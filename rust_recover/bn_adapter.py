"""Binary Ninja glue: build core inputs from a view, and write the recovered Rust metadata back.

Three rules hold for every access to Binary Ninja made here (the tests assert each one globally):

* Every access whose failure must not stop the run goes through :func:`guarded`, the one place that
  catches an exception: the failure is reported (logged at warn level, counted, listed in the report) and
  the element is skipped.  Cancellation always propagates.
* Every loop over a potentially large input polls cancellation through :class:`~.core.errors.Poller` and
  every cap that cuts a result is worded by :func:`~.core.errors.cap_text` ("at least N").
* Nothing the user, a PDB, an export or the loader named or typed is retyped or undefined
  (:func:`_protected_var`); a failed read counts as protected.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
import json
import re
from collections import Counter
from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core import elf, macho as machfile
from .core.detect import MAX_RAW_BYTES, detect, detect_more
from .core.errors import Cancelled, Poller, at_least, cap_text, sorted_polled
from .core.image import (KIND_DATA, KIND_RELRO, KIND_RODATA, MAX_IMAGE_BYTES, MAX_REGIONS, Image, Region,
                         flatten_spans)
from .core.location import match_locations, record_size
from .core.origin import assign, evidence_from_paths, vote
from .core.plan import (VAR_BYTES, VAR_LOCATION, VAR_STR, Plan, PlanOptions, build_plan, merge_comment,
                        strip_own_lines)
from .core.report import (NAME_NOT_READ, Analysis, crate_inventory, demotion_warnings, files_capped, files_capped_text,
                          is_partial, lower_bounds)
from .core.strslice import MAX_DECODE_WORK, MAX_TEXT_MEMORY, ScanOptions, scan

__all__ = [
    "LOCATION_TYPE", "LOGGER_NAME", "METADATA_KEY", "STR_TYPE", "TAG_TYPE", "AnalyzeOptions", "ApplySummary",
    "RemoveSummary", "analyze", "apply_plan", "guarded", "image_from_view", "load_state", "log", "raw_file_bytes",
    "remove_annotations", "show_message", "show_report", "type_source", "view_arch", "write_text",
]

LOGGER_NAME = "Rust Metadata Recover"
METADATA_KEY = "rust_recover.state"
#: Where a run records its annotations while the record at :data:`METADATA_KEY` cannot be read (that record is
#: never overwritten), so Remove Annotations can still take them back.  Same format.
SIDE_METADATA_KEY = "rust_recover.state.side"
#: Every data variable and tag this plugin ever wrote in the view (same format; Remove Annotations never
#: shrinks it).  Binary Ninja 6.0 does not undo ``store_metadata``/``remove_metadata``, so after a removal is
#: undone the annotations are back but the record at :data:`METADATA_KEY` is not: this history is how Remove
#: Annotations and Recover All still know them as this plugin's.
HISTORY_METADATA_KEY = "rust_recover.history"
STATE_FORMAT = "rust-recover-state"
STATE_VERSION = 1
TAG_TYPE = "Rust Origin"
TAG_ICON = "Rs"
STR_TYPE = "RustStr"
LOCATION_TYPE = "RustLocation"
#: Code references collected per panic location (or path string) at most.
MAX_REFS_PER_ADDRESS = 256
#: Code references collected in one analysis at most, over all panic locations and path strings (they and the
#: panic comment sites built from them are kept in memory); past it the remaining targets are not read.
MAX_TOTAL_REFS = 1_000_000
#: Callees followed per function when looking for vote candidates.
MAX_CALLEES = 256
#: Caller references read per allowed caller (``voteMaxCallers``) before a function counts as having too many.
CALLER_REFS_PER_CALLER = 64
MAX_LOGGED_ERRORS = 20
#: Changes (and removed items) between cancellation checks.
CHECK_EVERY = 1024
#: Data variables looked at inside the range of one new variable at most (see ``_protected_overlap``).
MAX_OVERLAP_CHECKS = 4096
#: Code references (and path strings) between two cancellation checks of the analysis.
REFS_POLL_EVERY = 256
#: Caller references (and data variables looked at by one overlap check) between two cancellation checks.
INNER_POLL_EVERY = 256
#: The detection evidence cap (per kind of evidence), the default of :func:`~.core.detect.detect`.
DETECT_MAX_EVIDENCE = 256

Progress = Optional[Callable[[str], None]]
CancelCheck = Optional[Callable[[], bool]]


# logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


def _check(cancelled: CancelCheck) -> None:
    if cancelled is not None and cancelled():
        raise Cancelled("cancelled")


Failure = Callable[[str, Exception], None]


def _log_failure(what: str, exc: Exception) -> None:
    log("warn", f"reading {what} failed: {type(exc).__name__}: {exc}")


def guarded(what: str, fn: Callable, *args, default=None, on_failure: Optional[Failure] = None):
    """``fn(*args)``, or ``default`` when it raises: the one guard of every Binary Ninja access.

    ``on_failure(what, exc)`` reports the failure (default: a warn-level log line); the caller then skips
    the element, so one bad element never stops (or undoes) the whole analysis, apply or removal.
    :class:`~.core.errors.Cancelled` always propagates.  This is the only function of the plugin that
    catches an exception without re-raising it (the engineering tests assert that).
    """
    try:
        return fn(*args)
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - one failed access must not stop the run; it is reported
        (on_failure if on_failure is not None else _log_failure)(what, exc)
        return default


# view -> core inputs


Warn = Callable[[str], None]


def _warn_log(text: str) -> None:
    log("warn", text)


def _read_or(warn: Warn, what: str, fn: Callable, default, consequence: str):
    """``fn()``, or ``default`` when it raises: the one guard of the view reads that build the image.

    The failure is passed to ``warn`` (logged at warn level and, during an analysis, listed in its
    warnings) with ``consequence``; cancellation propagates.
    """
    return guarded(what, fn, default=default,
                   on_failure=lambda failed, exc: warn(f"reading {failed} failed ({type(exc).__name__}: {exc}); "
                                                       f"{consequence}"))


def view_arch(bv, warn: Optional[Warn] = None) -> Tuple[int, bool]:
    """``(pointer size, little endian)`` of the view (8 / little endian when unknown or unreadable)."""
    warn = warn if warn is not None else _warn_log
    size = _read_or(warn, "the view's address size", lambda: getattr(bv, "address_size", None), None,
                    "the architecture's address size is used")
    if size not in (4, 8):
        size = _read_or(warn, "the architecture's address size",
                        lambda: getattr(getattr(bv, "arch", None), "address_size", None), None,
                        "8-byte pointers are assumed")
    if size not in (4, 8):
        size = 8
    big = _read_or(warn, "the view's byte order", lambda: getattr(bv, "endianness", None) == bn.Endianness.BigEndian,
                   False, "little endian is assumed")
    return int(size), not big


_CODE_SEMANTICS = 1
_RODATA_SEMANTICS = 2
_DATA_SEMANTICS = 3
_EXTERNAL_SEMANTICS = 4
#: Names of zero-fill sections (ELF and Mach-O).  A name proves nothing (a crafted file may give file-backed,
#: writable data that name), so such a section is listed like any other: only its file-backed bytes are read,
#: and when the file-backed bytes are not known its bytes are checked for data instead of scanned (see
#: :func:`image_from_view`), never left out silently.
_ZERO_FILL_SECTIONS = frozenset({".bss", ".tbss", ".sbss", "__bss", "__common", "__thread_bss"})
#: ``BinaryView.view_type`` of a Mach-O view: the only view type whose Mach-O load commands are read (see :func:`_is_relro`).
MACHO_VIEW_TYPE = "Mach-O"
#: Pieces (a section split at segment boundaries) listed at most; past it the listing stops with a warning.
MAX_SPAN_PIECES = 4 * MAX_REGIONS
#: Sections between two cancellation checks while the data sections are listed.
SECTIONS_POLL_EVERY = 256
#: Bytes of writable segments outside every section read at most to tell whether they hold data.
MAX_OUTSIDE_BYTES = 256 * 1024 * 1024
#: Bytes read per piece while the bytes outside every section are checked (cancellation is polled between).
OUTSIDE_CHUNK = 1024 * 1024


class _RelroProof:
    """The view address ranges proven read-only after relocation, found by bisection.

    ELF: the ``PT_GNU_RELRO`` range a loader applies (:func:`_relro_ranges`).  Mach-O: the segments whose load
    command carries ``SG_READ_ONLY`` (:func:`_macho_const_ranges`), each with its segment name (``names``).
    ``demoted`` collects, in order, the names of the Mach-O sections that :func:`_is_relro` refused although their
    name or the load commands claim a read-only segment (the caller warns once with their count).
    """

    __slots__ = ("starts", "ranges", "names", "demoted")

    def __init__(self, ranges: Sequence[Tuple[int, int]] = (), names: Optional[Sequence[str]] = None) -> None:
        order = sorted(range(len(ranges)), key=lambda number: tuple(ranges[number]))
        self.ranges = [(ranges[number][0], ranges[number][1]) for number in order]
        self.names = [names[number] if names is not None else "" for number in order]
        self.starts = [start for start, _ in self.ranges]
        self.demoted: Dict[str, None] = {}

    def holder(self, start: int, end: int) -> Optional[str]:
        """The segment name of the proven range holding ``[start, end)`` ("" for ELF), ``None`` when none does."""
        index = bisect.bisect_right(self.starts, start) - 1
        return self.names[index] if index >= 0 and end <= self.ranges[index][1] else None

    def covers(self, start: int, end: int) -> bool:
        return self.holder(start, end) is not None


def _macho_segment(name) -> str:
    """The segment part of a Mach-O section name as Binary Ninja gives it (``__DATA_CONST.__const``), else ""."""
    text = str(name)
    return text.partition(".")[0] if text.startswith("__") else ""


def _is_relro(name, start: int, end: int, proof: _RelroProof, macho: bool = False) -> bool:
    """True only when ``[start, end)`` is proven read-only after relocation (the one decision of KIND_RELRO).

    ELF (and every view that is not Mach-O): the range lies inside the ``PT_GNU_RELRO`` range the loader applies
    (no section name is trusted: without RELRO, ``.data.rel.ro``, ``.got`` and ``.init_array`` stay writable,
    and a crafted file may give a writable section any name).  Mach-O (only when ``macho``, i.e. the view's type
    is :data:`MACHO_VIEW_TYPE`): no name is trusted either.  The range must lie inside a segment whose load
    command carries ``SG_READ_ONLY`` (:func:`_macho_const_ranges`) AND the section's own segment name (Binary
    Ninja names a section ``<segment>.<section>``) must be that segment's name; when the two records disagree
    (a ``__DATA_CONST.<x>`` section in a writable ``__DATA`` segment, or a ``__DATA.<x>`` section inside a
    read-only segment), or a section names ``__DATA_CONST``/``__AUTH_CONST`` and no load command proves it, the
    piece stays writable and the section is added to ``proof.demoted`` (one counted warning, see :func:`_spans`).
    """
    if not macho:
        return proof.covers(start, end)
    segment = _macho_segment(name)
    holder = proof.holder(start, end)
    if holder is not None and holder == segment:
        return True
    if holder is not None or segment in machfile.CONST_SEGMENT_NAMES:
        proof.demoted.setdefault(str(name), None)
    return False


def _is_macho(bv, warn: Warn) -> bool:
    """True when the view's type is Mach-O (a failed read is not Mach-O: no section name is then trusted)."""
    return _read_or(warn, "the view's type", lambda: str(getattr(bv, "view_type", "") or ""), "",
                    "no Mach-O __DATA_CONST section is trusted to be read-only") == MACHO_VIEW_TYPE


def _macho_const_ranges(bv, segments: "_SegmentIndex", warn: Warn, cancelled: CancelCheck = None) -> _RelroProof:
    """The Mach-O segments proven read-only after the fixups, in view addresses (none when not proven).

    The load commands are read from the file (the parent view) and decided by :func:`.core.macho.const_segments`:
    a segment counts only when its command carries ``SG_READ_ONLY`` and no other segment command overlaps it
    (two commands claiming the same bytes are named in one warning and prove nothing).  The view may be
    rebased: the segments are moved by the difference that maps the segment holding the file's header onto the
    start of a view segment (none, or the view's start minus the lowest mapped segment), and each proven
    segment is kept only when it starts a segment of the view at the moved address (the unmatched ones are
    named in one warning).  Every failure proves nothing and keeps the data writable (uncertain).
    """
    consequence = "Mach-O __DATA_CONST data is treated as writable (its values are marked uncertain)"
    parent = _read_or(warn, "the file behind the view", lambda: getattr(bv, "parent_view", None), None, consequence)
    if parent is None:
        return _RelroProof()
    base = _read_or(warn, "the start of the file", lambda: int(getattr(parent, "start", 0) or 0), None, consequence)
    head = None if base is None else _read_or(warn, "the Mach-O header",
                                              lambda: bytes(parent.read(base, machfile.HEADER_BYTES_64) or b""), b"",
                                              consequence)
    if not head or not machfile.is_macho(head):
        return _RelroProof()  # a universal or unknown header proves nothing (the sections are counted and warned)
    needed = _read_or(warn, "the size of the Mach-O load commands", lambda: machfile.header_bytes_needed(head), None,
                      consequence)
    table = None if needed is None else _read_or(warn, "the Mach-O load commands",
                                                 lambda: bytes(parent.read(base, needed) or b""), None, consequence)
    commands = None if table is None else _read_or(warn, "the Mach-O load commands",
                                                   lambda: machfile.segment_commands(table, cancelled=cancelled), None,
                                                   consequence)
    found = None if commands is None else _read_or(warn, "the Mach-O segments",
                                                   lambda: machfile.const_segments(commands, cancelled=cancelled), None,
                                                   consequence)
    if found is None:
        return _RelroProof()
    if found.conflicting:
        shown = [f"{name} {lo:#x}-{hi:#x}" for lo, hi, name in found.conflicting]
        warn(f"{len(found.conflicting)} Mach-O segments marked SG_READ_ONLY are overlapped by another segment command "
             f"({_shown(shown)}), so which segment holds those bytes is not known; {consequence}")
    if not found.proven:
        return _RelroProof()
    start = _read_or(warn, "the view's start", lambda: int(bv.start), None, consequence)
    deltas = [0] + ([start - found.lowest] if start is not None and found.lowest is not None else [])
    delta = next((d for d in deltas if found.anchor is not None and segments.start_at(found.anchor + d) is not None),
                 None)
    ranges: List[Tuple[int, int]] = []
    names: List[str] = []
    unmatched: List[str] = []
    for lo, hi, name in Poller(cancelled, SECTIONS_POLL_EVERY, "cancelled while reading the Mach-O segments").each(
            found.proven):
        if delta is None or segments.start_at(lo + delta) is None:
            unmatched.append(f"{name} {lo:#x}-{hi:#x}")
            continue
        ranges.append((lo + delta, hi + delta))
        names.append(name)
    if unmatched:
        warn(f"{len(unmatched)} Mach-O segments marked SG_READ_ONLY could not be matched to a segment of the view "
             f"({_shown(unmatched)}); {consequence}")
    return _RelroProof(ranges, names)


def _relro_ranges(bv, segments: "_SegmentIndex", warn: Warn, cancelled: CancelCheck = None) -> _RelroProof:
    """The ``PT_GNU_RELRO`` ranges of the ELF file behind ``bv``, in view addresses (none when not proven).

    The program headers are read from the file (the parent view).  Each range is moved by the difference
    between the view's start and the lowest ``PT_LOAD`` address, and kept only when the ``PT_LOAD`` that
    holds it starts a segment of the view at the moved address (so a rebased or unusual mapping never
    makes writable data look static).  Every failure keeps the data writable (uncertain), with a warning;
    the ranges that match no segment are named in one warning.  Only the range a loader applies is proven:
    that of the LAST ``PT_GNU_RELRO`` entry (:attr:`.core.elf.ProgramHeaders.protected`; glibc and musl keep
    only that one), so the matched ranges of earlier entries are named in one warning and stay writable.  The
    ``PT_LOAD`` holding a range is found by bisection (linear overall), and ``cancelled`` is polled while the
    ranges are matched.
    """
    consequence = "relocated data is treated as writable (its values are marked uncertain)"
    parent = _read_or(warn, "the file behind the view", lambda: getattr(bv, "parent_view", None), None, consequence)
    if parent is None:
        return _RelroProof()
    base = _read_or(warn, "the start of the file", lambda: int(getattr(parent, "start", 0) or 0), None, consequence)
    if base is None:
        return _RelroProof()
    head = _read_or(warn, "the file header", lambda: bytes(parent.read(base, elf.IDENT_BYTES) or b""), b"",
                    consequence)
    if not elf.is_elf(head):
        return _RelroProof()
    needed = _read_or(warn, "the size of the ELF program headers", lambda: elf.header_bytes_needed(head), None,
                      consequence)
    table = None if needed is None else _read_or(warn, "the ELF program headers",
                                                 lambda: bytes(parent.read(base, needed) or b""), None, consequence)
    headers = None if table is None else _read_or(warn, "the ELF program headers",
                                                  lambda: elf.program_headers(table), None, consequence)
    if headers is None or not headers.relro or not headers.loads:
        return _RelroProof()
    said: List[str] = []

    def warn_said(text: str) -> None:
        said.append(text)
        warn(text)
    if not _loader_applies_relro(parent, base, head, headers, warn_said, consequence, cancelled):
        if said:  # the real reason (a failed read, an unknown dynamic table or flags) was given at warn level
            return _RelroProof()
        log("info", f"the file has {len(headers.relro)} PT_GNU_RELRO ranges but no dynamic loader is known to load "
                    "it (no PT_INTERP, and it is not a shared library: not ET_DYN, no PT_DYNAMIC table, or its "
                    "DT_FLAGS_1 marks a static-pie): a statically linked program relocates "
                    "itself and may never protect them (musl does not), so relocated data is treated as writable "
                    "(its values are marked uncertain)")
        return _RelroProof()
    start = _read_or(warn, "the view's start", lambda: int(bv.start), None, consequence)
    if start is None:
        return _RelroProof()
    loads = sorted(headers.loads)
    delta = start - loads[0][0]
    starts = [vaddr for vaddr, _ in loads]
    widest: List[Tuple[int, int]] = []  # (end, vaddr) of the load reaching furthest among those starting so far
    for vaddr, size in loads:
        widest.append(max(widest[-1], (vaddr + size, vaddr)) if widest else (vaddr + size, vaddr))
    poll = Poller(cancelled, SECTIONS_POLL_EVERY, "cancelled while reading the RELRO ranges")
    proven: List[Tuple[int, int]] = []
    unmatched: List[str] = []
    superseded: List[str] = []
    applied = set(headers.protected)
    for lo, hi in poll.each(headers.relro):
        index = bisect.bisect_right(starts, lo) - 1
        load = widest[index][1] if index >= 0 and hi <= widest[index][0] else None
        mapped = None if load is None else segments.start_at(load + delta)
        if mapped is None or mapped != load + delta:
            unmatched.append(f"{lo:#x}-{hi:#x}")
            continue
        if (lo, hi) not in applied:
            superseded.append(f"{lo:#x}-{hi:#x}")  # a later PT_GNU_RELRO entry replaces it in the loader
            continue
        proven.append((lo + delta, hi + delta))
    if unmatched:
        warn(f"{len(unmatched)} RELRO ranges of the file could not be matched to a segment of the view "
             f"({_shown(unmatched)}); {consequence}")
    if superseded:
        warn(f"the file has {headers.relro_entries} PT_GNU_RELRO program headers and a dynamic loader (glibc, musl) "
             f"protects only the range of the last one, so {len(superseded)} RELRO ranges of earlier ones are not "
             f"proven read-only ({_shown(superseded)}); {consequence}")
    return _RelroProof(proven)


def _loader_applies_relro(parent, base: int, head: bytes, headers: "elf.ProgramHeaders", warn: Warn,
                          consequence: str, cancelled: CancelCheck = None) -> bool:
    """True when a dynamic loader, which applies ``PT_GNU_RELRO``, is known to load the file (:func:`.core.elf.relro_applied`).

    A shared object's ``PT_DYNAMIC`` table is read from the file (at most :data:`~.core.elf.MAX_DYNAMIC_BYTES`)
    to tell it from a static-pie (``DF_1_PIE``); a failed read, and flags that are not known (the table passes
    the cap or ends before ``DT_NULL``, or its ``DT_FLAGS_1`` entries disagree: :func:`.core.elf.dynamic_flags`),
    prove nothing and are named at warn level with that reason.
    """
    flags = None
    if not headers.interp and headers.shared_object and headers.dynamic_conflict:
        warn("the file has several PT_DYNAMIC program headers that disagree, so whether it is a shared library or a "
             f"static-pie is not known; {consequence}")
    if not headers.interp and headers.shared_object and headers.dynamic is not None:
        offset, size = headers.dynamic
        table = _read_or(warn, "the ELF dynamic table",
                         lambda: bytes(parent.read(base + offset, min(size, elf.MAX_DYNAMIC_BYTES)) or b""), None,
                         consequence)
        found = None if table is None else _read_or(warn, "the ELF dynamic table",
                                                    lambda: elf.dynamic_flags(head, table, declared_size=size,
                                                                              cancelled=cancelled),
                                                    None, consequence)
        if found is not None:
            flags = found.value
            _warn_unknown_flags(found, size, warn, consequence)
    return elf.relro_applied(headers, flags)


def _warn_unknown_flags(found: "elf.DynamicFlags", size: int, warn: Warn, consequence: str) -> None:
    """Name at warn level why the ``DT_FLAGS_1`` of a shared object is not known (nothing when it is)."""
    if found.unknown == elf.UNKNOWN_CAPPED:
        warn(cap_text("the read of the ELF dynamic table", f"{elf.MAX_DYNAMIC_BYTES:#x} bytes", size,
                      "bytes are in the table (its PT_DYNAMIC file size)",
                      "no DT_NULL entry was found in the bytes read, so whether the file is a shared library or a "
                      f"static-pie (DF_1_PIE) is not known; {consequence}"))
    elif found.unknown == elf.UNKNOWN_TRUNCATED:
        warn("the ELF dynamic table ends before its DT_NULL entry, so whether the file is a shared library or a "
             f"static-pie (DF_1_PIE) is not known; {consequence}")
    elif found.unknown == elf.UNKNOWN_CONFLICT:
        shown = ", ".join(f"{value:#x}" for value in found.values[:MAX_LOGGED_ERRORS])
        warn(f"the ELF dynamic table has {len(found.values)} DT_FLAGS_1 entries that disagree ({shown}), so "
             f"whether the file is a shared library or a static-pie (DF_1_PIE) is not known; {consequence}")


def _shown(items: Sequence[str]) -> str:
    """The first :data:`MAX_LOGGED_ERRORS` of ``items`` for one aggregated warning."""
    return ", ".join(items[:MAX_LOGGED_ERRORS]) + (", ..." if len(items) > MAX_LOGGED_ERRORS else "")


class _SegmentIndex:
    """Segments sorted by start, found by bisection (no linear scan per section).

    The bounds of each segment are read once, each through :func:`guarded`: a segment whose bounds cannot be
    read is skipped (counted in ``skipped``), never the whole index.  ``complete`` is False when a segment was
    skipped or the segments could not be listed: a section found in no segment is then of unknown kind and
    treated as writable (see :func:`_data_kind`), so a failed read never makes data look static.
    """

    __slots__ = ("starts", "ends", "segments", "complete", "skipped", "piece_starts", "piece_ends", "piece_segments",
                 "_nonempty_starts")

    def __init__(self, segments: Optional[Sequence], cancelled: CancelCheck = None) -> None:
        poll = Poller(cancelled, SECTIONS_POLL_EVERY, "cancelled while listing the segments")
        failed: List[str] = []
        bounds = []
        for number, segment in enumerate(poll.each(segments if segments is not None else ())):
            found = guarded(f"the bounds of segment {number}", lambda g=segment: (int(g.start), int(g.end)),
                            on_failure=lambda what, exc: failed.append(f"{what} ({type(exc).__name__}: {exc})"))
            if found is not None:
                bounds.append((found[0], found[1], number, segment))
        bounds.sort(key=lambda item: (item[0], item[2]))
        self.starts = [start for start, _, _, _ in bounds]
        self.ends = [end for _, end, _, _ in bounds]
        self.segments = [segment for _, _, _, segment in bounds]
        self.skipped = failed
        self.complete = segments is not None and not failed
        self.piece_starts, self.piece_ends, self.piece_segments = _cover(bounds)
        self._nonempty_starts = {start for start, end, _, _ in bounds if end > start}

    def _piece(self, addr: int) -> int:
        index = bisect.bisect_right(self.piece_starts, addr) - 1
        return index if index >= 0 and addr < self.piece_ends[index] else -1

    def at(self, addr: int):
        """What holds ``addr``: its segment, the :class:`_Overlap` of every segment holding it, or ``None``."""
        index = self._piece(addr)
        return self.piece_segments[index] if index >= 0 else None

    def start_at(self, addr: int) -> Optional[int]:
        """``addr`` when a (non-empty) segment starts exactly there, else ``None``: only an exact start proves a
        mapping (see :func:`_relro_ranges`); a set lookup, so overlapping segments never hide or fake one."""
        return addr if addr in self._nonempty_starts else None

    def pieces(self, start: int, end: int) -> Iterator[Tuple[int, int, object]]:
        """``[start, end)`` split at segment boundaries: ``(lo, hi, holder)`` found by bisection.

        Every byte of the range is in exactly one piece, and the piece carries everything that holds that
        byte: one segment, or an :class:`_Overlap` (the weakest flags of every segment holding it) where
        segments overlap, so a byte is static only when no segment holding it is writable (a section running
        from a read-only into a writable segment is split, and a read-only segment nested in a writable one
        never makes the outer segment's bytes static).
        """
        position = start
        while position < end:
            index = self._piece(position)
            if index >= 0:
                stop = min(end, self.piece_ends[index])
                yield position, stop, self.piece_segments[index]
            else:
                following = bisect.bisect_right(self.piece_starts, position)
                stop = min(end, self.piece_starts[following]) if following < len(self.piece_starts) else end
                yield position, stop, None
            position = stop


class _Overlap:
    """The flags of bytes held by several (overlapping) segments: the weakest of them, so they are never static.

    Writable unless every segment holding the bytes says it is not; executable when any says it is; backed by
    the file when any is (``data_length`` is the sum of their file sizes, unknown when any of them is unknown
    or cannot be read).  Built from running counts, so each piece costs O(1) however many segments hold it.
    """

    __slots__ = ("count", "writable", "executable", "data_length")

    def __init__(self, count: int, writable: int, executable: int, unknown_length: int, length: int) -> None:
        self.count = count
        self.writable = writable > 0
        self.executable = executable > 0
        self.data_length = None if unknown_length else length


def _flag(segment, name: str):
    """One flag of a segment; ``None`` (unknown, never static) when it cannot be read (logged at warn level)."""
    return guarded(f"the {name} flag of a segment", lambda: getattr(segment, name, None))


def _segment_flags(segment) -> Tuple[int, int, int, int]:
    """``(maybe writable, executable, file size unknown, file size)`` of one segment, each read once."""
    length = _flag(segment, "data_length")
    known = isinstance(length, int) and not isinstance(length, bool)
    return (int(_flag(segment, "writable") is not False), int(_flag(segment, "executable") is True),
            int(not known), int(length) if known else 0)


def _cover(bounds: Sequence[Tuple[int, int, int, object]]) -> Tuple[List[int], List[int], List[object]]:
    """The address space held by the segments in ``bounds`` (sorted by start), cut where any segment starts or
    ends: ``(starts, ends, holders)`` with each holder the one segment holding that piece, or an
    :class:`_Overlap` of all of them.  Segments that do not overlap are taken as they are (no flag is read);
    otherwise one sweep with a heap of the open segments' ends (``O(n log n)``, at most ``2n`` pieces, O(1)
    per piece through running counts of the open segments' flags)."""
    live = [(start, end, segment) for start, end, _, segment in bounds if end > start]
    reach = None
    overlapping = False
    for start, end, _ in live:
        overlapping = overlapping or (reach is not None and start < reach)
        reach = end if reach is None else max(reach, end)
    if not overlapping:
        return [item[0] for item in live], [item[1] for item in live], [item[2] for item in live]
    flags = [_segment_flags(segment) for _, _, segment in live]
    starts: List[int] = []
    ends: List[int] = []
    holders: List[object] = []
    heap: List[Tuple[int, int]] = []  # (end, position) of the open segments
    active: Dict[int, None] = {}
    counts = [0, 0, 0, 0]
    following = 0

    def boundary() -> Optional[int]:
        candidates = [live[following][0]] if following < len(live) else []
        if heap:
            candidates.append(heap[0][0])
        return min(candidates) if candidates else None

    address = boundary()
    while address is not None:
        while heap and heap[0][0] == address:
            _, position = heapq.heappop(heap)
            del active[position]
            counts = [have - flag for have, flag in zip(counts, flags[position])]
        while following < len(live) and live[following][0] == address:
            heapq.heappush(heap, (live[following][1], following))
            active[following] = None
            counts = [have + flag for have, flag in zip(counts, flags[following])]
            following += 1
        upto = boundary()
        if active and upto is not None:
            if len(active) == 1:
                holder = live[next(iter(active))][2]
            else:
                holder = _Overlap(len(active), *counts)
            starts.append(address)
            ends.append(upto)
            holders.append(holder)
        address = upto
    return starts, ends, holders


def _segment_at(segments, addr: int):
    index = segments if isinstance(segments, _SegmentIndex) else _SegmentIndex(segments)
    return index.at(addr)


def _view_segments(bv, warn: Warn) -> Optional[List]:
    """The view's segments; ``None`` (with a warning) when they cannot be listed."""
    return _read_or(warn, "the view's segments", lambda: list(getattr(bv, "segments", None) or []), None,
                    "the segments are not used (all section bytes are read, and sections whose segment is not "
                    "known are treated as writable)")


def _writable(segment) -> bool:
    """True unless ``segment`` says it is not writable (an unknown answer counts as writable, never static)."""
    return getattr(segment, "writable", None) is not False


def _data_kind(semantics: int, segment, known: bool) -> str:
    """The one decision of whether a section's bytes are static (:data:`~.core.image.KIND_RODATA`) or writable.

    The segment's flags are the run-time truth: a section in a writable segment is writable whatever its
    semantics (a read-only data section linked into a writable segment, Mach-O ``__DATA.__const``).  Without
    a segment, read-only data semantics are trusted only when every segment of the view could be read
    (``known``); default semantics, a missing segment or a failed read are writable.  :func:`_is_relro` may
    then prove writable data read-only after relocation.
    """
    if semantics == _DATA_SEMANTICS:
        return KIND_DATA
    if segment is not None:
        return KIND_DATA if _writable(segment) else KIND_RODATA
    return KIND_RODATA if semantics == _RODATA_SEMANTICS and known else KIND_DATA


def _unscanned_writable(segment, index: "_SegmentIndex") -> bool:
    """True when bytes of a section that is not scanned as data (code or external semantics) in ``segment`` may
    be writable file-backed bytes: the segment is writable (or its flags are unknown) and backed by the file
    (or its file size is unknown), or no segment holds them while the segment list is incomplete.  A piece in
    no segment of a complete list is not mapped at run time, so nothing can write it."""
    if segment is None:
        return not index.complete
    if not _writable(segment):
        return False
    backed = getattr(segment, "data_length", None)
    return backed is None or int(backed) > 0


def _section_span(name, section, segments, proof: Optional[_RelroProof] = None, macho: bool = False,
                  executable_writable: Optional[List[str]] = None) -> List[Tuple[int, int, str, str]]:
    """The data spans of one section (none: code or external); raises when it cannot be read.

    The section is split at segment boundaries (:meth:`_SegmentIndex.pieces`) and the kind of every piece
    comes from :func:`_data_kind` with the segment that holds that piece, so a section that runs from a
    read-only segment into a writable one is static only where it is read-only.  Writable data is
    :data:`~.core.image.KIND_RELRO` only where :func:`_is_relro` proves it read-only after relocation;
    otherwise it is :data:`~.core.image.KIND_DATA` (values there are marked uncertain).  A piece of default
    semantics in an executable segment is code and is skipped; when that segment is also writable (or its
    flags are unknown) the section's name is added to ``executable_writable`` once, however many such pieces it
    has, so the caller can warn with an exact count (a string found only in the file may then lie there, in
    writable bytes).

    A section of code or external semantics is never scanned as data, but its pieces go through the same
    segment check (:func:`_unscanned_writable`): a piece in a writable segment (executable or not, such as a
    PowerPC bss-plt ``.plt``), or in no known segment while the segment list is incomplete, is named in
    ``executable_writable`` too, so writable bytes are never left unscanned silently.
    """
    semantics = int(getattr(section, "semantics", 0))
    index = segments if isinstance(segments, _SegmentIndex) else _SegmentIndex(segments)
    start, end = int(section.start), int(section.end)
    if semantics in (_CODE_SEMANTICS, _EXTERNAL_SEMANTICS):
        if executable_writable is not None and \
                any(_unscanned_writable(segment, index) for _, _, segment in index.pieces(start, end)):
            executable_writable.append(str(name))
        return []
    proof = proof if proof is not None else _RelroProof()
    spans: List[Tuple[int, int, str, str]] = []
    named = False  # the section is named once, however many executable and writable pieces it has
    for lo, hi, segment in index.pieces(start, end):
        if semantics not in (_RODATA_SEMANTICS, _DATA_SEMANTICS) and segment is not None and \
                getattr(segment, "executable", False) is True:
            if _writable(segment) and executable_writable is not None and not named:
                executable_writable.append(str(name))
                named = True
            continue
        kind = _data_kind(semantics, segment, index.complete)
        if kind == KIND_DATA and _is_relro(name, lo, hi, proof, macho):
            kind = KIND_RELRO
        spans.append((lo, hi, str(name), kind))
    return spans


def _section_bounds_and_spans(name, section, segments, proof: _RelroProof, macho: bool,
                              executable_writable: List[str]) -> Tuple[Tuple[int, int], List[Tuple[int, int, str, str]]]:
    """``((start, end), data spans)`` of one section (see :func:`_section_span`); raises when it cannot be read."""
    bounds = (int(section.start), int(section.end))
    return bounds, _section_span(name, section, segments, proof, macho, executable_writable)


def _merged(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """``ranges`` sorted and merged where they overlap or touch (empty ranges dropped)."""
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted(r for r in ranges if r[1] > r[0]):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _uncovered(covered: List[Tuple[int, int]], starts: List[int], start: int, end: int) -> List[Tuple[int, int]]:
    """The parts of ``[start, end)`` outside the merged, sorted ``covered`` ranges (``starts``: their starts)."""
    gaps: List[Tuple[int, int]] = []
    position = start
    index = max(0, bisect.bisect_right(starts, start) - 1)
    while index < len(covered) and covered[index][0] < end:
        lo, hi = covered[index]
        if hi > position:
            if lo > position:
                gaps.append((position, lo))
            position = max(position, hi)
        index += 1
    if position < end:
        gaps.append((position, end))
    return gaps


def _unscanned_code(segment, label: str, executable_writable: List[str]) -> bool:
    """True when ``segment`` holds code (executable, or its executable flag is unknown) and is not scanned as data.

    The one check of segment bytes that are skipped as code, used for the bytes outside every section
    (:func:`_gap_spans`) and for whole segments of a view without sections (:func:`_segment_span`): when the
    segment is also writable (or its writable flag is unknown) ``label`` is named in ``executable_writable``,
    so the caller warns, the results are partial and a value found only in the file behind the view (which may
    lie in those run-time-writable bytes) is marked uncertain, never shown as a static fact.
    """
    if getattr(segment, "executable", False) is False:
        return False
    if _writable(segment):
        executable_writable.append(label)
    return True


def _gap_spans(segment, lo_hi: Tuple[int, int], gaps: List[Tuple[int, int]], proof: _RelroProof,
               executable_writable: List[str]) -> List[Tuple[int, int]]:
    """The writable ones of ``gaps`` (bytes of ``segment`` outside every section); raises when a flag cannot be read.

    Executable bytes are code (a segment that is also writable is named in ``executable_writable``, so a
    version string found only in the file is marked uncertain); unreadable bytes hold nothing to read;
    read-only bytes (and those ``PT_GNU_RELRO`` proves read-only) cannot make a value found in the file
    uncertain, so only the writable gaps are returned.
    """
    if _unscanned_code(segment, f"segment {lo_hi[0]:#x}-{lo_hi[1]:#x}", executable_writable):
        return []
    if getattr(segment, "readable", True) is False or not _writable(segment):
        return []
    return [(lo, hi) for lo, hi in gaps if not proof.covers(lo, hi)]


def _past_cap(count: int, cap: int, warn: Warn, what: str, unit: str, consequence: str) -> bool:
    """True when ``count`` passed ``cap``: the one check of every listing cap of the adapter.

    A cut is never silent: it is warned (logged at warn level and, during an analysis, listed in its warnings,
    which makes the input partial) and worded by :func:`~.core.errors.cap_text` ("at least N").
    """
    if count <= cap:
        return False
    warn(cap_text(what, f"{cap} {unit}", count, f"{unit} were listed", consequence))
    return True


def _segment_gaps(index: _SegmentIndex, sections: Sequence[Tuple[int, int]], proof: _RelroProof,
                  executable_writable: List[str], skipped: Callable[[str], None],
                  cancelled: CancelCheck = None, warn: Optional[Warn] = None) -> List[Tuple[int, int]]:
    """Writable segment bytes that no section covers (linear: bisection into the merged sections).

    Each segment's flags are read through :func:`guarded`; a segment whose flags cannot be read is passed to
    ``skipped`` (named in a warning, so the results are partial) and left out.  Past :data:`MAX_SPAN_PIECES`
    pieces the listing stops with a warning (:func:`_past_cap`), so the input is partial and a value found only
    in the file behind the view is never a static fact (it may lie in the gaps that were not checked).
    """
    warn = warn if warn is not None else _warn_log
    covered = _merged(sections)
    starts = [lo for lo, _ in covered]
    poll = Poller(cancelled, SECTIONS_POLL_EVERY, "cancelled while listing the segments")
    spans: List[Tuple[int, int]] = []
    for number in poll.each(range(len(index.segments))):
        lo_hi = (index.starts[number], index.ends[number])
        gaps = _uncovered(covered, starts, *lo_hi)
        if not gaps:
            continue
        found = _read_or(skipped, f"segment {lo_hi[0]:#x}-{lo_hi[1]:#x}",
                         lambda s=index.segments[number], b=lo_hi, g=gaps: _gap_spans(s, b, g, proof,
                                                                                      executable_writable),
                         None, "skipped")
        spans.extend(found or ())
        if _past_cap(len(spans), MAX_SPAN_PIECES, warn, "listing the writable bytes outside every section", "pieces",
                     "the segments past them were not checked, so the results are partial (every count is a lower "
                     "bound) and a rustc version string found only in the file behind the view is marked uncertain"):
            break
    return spans


def _segment_span(segment, label: str, executable_writable: List[str]) -> Optional[Tuple[int, int, str, str]]:
    """The data span of a whole segment of a view without sections (None: code or unreadable).

    Code goes through :func:`_unscanned_code`, as the bytes outside every section do, so an executable segment
    that is also writable (RWX) is named in ``executable_writable`` and never left unscanned silently.
    """
    if _unscanned_code(segment, label, executable_writable) or not getattr(segment, "readable", True):
        return None
    kind = KIND_DATA if _writable(segment) else KIND_RODATA
    return int(segment.start), int(segment.end), "", kind


def _skipped_note(warn: Warn, what: str, skipped: List[str]) -> None:
    if skipped:
        warn(f"{len(skipped)} {what} could not be read and were not scanned ({_shown(skipped)}); the results are "
             "partial")


def _spans(bv, warn: Optional[Warn] = None, cancelled: CancelCheck = None,
           outside: Optional[List[Tuple[int, int]]] = None) -> List[Tuple[int, int, str, str]]:
    """``(start, end, name, kind)`` data spans of the view, sorted and without overlaps.

    ``outside`` (when given) receives the ranges of writable segment bytes that no section covers (see
    :func:`_segment_gaps`); they are not scanned, and :func:`analyze` checks whether they hold data.

    A section or segment whose properties cannot be read is skipped and named through ``warn``.  Where
    sections overlap, :func:`~.core.image.flatten_spans` gives each byte the least static kind of the
    sections covering it (writable bytes are never made static by a read-only section over them).
    """
    warn = warn if warn is not None else _warn_log
    poll = Poller(cancelled, SECTIONS_POLL_EVERY, "cancelled while listing the data sections")
    spans: List[Tuple[int, int, str, str]] = []
    segments = _view_segments(bv, warn)
    sections = _read_or(warn, "the view's sections", lambda: dict(getattr(bv, "sections", None) or {}), {},
                        "the segments are scanned instead")
    index = _SegmentIndex(segments, cancelled)
    if index.skipped:
        warn(f"the bounds of {len(index.skipped)} segments could not be read ({_shown(index.skipped)}); those "
             "segments are skipped, and sections in no known segment are treated as writable (their values are "
             "marked uncertain)")
    is_macho = _is_macho(bv, warn) if sections else False
    if is_macho:
        proof = _macho_const_ranges(bv, index, warn, cancelled)
    else:
        proof = _relro_ranges(bv, index, warn, cancelled) if sections else _RelroProof()
    skipped: List[str] = []
    executable_writable: List[str] = []
    covered: List[Tuple[int, int]] = []
    capped = False
    for name, section in poll.each(sections.items()):
        found = _read_or(skipped.append, f"section {name}",
                         lambda: _section_bounds_and_spans(name, section, index, proof, is_macho, executable_writable),
                         None, "skipped")
        if found is not None:
            covered.append(found[0])
            spans.extend(found[1])
        if _past_cap(len(spans), MAX_SPAN_PIECES, warn, "listing the data sections", "pieces",
                     "the sections past them were not scanned, so the results are partial (every count is a lower "
                     "bound)"):
            capped = True
            break
    _skipped_note(warn, "sections", skipped)
    if proof.demoted:
        # one counted warning for every Mach-O section whose read-only claim is not proven (see _is_relro)
        demoted = list(proof.demoted)
        warn(f"{at_least(len(demoted), capped)} Mach-O sections in writable segments are not proven read-only after "
             f"the fixups ({_shown(demoted)}): the section's segment name and the segment load command holding it "
             "disagree, or no load command of the file marks that segment SG_READ_ONLY (or it matches no segment of "
             "the view); their values are treated as writable (marked uncertain)")
    if sections and not capped and outside is not None:
        # Writable bytes of a segment that no section covers are listed, so analyze can tell whether they hold
        # data: they are never taken for static bytes, or left out, silently.
        gap_skipped: List[str] = []
        outside.extend(_segment_gaps(index, covered, proof, executable_writable, gap_skipped.append, cancelled, warn))
        _skipped_note(warn, "segments (their bytes outside every section)", gap_skipped)
    if not sections:
        for number, segment in enumerate(poll.each(segments or [])):
            span = _read_or(skipped.append, f"segment {number}",
                            lambda: _segment_span(segment, f"segment {number}", executable_writable), None,
                            "skipped")
            if span is not None:
                spans.append(span)
        _skipped_note(warn, "segments", skipped)
    if executable_writable:
        warn(f"{len(executable_writable)} sections of code or external semantics in writable segments, or sections "
             "of default semantics (or segment bytes outside every section, or whole segments of a view without "
             "sections) in segments that are both executable "
             f"and writable ({_shown(executable_writable)}), were not scanned as data, so the results are partial "
             "and a rustc version string found only in the file behind the view may lie in them and is marked "
             "uncertain")
    return flatten_spans(spans, cancelled=cancelled)


_UNKNOWN = object()


def _backed_range(segment):
    """``(start, stop)`` of the file-backed bytes of ``segment``, ``None`` when none, ``_UNKNOWN`` when unknown."""
    data_length = getattr(segment, "data_length", None)
    if data_length is None:
        return _UNKNOWN
    start = int(segment.start)
    stop = min(int(segment.end), start + max(0, int(data_length)))
    return (start, stop) if stop > start else None


def _backed_ranges(bv, warn: Optional[Warn] = None, cancelled: CancelCheck = None) -> Optional[List[Tuple[int, int]]]:
    """Merged ranges of the bytes the segments take from the file (``None``: unknown, read everything)."""
    warn = warn if warn is not None else _warn_log
    poll = Poller(cancelled, SECTIONS_POLL_EVERY, "cancelled while listing the segments")
    segments = _view_segments(bv, warn)
    if not segments:
        return None
    ranges: List[Tuple[int, int]] = []
    for index, segment in enumerate(poll.each(segments)):
        found = _read_or(warn, f"the file size of segment {index}", lambda: _backed_range(segment), _UNKNOWN,
                         "every section byte is read (bytes not in the file may read as zeros)")
        if found is _UNKNOWN:
            return None
        if found is not None:
            ranges.append(found)
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def image_from_view(bv, max_bytes: int = MAX_IMAGE_BYTES, *, cancelled: CancelCheck = None,
                    max_regions: int = MAX_REGIONS, outside: Optional[List[Tuple[int, int]]] = None) -> Image:
    """The data sections of ``bv`` (only bytes backed by the file).

    Parts past ``max_bytes``, and regions past ``max_regions`` (the core's own cap), are left out with a
    warning that says "at least N" (logged at warn level and listed in the analysis), never by failing.
    Each kind of cut (the byte cap, failed reads, short reads) is one aggregated warning with its count, not
    one line per piece.  ``cancelled`` is polled before every read.
    """
    regions: List[Region] = []
    warnings: List[str] = []

    def warn(text: str) -> None:
        log("warn", text)
        warnings.append(text)
    poll = Poller(cancelled, 1, "cancelled while reading the data sections")
    ptrsize, little = view_arch(bv, warn)
    backed = _backed_ranges(bv, warn, cancelled)
    total = 0
    gaps: Optional[List[Tuple[int, int]]] = [] if outside is not None else None
    pieces: List[Tuple[int, int, str, str]] = []
    zero_fill: List[Tuple[int, int]] = []
    for start, end, name, kind in _spans(bv, warn, cancelled, gaps):
        if backed is None and name in _ZERO_FILL_SECTIONS:
            # which of its bytes the file backs is not known: checked for data (not scanned), never left out
            zero_fill.append((start, end))
            continue
        pieces.extend((lo, hi, name, kind) for lo, hi in ([(start, end)] if backed is None else
                                                          [(max(start, lo), min(end, hi))
                                                           for lo, hi in _overlapping(backed, start, end)]))
    if zero_fill and outside is None:
        warn(f"{len(zero_fill)} pieces of sections named as zero-fill were not scanned (the bytes the file backs "
             "are not known), so the results are partial")
    over_cap: List[str] = []
    unreadable: List[str] = []
    short: List[str] = []
    for number, (lo, hi, name, kind) in enumerate(pieces):
        poll()
        if len(regions) >= max_regions:
            warn(cap_text("reading the data sections", f"{max_regions} regions", len(regions), "regions were read",
                          f"{len(pieces) - number} more pieces of sections or segments were not scanned, so the "
                          "results are partial (every count is a lower bound)"))
            break
        length = hi - lo
        label = f"{name or hex(lo)} ({length:#x} bytes at {lo:#x})"
        if total + length > max_bytes:
            over_cap.append(label)
            continue
        raw = guarded(label, lambda: bv.read(lo, length) or b"", default=None,
                      on_failure=lambda what, exc: unreadable.append(f"{what}: {type(exc).__name__}: {exc}"))
        if raw is None:
            continue
        if len(raw) < length:
            short.append(f"{len(raw):#x} of {label}")
        total += len(raw)
        if raw:
            regions.append(Region(lo, bytes(raw), name, kind))
    if over_cap:
        warn(cap_text("reading the data sections", f"{max_bytes:#x} bytes", total, "bytes were read",
                      f"{len(over_cap)} more pieces of sections or segments were not scanned ({_shown(over_cap)}), "
                      "so the results are partial (every count is a lower bound)"))
    if unreadable:
        warn(f"{len(unreadable)} pieces of sections or segments could not be read ({_shown(unreadable)}); they were "
             "not scanned, so the results are partial")
    if short:
        warn(f"only part of {len(short)} pieces of sections or segments could be read ({_shown(short)}); the rest "
             "was not scanned, so the results are partial")
    if outside is not None:
        # only the file-backed part of the gaps (zero fill past it holds nothing)
        outside.extend((max(start, lo), min(end, hi)) for start, end in gaps or ()
                       for lo, hi in ([(start, end)] if backed is None else _overlapping(backed, start, end)))
        outside.extend(zero_fill)
    return Image(regions, pointer_size=ptrsize, little_endian=little, warnings=warnings)


def _overlapping(ranges: List[Tuple[int, int]], start: int, end: int) -> List[Tuple[int, int]]:
    """The merged, sorted ``ranges`` that overlap ``[start, end)``, found by bisection."""
    index = max(0, bisect.bisect_right(ranges, (start, start)) - 1)
    found = []
    while index < len(ranges) and ranges[index][0] < end:
        lo, hi = ranges[index]
        if hi > start:
            found.append((lo, hi))
        index += 1
    return found


#: Said (not as a cut) when a view other than a Raw view has no file behind it (no parent view).
NO_FILE_NOTE = ("the view has no file behind it (no parent view): only its data sections were searched for the "
                "rustc version string, so a version string found there was not cross-checked against the file's "
                "non-loaded sections (such as ELF .comment)")


def raw_file_bytes(bv, max_bytes: int = MAX_IMAGE_BYTES,
                   warn: Optional[Callable[[str], None]] = None,
                   note: Optional[Callable[[str], None]] = None) -> Optional[bytes]:
    """The bytes of the file behind ``bv`` (for sections that are not loaded, such as ELF ``.comment``).

    A cut at ``max_bytes`` (worded by :func:`~.core.errors.cap_text`), a failed read and a file that reads as
    empty are passed to ``warn`` (default: logged at warn level), so the analysis can name them in its warnings;
    every such warning means the search of the file was cut, so :func:`analyze` then chooses no single rustc
    version or commit.  A Raw view without a parent is its own file.  Any other view without a parent has no
    file to search: :data:`NO_FILE_NOTE` goes to ``note`` (default: logged at info level), which is not a cut,
    and ``None`` is returned.
    """
    warn = warn if warn is not None else (lambda text: log("warn", text))
    parent = guarded("the file behind the view", lambda: getattr(bv, "parent_view", None), default=_FAILED,
                     on_failure=lambda what, exc: warn(
                         f"the file behind the view could not be found ({type(exc).__name__}: {exc}); the rustc "
                         "version string in non-loaded sections was not searched, so no single rustc version or "
                         "commit is chosen"))
    if parent is _FAILED:
        return None
    if parent is None:
        # A Raw view is the file itself, so it is searched as the file.  Any other view without a parent has no
        # file to search: that is not a cut (no warning; nothing more can be read), but NO_FILE_NOTE goes to
        # ``note`` so the report says that a version string found in the image was not cross-checked.
        view_type = guarded("the view's type", lambda: str(getattr(bv, "view_type", "") or ""), default="")
        if view_type != "Raw":
            (note if note is not None else (lambda text: log("info", text)))(NO_FILE_NOTE)
            return None
        parent = bv
    size = guarded("the size of the file", lambda: (int(getattr(parent, "start", 0)),
                                                    int(getattr(parent, "length", 0) or len(parent))),
                   on_failure=lambda what, exc: warn(
                       f"the size of the file behind the view could not be read ({type(exc).__name__}: {exc}); the "
                       "rustc version string in non-loaded sections was not searched"))
    if size is None:
        return None
    start, length = size
    if length > max_bytes:
        warn(cap_text("the search of the file for the rustc version", f"{max_bytes:#x} bytes", max_bytes,
                      f"of the {length:#x} file bytes were searched",
                      f"only the first {max_bytes:#x} of {length:#x} file bytes were searched, so a version string "
                      "past them was not found and no single rustc version or commit is chosen"))
        length = max_bytes
    data = guarded("the file", lambda: parent.read(start, length) if length > 0 else b"", default=_FAILED,
                   on_failure=lambda what, exc: warn(
                       f"the file behind the view could not be read ({type(exc).__name__}: {exc}); the rustc "
                       "version string in non-loaded sections was not searched"))
    if data is _FAILED:
        return None
    if length <= 0:
        warn("the file behind the view reads as empty, so it was not searched for the rustc version string in "
             "non-loaded sections and no single rustc version or commit is chosen")
        return None
    got = len(data) if data else 0
    if got < length:
        warn(f"only {got:#x} of {length:#x} file bytes could be read; the rest was not searched for the rustc "
             "version, so no single rustc version or commit is chosen")
    return bytes(data) if data else None


def _function_start(ref) -> Optional[int]:
    function = getattr(ref, "function", None)
    start = getattr(function, "start", None) if function is not None else None
    return int(start) if isinstance(start, int) else None


def _ref_key(ref) -> Tuple[Optional[int], int]:
    return _function_start(ref), int(ref.address)


Guard = Callable[..., object]


def code_refs(bv, address: int, cap: Optional[int] = None,
              guard: Optional[Guard] = None) -> Tuple[Tuple[Tuple[Optional[int], int], ...], bool]:
    """``(((function start or None, code address), ...), capped)`` for the code references to ``address``.

    ``capped`` is True whenever Binary Ninja returned all ``cap + 1`` references asked for: references past
    them were never fetched, whether or not duplicates among the fetched ones left fewer than ``cap`` kept.

    With ``guard`` (:meth:`_Notes.call`) a reference that cannot be read is reported and skipped; without
    it the failure propagates.
    """
    cap = MAX_REFS_PER_ADDRESS if cap is None else cap
    found: List[Tuple[Optional[int], int]] = []
    seen: Set[Tuple[Optional[int], int]] = set()
    capped = False
    for fetched, ref in enumerate(bv.get_code_refs(address, None, cap + 1)):
        if fetched >= cap:
            # cap + 1 references were asked for and this one arrived, so more may exist past it (also when
            # some of those fetched were duplicates and fewer than ``cap`` distinct ones were kept)
            capped = True
        key = _ref_key(ref) if guard is None else guard("code references", _ref_key, ref)
        if key is None or key in seen:
            continue
        if len(found) >= cap:
            capped = True
            break
        seen.add(key)
        found.append(key)
    return tuple(found), capped


def callers_of(bv, start: int, cap: int, max_refs: Optional[int] = None,
               poll: Optional[Poller] = None) -> Optional[List[int]]:
    """Distinct callers of the function at ``start``; ``None`` when they are not all known.

    ``None`` means more than ``cap`` distinct callers, or more than ``max_refs`` caller references
    (default ``cap * CALLER_REFS_PER_CALLER``): the list is never returned cut short, because the vote
    must see every caller.  A reference from outside any function counts as a caller of its own (its
    address), which carries no label, so such a function is not voted.  ``poll`` (a
    :class:`~.core.errors.Poller`) is called before every reference, so a cancel request is honored inside a
    function with many caller references.

    Binary Ninja's ``get_callers`` takes no item cap, so the code references to ``start`` (every call to it is
    one) are counted first with ``max_items``: a function with more than ``max_refs`` of them is not voted, and
    ``get_callers`` is then never asked for an unbounded list.
    """
    limit = cap * CALLER_REFS_PER_CALLER if max_refs is None else max_refs
    for count, _ in enumerate(bv.get_code_refs(start, None, limit + 1)):
        if poll is not None:
            poll()
        if count >= limit:
            return None
    callers: Set[int] = set()
    for count, ref in enumerate(bv.get_callers(start)):
        if poll is not None:
            poll()
        if count >= limit:
            return None
        caller = _function_start(ref)
        callers.add(caller if caller is not None else int(ref.address))
        if len(callers) > cap:
            return None
    return sorted(callers)


def _start_of(function) -> int:
    return int(function.start)


def callees_capped(function, cap: int = MAX_CALLEES, guard: Optional[Guard] = None) -> Tuple[List[int], bool]:
    """``(callee starts, capped)``: at most ``cap`` callees, ``capped`` when the function has more.

    With ``guard`` a callee whose start cannot be read is reported and skipped (it is only a vote candidate).
    """
    callees = list(itertools.islice(function.callees, cap + 1))
    if guard is None:
        return [_start_of(c) for c in callees[:cap]], len(callees) > cap
    starts = [guard("callees", _start_of, c) for c in callees[:cap]]
    return [start for start in starts if start is not None], len(callees) > cap


class _Notes:
    """Warnings of one analysis: each is logged at warn level and listed in the report.

    :meth:`call` routes an adapter read that may raise through :func:`guarded`: a failure is counted
    (the first ``MAX_LOGGED_ERRORS`` per kind are logged), the default is used and the run goes on;
    :meth:`finish` adds one warning per kind of failure.  Cancellation always propagates.
    :meth:`cap` is the one place where a cap of the analysis is reported (worded by
    :func:`~.core.errors.cap_text`, so it says "at least N"); with ``functions=True`` it also makes the
    function counts lower bounds (``functions_partial``).
    """

    def __init__(self) -> None:
        self.warnings: List[str] = []
        self.failures: Counter = Counter()
        self.callees_capped = 0
        self.functions_cut = False

    def warn(self, text: str) -> None:
        log("warn", text)
        self.warnings.append(text)

    def cut_functions(self, text: str) -> None:
        """Warn about a cut of the function origins; their counts become lower bounds."""
        self.functions_cut = True
        self.warn(text)

    def cap(self, what: str, cap, count: int, unit: str, consequence: str = "", *, functions: bool = False) -> None:
        """Report a cap that cut a result: ``"<what> stopped at its cap of <cap>: at least <count> <unit>"``."""
        text = cap_text(what, cap, count, unit, consequence)
        if functions:
            self.cut_functions(text)
        else:
            self.warn(text)

    def _failed(self, what: str, exc: Exception) -> None:
        self.failures[what] += 1
        if self.failures[what] <= MAX_LOGGED_ERRORS:
            log("warn", f"reading {what} failed: {type(exc).__name__}: {exc}")
        elif self.failures[what] == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more reads of {what} failed (at least {MAX_LOGGED_ERRORS + 1} in all); only the first "
                        f"{MAX_LOGGED_ERRORS} are logged, and the report gives the count")

    @property
    def functions_partial(self) -> bool:
        return self.functions_cut or any(what in self.failures for what in _FUNCTION_READS)

    def call(self, what: str, fn: Callable, *args, default=None):
        return guarded(what, fn, *args, default=default, on_failure=self._failed)

    def finish(self) -> Tuple[str, ...]:
        for what in sorted(self.failures):
            self.warn(f"{self.failures[what]} reads of {what} failed and were skipped; the results that depend "
                      "on them are partial (counts are lower bounds)")
        return tuple(self.warnings)


#: Reads whose failure leaves function origins out (the ``what`` of :meth:`_Notes.call`).
_FUNCTION_READS = ("code references", "functions", "callees", "callers", "the function list")


def _holds_data(bv, lo: int, hi: int) -> bool:
    """True when ``[lo, hi)`` holds a non-zero byte or reads short (raises when it cannot be read)."""
    raw = bv.read(lo, hi - lo) or b""
    return len(raw) < hi - lo or raw.count(0) != len(raw)


def _outside_holds_data(bv, outside: Sequence[Tuple[int, int]], notes: "_Notes", cancelled: CancelCheck) -> bool:
    """Whether the writable bytes outside every section (``outside``, from :func:`image_from_view`) hold data.

    They are not scanned, so when any holds a non-zero byte, cannot be read, or lies past
    :data:`MAX_OUTSIDE_BYTES`, one warn-level warning names them: the results are then partial and a rustc
    version string found only in the file behind the view is not a static fact (it may lie there).  All-zero
    padding holds no slice, location or version string and is not named.  Reads go in pieces of
    :data:`OUTSIDE_CHUNK` bytes through :meth:`_Notes.call`, polling cancellation between them.
    """
    poll = Poller(cancelled, 1, "cancelled while checking the bytes outside every section")
    holding: List[str] = []
    budget = MAX_OUTSIDE_BYTES
    cut = 0
    for lo, hi in outside:
        if hi <= lo:
            continue
        label = f"{lo:#x}-{hi:#x}"
        for piece in range(lo, hi, OUTSIDE_CHUNK):
            poll()
            stop = min(hi, piece + OUTSIDE_CHUNK)
            if budget < stop - piece:
                cut += 1
                holding.append(label)
                break
            budget -= stop - piece
            if notes.call("the bytes outside every section", _holds_data, bv, piece, stop, default=True):
                holding.append(label)
                break
    if cut:
        notes.warn(cap_text("checking the bytes outside every section", f"{MAX_OUTSIDE_BYTES:#x} bytes",
                            MAX_OUTSIDE_BYTES - budget, "bytes were checked",
                            f"{cut} more ranges were not checked and count as holding data"))
    if holding:
        notes.warn(f"{len(holding)} ranges of writable segments outside every section hold data, could not be read "
                   f"or were not checked ({_shown(holding)}); they were not scanned, so the results are partial and "
                   "a rustc version string found only in the file behind the view is marked uncertain (it may lie "
                   "in them)")
    return bool(holding)


@dataclass(frozen=True)
class AnalyzeOptions:
    scan: ScanOptions = ScanOptions()
    max_locations: int = 100_000
    vote_depth: int = 2
    vote_max_functions: int = 10_000
    vote_max_callers: int = 32


def _vote_candidates(bv, labelled: Set[int], depth: int, limit: int, cancelled: CancelCheck,
                     notes: Optional[_Notes] = None) -> Tuple[Set[int], bool]:
    """Unlabelled functions reachable from labelled ones through at most ``depth`` calls (``limit`` at most)."""
    notes = notes if notes is not None else _Notes()
    candidates: Set[int] = set()
    poll = Poller(cancelled, 1)
    frontier = sorted_polled(list(labelled), poll=poll)
    capped = False
    for _ in range(depth):
        following: List[int] = []
        for start in frontier:
            poll()
            function = notes.call("functions", lambda s=start: bv.get_function_at(s))
            if function is None:
                continue
            callees, cut = notes.call("callees", callees_capped, function, MAX_CALLEES, notes.call,
                                      default=([], False))
            notes.callees_capped += int(cut)
            for callee in callees:
                if callee in labelled or callee in candidates:
                    continue
                if len(candidates) >= limit:
                    capped = True
                    break
                candidates.add(callee)
                following.append(callee)
            if capped:
                break
        if capped or not following:
            break
        frontier = following
    return candidates, capped


def analyze(bv, options: AnalyzeOptions = AnalyzeOptions(), *, progress: Progress = None,
            cancelled: CancelCheck = None) -> Analysis:
    """Detect Rust, find string slices and panic locations, and label functions by origin.

    A failed read of the view is logged, skipped and reported (see :class:`_Notes`); it never stops
    the analysis.  Every cap that cuts a result is logged at warn level and listed in the warnings.
    """
    notes = _Notes()

    def step(text: str) -> None:
        _check(cancelled)
        if progress is not None:
            progress(text)

    step("reading data sections")
    outside: List[Tuple[int, int]] = []
    image = image_from_view(bv, cancelled=cancelled, outside=outside)
    notes.warnings.extend(image.warnings)  # already logged by image_from_view
    # writable bytes outside every section that hold data were not scanned: the input is then partial too
    input_partial = _outside_holds_data(bv, outside, notes, cancelled) or bool(image.warnings)
    step("detecting the Rust toolchain")
    # A rustc version or commit is chosen only from a complete search: when part of the image could not be read
    # or was cut, a disagreeing candidate may lie in the bytes left out (see Detection.input_partial).
    detection = detect(image, cancelled=cancelled, input_partial=input_partial)
    if len(detection.versions) <= 1:
        # Also with exactly one version string in the data sections: it may be a literal in read-only data, and
        # only the file behind the view holds non-loaded sections such as ELF .comment.  A disagreeing version
        # string there makes the version ambiguous (never the image's one shown as a confident fact), and a
        # failed or cut search of the file leaves the one candidate "not determined".
        raw_cuts: List[str] = []

        def raw_warn(text: str) -> None:
            raw_cuts.append(text)
            notes.warn(text)
        raw = notes.call("the file behind the view", raw_file_bytes, bv, MAX_IMAGE_BYTES, raw_warn, notes.warn,
                         default=_FAILED)
        if raw is _FAILED:
            # any failure of the search of the file is a cut: the file was not searched, so it may hold a
            # version string that picks another commit (never a confident value from the image alone)
            raw_cuts.append("the file behind the view")
            raw = None
        if raw is not None:
            # Evidence found only in the file is a static fact (a non-loaded section such as .comment) only when
            # the whole image was read: otherwise it may come from writable data that was left out of the image.
            detection = detect_more(detection, raw, cancelled=cancelled, static=not input_partial,
                                    input_partial=bool(raw_cuts))
        elif raw_cuts:
            detection = detect_more(detection, b"", cancelled=cancelled, input_partial=True)
    if detection.evidence_capped:
        notes.cap("the detection evidence", f"{DETECT_MAX_EVIDENCE} items per kind", len(detection.evidence),
                  "items were found", f"the lists of {', '.join(detection.capped_kinds)} were cut, so no single "
                  "rustc version or commit is chosen from a cut list")
    if detection.raw_truncated:
        notes.cap("the search of the file for the rustc version", f"{MAX_RAW_BYTES:#x} bytes (the detection's own cap)",
                  MAX_RAW_BYTES, "bytes were searched", "a version string past them was not found, so no single "
                  "rustc version or commit is chosen")
    step("scanning for string slices")
    if options.scan.max_results == 0:
        notes.warn("the string slice scan is turned off (maxStrings is 0): no string slices, panic locations, "
                   "crates, comments or function origins are recovered, and the analysis counts as partial, so "
                   "Recover All keeps every comment line and tag of earlier runs")
    strings = scan(image, options.scan, cancelled=cancelled, progress=progress)
    if strings.text_capped:
        notes.cap("the string slice scan", f"{MAX_TEXT_MEMORY} bytes of decoded text", len(strings.strings),
                  "string slices")
    elif strings.decode_capped:
        notes.cap("the string slice scan", f"{MAX_DECODE_WORK} examined bytes of candidate text",
                  len(strings.strings), "string slices")
    elif strings.capped and options.scan.max_results:  # a scan turned off (0) is named above
        notes.cap("the string slice scan", options.scan.max_results, len(strings.strings), "string slices")
    step("matching panic locations")
    locations = match_locations(image, strings, max_results=options.max_locations, cancelled=cancelled)
    if locations.capped:
        notes.cap("the panic location match", options.max_locations, len(locations.locations), "panic locations")
    step("collecting code references")
    location_refs: Dict[int, Tuple[Tuple[Optional[int], int], ...]] = {}
    refs_capped = 0
    paths_by_function: Dict[int, List[Tuple[str, bool, bool]]] = {}
    poll = Poller(cancelled, CHECK_EVERY, "cancelled while collecting code references")
    # each target carries its provenance (static, ambiguous) into the origin evidence (see core.origin)
    targets = [(loc.address, loc.file, loc.static, loc.ambiguous) for loc in poll.each(locations.locations)]
    targets += [(item.address, item.text, item.static, item.ambiguous) for item in poll.each(strings.strings)
                if locations.at(item.address) is None and strings.is_source_path(item)]
    total_refs = 0
    run_cut = 0  # targets whose references the run-wide cap cut or left unread
    # functions that refer to a target whose references were cut (either cap): which functions got that target as
    # evidence, and how often, depends on Binary Ninja's reference order, so their origins carry a cut note
    refs_cut_functions: Set[int] = set()
    for count, (address, path, static, ambiguous) in enumerate(targets):
        if count % REFS_POLL_EVERY == 0:
            step(f"collecting code references ({count} of {len(targets)})")
        room = MAX_TOTAL_REFS - total_refs
        if room <= 0:
            run_cut += len(targets) - count
            break
        cap = min(MAX_REFS_PER_ADDRESS, room)
        refs, capped = notes.call("code references", code_refs, bv, address, cap, notes.call,
                                  default=((), False))
        total_refs += len(refs)
        if capped and cap < MAX_REFS_PER_ADDRESS:
            run_cut += 1
        else:
            refs_capped += int(capped)
        if locations.at(address) is not None:
            location_refs[address] = refs
        for function, _ in refs:
            if function is not None:
                paths_by_function.setdefault(function, []).append((path, static, ambiguous))
                if capped:
                    refs_cut_functions.add(function)
    if refs_capped:
        notes.cap(f"the code references of {refs_capped} panic locations or path strings", MAX_REFS_PER_ADDRESS,
                  MAX_REFS_PER_ADDRESS + 1, "references each were found",
                  f"they have more than {MAX_REFS_PER_ADDRESS} code references each; only the first "
                  f"{MAX_REFS_PER_ADDRESS} of each are used")
    if run_cut:
        notes.cap("the code references of the analysis", f"{MAX_TOTAL_REFS} references in all", total_refs,
                  "references were collected", f"the references of {run_cut} panic locations or path strings were "
                  "cut or not read, so their panic comments and the function origins resting on them are missing",
                  functions=True)
    # one classification memo per analysis: the crate inventory below reuses the paths classified here
    origins = assign(evidence_from_paths(paths_by_function, memo=strings.source_paths, cancelled=cancelled),
                     refs_cut=refs_cut_functions, cancelled=cancelled)
    step("voting over callers")
    callers: Dict[int, Optional[List[int]]] = {}
    if options.vote_depth > 0 and options.vote_max_functions > 0 and origins:
        candidates, capped = _vote_candidates(bv, set(origins), options.vote_depth,
                                              options.vote_max_functions * 4, cancelled, notes)
        if capped:
            notes.cap("the caller vote", f"{len(candidates)} candidate functions at most (4 x voteMaxFunctions)",
                      len(candidates), "candidates were found",
                      "functions past it were not voted, so the function origin counts are lower bounds",
                      functions=True)
        if notes.callees_capped:
            notes.cap(f"the callee list of {notes.callees_capped} functions", MAX_CALLEES, MAX_CALLEES + 1,
                      "callees each", f"functions have more than {MAX_CALLEES} callees; only the first "
                      f"{MAX_CALLEES} of each were vote candidates, so the vote may have missed some functions",
                      functions=True)
        poll = Poller(cancelled, INNER_POLL_EVERY, "cancelled while reading callers")
        for start in poll.each(sorted_polled(list(candidates), poll=poll)):
            found = notes.call("callers", callers_of, bv, start, options.vote_max_callers, None, poll, default=False)
            if found is not False:  # a failed read leaves the function out of the vote
                callers[start] = found
    votes = vote(origins, callers, max_depth=options.vote_depth, max_count=options.vote_max_functions,
                 cancelled=cancelled)
    if votes.capped:
        notes.cap("the caller vote", f"{options.vote_max_functions} functions", votes.voted,
                  "functions were labelled by the vote", functions=True)
    if votes.too_many_callers:
        notes.cap("the caller vote", f"{options.vote_max_callers} callers (or "
                  f"{options.vote_max_callers * CALLER_REFS_PER_CALLER} caller references) per function",
                  votes.too_many_callers, "functions were left unlabelled",
                  f"{votes.too_many_callers} vote candidates have more callers than that and were not voted",
                  functions=True)
    # a failed read leaves the total unknown (None), never 0: "0 functions" would be a false fact
    functions = notes.call("the function list", lambda: list(getattr(bv, "functions", None) or []), default=None)
    names: Dict[int, str] = {}
    poll = Poller(cancelled, CHECK_EVERY)
    unknown = functions is None  # a failed read leaves the name of a labelled function unknown, never sub_<addr>
    for function in poll.each(functions or ()):
        start = notes.call("function names", lambda f=function: int(f.start))
        unknown = unknown or start is None
        if start is not None and start in votes.origins:
            name = notes.call("function names", lambda f=function: str(f.name))
            names[start] = NAME_NOT_READ if name is None else name
    if unknown:
        for start in poll.each(votes.origins):
            names.setdefault(start, NAME_NOT_READ)
    functions_partial = notes.functions_partial
    crates = crate_inventory(strings, locations, cancelled=cancelled)
    analysis = Analysis(detection, strings, locations, votes, crates, location_refs,
                        refs_capped, names, None if functions is None else len(functions),
                        input_partial=input_partial,
                        functions_partial=functions_partial)
    capped_files = files_capped(analysis, cancelled=cancelled)
    if capped_files:
        # worded "at least N" when a cap or a failed read cut the function results, as in the Findings table
        notes.warn(files_capped_text(capped_files, lower_bounds(analysis).functions))
    # every demoted class (uncertain, ambiguous, contested, cut) gets exactly one counted warning, from one place
    for text in demotion_warnings(analysis, cancelled=cancelled):
        notes.warn(text)
    return dataclasses.replace(analysis, warnings=notes.finish())


# applying


def type_source(pointer_size: int) -> str:
    """C declarations of ``RustStr`` (``&str``) and ``RustLocation`` (``core::panic::Location``)."""
    usize = "uint64_t" if pointer_size == 8 else "uint32_t"
    return (f"struct {STR_TYPE} {{ char* ptr; {usize} len; }};\n"
            f"struct {LOCATION_TYPE} {{ struct {STR_TYPE} file; uint32_t line; uint32_t col; }};")


@dataclass
class ApplySummary:
    string_bytes: int = 0
    string_slices: int = 0
    panic_locations: int = 0
    comments: int = 0
    tags: int = 0
    kept_user_data: int = 0
    #: Existing data variables of another type not retyped because the new type rests on an uncertain inference
    #: (an initial value in writable data, a pair kept only by a tie rule, or ``char[len]`` bytes that overlap
    #: another slice's bytes): an uncertain inference never replaces an existing type.
    kept_uncertain: int = 0
    #: Functions that carry a "Rust Origin" tag this plugin did not write: the tag is kept, none is added.
    kept_user_tags: int = 0
    #: Comment lines and tags of earlier runs that the new results no longer contain (removed).
    stale_removed: int = 0
    #: Comment sites and tags of earlier runs kept because the analysis was partial (see ``Plan.partial``).
    stale_kept: int = 0
    #: Annotations not applied because the record of annotations reached ``MAX_RECORD_CHARS``.
    unrecorded: int = 0
    unchanged: int = 0
    types_defined: int = 0
    #: String slices and panic locations not typed because their type could not be defined.
    untyped: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False

    def rows(self) -> List[Tuple[str, str]]:
        return [("String bytes typed as char arrays", str(self.string_bytes)),
                (f"String slices typed as {STR_TYPE}", str(self.string_slices)),
                (f"Panic locations typed as {LOCATION_TYPE}", str(self.panic_locations)),
                ("Comments written", str(self.comments)),
                (f"Functions tagged \"{TAG_TYPE}\"", str(self.tags)),
                ("Data left as the user typed it", str(self.kept_user_data)),
                ("Existing data not retyped (the new type rests on an uncertain inference: an initial value in "
                 "writable data, a pair kept only by a tie rule, or bytes that overlap another slice's bytes)",
                 str(self.kept_uncertain)),
                (f"Functions whose own \"{TAG_TYPE}\" tag was kept (not replaced)", str(self.kept_user_tags)),
                ("Comments and tags of earlier runs removed (no longer found)", str(self.stale_removed)),
                ("Comments and tags of earlier runs kept (the analysis was partial)", str(self.stale_kept)),
                ("Not applied (the record of annotations is full or cannot be read)", str(self.unrecorded)),
                ("Already up to date", str(self.unchanged)),
                ("Types defined", str(self.types_defined)),
                (f"Slices and locations left untyped ({STR_TYPE} or {LOCATION_TYPE} could not be defined)",
                 str(self.untyped)),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors))]


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv, report: Callable[[str], None]) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it.

    Opening, committing and reverting the step go through :func:`guarded`: when Binary Ninja refuses one
    of them, ``report`` says so and the run goes on (its changes stand, possibly in several undo steps).
    """
    state = _UndoState()

    def failed(what: str, exc: Exception) -> None:
        report(f"could not {what}: {type(exc).__name__}: {exc}")

    transaction = guarded("look up the undo transaction", lambda: getattr(bv, "undoable_transaction", None),
                          on_failure=failed)
    manager = guarded("open the undo transaction", transaction, on_failure=failed) if callable(transaction) else None
    if manager is not None and guarded("enter the undo transaction", lambda: manager.__enter__(), default=_FAILED,
                                       on_failure=failed) is not _FAILED:
        try:
            yield state
        except Exception as exc:
            if guarded("revert the undo transaction", lambda: manager.__exit__(type(exc), exc, exc.__traceback__),
                       default=_FAILED, on_failure=failed) is not _FAILED:
                state.reverted = True
            raise
        guarded("commit the undo transaction", lambda: manager.__exit__(None, None, None), on_failure=failed)
        return
    begin = guarded("look up the undo actions", lambda: getattr(bv, "begin_undo_actions", None), on_failure=failed)
    token = guarded("begin the undo actions", begin, default=_FAILED, on_failure=failed) if callable(begin) else _FAILED
    if token is _FAILED:
        report("the changes of this run are not grouped in one undo step (see the log)")
        yield state
        return
    try:
        yield state
    except Exception:
        revert = guarded("look up the undo revert", lambda: getattr(bv, "revert_undo_actions", None),
                         on_failure=failed)
        if callable(revert) and guarded("revert the undo actions", revert, token, default=_FAILED,
                                        on_failure=failed) is not _FAILED:
            state.reverted = True
        raise
    commit = guarded("look up the undo commit", lambda: getattr(bv, "commit_undo_actions", None), on_failure=failed)
    if callable(commit):
        guarded("commit the undo actions", commit, token, on_failure=failed)


class _Writer:
    """The state of one apply or removal: counts, the error log and the cancellation poll."""

    def __init__(self, bv, summary, cancelled: CancelCheck, progress: Progress) -> None:
        self.bv = bv
        self.summary = summary
        self.cancelled = cancelled
        self.progress = progress
        self.calls = 0
        self.poll = Poller(cancelled, 1, "cancelled")
        #: Polled inside the work of one item (the data variables of one overlap check).
        self.inner = Poller(cancelled, INNER_POLL_EVERY, "cancelled")
        #: Record entries of earlier runs that this run removed (keys of :func:`_entry_key`).
        self.cleaned: Set[Tuple[str, object]] = set()
        #: The plan is partial: nothing an earlier run wrote is removed or replaced (see ``Plan.partial``).
        self.additive = False
        #: Keys (:func:`_entry_key`) of the record of earlier runs: entries already there cost nothing.
        self.prior_keys: Set[Tuple[str, object]] = set()
        #: Characters the stored record will hold at most (see :meth:`reserve`).
        self.record_chars = 0
        #: No record can be stored for this run (neither the record nor the side record can be read): every
        #: recorded write is refused (see :meth:`reserve`).
        self.record_lost = False
        #: The id of the "Rust Origin" tag type (set once the type exists; see :func:`_function_tags`).
        self.tag_type_id = None
        #: ``(address, type text) -> entry`` of every data variable the history (:data:`HISTORY_METADATA_KEY`)
        #: says this plugin defined at some time (see :func:`_define_var`).
        self.history_vars: Dict[Tuple[int, str], List[object]] = {}

    def poll_each(self, items):
        """Yield every item of ``items``, polling cancellation every :data:`CHECK_EVERY` items."""
        for item in items:
            self.calls += 1
            if self.calls % CHECK_EVERY == 0:
                self.poll.check()
            yield item

    def tick(self, what: str) -> None:
        self.calls += 1
        if self.calls % CHECK_EVERY == 0:
            self.poll.check()
            if self.progress is not None:
                self.progress(f"{what} ({self.calls})")

    def error(self, text: str) -> None:
        self.summary.errors += 1
        if self.summary.errors <= MAX_LOGGED_ERRORS:
            log("warn", text)
        elif self.summary.errors == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more errors follow (at least {MAX_LOGGED_ERRORS + 1} in all); only the first "
                        f"{MAX_LOGGED_ERRORS} are logged, and the report gives the count")

    def failed(self, what: str, exc: Exception) -> None:
        self.error(f"could not {what}: {type(exc).__name__}: {exc}")

    def guard(self, what: str, fn: Callable, *args, default=None):
        """A write (or the read it depends on) through :func:`guarded`: a failure is counted and logged,
        ``default`` is returned and the run goes on with the next item.  Cancellation propagates."""
        return guarded(what, fn, *args, default=default, on_failure=self.failed)

    def reserve(self, section: str, entry) -> bool:
        """Room in the record for ``entry`` of ``section``: the one check before every recorded write.

        False (the write is then skipped and counted in ``unrecorded``) when the record would pass
        :data:`MAX_RECORD_CHARS`, so the plugin never writes an annotation it cannot record (a longer
        record could not be read back, and Remove Annotations could no longer take the annotation back), and
        always when no record can be stored for this run (``record_lost``).
        """
        if self.record_lost:
            self.summary.unrecorded += 1
            return False
        if _entry_key(section, entry) in self.prior_keys:
            return True
        cost = len(json.dumps(entry)) + 2
        if self.record_chars + cost > MAX_RECORD_CHARS:
            self.summary.unrecorded += 1
            return False
        self.record_chars += cost
        return True


def _named_type(bv, name: str, fallback):
    """The named type reference of ``name`` (the structure itself when it cannot be parsed, with a log line)."""
    found = guarded(f"a reference to the type {name}", lambda: bv.parse_type_string(f"struct {name}")[0],
                    on_failure=lambda what, exc: log("warn", f"could not parse {what} ({type(exc).__name__}: "
                                                             f"{exc}); the structure itself is used"))
    return found if found is not None else fallback


_TYPE_NAMES = (STR_TYPE, LOCATION_TYPE)


def _define_types(bv, writer: _Writer) -> Dict[str, Tuple[object, int]]:
    """``name -> (type, width)`` of ``RustStr`` and ``RustLocation``: the user's own definitions when present,
    else new user types.

    Each look-up and definition is guarded on its own.  A type whose look-up fails is never defined (it may
    be the user's) and is reported as missing.  ``width`` is the width of the type as it is in the view (a
    user's or a PDB's type of that name may differ from the assumed layout); a type whose width cannot be
    read is left out (its slices or locations stay untyped).
    """
    looked = {name: writer.guard(f"look up the type {name}", lambda n=name: bv.get_type_by_name(n), default=_FAILED)
              for name in _TYPE_NAMES}
    missing = [name for name in _TYPE_NAMES if looked[name] is None]
    if missing:
        parsed = writer.guard("parse the Rust types", lambda: bv.parse_types_from_string(type_source(view_arch(bv)[0])),
                              default=_FAILED)
        if parsed is _FAILED:
            return {}  # counted once: every slice and location is then counted as untyped
        declared = writer.guard("read the parsed Rust types", lambda: dict(getattr(parsed, "types", None) or {}),
                                default={})
        for name, type_obj in declared.items():
            if str(name) in missing and writer.guard(f"define the type {name}", lambda n=name, t=type_obj:
                                                     bv.define_user_type(n, t), default=_FAILED) is not _FAILED:
                writer.summary.types_defined += 1
    types: Dict[str, Tuple[object, int]] = {}
    for name in _TYPE_NAMES:
        existing = looked[name] if looked[name] is not None else \
            writer.guard(f"look up the type {name}", lambda n=name: bv.get_type_by_name(n), default=_FAILED)
        if existing is _FAILED:
            continue  # counted by the guard
        if existing is not None:
            width = writer.guard(f"read the width of the type {name}", lambda t=existing: int(t.width))
            if width is not None:
                types[name] = (_named_type(bv, name, existing), width)
        else:
            writer.error(f"could not define the type {name}: it is not in the view after defining it")
    return types


def _char_array(length: int):
    return bn.Type.array(bn.Type.char(), length)


def _protected_var(bv, var) -> bool:
    """True when ``var`` must never be retyped or undefined by this plugin.

    That is when the user defined it, when a symbol names it (a PDB, export, import, loader or user name),
    or when either cannot be read (a failed read never overwrites anything).  The one predicate behind
    :func:`_define_var` and :func:`_protected_overlap`.
    """
    def check() -> bool:
        if getattr(var, "auto_discovered", False) is not True:
            return True  # user defined (or unknown)
        return bv.get_symbol_at(int(var.address)) is not None
    return bool(guarded("whether a data variable is protected", check, default=True,
                        on_failure=_kept_on_failure))


def _kept_on_failure(what: str, exc: Exception) -> None:
    log("warn", f"could not read {what} ({type(exc).__name__}: {exc}); it is left as it is")



def _protected_overlap(bv, address: int, width: int, poll: Optional[Poller] = None, static: bool = True) -> bool:
    """True when a protected data variable that does not start at ``address`` overlaps ``[address, address + width)``.

    Defining a variable over such a range would make Binary Ninja undefine it.  A range holding more than
    :data:`MAX_OVERLAP_CHECKS` variables raises (the write is then counted as an error).  When the new variable
    is not ``static`` (it rests on an initial value in writable data, on an ambiguous pair or on contested bytes), every variable counts
    as protected: an uncertain inference never replaces an existing type, not even one the analysis gave.
    """
    def protected(var) -> bool:
        return not static or _protected_var(bv, var)
    previous = bv.get_previous_data_var_before(address)
    if previous is not None and int(previous.address) < address < \
            int(previous.address) + int(getattr(previous.type, "width", 0) or 0) and protected(previous):
        return True
    cursor = address
    for _ in range(MAX_OVERLAP_CHECKS):
        if poll is not None:
            poll()
        following = bv.get_next_data_var_after(cursor)
        if following is None or int(following.address) >= address + width or int(following.address) <= cursor:
            return False
        if protected(following):
            return True
        cursor = int(following.address)
    raise RuntimeError(f"more than {MAX_OVERLAP_CHECKS} data variables lie in its {width:#x} bytes; it was left "
                       "as it is")


def _define_var(writer: _Writer, address: int, width: int, type_obj, record: List[List[object]],
                static: bool = True) -> bool:
    """Define ``type_obj`` at ``address`` unless that would retype or undefine a protected variable.

    When the variable does not rest on a certain inference (``static`` False: ``DataVarOp.static``, an initial
    value in writable data, a ``&str`` pair kept only by a tie rule, or ``char[len]`` bytes that overlap another
    slice's bytes), an existing variable of another type
    at or inside the range is never retyped or undefined, auto-discovered ones included: the inference is
    uncertain (counted in ``ApplySummary.kept_uncertain``).
    """
    bv = writer.bv
    # Binary Ninja's get_data_var_at returns the variable that CONTAINS the address, which may start before it
    existing = bv.get_data_var_at(address)
    existing_type = str(existing.type) if existing is not None else None
    existing_start = int(existing.address) if existing is not None else None
    if existing is not None and existing_start == address and existing_type == str(type_obj):
        # Already in place (from an earlier run, or defined by the user or the analysis before this plugin
        # ran).  Recorded again only when the history says this plugin defined it (its record was lost, for
        # example by undoing a removal: Binary Ninja does not undo the metadata) and no user name claims it,
        # so Remove Annotations can take it back; one the user or the analysis defined is never recorded.
        writer.summary.unchanged += 1
        mine = writer.history_vars.get((address, _type_text(existing_type)))
        if mine is not None and not guarded(f"whether a user name is at {address:#x}", _user_named, bv, address,
                                            default=True, on_failure=_kept_on_failure) \
                and writer.reserve("data_vars", mine):
            record.append(mine)
        return False
    if (existing is not None and _protected_var(bv, existing)) or \
            _protected_overlap(bv, address, width, writer.inner):
        writer.summary.kept_user_data += 1
        return False
    if not static and (existing is not None or _protected_overlap(bv, address, width, writer.inner, False)):
        writer.summary.kept_uncertain += 1
        return False
    # an analysis variable this one replaces (auto-discovered, unnamed: every other one returned above) is
    # recorded by its type, and by its own start when that is before ``address`` (defining this variable
    # undefines it there), so Remove Annotations can put it back where it was when Binary Ninja no longer has it
    if existing is None:
        entry = [address, str(type_obj)]
    elif existing_start == address:
        entry = [address, str(type_obj), existing_type]
    else:
        entry = [address, str(type_obj), existing_type, existing_start]
    if not writer.reserve("data_vars", entry):
        return False
    bv.define_user_data_var(address, type_obj)
    record.append(entry)
    return True


def _set_comment(writer: _Writer, function_start: Optional[int], address: int, text: str,
                 record: Dict[str, List[object]]) -> None:
    bv = writer.bv
    function = bv.get_function_at(function_start) if function_start is not None else None
    target = function if function is not None else bv
    existing = target.get_comment_at(address) or ""
    merged = merge_comment(existing, text)
    section, entry = ("function_comments", [function_start, address]) if function is not None else \
        ("data_comments", address)
    if merged is not None and writer.additive and strip_own_lines(existing) is not None:
        # a partial analysis never replaces a line an earlier run wrote (it may lack what that run found)
        writer.summary.stale_kept += 1
        return
    if not writer.reserve(section, entry):
        return
    if merged is None:
        record[section].append(entry)
        writer.summary.unchanged += 1
        return
    target.set_comment_at(address, merged)
    record[section].append(entry)  # only after a successful write (as for data variables and tags)
    writer.summary.comments += 1


def _ensure_tag_type(bv) -> bool:
    if bv.get_tag_type(TAG_TYPE) is not None:
        return True
    bv.create_tag_type(TAG_TYPE, TAG_ICON)
    return bv.get_tag_type(TAG_TYPE) is not None


def _tag_type_id(bv):
    """The id of the "Rust Origin" tag type of ``bv`` (``None`` when it has none or it cannot be read; the tags
    are then told by the name of their type alone)."""
    def read():
        found = bv.get_tag_type(TAG_TYPE)
        return None if found is None else getattr(found, "id", None)
    return guarded(f"the id of the \"{TAG_TYPE}\" tag type", read, on_failure=_kept_on_failure)


def _is_own_type(tag, type_id) -> bool:
    """True when ``tag`` is of the "Rust Origin" type, told by the name of its type (or by the type's id).

    A tag whose type cannot be read is not counted as one (it is never removed or replaced).
    """
    def read() -> bool:
        kind = tag.type
        if str(getattr(kind, "name", "")) == TAG_TYPE:
            return True
        return type_id is not None and getattr(kind, "id", None) == type_id
    return bool(guarded("the type of a function tag", read, default=False, on_failure=_kept_on_failure))


def _function_tags(function, auto: bool, type_id=None) -> List[object]:
    """The "Rust Origin" tags of ``function`` of one kind (``auto``), read through the UNTYPED query.

    In Binary Ninja 6.0, after Recover All, Undo and Redo, the tags this plugin wrote come back as tags of the
    same tag type (same name and id) that the typed queries (``get_function_tags(auto, "Rust Origin")``) no
    longer list; only the untyped query does.  So every tag of the function is listed and filtered by its
    type here, the one place this plugin enumerates its tags.
    """
    return [tag for tag in function.get_function_tags(auto) if _is_own_type(tag, type_id)]


def _tag_texts(function, type_id=None) -> List[Tuple[object, str, bool]]:
    """``(tag, text, auto)`` of the "Rust Origin" tags of ``function``: its user tags, then its auto tags.

    Auto tags are read too because Binary Ninja's redo may restore the user tags this plugin added as AUTO
    tags.  Nobody but this plugin writes tags of this type, and the user can only write user tags, so a
    "Rust Origin" auto tag is always this plugin's.  Both kinds are listed through :func:`_function_tags`.
    """
    return [(tag, str(getattr(tag, "data", "")), auto) for auto in (False, True)
            for tag in _function_tags(function, auto, type_id)]


def _untag(function, tag, auto: bool) -> None:
    """Remove ``tag`` from ``function`` through the call of its kind (a user tag or an auto tag)."""
    if auto:
        function.remove_auto_function_tag(tag)
    else:
        function.remove_user_function_tag(tag)


def _tag(writer: _Writer, start: int, text: str, record: List[object], owned: Dict[int, Set[str]]) -> None:
    """Tag the function at ``start`` with ``text``; only tags this plugin recorded are ever replaced.

    A "Rust Origin" user tag whose text is not in the record of earlier runs (``owned``, which holds the
    history's tags too after an undone removal) was written or corrected by the user (or the record was
    lost): it is kept, and no tag is added beside it.  An auto tag of that type is this plugin's own (Binary
    Ninja's redo may turn its user tags into auto tags, see :func:`_tag_texts`): it counts as recorded, so a
    run after an undo and redo never adds a second copy beside it.  The tags are listed through the untyped
    query (:func:`_function_tags`), so the ones a redo left outside the typed query are seen too.
    """
    function = writer.bv.get_function_at(start)
    if function is None:
        writer.error(f"could not tag the function at {start:#x}: there is no function there any more")
        return
    mine = owned.get(start, set())
    current = _tag_texts(function, writer.tag_type_id)
    if writer.additive and any((old in mine or auto) and old != text for _, old, auto in current):
        # a partial analysis never replaces a tag an earlier run wrote (it may lack evidence that run had)
        writer.summary.stale_kept += 1
        return
    if not writer.reserve("tagged", [start, text]):
        return  # checked before anything changes: an old tag is never removed for a tag that cannot be added
    replaced = 0
    for tag, old, auto in current:
        if (old in mine or auto) and old != text:
            _untag(function, tag, auto)
            writer.cleaned.add(_entry_key("tagged", [start, old]))
            replaced += 1
    if any(old not in mine and not auto for _, old, auto in current):
        writer.summary.kept_user_tags += 1
        return
    if any(old == text for _, old, _ in current):
        record.append([start, text])  # the tag is there already (this plugin's own: every other one returned)
        if replaced:
            writer.summary.tags += 1
        else:
            writer.summary.unchanged += 1
        return
    function.add_tag(TAG_TYPE, text)
    # recorded only once the tag is written: a failed write never leaves a record entry claiming a tag, which
    # Remove Annotations could otherwise take for this plugin's and delete from an identical user tag later
    record.append([start, text])
    writer.summary.tags += 1


def _empty_state() -> Dict[str, List[object]]:
    return {"data_vars": [], "function_comments": [], "data_comments": [], "tagged": []}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


#: The shape of each entry of the record; entries of another shape are dropped when it is read.
_RECORD_SHAPES: Dict[str, Callable[[object], bool]] = {
    # [address, type], [address, type, type of the analysis variable it replaced] or, when that variable
    # started before the address, [address, type, its type, its start]
    "data_vars": lambda e: isinstance(e, list) and len(e) in (2, 3, 4) and _is_int(e[0]) and
    all(isinstance(text, str) for text in e[1:3]) and (len(e) < 4 or _is_int(e[3])),
    "function_comments": lambda e: isinstance(e, list) and len(e) == 2 and _is_int(e[0]) and _is_int(e[1]),
    "data_comments": _is_int,
    "tagged": lambda e: isinstance(e, list) and len(e) == 2 and _is_int(e[0]) and isinstance(e[1], str),
}


def _entry_key(section: str, entry) -> Tuple[str, object]:
    """The hashable key of one record entry (O(1), no encoding): ``(section, entry as a tuple)``."""
    return section, tuple(entry) if isinstance(entry, list) else entry


def _owned_tags(state, poll: Optional[Poller] = None) -> Dict[int, Set[str]]:
    """``function start -> texts of the tags this plugin wrote there`` (empty when the record is unreadable)."""
    owned: Dict[int, Set[str]] = {}
    if state is not _UNREADABLE:
        for start, text in (poll.each(state["tagged"]) if poll is not None else state["tagged"]):
            owned.setdefault(start, set()).add(text)
    return owned


def _record_keys(state, poll: Optional[Poller] = None) -> Set[Tuple[str, object]]:
    """The keys (:func:`_entry_key`) of every entry of ``state`` (none when it is unreadable)."""
    keys: Set[Tuple[str, object]] = set()
    if state is not _UNREADABLE:
        for section in _RECORD_SHAPES:
            for entry in (poll.each(state[section]) if poll is not None else state[section]):
                keys.add(_entry_key(section, entry))
    return keys


def _strip_stale(target, address: int) -> bool:
    """Remove this plugin's lines from the comment at ``address`` of ``target``; True when one was removed."""
    cleaned = strip_own_lines(target.get_comment_at(address) or "")
    if cleaned is None:
        return False
    target.set_comment_at(address, cleaned)
    return True


def _clear_function_comment(bv, function_start: int, address: int) -> bool:
    function = bv.get_function_at(function_start)
    return function is not None and _strip_stale(function, address)


def _remove_own_tag(bv, start: int, text: str, type_id=None) -> int:
    """Remove the "Rust Origin" tags with exactly ``text`` (this plugin's) from the function at ``start``.

    User and auto tags alike, listed through the untyped query (:func:`_function_tags`): after an undo and a
    redo Binary Ninja's typed query no longer lists them.
    """
    if bv.get_tag_type(TAG_TYPE) is None:
        return 0
    function = bv.get_function_at(start)
    if function is None:
        return 0
    if type_id is None:
        type_id = _tag_type_id(bv)
    removed = 0
    for tag, current, auto in _tag_texts(function, type_id):
        if current == text:
            _untag(function, tag, auto)
            removed += 1
    return removed


def _remove_auto_tags(function, type_id=None) -> int:
    """Remove every "Rust Origin" auto tag of ``function`` (all are this plugin's, see :func:`_tag_texts`)."""
    removed = 0
    for tag in _function_tags(function, True, type_id):
        function.remove_auto_function_tag(tag)
        removed += 1
    return removed


def _stale_entries(plan: Plan, prior, writer: _Writer) -> List[Tuple[str, object]]:
    """``(section, entry)`` of every record entry of earlier runs that ``plan`` no longer contains (polled)."""
    stale: List[Tuple[str, object]] = []
    if not any(prior[section] for section in _RECORD_SHAPES):
        return stale
    function_sites = {(op.function, op.address) for op in writer.inner.each(plan.comments) if op.function is not None}
    any_site = {op.address for op in writer.inner.each(plan.comments)}
    tagged = {op.function for op in writer.inner.each(plan.tags)}
    stale.extend(("function_comments", entry) for entry in writer.poll_each(prior["function_comments"])
                 if (entry[0], entry[1]) not in function_sites)
    stale.extend(("data_comments", address) for address in writer.poll_each(prior["data_comments"])
                 if address not in any_site)
    # a tag of a function the plan still tags is replaced (or kept) by _tag
    stale.extend(("tagged", entry) for entry in writer.poll_each(prior["tagged"]) if entry[0] not in tagged)
    return stale


def _clear_stale(bv, plan: Plan, prior, writer: _Writer) -> None:
    """Remove the comment lines and tags of earlier runs that the new plan no longer contains.

    Only a complete plan removes anything: a partial one (``Plan.partial``: a cap or a failed read cut the
    analysis) may lack results that are still valid, so the stale entries are kept (counted in
    ``stale_kept`` and named in one warn-level line) and stay recorded.  Each removal goes through
    :meth:`_Writer.guard`; a removed entry is noted in ``writer.cleaned`` so it is dropped from the record, a
    failed one stays recorded (Remove Annotations can still take it back).
    """
    if prior is _UNREADABLE:
        return
    stale = _stale_entries(plan, prior, writer)
    summary = writer.summary
    if plan.partial:
        if stale:
            summary.stale_kept += len(stale)
            log("warn", f"the analysis was partial (a cap or a failed read cut it), so {len(stale)} comment sites "
                        "and tags of earlier runs that it did not find again were kept as they are")
        return
    for section, entry in stale:
        writer.tick("removing outdated comments and tags")
        if section == "function_comments":
            done = writer.guard(f"remove the outdated comment at {entry[1]:#x}", _clear_function_comment, bv,
                                entry[0], entry[1], default=_FAILED)
        elif section == "data_comments":
            done = writer.guard(f"remove the outdated comment at {entry:#x}", _strip_stale, bv, entry,
                                default=_FAILED)
        else:
            done = writer.guard(f"remove the outdated tag of the function at {entry[0]:#x}", _remove_own_tag, bv,
                                entry[0], entry[1], default=_FAILED)
        if done is not _FAILED:
            summary.stale_removed += int(done)
            writer.cleaned.add(_entry_key(section, entry))


def _apply_ops(bv, plan: Plan, writer: _Writer, record: Dict[str, List[object]],
               owned: Optional[Dict[int, Set[str]]] = None) -> None:
    summary = writer.summary
    types = writer.guard("define the Rust types", _define_types, bv, writer, default={}) if plan.data_vars else {}
    pointer_size = view_arch(bv)[0]
    untyped: Dict[str, int] = {}
    arrays: Dict[int, object] = {}  # char[length] built once per distinct length
    for op in plan.data_vars:
        writer.tick("typing data")
        if op.kind == VAR_BYTES:
            # built through the guard like every Binary Ninja call: a type that cannot be built skips this one
            # string (counted and logged as an error), never the whole run
            type_obj = arrays.get(op.length)
            if type_obj is None:
                type_obj = writer.guard(f"build the type char[{op.length}] of the string bytes at {op.address:#x}",
                                        _char_array, op.length)
                if type_obj is None:
                    continue
                arrays[op.length] = type_obj
            width = op.length
        else:
            # the overlap check covers the wider of the assumed layout and the type actually applied (a
            # user's or a PDB's type of that name may be wider)
            name, assumed = (STR_TYPE, 2 * pointer_size) if op.kind == VAR_STR else \
                (LOCATION_TYPE, record_size(pointer_size))
            type_obj, actual = types.get(name, (None, 0))
            width = max(assumed, actual)
        if type_obj is None:
            untyped[op.kind] = untyped.get(op.kind, 0) + 1
            summary.untyped += 1
            continue
        if writer.guard(f"type {op.address:#x}", _define_var, writer, op.address, width, type_obj,
                        record["data_vars"], op.static):
            if op.kind == VAR_BYTES:
                summary.string_bytes += 1
            elif op.kind == VAR_STR:
                summary.string_slices += 1
            elif op.kind == VAR_LOCATION:
                summary.panic_locations += 1
    if untyped:
        log("warn", "left untyped because their type could not be defined: " + ", ".join(
            f"{count} {STR_TYPE if kind == VAR_STR else LOCATION_TYPE}" for kind, count in sorted(untyped.items())))
    for op in plan.comments:
        writer.tick("writing comments")
        writer.guard(f"comment {op.address:#x}", _set_comment, writer, op.function, op.address, op.text, record)
    if plan.tags and writer.guard(f"create the \"{TAG_TYPE}\" tag type", _ensure_tag_type, bv):
        writer.tag_type_id = _tag_type_id(bv)
        for op in plan.tags:
            writer.tick("tagging functions")
            writer.guard(f"tag the function at {op.function:#x}", _tag, writer, op.function, op.text,
                         record["tagged"], owned if owned is not None else {})


def apply_plan(bv, plan: Plan, *, progress: Progress = None, cancelled: CancelCheck = None) -> ApplySummary:
    """Write ``plan`` into ``bv`` in one undo step; cancelling reverts every change of the run.

    A write that fails is counted, logged and skipped (see :meth:`_Writer.guard`); the rest of the run
    goes on.  The record of what the run defined is stored inside the same undo step, but Binary Ninja 6.0
    does not undo ``store_metadata``: undoing the run leaves the record as it is (its entries then name
    annotations that are gone, which Remove Annotations skips).  When this plugin reverts the run (an error or
    a cancel) it puts the record of earlier runs back as it was itself.  The run is added to the history
    (:data:`HISTORY_METADATA_KEY`); after an undone removal (:func:`_removal_undone`) the annotations of the
    history that are still in place are recorded again.  A record of earlier runs that cannot be read is
    never overwritten.
    """
    summary = ApplySummary()
    writer = _Writer(bv, summary, cancelled, progress)
    writer.additive = bool(plan.partial)
    record = _empty_state()
    key = METADATA_KEY
    previous = _raw_state(bv)
    # Binary Ninja does not undo the metadata: a reverted run puts the history back as it found it too, so the
    # entries of a run that was undone never count as this plugin's later on
    previous_history = _raw_state(bv, HISTORY_METADATA_KEY)
    state = _UndoState()
    try:
        prior = _read_prior(previous, writer)
        if prior is _UNREADABLE:
            # the record is kept as it is (never overwritten); this run is recorded beside it, so Remove
            # Annotations can still take back what it writes
            key = SIDE_METADATA_KEY
            previous = _raw_state(bv, key)
            prior = _read_prior(previous, writer)
            log("warn", "the record of earlier runs could not be read; it is kept as it is, and this run is recorded "
                        f"beside it (in {SIDE_METADATA_KEY}) so Remove Annotations can take it back")
        # with neither record readable, nothing is recorded, so nothing is written (see _Writer.reserve)
        writer.record_lost = prior is _UNREADABLE
        writer.prior_keys = _record_keys(prior, writer.inner)
        writer.record_chars = 0 if prior is _UNREADABLE else _record_size(previous)
        history = _UNREADABLE
        with _undo_group(bv, writer.error) as state:
            try:
                # read inside the undo step: a cancel while reading it reverts the run like any other
                history = _load_history(bv, writer.poll_each)
                owned = _owned_tags(prior, writer.inner)
                if _removal_undone(bv, history, writer.prior_keys, writer.inner):
                    # an undone removal brought annotations back without their record: they are recorded again
                    writer.history_vars = _history_vars(history, writer.inner)
                    for start, texts in _owned_tags(history, writer.inner).items():
                        owned.setdefault(start, set()).update(texts)
                _clear_stale(bv, plan, prior, writer)
                _apply_ops(bv, plan, writer, record, owned)
            finally:
                _save_state(bv, record, writer.cleaned, key)
                _save_history(bv, history, record)
        if writer.record_lost and summary.unrecorded:
            log("warn", f"at least {summary.unrecorded} annotations were not applied: neither the record of earlier "
                        "runs nor the record beside it could be read, so nothing this run writes could be recorded, "
                        "and Remove Annotations could not take it back")
        elif summary.unrecorded:
            log("warn", cap_text("the record of this plugin's annotations", f"{MAX_RECORD_CHARS} characters",
                                 summary.unrecorded, "annotations were not applied",
                                 "they would make the record too long to read back, and Remove Annotations could "
                                 "not take them back; everything that was applied is recorded"))
    except Cancelled:
        summary.cancelled = True
        summary.reverted = state.reverted
        log("warn", "cancelled while applying; " + ("every change of this run was undone" if summary.reverted
                                                    else "the changes made so far were kept"))
    except Exception:
        if state.reverted:
            _restore_raw_state(bv, previous, key)
            _restore_history(bv, previous_history)
        raise
    if summary.reverted:
        _restore_raw_state(bv, previous, key)
        _restore_history(bv, previous_history)
    return summary


def _restore_history(bv, raw) -> None:
    """Put the history back as :func:`_raw_state` found it before a reverted run (an unreadable one was never
    overwritten, so it is left as it is)."""
    if raw is not _UNREADABLE:
        _restore_raw_state(bv, raw, HISTORY_METADATA_KEY)


def _read_prior(previous, writer: _Writer):
    """The record ``previous`` (as :func:`_raw_state` found it) decoded: empty when missing, else
    :func:`_parse_state` (``_UNREADABLE`` when it cannot be read or decoded)."""
    if previous is _UNREADABLE:
        return _UNREADABLE
    return _empty_state() if previous is _MISSING else _parse_state(previous, writer.poll_each)


# state


_MISSING = object()
#: The record exists but could not be read: it is never overwritten or removed.
_UNREADABLE = object()
_FAILED = object()


def _query_record(bv, key: str = METADATA_KEY):
    """The record stored at ``key`` exactly as it is: ``_MISSING`` when there is none, ``_UNREADABLE`` when the
    read fails."""
    absent = []

    def failed(what: str, exc: Exception) -> None:
        if isinstance(exc, KeyError):
            absent.append(True)  # Binary Ninja's answer for a key that is not stored
        else:
            log("warn", f"could not read {what} ({type(exc).__name__}: {exc}); it is left as it is")
    raw = guarded("the record of earlier runs in the view's metadata", lambda: bv.query_metadata(key),
                  default=_UNREADABLE, on_failure=failed)
    return _MISSING if absent else raw


#: Characters of a stored record decoded at most (a longer one counts as unreadable and is kept as it is).
MAX_RECORD_CHARS = 64 * 1024 * 1024


def _decode_record(raw):
    if isinstance(raw, (str, bytes)):
        if len(raw) > MAX_RECORD_CHARS:
            raise ValueError(f"the record is longer than {MAX_RECORD_CHARS} characters")
        return json.loads(raw)
    return raw


def _record_size(raw) -> int:
    """The characters the stored record takes (at least those of an empty record, which every store writes)."""
    empty = len(json.dumps({"format": STATE_FORMAT, "version": STATE_VERSION, **_empty_state()}))
    return max(empty, len(raw) if isinstance(raw, (str, bytes)) else 0)


def _parse_state(raw, each: Optional[Callable] = None):
    """The record of earlier runs, or ``_UNREADABLE`` when it cannot be decoded (corrupt, too deep, too long).

    Decoding goes through :func:`guarded`, so no record (a ``.bndb`` may carry any) can stop a run; an
    unreadable record is kept as it is.  A record that decodes but is of another format or version (written
    by another version of the plugin, which may know data variables and tags this one cannot read), or whose
    sections have the wrong type, is unreadable too: it is kept as it is, with a warning, never overwritten.
    Entries of an unexpected shape inside a well-formed record are dropped.  ``each``
    (:meth:`_Writer.poll_each`) polls cancellation while the entries are checked.
    """
    decoded = guarded("the record of earlier runs in the view's metadata", _decode_record, raw, default=_UNREADABLE,
                      on_failure=lambda what, exc: log("warn", f"could not decode {what} ({type(exc).__name__}: "
                                                               f"{str(exc)[:200]}); it is left as it is"))
    if decoded is _UNREADABLE:
        return _UNREADABLE
    state = _empty_state()
    if not isinstance(decoded, dict) or decoded.get("format") != STATE_FORMAT or \
            decoded.get("version") != STATE_VERSION or \
            any(key in decoded and not isinstance(decoded[key], list) for key in _RECORD_SHAPES):
        log("warn", "the record of earlier runs in the view's metadata is not a version "
                    f"{STATE_VERSION} {STATE_FORMAT} record (another version of the plugin may have written it); "
                    "it is left as it is and not overwritten")
        return _UNREADABLE
    each = each if each is not None else iter
    for key, shape in _RECORD_SHAPES.items():
        value = decoded.get(key)
        if isinstance(value, list):
            state[key] = [entry for entry in each(value) if shape(entry)]
    return state


def load_state(bv) -> Dict[str, List[object]]:
    """The recorded annotations of earlier runs (empty when missing, corrupt, unreadable or of another format).

    While the record cannot be read, the runs since are recorded beside it (:data:`SIDE_METADATA_KEY`): that
    record is returned then.
    """
    for key in (METADATA_KEY, SIDE_METADATA_KEY):
        raw = _query_record(bv, key)
        state = _empty_state() if raw is _MISSING or raw is _UNREADABLE else _parse_state(raw)
        if raw is not _UNREADABLE and state is not _UNREADABLE:
            return state
    return _empty_state()


def _raw_state(bv, key: str = METADATA_KEY):
    """The record stored at ``key`` exactly as it is (``_MISSING`` when there is none, ``_UNREADABLE`` when
    unreadable)."""
    return _query_record(bv, key)


def _restore_failed(what: str, exc: Exception) -> None:
    log("warn", f"could not restore the record of earlier runs in the view's metadata ({type(exc).__name__}: {exc})")


def _restore_raw_state(bv, raw, key: str = METADATA_KEY) -> None:
    """Put the record at ``key`` back as :func:`_raw_state` found it (after a reverted run)."""
    if raw is _UNREADABLE:
        log("warn", "the record of earlier runs was not restored: it could not be read before the run")
        return
    current = _query_record(bv, key)
    if current is _UNREADABLE:
        log("warn", "could not restore the record of earlier runs in the view's metadata: it cannot be read")
    elif raw is _MISSING:
        if current is not _MISSING:
            guarded("remove the record", lambda: bv.remove_metadata(key), on_failure=_restore_failed)
    elif current != raw:
        guarded("store the record", lambda: bv.store_metadata(key, raw), on_failure=_restore_failed)


#: Sections of the history (:data:`HISTORY_METADATA_KEY`): comments need none, they are found by their prefix.
_HISTORY_SECTIONS = ("data_vars", "tagged")


def _load_history(bv, each: Optional[Callable] = None):
    """The history of this plugin's data variables and tags in ``bv`` (empty when there is none), or
    ``_UNREADABLE`` when it cannot be read or decoded (it is then never overwritten)."""
    raw = _query_record(bv, HISTORY_METADATA_KEY)
    if raw is _MISSING:
        return _empty_state()
    if raw is _UNREADABLE:
        return _UNREADABLE
    return _parse_state(raw, each)


def _removal_undone(bv, history, recorded: Set[Tuple[str, object]], poll: Optional[Poller] = None) -> bool:
    """True when ``history`` tells of a removal that was undone: a "Rust Origin" tag this plugin wrote (an entry of
    the history) is on its function although the record (``recorded``, keys of :func:`_entry_key`) no longer
    names it.  Never raises (a failed read counts as no evidence).

    Binary Ninja 6.0 does not undo the metadata, so after Remove Annotations is undone the annotations are back
    and their record is not.  Only then are the history's data variables and tags taken for this plugin's: a
    variable of the same type that the user defines after a removal (no tag of this plugin comes back with it)
    is never taken for one.
    """
    if history is _UNREADABLE:
        return False
    for entry in (poll.each(history["tagged"]) if poll is not None else history["tagged"]):
        if _entry_key("tagged", entry) in recorded:
            continue
        start, text = entry

        def back(start=start, text=text) -> bool:
            function = bv.get_function_at(start)
            return function is not None and any(current == text for _, current, _ in _tag_texts(function))
        if guarded(f"whether the tag of the function at {start:#x} is back", back, default=False,
                   on_failure=_kept_on_failure):
            return True
    return False


def _history_vars(history, poll: Optional[Poller] = None) -> Dict[Tuple[int, str], List[object]]:
    """``(address, type text) -> entry`` of the data variables of ``history`` (none when it is unreadable)."""
    found: Dict[Tuple[int, str], List[object]] = {}
    if history is not _UNREADABLE:
        for entry in (poll.each(history["data_vars"]) if poll is not None else history["data_vars"]):
            found.setdefault((entry[0], _type_text(str(entry[1]))), entry)
    return found


def _save_history(bv, history, record: Dict[str, List[object]]) -> None:
    """Add the data variables and tags of ``record`` (one run) to the history; never raises.

    The history only grows (Remove Annotations never shrinks it); an unreadable one is kept as it is, and one
    that would pass :data:`MAX_RECORD_CHARS` is not stored (a warning says so).
    """
    def save() -> None:
        if history is _UNREADABLE:
            return
        merged = {**_empty_state(), **{section: _merge_unique(history[section], record[section])
                                       for section in _HISTORY_SECTIONS}}
        if all(len(merged[section]) == len(history[section]) for section in _HISTORY_SECTIONS):
            return  # nothing new
        text = json.dumps({"format": STATE_FORMAT, "version": STATE_VERSION, **merged})
        if len(text) > MAX_RECORD_CHARS:
            log("warn", f"the history of this plugin's annotations would pass {MAX_RECORD_CHARS} characters, so this "
                        "run is not added to it; Remove Annotations still takes the run back through its record")
            return
        bv.store_metadata(HISTORY_METADATA_KEY, text)
    guarded("add this run to the history of the annotations", save,
            on_failure=lambda what, exc: log("warn", f"could not {what} ({type(exc).__name__}: {exc}); Remove "
                                                     "Annotations still takes the run back through its record"))


def _merge_unique(old: List[object], new: List[object]) -> List[object]:
    """``old`` then ``new`` without repeats (linear: one O(1) key per entry, no encoding per entry)."""
    seen = set()
    result = []
    for item in itertools.chain(old, new):
        key = _entry_key("", item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _save_state(bv, record: Dict[str, List[object]], cleaned: Optional[Set[str]] = None,
                key: str = METADATA_KEY) -> None:
    """Store the record of earlier runs at ``key`` merged with ``record``, without the entries this run ``cleaned``.

    Not cancellable on purpose (it runs in ``finally``, so the record always matches what was applied): its
    work is linear in a record bounded by :data:`MAX_RECORD_CHARS` (see :meth:`_Writer.reserve`).
    """
    raw = _query_record(bv, key)
    previous = _UNREADABLE if raw is _UNREADABLE else _empty_state() if raw is _MISSING else _parse_state(raw)
    if previous is _UNREADABLE:
        # apply_plan refuses every recorded write when it cannot read this record (_Writer.record_lost), so
        # only a record that became unreadable during the run gets here
        log("warn", "the record of earlier runs could not be read, so it is kept as it is and the record of this "
                    "run is not stored; Remove Annotations will still remove comments but not the data "
                    "variables or tags of this run")
        return
    gone = cleaned or set()
    merged = {key: _merge_unique([entry for entry in previous[key] if _entry_key(key, entry) not in gone],
                                 record[key])
              for key in previous}
    text = json.dumps({"format": STATE_FORMAT, "version": STATE_VERSION, **merged})
    if len(text) > MAX_RECORD_CHARS:
        # never store a record that a later run could not read (it would stop recording and removing)
        log("warn", f"the record of the annotations would be {len(text)} characters, more than the "
                    f"{MAX_RECORD_CHARS} that can be read back; the record of earlier runs is kept as it is and "
                    "the record of this run is not stored")
        return
    guarded("record the annotations", lambda: bv.store_metadata(key, text),
        on_failure=lambda what, exc: log("warn", f"could not record the annotations in the view's metadata "
                                                 f"({type(exc).__name__}: {exc}); Remove Annotations will still "
                                                 "remove comments and tags but not the data variables"))


# removing


@dataclass
class RemoveSummary:
    data_vars: int = 0
    data_kept: int = 0
    #: Recorded variables that Binary Ninja's analysis has redefined since (auto-discovered, of another type):
    #: they are the analysis's own now and are left as they are (no user retyped or named them).
    data_reanalyzed: int = 0
    #: Analysis variables that a removed variable had replaced, defined again with their recorded type.
    data_restored: int = 0
    comments: int = 0
    tags: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False
    details: List[str] = field(default_factory=list)

    def rows(self) -> List[Tuple[str, str]]:
        return [("Data variables removed", str(self.data_vars)),
                ("Data variables kept (retyped or named since)", str(self.data_kept)),
                ("Data variables left to the analysis (it redefined them since)", str(self.data_reanalyzed)),
                ("Analysis data variables put back (a removed variable had replaced them)",
                 str(self.data_restored)),
                ("Comments cleaned", str(self.comments)),
                ("Function tags removed", str(self.tags)),
                (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors))]


def _clean_comment(target, address: int, summary: RemoveSummary) -> None:
    cleaned = strip_own_lines(target.get_comment_at(address) or "")
    if cleaned is not None:
        target.set_comment_at(address, cleaned)
        summary.comments += 1


def _type_text(text: str) -> str:
    """``text`` (a type as ``str(Type)`` gives it) in one spelling: single spaces, no space before ``[``, no
    leading ``struct`` (a named structure reference and the structure print with and without it)."""
    text = " ".join(text.split()).replace(" [", "[")
    return text[len("struct "):] if text.startswith("struct ") else text


_CHAR_ARRAY = re.compile(r"char\[(0x[0-9a-fA-F]+|[0-9]+)\]")


def _rebuild_type(bv, text: str):
    """The type spelled ``text`` (recorded by :func:`_define_var`): ``char[N]`` built directly, any other type
    through ``parse_type_string``."""
    found = _CHAR_ARRAY.fullmatch(_type_text(text))
    if found is not None:
        count = found.group(1)
        return _char_array(int(count, 16) if count.startswith("0x") else int(count))
    return bv.parse_type_string(text)[0]


def _replaced(item: List[object]) -> Optional[Tuple[int, str]]:
    """``(start, type text)`` of the analysis variable a recorded variable (``item``) had replaced, or None.

    Its start is ``item[3]`` when it started before the recorded variable (Binary Ninja's ``get_data_var_at``
    returns the variable that contains an address), else the recorded variable's own address.
    """
    if len(item) < 3:
        return None
    return (int(item[3]) if len(item) > 3 else int(item[0])), str(item[2])


def _restore_replaced(bv, start: int, text: str, summary: RemoveSummary) -> None:
    """Define the analysis variable of type ``text`` at ``start`` that a removed variable of this plugin had
    replaced, when Binary Ninja did not bring it back by itself (its redo restores this plugin's variables as
    auto variables, which overwrites the analysis variable underneath).  Nothing is defined when a variable
    contains ``start`` or a protected one (the user's or a named one, see :func:`_protected_overlap`) lies in
    its range: putting it back must never undefine one of those."""
    if bv.get_data_var_at(start) is not None:
        return  # the analysis variable came back (or another one is there): left as it is
    type_obj = _rebuild_type(bv, text)
    if _protected_overlap(bv, start, int(getattr(type_obj, "width", 0) or 0)):
        log("warn", f"the analysis data variable at {start:#x} was not put back: a variable the user defined or "
                    "named lies in its range; the analysis may define it again")
        return
    bv.define_data_var(start, type_obj)
    summary.data_restored += 1


def _restore_all_replaced(bv, pending: List[Tuple[int, str]], summary: RemoveSummary) -> None:
    """Put back the analysis variables of ``pending`` (from :func:`_remove_var`), once every recorded variable
    was removed, so one that spans several removed variables is defined only once and undefines none of them."""
    done: Set[int] = set()
    for start, text in pending:
        if start in done:
            continue
        done.add(start)
        guarded(f"put back the analysis data variable at {start:#x}", _restore_replaced, bv, start, text, summary,
                on_failure=lambda what, exc: log("warn", f"could not {what} ({type(exc).__name__}: {exc}); the "
                                                         "analysis may define it again"))


def _user_named(bv, address: int) -> bool:
    """True when a USER symbol (a name the user gave) is at ``address``; raises when it cannot be read.

    A symbol of the loader, a PDB or an export (an auto symbol, such as the ``anon.<hash>.<n>.llvm.<n>`` names
    an ELF symbol table gives string constants) is not the user's change: it was there before this plugin
    defined the variable, or names the address whatever its type.  A symbol whose kind cannot be read counts
    as the user's (nothing is undefined on a failed read).
    """
    symbol = bv.get_symbol_at(address)
    return symbol is not None and getattr(symbol, "auto", False) is not True


def _remove_var(bv, item: List[object], summary: RemoveSummary, quiet: bool = False,
                pending: Optional[List[Tuple[int, str]]] = None) -> None:
    """Undefine the variable this plugin defined at ``item[0]`` with the type ``item[1]``, unless the user
    changed it since: retyped it (a user variable of another type) or named it (a user symbol, see
    :func:`_user_named`).  The recorded annotation is compared with the current state; a symbol of the loader
    or a PDB at the address does not keep it.  A read that fails raises, so :meth:`_Writer.guard` counts it and
    the record is kept for a later run (nothing is undefined on a failed read).

    Binary Ninja's redo may restore this plugin's user variables as auto variables: an auto variable of the
    recorded type is this plugin's and is undefined as an auto variable (without blacklisting the address,
    so the analysis may define it again).  An auto variable of another type is the analysis's own (it
    redefined the address since): it is left as it is and counted apart from the user's changes.  When the
    recorded variable had replaced an analysis variable (``item[2]``, its type; ``item[3]``, its start when that
    was before ``item[0]``) and nothing is at its start once it is removed, that variable is defined again at
    its own start: at once, or, given ``pending``, by :func:`_restore_all_replaced` after every removal.
    ``quiet`` (an entry found through the history, not the record): a variable that is not removed is not
    counted.  A variable that contains the address but starts before it (Binary Ninja's ``get_data_var_at``
    returns it) is not the recorded one: the recorded one is gone.
    """
    address = int(item[0])
    existing = bv.get_data_var_at(address)
    if existing is None or int(existing.address) != address:
        return
    auto = getattr(existing, "auto_discovered", False) is True
    if _type_text(str(existing.type)) != _type_text(str(item[1])):
        if quiet:
            return
        if auto and not _user_named(bv, address):
            summary.data_reanalyzed += 1
        else:
            summary.data_kept += 1
        return
    if _user_named(bv, address):
        if not quiet:
            summary.data_kept += 1
        return
    if auto:
        bv.undefine_data_var(address, False)
    else:
        bv.undefine_user_data_var(address)
    summary.data_vars += 1
    replaced = _replaced(item)
    if replaced is not None:
        if pending is not None:
            pending.append(replaced)
        else:
            _restore_all_replaced(bv, [replaced], summary)


def _remove_tags(bv, entry: List[object], summary: RemoveSummary) -> None:
    """Remove the tag recorded by ``entry`` (``[function start, text]``); a tag of other text is the user's."""
    summary.tags += _remove_own_tag(bv, int(entry[0]), str(entry[1]))


def _hex_label(value, attribute: Optional[str] = None) -> str:
    """``value`` (or its ``attribute``) as a hex address for a log line; never raises.

    The one helper for every label read from a Binary Ninja object outside :meth:`_Writer.guard`: building
    a label must not stop the run (a failed read is logged at warn level and the item is still processed).
    """
    def read() -> str:
        return f"{int(getattr(value, attribute) if attribute else value):#x}"
    return guarded("an address for a log line", read, default="an unreadable address")


def _remove_all(bv, state: Dict[str, List[object]], writer: _Writer, left: List[object],
                left_tags: Optional[List[object]] = None, history=None) -> None:
    """Every removal goes through :meth:`_Writer.guard`: a failing item is counted and skipped, the rest goes on.

    Records of data variables (``left``) and tags (``left_tags``) whose removal failed are collected so
    they are kept for a later run.  Only the tags in the record or the ``history``, and the "Rust Origin" auto
    tags (this plugin's tags as Binary Ninja's redo may restore them), are removed: a "Rust Origin" user tag
    the user wrote or corrected is never touched.

    Binary Ninja 6.0 does not undo the metadata, so after a removal is undone the record is gone while the
    annotations are back.  So besides the record, the data variables and tags of the ``history``
    (:data:`HISTORY_METADATA_KEY`) are removed where they are still as this plugin left them
    (:func:`_remove_var`); comment lines are found by their prefix.  Data variables are never found by their
    type alone: a ``RustStr`` the user defined before a run looks the same as this plugin's.
    """
    left_tags = left_tags if left_tags is not None else []
    summary = writer.summary

    def phase(text: str) -> None:
        writer.poll.check()
        if writer.progress is not None:
            writer.progress(text)
    phase("removing data variables")
    seen: Set[int] = set()
    pending: List[Tuple[int, str]] = []
    for item in state["data_vars"]:
        writer.tick("removing data variables")
        if not _RECORD_SHAPES["data_vars"](item):
            continue
        seen.add(item[0])
        if writer.guard(f"remove the data variable at {item[0]:#x}", _remove_var, bv, item, summary, False,
                        pending, default=_FAILED) is _FAILED:
            left.append(item)
    extra = [item for item in writer.poll_each(history["data_vars"]) if item[0] not in seen] \
        if history is not None else []
    for item in extra:
        writer.tick("removing data variables")
        if writer.guard(f"remove the data variable at {item[0]:#x}", _remove_var, bv, item, summary, True,
                        pending, default=_FAILED) is _FAILED:
            left.append(item)
    if pending:
        phase("putting back analysis data variables")
        _restore_all_replaced(bv, pending, summary)
    phase("cleaning data comments")
    comments = writer.guard("list the data comments", lambda: sorted_polled(
        list(dict(getattr(bv, "address_comments", None) or {})), poll=writer.inner), default=[])
    for address in comments:
        writer.tick("cleaning data comments")
        writer.guard(f"clean the comment at {_hex_label(address)}", _clean_comment, bv, address, summary)
    phase("cleaning functions")
    functions = writer.guard("list the functions", lambda: list(bv.functions), default=[])
    for function in functions:
        writer.tick("cleaning functions")
        start = _hex_label(function, "start")
        addresses = writer.guard(f"list the comments of the function at {start}",
                                 lambda: sorted_polled(list(dict(getattr(function, "comments", None) or {})),
                                                       poll=writer.inner), default=[])
        for address in addresses:
            writer.tick("cleaning function comments")
            writer.guard(f"clean the comment at {_hex_label(address)}", _clean_comment, function,
                         address, summary)
    phase("removing tags")
    recorded = {_entry_key("tagged", entry) for entry in writer.poll_each(state["tagged"])}
    tagged = list(state["tagged"]) + ([entry for entry in writer.poll_each(history["tagged"])
                                       if _entry_key("tagged", entry) not in recorded] if history is not None else [])
    for entry in tagged:
        writer.tick("removing tags")
        if writer.guard(f"remove the tag of the function at {_hex_label(entry[0])}", _remove_tags, bv, entry,
                        summary, default=_FAILED) is _FAILED:
            left_tags.append(entry)
    # Binary Ninja's redo may restore this plugin's tags as auto tags; every "Rust Origin" auto tag is this
    # plugin's (see _tag_texts), so the ones the record does not name (a lost or older record) go too
    if functions and writer.guard(f"look up the \"{TAG_TYPE}\" tag type", lambda: bv.get_tag_type(TAG_TYPE)) is not None:
        type_id = _tag_type_id(bv)
        for function in functions:
            writer.tick("removing tags")
            summary.tags += writer.guard(f"remove the auto tags of the function at {_hex_label(function, 'start')}",
                                         _remove_auto_tags, function, type_id, default=0)


def remove_annotations(bv, *, progress: Progress = None, cancelled: CancelCheck = None) -> RemoveSummary:
    """Remove this plugin's data variables (where unchanged), comment lines and tags in one undo step.

    A removal that fails is counted, logged and skipped (see :meth:`_Writer.guard`); the rest goes on.
    When any failed, the record of the data variables that are still in place is kept, so running
    Remove Annotations again can finish the job.  The record is updated inside the same undo step as the
    removals, but Binary Ninja 6.0 does not undo ``store_metadata`` or ``remove_metadata``: undoing the removal
    brings the annotations back WITHOUT their record.  So the removal also goes by the history
    (:data:`HISTORY_METADATA_KEY`, never shrunk; see :func:`_remove_all`), comment lines are found by their
    prefix, and a later Recover All records again what it finds of its own (see
    :func:`_define_var` and :func:`_tag`).  When the run is reverted by this plugin (an error or a cancel) the
    record is put back as it was.  A record that cannot be read counts as an error, so it is kept as it is.  The record of runs made while it could not be read
    (:data:`SIDE_METADATA_KEY`) is read and updated the same way, so those runs are taken back too.
    """
    summary = RemoveSummary()
    writer = _Writer(bv, summary, cancelled, progress)
    left: List[object] = []
    left_tags: List[object] = []
    undo = _UndoState()
    #: ``[key, record as found, decoded record or _UNREADABLE]`` of the main record and of the side record
    stored: List[List[object]] = []
    try:
        for key in (METADATA_KEY, SIDE_METADATA_KEY):
            previous = _raw_state(bv, key)
            if key == SIDE_METADATA_KEY and previous is _MISSING:
                continue
            label = "the record of earlier runs" if key == METADATA_KEY else \
                f"the record of runs made while it could not be read ({key})"
            if previous is _UNREADABLE:
                writer.error(f"could not read {label}: their data variables were not removed and the record is kept")
                stored.append([key, previous, _UNREADABLE])
                continue
            stored.append([key, previous, _UNREADABLE])
            state = _empty_state() if previous is _MISSING else _parse_state(previous, writer.poll_each)
            if state is _UNREADABLE:
                stored[-1][1] = _UNREADABLE
                writer.error(f"could not decode {label}: their data variables and tags were not removed and the "
                             "record is kept")
            stored[-1][2] = state
        readable = [(key, state) for key, _, state in stored if state is not _UNREADABLE]
        merged = {section: [entry for _, state in readable for entry in state[section]] for section in _RECORD_SHAPES}
        with _undo_group(bv, writer.error) as undo:
            history = _load_history(bv, writer.poll_each)
            if not _removal_undone(bv, history, _record_keys(merged, writer.inner), writer.inner):
                history = _UNREADABLE  # no removal was undone: the record alone names this plugin's annotations
            _remove_all(bv, merged, writer, left, left_tags, None if history is _UNREADABLE else history)
            for key, raw, state in stored:
                if state is _UNREADABLE or len(readable) == 1:
                    _update_record_after_remove(bv, summary, left, left_tags, state is not _UNREADABLE, key)
                else:
                    owned = _record_keys(state, writer.inner)
                    _update_record_after_remove(
                        bv, summary, [e for e in left if _entry_key("data_vars", e) in owned],
                        [e for e in left_tags if _entry_key("tagged", e) in owned], True, key)
    except Cancelled:
        summary.cancelled = True
        summary.reverted = undo.reverted
        if summary.reverted:
            _restore_records(bv, stored)
        return summary
    except Exception:
        if undo.reverted:
            _restore_records(bv, stored)
        raise
    return summary


def _restore_records(bv, stored: List[List[object]]) -> None:
    """Put every record :func:`remove_annotations` read back as it found it (after a reverted run)."""
    for key, raw, _ in stored:
        _restore_raw_state(bv, raw, key)


def _update_record_after_remove(bv, summary: RemoveSummary, left: List[object],
                                left_tags: Optional[List[object]] = None, readable: bool = True,
                                key: str = METADATA_KEY) -> None:
    """Inside the undo step of a removal: keep the record at ``key`` of what is still in place, or drop it.

    The record kept holds only the data variables (``left``) and tags (``left_tags``) whose removal failed:
    an entry of one already removed is never kept, so a later removal cannot undefine a variable the user
    defines there afterwards.  When nothing is left the record is dropped even if other removals (comments)
    failed: comments are found again by scanning, not through the record.  An unreadable record
    (``readable`` False) is kept as it is.
    """
    left_tags = left_tags or []
    if summary.errors:
        log("warn", f"{summary.errors} annotations could not be removed (see the log); run Remove Annotations "
                    "again to retry them")
        if not readable:
            return
        if left or left_tags:
            guarded("keep the record", lambda: bv.store_metadata(
                key, json.dumps({"format": STATE_FORMAT, "version": STATE_VERSION,
                                 **{**_empty_state(), "data_vars": left, "tagged": left_tags}})),
                on_failure=lambda what, exc: log("warn", f"could not keep the record of the {len(left)} data "
                                                         f"variables and {len(left_tags)} tags that were not "
                                                         f"removed ({exc})"))
            return
    guarded("drop the record", lambda: bv.remove_metadata(key))


def write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def plan_for(analysis: Analysis, options: PlanOptions, *, cancelled: CancelCheck = None) -> Plan:
    return build_plan(analysis.strings, analysis.locations, analysis.origins, analysis.location_refs, options,
                      cancelled=cancelled, partial=is_partial(analysis))
