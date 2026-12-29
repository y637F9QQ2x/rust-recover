"""Detect a Rust binary: the rustc version string, rustc commit paths and runtime marker strings.

Scans are windowed (``WINDOW`` bytes overlapping by ``OVERLAP``, longer than
any match) so no single regular-expression call runs over a whole large buffer.  Cancellation is polled
per window through :class:`~.errors.Poller`.  Raw file data past :data:`MAX_RAW_BYTES` is not scanned and
``Detection.raw_truncated`` says so (the adapter warns).

The evidence cap (``max_evidence``) applies to each kind of evidence on its own (:data:`KINDS`), so runtime
markers or commit paths never crowd a rustc version string out.  A kind whose list was cut is named in
``Detection.capped_kinds``: a value chosen from a cut list ("the one version", "the one commit") is never
rendered as a fact, since a disagreeing candidate may lie past the cap (see :meth:`Detection.version_text`).
The same holds for cut input: when the raw file search was cut (``raw_truncated``) or part of the image or
of the file could not be read or was left out (``input_partial``), :attr:`Detection.search_cut` is True and no
single version or commit is chosen either (the candidates found are listed as "not determined").
:attr:`Detection.chosen_from_cut` is the one decision both rules go through.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .errors import ParseError, Poller, at_least, checked
from .image import STATIC_KINDS, Image
from .provenance import qualify

CONFIDENCE_HIGH = "high"
CONFIDENCE_MEDIUM = "medium"
CONFIDENCE_LOW = "low"
CONFIDENCE_NONE = "none"

WINDOW = 1 << 20
#: Longer than the longest possible match of every pattern below.
OVERLAP = 512
#: Bytes of raw file data scanned at most.
MAX_RAW_BYTES = 256 * 1024 * 1024

#: ``rustc version 1.75.0 (82e1608df 2023-12-21)`` as rustc writes it into the ELF ``.comment`` section.
VERSION_RE = re.compile(
    rb"rustc version (\d{1,3}\.\d{1,4}\.\d{1,4}(?:-[0-9A-Za-z.]{1,32})?) \(([0-9a-f]{7,40}) (\d{4}-\d{2}-\d{2})\)")
#: The remapped source path prefix of the standard library: ``/rustc/<40 hex digits>/``.
COMMIT_RE = re.compile(rb"/rustc/([0-9a-f]{40})[/\\]")
#: Strings of the Rust runtime and standard library (each counts once).
MARKERS: Tuple[bytes, ...] = (
    b"called `Option::unwrap()` on a `None` value",
    b"called `Result::unwrap()` on an `Err` value",
    b"RUST_BACKTRACE",
    b"rust_panic",
    b"rust_begin_unwind",
    b"/.cargo/registry/src/",
    b"\\.cargo\\registry\\src\\",
    b"library/std/src/",
    b"library\\std\\src\\",
    b"library/core/src/",
    b"library\\core\\src\\",
    b"panicked at ",
    b"attempt to add with overflow",
    b"capacity overflow",
)
MARKER_RE = re.compile(b"|".join(re.escape(m) for m in MARKERS))

#: The kinds of evidence; each has its own cap.
KIND_VERSION = "version"
KIND_COMMIT = "commit"
KIND_MARKER = "marker"
KINDS = (KIND_VERSION, KIND_COMMIT, KIND_MARKER)

Progress = Optional[Callable[[str], None]]
CancelCheck = Optional[Callable[[], bool]]


@dataclass(frozen=True, slots=True)
class Evidence:
    """One finding: ``kind`` is ``version``, ``commit`` or ``marker``; ``where`` an address or ``file+0x..``.

    ``static`` is False when the text was read from data writable at run time (an initial value only).
    """

    kind: str
    where: str
    text: str
    static: bool = True


@dataclass(frozen=True)
class Detection:
    confidence: str
    rustc_version: Optional[str]
    rustc_short_commit: Optional[str]
    rustc_date: Optional[str]
    commits: Tuple[str, ...]
    markers: Tuple[str, ...]
    evidence: Tuple[Evidence, ...]
    evidence_capped: bool
    #: Raw file data past :data:`MAX_RAW_BYTES` was not searched.
    raw_truncated: bool = False

    #: Every distinct rustc version string found (``1.75.0 (82e1608df 2023-12-21)``), in the order found.
    versions: Tuple[str, ...] = ()
    #: The version string was read from bytes that cannot change at run time.
    version_static: bool = True
    #: Kinds of evidence (:data:`KINDS`) whose list was cut at the cap: other candidates may exist.
    capped_kinds: Tuple[str, ...] = ()
    #: Part of the image or of the file could not be read or was left out: other candidates may exist.
    input_partial: bool = False

    @property
    def search_cut(self) -> bool:
        """Part of the input was not searched (raw file cap, unreadable or cut image or file)."""
        return self.raw_truncated or self.input_partial

    def chosen_from_cut(self, kind: str) -> bool:
        """True when "exactly one" candidate of ``kind`` cannot be told: its list or the input was cut."""
        return kind in self.capped_kinds or self.search_cut

    @property
    def versions_capped(self) -> bool:
        return KIND_VERSION in self.capped_kinds

    @property
    def commits_capped(self) -> bool:
        return KIND_COMMIT in self.capped_kinds

    @property
    def is_rust(self) -> bool:
        """True for high and medium confidence (low confidence is a single marker and is not trusted)."""
        return self.confidence in (CONFIDENCE_HIGH, CONFIDENCE_MEDIUM)

    @property
    def version_ambiguous(self) -> bool:
        """Several rustc version strings disagree, or the list of them or the input was cut (a disagreeing one
        may lie past it): none of them is reported as the version."""
        return len(self.versions) > 1 or (self.chosen_from_cut(KIND_VERSION) and bool(self.versions))

    @property
    def rustc_commit(self) -> Optional[str]:
        """The full rustc commit, only when the evidence names exactly one.

        With a version string: the one ``/rustc/<hash>/`` commit that starts with its short commit (``None``
        when none or several do).  Without one: the commit when exactly one was found, else ``None`` (several
        commits are ambiguous; :meth:`commit_text` lists them).
        """
        if self.chosen_from_cut(KIND_COMMIT):
            return None  # "exactly one" cannot be told from a list (or an input) cut short
        if self.rustc_short_commit:
            matches = [commit for commit in self.commits if commit.startswith(self.rustc_short_commit)]
            return matches[0] if len(matches) == 1 else None
        return self.commits[0] if len(self.commits) == 1 and not self.version_ambiguous else None

    def _commit_list(self) -> str:
        """The commits found, worded as a lower bound when the list or the input was cut."""
        cut = self.chosen_from_cut(KIND_COMMIT)
        return (f"{at_least(len(self.commits), cut)} /rustc/ commits" +
                ((" (the list was cut at its cap)" if self.commits_capped else
                  " (only part of the input was searched, so another commit may lie in the bytes that were not)")
                 if cut else "") +
                ": " + ", ".join(self.commits[:8]) + (", ..." if len(self.commits) > 8 else ""))

    @property
    def commit_static(self) -> bool:
        """The chosen commit is a static fact: its path was read from static bytes and, when the short commit
        of the version string chose it, the version string was read from static bytes as well."""
        commit = self.rustc_commit
        if commit is None:
            return False
        if self.rustc_short_commit and not self.version_static:
            return False
        return any(item.static for item in self.evidence if item.kind == "commit" and item.text == commit)

    def version_text(self) -> str:
        """The rustc version as it is rendered: qualified when uncertain, the candidates when ambiguous."""
        if self.version_ambiguous:
            if self.chosen_from_cut(KIND_VERSION):
                return qualify("not determined", True, f"at least {len(self.versions)} rustc version strings were "
                               "found and " + ("the list was cut at its cap" if self.versions_capped else
                                               "only part of the input was searched") +
                               ", so another one may disagree: " + self._version_candidates())
            return qualify("not determined", True, f"{len(self.versions)} rustc version strings disagree: " +
                           self._version_candidates())
        if self.rustc_version is None:
            return "not found"
        return qualify(self.rustc_version, self.version_static)

    def _version_candidates(self) -> str:
        """The rustc version strings found, each marked uncertain when it was read only from writable data."""
        static = {item.text for item in self.evidence if item.kind == KIND_VERSION and item.static}
        return ", ".join(qualify(version, f"rustc version {version}" in static) for version in self.versions)

    def date_text(self) -> str:
        if self.version_ambiguous:
            return qualify("not determined", True, "see the rustc version")
        return qualify(self.rustc_date, self.version_static) if self.rustc_date else "not found"

    def commit_text(self) -> str:
        """The rustc commit as it is rendered: one commit only when the evidence names exactly one."""
        commit = self.rustc_commit
        if commit is not None:
            return qualify(commit, self.commit_static)
        if self.rustc_short_commit and self.commits:
            return qualify(qualify(self.rustc_short_commit, self.version_static), True,
                           "short commit of the version string; the /rustc/ paths name other or several commits: " +
                           self._commit_list())
        if self.rustc_short_commit:
            return qualify(self.rustc_short_commit, self.version_static)
        if self.commits:
            return qualify("not determined", True, self._commit_list())
        return "not found"

    def rustc_label(self) -> str:
        """Short rustc description of the summary line."""
        if self.version_ambiguous:
            return qualify("ambiguous rustc version", self.version_static)
        if self.rustc_version is not None:
            return qualify(self.rustc_version, self.version_static)
        commit = self.rustc_commit
        if commit is not None:
            return qualify(commit[:12], self.commit_static)
        return "ambiguous rustc commit" if self.commits else "unknown rustc"


def windows(data: memoryview, window: int = WINDOW, overlap: int = OVERLAP) -> Iterator[Tuple[int, bytes, int]]:
    """``(base offset, chunk, accept limit)``: matches starting before ``accept limit`` belong to this chunk."""
    if window <= 0 or overlap < 0:
        raise ParseError("window must be positive and overlap non-negative")
    size = len(data)
    pos = 0
    while pos < size:
        chunk = bytes(data[pos:pos + window + overlap])
        yield pos, chunk, window
        pos += window


class _Collector:
    """The evidence found so far, with one cap per kind: the one place evidence is added and capped.

    Evidence is kept once per ``(kind, text)``; when the same text is found again in static IMAGE bytes after a
    copy in writable data, the kept item is upgraded to the static copy, so the provenance of a value never
    depends on which copy lies at the lower address (a static copy proves the value whatever else holds it).

    Evidence from the raw file never upgrades anything (``upgrade=False``): the file also holds the initial
    bytes of every writable section the image scan read, so a text the image found in writable data is always
    found again in the file, and that copy proves nothing.  The file may only add texts the image did not hold.
    """

    __slots__ = ("found", "index", "counts", "capped", "cap")

    def __init__(self, found: Sequence[Evidence], max_evidence: int, capped: Sequence[str] = ()) -> None:
        self.found: List[Evidence] = []
        self.index: Dict[Tuple[str, str], int] = {}
        self.counts = {kind: 0 for kind in KINDS}
        for item in found:
            at = self.index.get((item.kind, item.text))
            if at is None:
                self.index[(item.kind, item.text)] = len(self.found)
                self.found.append(item)
                self.counts[item.kind] = self.counts.get(item.kind, 0) + 1
            elif item.static and not self.found[at].static:
                self.found[at] = item
        self.capped = set(capped)
        self.cap = max_evidence

    def add(self, kind: str, where: str, text: str, static: bool, upgrade: bool = True) -> None:
        key = (kind, text)
        at = self.index.get(key)
        if at is not None:
            if upgrade and static and not self.found[at].static:
                self.found[at] = Evidence(kind, where, text, True)  # the static copy proves the value
            return
        if self.counts.get(kind, 0) >= self.cap:
            self.capped.add(kind)
            return
        self.index[key] = len(self.found)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        self.found.append(Evidence(kind, where, text, static))

    def capped_kinds(self) -> Tuple[str, ...]:
        return tuple(kind for kind in KINDS if kind in self.capped)


def _scan_blob(data: memoryview, where: Callable[[int], str], collector: _Collector, cancelled: CancelCheck,
               static: bool = True, upgrade: bool = True) -> None:
    """Add the evidence in ``data`` to ``collector`` (``upgrade``: see :class:`_Collector`)."""
    poll = Poller(cancelled, 1, "cancelled while detecting")
    for base, chunk, limit in windows(data):
        poll()
        for pattern, kind in ((VERSION_RE, KIND_VERSION), (COMMIT_RE, KIND_COMMIT), (MARKER_RE, KIND_MARKER)):
            for match in pattern.finditer(chunk):
                if match.start() >= limit:
                    break
                text = (match.group(1) if kind == KIND_COMMIT else match.group(0)).decode("ascii", "replace")
                collector.add(kind, where(base + match.start()), text, static, upgrade)


def _check_cap(max_evidence) -> None:
    if not isinstance(max_evidence, int) or isinstance(max_evidence, bool) or max_evidence < 1:
        raise ParseError("max_evidence must be an integer of at least 1")


@checked
def detect(image: Image, raw: Optional[bytes] = None, *, max_evidence: int = 256,
           cancelled: CancelCheck = None, raw_static: bool = True, input_partial: bool = False) -> Detection:
    """Look for Rust in the image's data regions and in ``raw`` (the whole file, for non-loaded sections).

    ``max_evidence`` caps each kind of evidence on its own.  ``raw_static`` says whether evidence found only in
    ``raw`` is a static fact (see :func:`detect_more`).  ``input_partial`` says part of the image could not be
    read or was cut (no single version or commit is then chosen).
    """
    if not isinstance(image, Image):
        raise ParseError("detect needs an Image")
    _check_cap(max_evidence)
    collector = _Collector((), max_evidence)
    for region in image.regions:
        start = region.start
        _scan_blob(memoryview(region.data), lambda off, s=start: f"{s + off:#x}", collector, cancelled,
                   region.kind in STATIC_KINDS)
    truncated = False
    if raw is not None:
        _scan_raw(raw, collector, cancelled, raw_static)
        truncated = len(raw) > MAX_RAW_BYTES
    return summarize(collector.found, collector.capped_kinds(), truncated, bool(input_partial))


@checked
def detect_more(previous: Detection, raw: bytes, *, max_evidence: int = 256,
                cancelled: CancelCheck = None, static: bool = True, input_partial: bool = False) -> Detection:
    """``previous`` (from :func:`detect` over the image) extended by the evidence in ``raw``.

    Only ``raw`` is scanned, so the data regions are not read a second time.  ``static`` must be False when
    part of the image could not be read or was cut: evidence found only in the file may then come from
    writable data that was left out of the image, so it is not a static fact (it is rendered uncertain).
    A text ``previous`` found in writable data stays uncertain whatever ``static`` says: the file also holds
    the initial bytes of those writable sections, so its copy proves nothing (see :class:`_Collector`).
    ``input_partial`` says the file could not be read whole or was cut; it adds to ``previous.input_partial``.
    """
    if not isinstance(previous, Detection):
        raise ParseError("detect_more needs a Detection")
    _check_cap(max_evidence)
    collector = _Collector(previous.evidence, max_evidence, previous.capped_kinds)
    _scan_raw(raw, collector, cancelled, static)
    return summarize(collector.found, collector.capped_kinds(),
                     previous.raw_truncated or len(raw) > MAX_RAW_BYTES, previous.input_partial or bool(input_partial))


def _scan_raw(raw: bytes, collector: _Collector, cancelled: CancelCheck, static: bool) -> None:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ParseError("raw file data must be bytes")
    blob = memoryview(raw)[:MAX_RAW_BYTES]
    # the file holds the initial bytes of the writable sections too: its copies never upgrade image evidence
    _scan_blob(blob, lambda off: f"file+{off:#x}", collector, cancelled, bool(static), upgrade=False)


@checked
def summarize(found: Sequence[Evidence], capped=False, raw_truncated: bool = False,
              input_partial: bool = False) -> Detection:
    """The detection the evidence supports; candidates that disagree are kept apart, never one picked.

    ``capped`` names the kinds whose list was cut (a bool True means every kind: nothing is then rendered as
    the one version or commit).  With ``raw_truncated`` or ``input_partial`` (cut input) no single version
    or commit is chosen either.
    """
    if isinstance(capped, bool):
        kinds: Tuple[str, ...] = KINDS if capped else ()
    else:
        kinds = tuple(kind for kind in KINDS if kind in set(capped))
    parsed = []
    statics = {}
    for item in found:
        if item.kind == "version":
            match = VERSION_RE.search(item.text.encode("ascii", "replace"))
            if match is not None:
                triple = tuple(match.group(i).decode("ascii") for i in (1, 2, 3))
                if triple not in statics:
                    parsed.append(triple)
                statics[triple] = statics.get(triple, False) or bool(item.static)
    versions = tuple(f"{v} ({short} {date})" for v, short, date in parsed)
    version = short = date = None
    # with no single version chosen: whether every candidate was read from static bytes
    version_static = all(statics.values())
    if len(parsed) == 1 and KIND_VERSION not in kinds and not raw_truncated and not input_partial:
        version, short, date = parsed[0]
        version_static = statics[parsed[0]]
    commits = tuple(sorted({item.text for item in found if item.kind == "commit"}))
    markers = tuple(sorted({item.text for item in found if item.kind == "marker"}))
    if parsed or commits:
        confidence = CONFIDENCE_HIGH
    elif len(markers) >= 2:
        confidence = CONFIDENCE_MEDIUM
    elif markers:
        confidence = CONFIDENCE_LOW
    else:
        confidence = CONFIDENCE_NONE
    return Detection(confidence, version, short, date, commits, markers, tuple(found), bool(kinds),
                     bool(raw_truncated), versions, version_static, kinds, bool(input_partial))
