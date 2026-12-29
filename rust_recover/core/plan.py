"""Turn an analysis into a list of changes: data variables, comments and function tags.

The plan is pure data; the adapter applies it in one undo step and leaves
what the user defined alone.  Every comment that states a recovered value renders it through
:func:`.provenance.qualify`, so an initial value in writable data is marked uncertain and a value resting on a
``&str`` pair kept only by a tie rule is marked ambiguous.  A data variable is applied as certain only when
:func:`.provenance.certain` holds (``DataVarOp.static``; for ``char[len]`` bytes also only when no other kept slice
claims overlapping bytes); otherwise it never replaces an existing type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .errors import Poller, checked, sorted_polled
from .location import LocationResult
from .origin import FunctionOrigin
from .provenance import qualify
from .strslice import ScanResult

#: Every comment line this plugin writes starts with this marker (Remove Annotations deletes exactly those).
PREFIX = "[rust-recover] "
VAR_BYTES = "bytes"
VAR_STR = "str"
VAR_LOCATION = "location"
#: Panic locations listed in one comment at most (the rest is counted).
MAX_PANICS_PER_COMMENT = 8
#: Characters of string text quoted in a string comment.
PREVIEW = 60


@dataclass(frozen=True)
class PlanOptions:
    define_strings: bool = True
    define_locations: bool = True
    comment_panics: bool = True
    comment_strings: bool = False
    tag_functions: bool = True


@dataclass(frozen=True, slots=True)
class DataVarOp:
    address: int
    kind: str
    length: int = 0
    #: True only when the variable rests on a certain inference (:func:`.provenance.certain`: static and not
    #: ambiguous).  False for an initial value in writable data (a ``&str`` pair or a panic location record there,
    #: and the bytes such a pair points to) and for a pair kept only by a tie rule (and the location record and
    #: bytes built on it), and for the ``char[len]`` bytes of a slice whose bytes overlap another kept slice's
    #: (``RustStr.bytes_certain``): the adapter then never retypes or undefines an existing variable.
    static: bool = True


@dataclass(frozen=True, slots=True)
class CommentOp:
    address: int
    text: str
    #: The function whose comment this is (code sites), or ``None`` for a data comment.
    function: Optional[int] = None


@dataclass(frozen=True, slots=True)
class TagOp:
    function: int
    text: str


@dataclass(frozen=True)
class Plan:
    data_vars: Tuple[DataVarOp, ...] = ()
    comments: Tuple[CommentOp, ...] = ()
    tags: Tuple[TagOp, ...] = ()
    #: The analysis behind the plan was cut by a cap or a failed read (see :func:`.report.is_partial`): the
    #: plan may lack results an earlier run found, so applying it is additive only (nothing an earlier run
    #: wrote is removed or replaced).
    partial: bool = False

    def counts(self) -> Dict[str, int]:
        kinds = {VAR_BYTES: 0, VAR_STR: 0, VAR_LOCATION: 0}
        for op in self.data_vars:
            kinds[op.kind] += 1
        return {"string_bytes": kinds[VAR_BYTES], "string_slices": kinds[VAR_STR],
                "panic_locations": kinds[VAR_LOCATION], "comments": len(self.comments), "tags": len(self.tags)}


def preview(text: str, limit: int = PREVIEW) -> str:
    """``text`` quoted on one line, escaped, shortened to ``limit`` characters with ``...``."""
    escaped = text.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "\\r") \
        .replace("\t", "\\t")
    return f"\"{escaped[:limit]}...\"" if len(escaped) > limit else f"\"{escaped}\""


def panic_comment(texts: Sequence[str]) -> str:
    unique = sorted(set(texts))
    shown = unique[:MAX_PANICS_PER_COMMENT]
    text = "panic at " + "; ".join(shown)
    if len(unique) > len(shown):
        text += f" (and {len(unique) - len(shown)} more)"
    return text


@checked
def build_plan(strings: ScanResult, locations: LocationResult, origins: Mapping[int, FunctionOrigin],
               location_refs: Mapping[int, Sequence[Tuple[Optional[int], int]]],
               options: PlanOptions = PlanOptions(), *, cancelled=None, partial: bool = False) -> Plan:
    """The changes for ``options``; ``location_refs`` maps a location to its ``(function, code address)`` refs.

    ``cancelled`` is polled every :data:`~.errors.POLL_EVERY` items of every pass, the sorts included
    (:func:`~.errors.sorted_polled`).  ``partial`` says the
    analysis was cut (see :attr:`Plan.partial`).
    """
    poll = Poller(cancelled, message="cancelled while planning the changes")
    data_vars: List[DataVarOp] = []
    comments: List[CommentOp] = []
    if options.define_locations:
        data_vars.extend(DataVarOp(loc.address, VAR_LOCATION, 0, loc.certain) for loc in poll.each(locations.locations))
    if options.define_strings:
        for item in poll.each(strings.strings):
            if not (options.define_locations and locations.at(item.address) is not None):
                data_vars.append(DataVarOp(item.address, VAR_STR, 0, item.certain))
            if item.define_bytes:
                # the bytes are a fact only when no other kept slice claims overlapping bytes (bytes_certain)
                data_vars.append(DataVarOp(item.target, VAR_BYTES, item.length, item.bytes_certain))
    if options.comment_strings:
        for item in poll.each(strings.strings):
            if locations.at(item.address) is None:
                comments.append(CommentOp(item.address, qualify(f"&str {item.length} bytes: {preview(item.text)}",
                                                                item.static, item.ambiguity(),
                                                                doubt=item.bytes_doubt())))
    if options.comment_panics:
        sites: Dict[Tuple[Optional[int], int], List[str]] = {}
        for loc in poll.each(locations.locations):
            for function, address in location_refs.get(loc.address, ()):
                sites.setdefault((function, address), []).append(loc.rendered())
        # every sort of the plan goes through sorted_polled: one C-level sort of millions of items never polls
        for function, address in poll.each(sorted_polled(list(sites), _site_order, poll=poll)):
            comments.append(CommentOp(address, panic_comment(sites[(function, address)]), function))
    tags: List[TagOp] = []
    if options.tag_functions:
        tags = [TagOp(f, origins[f].tag_text) for f in poll.each(sorted_polled(list(origins), poll=poll))]
    data_vars = sorted_polled(data_vars, _var_order, poll=poll)
    return Plan(tuple(data_vars), tuple(comments), tuple(tags), bool(partial))


def _site_order(site: Tuple[Optional[int], int]) -> Tuple[int, int]:
    return site[1], site[0] or 0


def _var_order(op: DataVarOp) -> Tuple[int, str]:
    return op.address, op.kind


def _user_lines(comment: str) -> List[str]:
    """The lines of ``comment`` that this plugin did not write, exactly as they are (blank lines included)."""
    return [line for line in comment.split("\n") if not line.startswith(PREFIX)]


def strip_own_lines(comment: str) -> Optional[str]:
    """``comment`` without this plugin's lines; ``None`` when nothing changes.

    The user's lines are kept byte for byte, leading and trailing blank lines included, so removing
    after :func:`merge_comment` gives back the comment as the user wrote it.
    """
    if not comment or PREFIX not in comment:
        return None
    result = "\n".join(_user_lines(comment))
    return result if result != comment else None


def merge_comment(existing: str, text: str) -> Optional[str]:
    """``existing`` with the line ``PREFIX + text`` (replacing this plugin's old lines); ``None``: unchanged.

    The user's lines are never changed (not even blank lines at the start or end), so a second run
    with the same text reports the comment unchanged.
    """
    line = PREFIX + text
    base = existing or ""
    kept = _user_lines(base) if base else []
    merged = "\n".join(kept + [line])
    return None if merged == base else merged
