"""Assign an origin (std, a registry or git crate, first-party) to functions from the source paths they refer to.

Evidence of a function is the source path of every panic location (and
``.rs`` path string) its code refers to.  Code of a lower layer is inlined into
a higher one (standard library helpers into crates, crates into the program),
never the other way round, so the highest layer present wins: first-party,
then git and registry crates, then the standard library.  Within a layer the
label with the most evidence wins.  On an exact tie (another label of the same layer with as much evidence)
the alphabetically first is kept so the result is deterministic, but it is not a fact: the other labels are
kept in ``FunctionOrigin.ambiguous_with`` and the tag carries an ``(ambiguous: ...)`` note that names them
(:func:`.provenance.qualify`); a vote over such callers inherits the note.  A crate
label whose every path lies under ``/cargo/registry/`` (the cargo home of the
Rust project's own release builds, with or without ``src/``) is marked as a
toolchain build: such a
crate is usually a dependency of the standard library (``hashbrown`` inlined
into ``std``), and its tag says so.

The bounded vote then labels functions without evidence whose callers all
carry the same label, round by round (labels of one round are only used in
the next, so the result does not depend on iteration order and cycles end).

Provenance: evidence read from a panic location or ``&str`` pair in data writable at run time is an
initial value only.  A function whose label would not win on its static evidence alone (no static
evidence, or writable evidence that outweighs or outranks it; for a vote, callers that include such a
function) is ``uncertain`` and its tag says so (:func:`.provenance.qualify`).  A label that ties with others
on its static evidence alone, a tie that writable evidence breaks, keeps those others in
``FunctionOrigin.static_tied_with`` and its tag carries a ``(static tie: ...)`` note that names them (a vote
over such callers inherits it).  So a label is rendered without a note only when it wins the static evidence
alone without a tie.  Each file of a function that only
writable evidence names is listed in ``FunctionOrigin.writable_files`` and rendered marked
(:meth:`FunctionOrigin.rendered_files`).

Evidence read from a ``&str`` pair kept only by a tie rule (``RustStr.ambiguous``; the evidence is then
``(path, static, True)``) is not a fact either.  A label that would not win on the certain evidence alone
(static and not ambiguous, :func:`.provenance.certain`) as its sole winner (another label wins it, or ties with it
there and only the alphabetical tie-break of :func:`winner` picks it) while such evidence was used sets
``FunctionOrigin.ambiguous_evidence``, and its tag carries an ``(ambiguous: ...)`` note that says so (a vote over
such callers inherits it).  Each file named only by such evidence is listed in ``FunctionOrigin.ambiguous_files``
and rendered with the note.  So a tag rendered without a note always wins the certain evidence alone, and
without a tie: identical evidence never gets a note or not depending on crate names.

Evidence cut by a cap is no fact either.  When the code references of a panic location or path string were cut at
their cap, which functions got that location as evidence, and how often, depends on the order in which Binary
Ninja listed the references: a function that refers to such a target may have lost some of its references to it,
so its winner could lose a tie or flip.  :func:`assign` marks every function in ``refs_cut`` (the functions that
refer to a target whose references were cut) with ``FunctionOrigin.refs_cut``, and its tag carries a
``(cut evidence: ...)`` note (:data:`REFS_CUT_NOTE`, through :func:`.provenance.qualify`); a vote over such callers
inherits it.

Work is linear: every distinct path is classified once (:meth:`.paths.SourcePathMemo.classify`, shared with the
crate inventory when the caller passes the scan's memo), the toolchain
check is a prefix test, and every loop polls cancellation through :class:`~.errors.Poller`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Collection, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .errors import ParseError, Poller, checked, sorted_polled
from .paths import KIND_FIRST_PARTY, KIND_STD, SourcePathMemo, classify, is_toolchain_build_path
from .provenance import AMBIGUOUS_PAIR_NOTE, certain, merged_ambiguous, pair_ambiguity, qualify

#: Suffix of the tag of a function whose crate comes from the Rust project's own release builds.
TOOLCHAIN_NOTE = " (Rust toolchain build)"

SOURCE_EVIDENCE = "evidence"
SOURCE_VOTE = "vote"
#: Most files kept per function origin.
MAX_FILES = 16
#: Largest vote depth accepted.
MAX_DEPTH = 64
#: Competing labels named in the ambiguity note of one tag at most (the rest is counted; the export lists all).
MAX_AMBIGUOUS_NAMES = 4
#: Part of the ambiguity note of a label that rests on a ``&str`` pair kept only by a tie rule.
PAIR_EVIDENCE_NOTE = "its evidence rests on a string pair for which " + AMBIGUOUS_PAIR_NOTE
#: The cut-evidence note of a function that refers to a target whose code references were cut at their cap.
REFS_CUT_NOTE = ("it refers to a panic location or path string whose code references a cap stopped (at least one "
                 "more exists), so some of its evidence may be missing")
#: Competing labels a voted function inherits from its callers at most (each caller keeps all of its own).
MAX_VOTE_AMBIGUOUS = 64


def rank(label: str) -> int:
    if label == KIND_FIRST_PARTY:
        return 3
    if label.startswith(("registry:", "git:")):
        return 2
    if label == KIND_STD:
        return 1
    return 0


def display(label: str) -> str:
    """``registry:serde@1.0.188`` -> ``serde@1.0.188``; ``std`` and ``first-party`` stay."""
    kind, _, rest = label.partition(":")
    return rest if kind in ("registry", "git") and rest else label


@dataclass(frozen=True, slots=True)
class FunctionOrigin:
    function: int
    label: str
    source: str = SOURCE_EVIDENCE
    evidence: int = 0
    files: Tuple[str, ...] = ()
    files_capped: bool = False
    depth: int = 0
    #: Every path of the label is under ``/cargo/registry/``: likely a standard library dependency.
    toolchain_build: bool = False
    #: The label rests only on initial values in writable data (see the module notes).
    uncertain: bool = False
    #: The paths of ``files`` known only from initial values in writable data (no static evidence names them).
    writable_files: Tuple[str, ...] = ()
    #: Other labels of the same layer with exactly as much evidence as ``label`` (sorted): the pick among them
    #: is arbitrary, so it is rendered with an ambiguity note (see the module notes).
    ambiguous_with: Tuple[str, ...] = ()
    #: Labels not in ``ambiguous_with`` with exactly as much STATIC evidence as ``label`` (sorted): writable
    #: evidence or the alphabetical order broke that tie, so the label is rendered with a static-tie note.
    static_tied_with: Tuple[str, ...] = ()
    #: The label would not win on the certain evidence alone (static and unambiguous) without a tie, and evidence
    #: from a ``&str`` pair kept only by a tie rule was used (see the module notes); a vote inherits it.
    ambiguous_evidence: bool = False
    #: The paths of ``files`` that no certain evidence names and that carry the ambiguity note (see the module
    #: notes and :func:`.provenance.merged_ambiguous`).
    ambiguous_files: Tuple[str, ...] = ()
    #: The function refers to a panic location or path string whose code references were cut at their cap, so
    #: its evidence may be incomplete (see the module notes); a vote inherits it.
    refs_cut: bool = False

    @property
    def ambiguous(self) -> bool:
        return bool(self.ambiguous_with)

    def ambiguity(self) -> str:
        """The text of the ambiguity note (empty when the label is neither tied nor resting on an ambiguous pair)."""
        parts = []
        if self.ambiguous_with:
            names = [display(label) for label in self.ambiguous_with[:MAX_AMBIGUOUS_NAMES]]
            more = len(self.ambiguous_with) - len(names)
            if more:
                # a vote keeps at most MAX_VOTE_AMBIGUOUS inherited labels, so a full list may hide more
                cut = self.source == SOURCE_VOTE and len(self.ambiguous_with) >= MAX_VOTE_AMBIGUOUS
                names.append(f"{'at least ' if cut else ''}{more} more")
            parts.append("as much evidence for " + ", ".join(names))
        if self.ambiguous_evidence:
            parts.append(PAIR_EVIDENCE_NOTE)
        return "; ".join(parts)

    def static_tie(self) -> str:
        """The text of the static-tie note (empty when the static evidence alone decides the label)."""
        if not self.static_tied_with:
            return ""
        names = [display(label) for label in self.static_tied_with[:MAX_AMBIGUOUS_NAMES]]
        more = len(self.static_tied_with) - len(names)
        if more:
            cut = self.source == SOURCE_VOTE and len(self.static_tied_with) >= MAX_VOTE_AMBIGUOUS
            names.append(f"{'at least ' if cut else ''}{more} more")
        return "as much static evidence for " + ", ".join(names) + "; writable data or the name order decides"

    def rendered_files(self) -> Tuple[str, ...]:
        """``files`` as they are shown: a path known only from writable data is marked through
        :func:`.provenance.qualify` (the one place a function's files are rendered)."""
        writable = set(self.writable_files)
        ambiguous = set(self.ambiguous_files)
        return tuple(qualify(path, path not in writable, pair_ambiguity(path in ambiguous)) for path in self.files)

    def qualified(self, text: str) -> str:
        """``text`` (the label, or a function's name in a list of this origin's functions) with every provenance
        note of this origin, through :func:`.provenance.qualify`: the one place an origin's notes are rendered, so
        the tag, the reports and the export never disagree about them."""
        return qualify(text, not self.uncertain, self.ambiguity(), self.static_tie(),
                       cut=REFS_CUT_NOTE if self.refs_cut else "")

    @property
    def tag_text(self) -> str:
        text = display(self.label)
        if self.toolchain_build:
            text += TOOLCHAIN_NOTE
        if self.source == SOURCE_VOTE:
            text += " (caller vote)"
        return self.qualified(text)


@dataclass(frozen=True)
class VoteResult:
    origins: Dict[int, FunctionOrigin]
    voted: int = 0
    #: ``max_count`` stopped the vote (more functions might have been labelled).
    capped: bool = False
    #: Candidates skipped because they have more callers than the caller cap.
    too_many_callers: int = 0


#: One piece of evidence: a path, or ``(path, static[, ambiguous])`` where ``static`` is False for an initial
#: value in writable data and ``ambiguous`` is True for a ``&str`` pair kept only by a tie rule.
PathRef = Union[str, Tuple[str, bool], Tuple[str, bool, bool]]


def _path_ref(ref) -> Tuple[str, bool, bool]:
    """``(path, static, ambiguous)`` of one piece of evidence (a path, or ``(path, static[, ambiguous])``)."""
    if isinstance(ref, str):
        return ref, True, False
    if isinstance(ref, tuple) and len(ref) in (2, 3) and isinstance(ref[0], str):
        return ref[0], bool(ref[1]), bool(ref[2]) if len(ref) > 2 else False
    raise ParseError(f"evidence must be a path or a (path, static[, ambiguous]) tuple, not {type(ref).__name__}")


def _items(items) -> list:
    """``(label, path, static, ambiguous)`` of every well-formed evidence item (``(label, path[, static[,
    ambiguous]])``)."""
    usable = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) not in (2, 3, 4) or not isinstance(item[0], str):
            raise ParseError("evidence items are (label, path[, static[, ambiguous]]) tuples")
        usable.append((item[0], item[1], bool(item[2]) if len(item) > 2 else True,
                       bool(item[3]) if len(item) > 3 else False))
    return usable


@checked
def evidence_from_paths(refs: Mapping[int, Iterable[PathRef]], *, memo: Optional[SourcePathMemo] = None,
                        cancelled=None) -> Dict[int, Tuple[Tuple, ...]]:
    """``function -> ((label, path, static[, ambiguous]), ...)`` for every classifiable path a function refers to.

    A plain path string is static, unambiguous evidence; ``(path, static[, ambiguous])`` carries its provenance
    (an item gets the fourth field only when it is ambiguous).  ``memo`` is the
    :class:`~.paths.SourcePathMemo` of the scan the paths come from (``ScanResult.source_paths``), shared with
    the crate inventory so each distinct path is classified once per analysis; a fresh one when not given.
    """
    if memo is not None and not isinstance(memo, SourcePathMemo):
        raise ParseError("memo must be a SourcePathMemo")
    poll = Poller(cancelled, message="cancelled while collecting origin evidence")
    memo = memo if memo is not None else SourcePathMemo()

    def classify_once(path: str):
        return memo.classify(path, classify)
    result: Dict[int, Tuple[Tuple, ...]] = {}
    for function, paths in poll.each(refs.items()):
        items = []
        for ref in paths:
            poll()
            path, static, ambiguous = _path_ref(ref)
            label = classify_once(path).label
            if label is not None:
                items.append((label, path, static, True) if ambiguous else (label, path, static))
        if items:
            result[function] = tuple(items)
    return result


@checked
def winner(labels: Iterable[str]) -> Optional[str]:
    """The one decision of which label wins: the highest :func:`rank`, then the most evidence, then the
    alphabetically first; ``None`` when there is no label.

    :func:`assign` runs it twice, over all evidence and over the static evidence alone, and a label is a fact
    only when both agree.
    """
    counts = Counter(labels)
    if not counts:
        return None
    return min(counts.items(), key=lambda kv: (-rank(kv[0]), -kv[1], kv[0]))[0]


@checked
def _tied_with(labels: Iterable[str], *, poll: Optional[Poller] = None) -> Tuple[str, ...]:
    """The labels other than :func:`winner` with the same :func:`rank` and exactly as much evidence (sorted):
    the winner was picked among them only by the alphabetical tie-break, so it is ambiguous."""
    counts = Counter(labels)
    best = winner(counts.elements())
    if best is None:
        return ()
    return tuple(sorted_polled([label for label, count in counts.items()
                                if label != best and rank(label) == rank(best) and count == counts[best]], poll=poll))


def _sole_winner(labels: Sequence[str], label: str, poll: Optional[Poller] = None) -> bool:
    """``label`` wins ``labels`` without a tie: :func:`winner` picks it and :func:`_tied_with` is empty, so the
    alphabetical tie-break was not what decided it (the one test of a certain-evidence win)."""
    return winner(labels) == label and not _tied_with(labels, poll=poll)


@checked
def assign(evidence: Mapping[int, Sequence[Tuple]], *, refs_cut: Collection[int] = (),
           cancelled=None) -> Dict[int, FunctionOrigin]:
    """The origin of every function with evidence (``function -> ((label, path[, static[, ambiguous]]), ...)``).

    ``refs_cut``: functions that refer to a target whose code references were cut at their cap; their origins
    are marked ``refs_cut`` (see the module notes).
    """
    poll = Poller(cancelled, message="cancelled while assigning origins")
    if not isinstance(refs_cut, (set, frozenset)):
        refs_cut = frozenset(poll.each(refs_cut))
    origins: Dict[int, FunctionOrigin] = {}
    for function, items in poll.each(evidence.items()):
        if not isinstance(function, int):
            raise ParseError("function addresses are integers")
        usable = [item for item in _items(items) if rank(item[0]) > 0]
        if not usable:
            continue
        label = winner(item[0] for item in usable)
        # an exact tie is resolved alphabetically only to stay deterministic; it is never rendered as a fact
        ambiguous_with = _tied_with((item[0] for item in usable), poll=poll)
        files = sorted_polled(list({item[1] for item in usable if item[0] == label}), poll=poll)
        own = [item for item in usable if item[0] == label]
        static_paths = {path for _, path, static, _ in own if static}
        certain_paths = {path for _, path, static, ambiguous in own if certain(static, ambiguous)}
        unambiguous_paths = {path for _, path, _, ambiguous in own if not ambiguous}
        kept = tuple(files[:MAX_FILES])
        toolchain = rank(label) == 2 and all(is_toolchain_build_path(path) for path in files)
        # A fact only when the static evidence alone decides the same label: writable (run-time settable)
        # evidence may add weight, but it must never be what makes a label win (see :func:`winner`).
        static_labels = [item[0] for item in usable if item[2]]
        uncertain = winner(static_labels) != label
        # A pair kept only by a tie rule is no fact either: when the certain evidence alone (static and
        # unambiguous) would not pick this label as its UNIQUE winner (another label wins it, or ties with it and
        # only the alphabetical order of winner() decides), the tag says that it rests on such a pair.
        ambiguous_evidence = any(item[3] for item in usable) and \
            not _sole_winner([item[0] for item in usable if certain(item[2], item[3])], label, poll)
        # An exact tie in the static evidence that writable evidence (or the alphabetical order) broke is still a
        # tie: the competing labels the ambiguity note does not name are kept and named in a note of their own.
        static_tie = _tied_with(static_labels, poll=poll) if not uncertain else ()
        unnamed = set(static_tie) - set(ambiguous_with)
        origins[function] = FunctionOrigin(function, label, SOURCE_EVIDENCE, len(usable), kept,
                                           len(files) > MAX_FILES, 0, toolchain, uncertain,
                                           tuple(path for path in kept if path not in static_paths),
                                           ambiguous_with, tuple(sorted_polled(list(unnamed), poll=poll)),
                                           ambiguous_evidence,
                                           tuple(path for path in kept
                                                 if merged_ambiguous(path in static_paths, path in certain_paths,
                                                                     path in unambiguous_paths)),
                                           function in refs_cut)
    return origins


def _inherited_ambiguity(callers: Iterable[FunctionOrigin], poll: Poller,
                         field: str = "ambiguous_with") -> Tuple[str, ...]:
    """The competing labels a voted function inherits from its callers (sorted), at most
    :data:`MAX_VOTE_AMBIGUOUS` of them: the work per vote stays bounded by the caller cap plus that cap, and
    every caller listed in the export names all of its own.  ``field`` is ``ambiguous_with`` or
    ``static_tied_with``."""
    found: set = set()
    for caller in callers:
        for other in getattr(caller, field):
            if len(found) >= MAX_VOTE_AMBIGUOUS:
                return tuple(sorted_polled(list(found), poll=poll))
            found.add(other)
    return tuple(sorted_polled(list(found), poll=poll))


@checked
def vote(origins: Mapping[int, FunctionOrigin], callers: Mapping[int, Optional[Sequence[int]]], *,
         max_depth: int = 2, max_count: int = 10_000, cancelled=None) -> VoteResult:
    """Label unlabelled functions in ``callers`` (``None``: more callers than the cap) whose callers all agree.

    ``cancelled`` is polled every :data:`~.errors.POLL_EVERY` candidates of every round.
    """
    if not isinstance(max_depth, int) or not 0 <= max_depth <= MAX_DEPTH:
        raise ParseError(f"max_depth must be between 0 and {MAX_DEPTH}")
    if not isinstance(max_count, int) or max_count < 0:
        raise ParseError("max_count must be a non-negative integer")
    poll = Poller(cancelled, message="cancelled while voting over callers")
    if any(not isinstance(f, int) for f in callers) or any(not isinstance(f, int) for f in origins):
        raise ParseError("function addresses are integers")
    labelled: Dict[int, FunctionOrigin] = dict(origins)
    voted = 0
    capped = False
    too_many = {f for f, c in callers.items() if c is None and f not in labelled}
    for depth in range(1, max_depth + 1):
        if capped:
            break
        snapshot = dict(labelled)
        added = 0
        for function in poll.each(sorted_polled(list(callers), poll=poll)):
            if function in snapshot:
                continue
            calls = callers[function]
            if calls is None:
                continue
            if not isinstance(calls, (list, tuple, set, frozenset)):
                raise ParseError("callers are lists of function addresses (or None)")
            others = [c for c in calls if c != function]
            if not others or any(c not in snapshot for c in others):
                continue
            labels = {snapshot[c].label for c in others}
            if len(labels) != 1:
                continue
            if voted >= max_count:
                capped = True
                break
            toolchain = all(snapshot[c].toolchain_build for c in others)
            uncertain = any(snapshot[c].uncertain for c in others)
            # a caller whose label was an exact tie passes the ambiguity on (the vote can be no surer than it)
            ambiguous_with = _inherited_ambiguity((snapshot[c] for c in others), poll)
            static_tied = tuple(label for label in _inherited_ambiguity((snapshot[c] for c in others), poll,
                                                                        "static_tied_with")
                                if label not in ambiguous_with)
            ambiguous_evidence = any(snapshot[c].ambiguous_evidence for c in others)
            refs_cut = any(snapshot[c].refs_cut for c in others)  # the vote can be no surer than its callers
            labelled[function] = FunctionOrigin(function, labels.pop(), SOURCE_VOTE, 0, (), False, depth, toolchain,
                                                uncertain, (), ambiguous_with, static_tied, ambiguous_evidence,
                                                refs_cut=refs_cut)
            voted += 1
            added += 1
        if not added:
            break
    return VoteResult(labelled, voted, capped, len(too_many))
