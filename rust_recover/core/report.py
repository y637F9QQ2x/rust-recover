"""The analysis record, the crate inventory and the Markdown, text and JSON reports."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .detect import KIND_COMMIT, KIND_VERSION, Detection
from .errors import ParseError, Poller, at_least, cap_text, checked, sorted_polled
from .location import LocationResult
from .origin import MAX_FILES, SOURCE_VOTE, FunctionOrigin, VoteResult, display
from .paths import KIND_FIRST_PARTY, KIND_GIT, KIND_REGISTRY, KIND_STD, SourcePathMemo, classify
from .provenance import UNCERTAIN_NOTE, certain, label as provenance_label, merged_ambiguous, pair_ambiguity, qualify
from .strslice import ScanResult

FORMAT = "rust-recover"
FORMAT_VERSION = 1
#: Rows of one table in the Markdown report at most (the export has everything).
MAX_ROWS = 500
#: Shown for a labelled function whose name could not be read: a made-up ``sub_<addr>`` could hide a name the
#: user or a PDB gave it, so the name is marked unresolved instead.
NAME_NOT_READ = "(name not read)"
#: String text exported at most, in characters; strings past it are counted, not listed.
MAX_EXPORT_TEXT = 64 * 1024 * 1024
#: Largest JSON document produced.
MAX_OUTPUT = 256 * 1024 * 1024
#: Characters of :data:`MAX_OUTPUT` kept for what :func:`to_json` adds after it has measured the document
#: without its item lists (the export's own warnings and omitted counts); the item lists share the rest.
EXPORT_RESERVE = 64 * 1024
#: Characters an item may need in the indented export beyond its compact JSON, per entry (indentation and
#: line breaks of an entry nested up to 7 levels deep).
EXPORT_ENTRY_OVERHEAD = 16
#: Distinct source paths classified between two cancellation checks (one path may cost milliseconds).
CLASSIFY_POLL_EVERY = 64
#: JSON chunks written between two cancellation checks of :func:`encode`.
ENCODE_POLL_EVERY = 4096
UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CrateInfo:
    kind: str
    name: str
    version: Optional[str] = None
    registry: Optional[str] = None
    files: int = 0
    locations: int = 0
    toolchain_build: bool = False
    #: At least one of its source paths was read from bytes that cannot change at run time (a ``&str`` pair or
    #: a panic location in static data); False when every one is an initial value in writable data.
    static: bool = True
    #: Every distinct registry (index) named by the crate's paths, sorted; ``registry`` is set only when all of
    #: the paths name the same one (a path that names none counts as a different value).
    registries: Tuple[str, ...] = ()
    #: The crate's paths disagree about the registry: ``registry`` is ``None`` and ``registries`` lists them.
    registry_ambiguous: bool = False
    #: No source naming the crate is both static and unambiguous where a static one exists, or every source is a
    #: ``&str`` pair kept only by a tie rule (or a panic location built on one): the crate is not a fact
    #: (:func:`.provenance.merged_ambiguous`).
    ambiguous: bool = False

    @property
    def label(self) -> str:
        return f"{self.name}@{self.version}" if self.version else self.name

    def ambiguity(self) -> str:
        """The text of the ambiguity note (empty when a certain source names the crate)."""
        return pair_ambiguity(self.ambiguous)

    def rendered(self) -> str:
        """The crate name as it is shown: marked through :func:`.provenance.qualify` when not static or when
        it rests on ambiguous pairs only."""
        return qualify(self.name, self.static, self.ambiguity())


@dataclass(frozen=True)
class Analysis:
    detection: Detection
    strings: ScanResult
    locations: LocationResult
    votes: VoteResult
    crates: Tuple[CrateInfo, ...] = ()
    #: ``location address -> ((function start or None, code address), ...)``.
    location_refs: Mapping[int, Tuple[Tuple[Optional[int], int], ...]] = field(default_factory=dict)
    #: Locations whose code references were cut at the per-location cap.
    refs_capped: int = 0
    function_names: Mapping[int, str] = field(default_factory=dict)
    #: Functions of the view; ``None`` when the function list could not be read (the total is then unknown,
    #: and no count derived from it is rendered as a number).
    functions_total: Optional[int] = 0
    warnings: Tuple[str, ...] = ()
    #: Part of the data could not be read or was past a cap: every count found in it is a lower bound.
    input_partial: bool = False
    #: A read or cap cut the code references, callees or callers: the function labels are a lower bound.
    functions_partial: bool = False

    @property
    def origins(self) -> Mapping[int, FunctionOrigin]:
        return self.votes.origins


@dataclass(frozen=True)
class LowerBounds:
    """Which counts of an analysis are lower bounds ("at least N") because a cap or a failed read cut them.

    Panic locations, crates and function origins are found only among the string slices that were kept, so
    a cut string scan makes all of them lower bounds; :func:`lower_bounds` is the one place that says so.
    """

    strings: bool = False
    locations: bool = False
    crates: bool = False
    functions: bool = False


def lower_bounds(analysis: Analysis) -> LowerBounds:
    strings = bool(analysis.strings.capped or analysis.input_partial)
    locations = strings or analysis.locations.capped
    functions = locations or analysis.functions_partial or analysis.refs_capped > 0 or analysis.votes.capped
    return LowerBounds(strings, locations, locations, functions)


@checked
def is_partial(analysis: Analysis) -> bool:
    """True when a cap or a failed read cut any result the plan is built from (the one decision of
    :attr:`.plan.Plan.partial`): such a plan may lack what an earlier run found, so it must not take it away."""
    bounds = lower_bounds(analysis)
    return bool(bounds.strings or bounds.locations or bounds.crates or bounds.functions)


def _note_source(entry: List[object], static: bool, ambiguous: bool) -> None:
    """Add one source (slice or location) to ``[count, static, certain, unambiguous]`` (each "any source")."""
    entry[1] = bool(entry[1]) or bool(static)
    entry[2] = bool(entry[2]) or certain(static, ambiguous)
    entry[3] = bool(entry[3]) or not ambiguous


def _source_paths(strings: ScanResult, locations: LocationResult, poll: Poller) -> Dict[str, List[object]]:
    """``path -> [number of panic locations, static, certain, unambiguous]`` for every ``.rs`` path among the
    slices and locations.

    ``static`` is True when at least one slice or location naming the path lies in static data, ``certain`` when
    one is also not ambiguous (:func:`.provenance.certain`), ``unambiguous`` when one is not ambiguous.
    """
    paths: Dict[str, List[object]] = {}
    for item in poll.each(strings.strings):
        if strings.is_source_path(item):
            _note_source(paths.setdefault(item.text, [0, False, False, False]), item.static, item.ambiguous)
    for loc in poll.each(locations.locations):
        entry = paths.setdefault(loc.file, [0, False, False, False])
        entry[0] = int(entry[0]) + 1  # type: ignore[call-overload]
        _note_source(entry, loc.static, loc.ambiguous)
    return paths


def _one_registry(registries) -> Optional[str]:
    """The registry of a crate when all of its paths agree on it; ``None`` when they disagree."""
    return next(iter(registries)) if len(registries) == 1 else None


@checked
def crate_inventory(strings: ScanResult, locations: LocationResult, *, cancelled=None) -> Tuple[CrateInfo, ...]:
    """One entry per (kind, crate, version), sorted by kind then name; first-party code is one entry per crate.

    ``CrateInfo.static`` is False when every slice and location naming the crate's paths is an initial value in
    writable data; ``CrateInfo.ambiguous`` is True when no certain (static, unambiguous) source names it though a
    static one does, or when every source is a ``&str`` pair kept only by a tie rule (or a location built on
    one).  Renderers mark such a crate through :meth:`CrateInfo.rendered`.

    ``CrateInfo.registry`` is one value only when every path of the crate names that registry; when the paths
    disagree (the same crate and version under two registry indexes, or under an index and a layout without
    one) it is ``None``, ``registry_ambiguous`` is True and ``registries`` names every one, never the first
    path's by address order.

    ``cancelled`` is polled every :data:`~.errors.POLL_EVERY` slices and locations, and every
    :data:`CLASSIFY_POLL_EVERY` distinct paths (each is classified once per analysis: the memo of the scan,
    ``ScanResult.source_paths``, is the one :func:`.origin.evidence_from_paths` also uses).
    """
    poll = Poller(cancelled, message="cancelled while listing crates")
    paths = _source_paths(strings, locations, poll)
    groups: Dict[Tuple[str, str, Optional[str]], Dict[str, object]] = {}
    classify_poll = Poller(cancelled, CLASSIFY_POLL_EVERY, "cancelled while listing crates")
    memo = getattr(strings, "source_paths", None)
    memo = memo if isinstance(memo, SourcePathMemo) else SourcePathMemo()
    for path, (count, static, sure, unambiguous) in classify_poll.each(paths.items()):
        source = memo.classify(path, classify)
        if source.kind == KIND_STD:
            name = source.crate or "std"
        elif source.kind in (KIND_REGISTRY, KIND_GIT):
            name = source.crate or UNKNOWN
        elif source.kind == KIND_FIRST_PARTY:
            name = source.crate or "(workspace)"
        else:
            continue  # pragma: no cover - only .rs paths are collected
        key = (source.kind, name, source.version)
        entry = groups.setdefault(key, {"files": set(), "locations": 0, "registries": set(),
                                        "toolchain": source.toolchain_build, "static": False,
                                        "certain": False, "unambiguous": False})
        entry["registries"].add(source.registry)  # type: ignore[union-attr]
        entry["static"] = bool(entry["static"]) or bool(static)
        entry["certain"] = bool(entry["certain"]) or bool(sure)
        entry["unambiguous"] = bool(entry["unambiguous"]) or bool(unambiguous)
        entry["files"].add(path)  # type: ignore[union-attr]
        # a hedge only when every path of the crate says so (as origin.assign decides), never by path order
        entry["toolchain"] = bool(entry["toolchain"]) and bool(source.toolchain_build)
        entry["locations"] = int(entry["locations"]) + count  # type: ignore[call-overload]
    order = {KIND_FIRST_PARTY: 0, KIND_REGISTRY: 1, KIND_GIT: 2, KIND_STD: 3}
    result = [CrateInfo(kind, name, version, _one_registry(entry["registries"]),  # type: ignore[arg-type]
                        len(entry["files"]), int(entry["locations"]),  # type: ignore[arg-type, call-overload]
                        bool(entry["toolchain"]), bool(entry["static"]),
                        tuple(sorted_polled([r for r in entry["registries"] if r is not None],  # type: ignore[union-attr]
                                            poll=poll)),
                        len(entry["registries"]) > 1,  # type: ignore[arg-type]
                        merged_ambiguous(bool(entry["static"]), bool(entry["certain"]), bool(entry["unambiguous"])))
              for (kind, name, version), entry in poll.each(groups.items())]
    return tuple(sorted_polled(result, lambda c: (order.get(c.kind, 9), c.name, c.version or ""), poll=poll))


#: How a count that could not be determined is rendered (a failed read of what it is counted from).
NOT_KNOWN = "not known"


@checked
def origin_counts(analysis: Analysis, *, cancelled=None) -> Dict[str, Optional[int]]:
    """Functions per origin kind; when :func:`lower_bounds` says ``functions``, the labelled kinds are lower
    bounds and ``unknown`` an upper bound (see :func:`origin_count_texts`).  ``unknown`` is ``None`` when the
    total number of functions is not known (the function list could not be read)."""
    poll = Poller(cancelled, message="cancelled while counting origins")
    counts: Counter = Counter()
    for origin in poll.each(analysis.origins.values()):
        kind = origin.label.partition(":")[0]
        counts[kind] += 1
    result: Dict[str, Optional[int]] = {key: counts.get(key, 0)
                                        for key in (KIND_FIRST_PARTY, KIND_REGISTRY, KIND_GIT, KIND_STD)}
    total = analysis.functions_total
    result[UNKNOWN] = None if total is None else max(0, int(total) - len(analysis.origins))
    return result


def origin_count_texts(analysis: Analysis, *, cancelled=None) -> Dict[str, str]:
    """:func:`origin_counts` as report text: "at least N" for labelled kinds, "at most N" for ``unknown`` when cut,
    :data:`NOT_KNOWN` for ``unknown`` when the total is not known."""
    partial = lower_bounds(analysis).functions
    texts = {}
    for kind, count in origin_counts(analysis, cancelled=cancelled).items():
        if count is None:
            texts[kind] = f"{NOT_KNOWN} (the function list could not be read)"
        elif partial and kind == UNKNOWN:
            texts[kind] = f"at most {count}"
        else:
            texts[kind] = _at_least(count, partial)
    return texts


@checked
def files_capped(analysis: Analysis, label: Optional[str] = None, *, cancelled=None) -> int:
    """Functions (of ``label``, or of any label) whose list of source files was cut at ``MAX_FILES``."""
    poll = Poller(cancelled, message="cancelled while counting origins")
    return sum(1 for origin in poll.each(analysis.origins.values())
               if origin.files_capped and (label is None or origin.label == label))


@checked
def writable_counts(analysis: Analysis, *, cancelled=None) -> Dict[str, int]:
    """String slices, panic locations and function origins that rest on initial values in writable data."""
    poll = Poller(cancelled, message="cancelled while counting provenance")
    return {"strings": sum(1 for item in poll.each(analysis.strings.strings) if not item.static),
            "panic_locations": sum(1 for loc in poll.each(analysis.locations.locations) if not loc.static),
            "functions": sum(1 for origin in poll.each(analysis.origins.values()) if origin.uncertain),
            "crates": sum(1 for crate in poll.each(analysis.crates) if not crate.static)}


@checked
def ambiguous_counts(analysis: Analysis, *, cancelled=None) -> Dict[str, int]:
    """Function origins picked among labels with as much evidence (marked ambiguous), crates whose paths
    name more than one registry (exported without one registry), string slices kept only by a tie rule
    among readings of adjacent slots that hold as many pairs (marked ambiguous), the panic locations,
    function origins and crates that rest on such slices (marked ambiguous), function origins whose static
    evidence ties with another label that writable data or the name order broke (``static_ties``, marked with a
    static-tie note) and function origins that refer to a target whose code references were cut at their cap
    (``refs_cut``, marked with a cut-evidence note)."""
    poll = Poller(cancelled, message="cancelled while counting ambiguous values")
    return {"functions": sum(1 for origin in poll.each(analysis.origins.values()) if origin.ambiguous),
            "crate_registries": sum(1 for crate in poll.each(analysis.crates) if crate.registry_ambiguous),
            "strings": sum(1 for item in poll.each(analysis.strings.strings) if item.ambiguous),
            "panic_locations": sum(1 for loc in poll.each(analysis.locations.locations) if loc.ambiguous),
            "function_evidence": sum(1 for origin in poll.each(analysis.origins.values())
                                     if origin.ambiguous_evidence),
            "crates": sum(1 for crate in poll.each(analysis.crates) if crate.ambiguous),
            "static_ties": sum(1 for origin in poll.each(analysis.origins.values()) if origin.static_tied_with),
            "refs_cut": sum(1 for origin in poll.each(analysis.origins.values()) if origin.refs_cut)}


@dataclass(frozen=True, slots=True)
class Count:
    """One count of the findings, with whether a cap or a failed read may have cut it (:func:`finding_counts`).

    ``path`` is where the value sits in the JSON export and ``flag`` where its lower-bound flag goes.  ``warn``
    is set for a count of values that were demoted (marked uncertain, ambiguous, contested or cut, or left out
    because two readings conflict): :func:`demotion_warnings` turns each nonzero one into exactly one counted
    warning, so no demoted class is silent.
    """

    key: str
    label: str
    value: int
    at_least: bool
    path: Tuple[str, ...]
    flag: Tuple[str, ...]
    warn: str = ""

    def text(self) -> str:
        return _at_least(self.value, self.at_least)

    def warning(self) -> str:
        """The counted warning of a demoted class (empty for a count that is no demotion, or zero)."""
        return f"{self.text()} {self.warn}" if self.warn and self.value else ""


#: Keys of :func:`finding_counts` rendered after the function origin rows of the Markdown report.
_AFTER_ORIGINS = ("voted", "too_many_callers", "files_capped")


@checked
def finding_counts(analysis: Analysis, *, cancelled=None) -> Tuple[Count, ...]:
    """Every count of the findings that depends on what was scanned, each with its lower-bound flag.

    The ONE place that decides whether such a count is "at least N": everything counted among the string slices
    that were kept (sharing, overlaps, rejected and alternate candidates, slices in writable data) is a lower bound
    when the scan or the input was cut (:func:`lower_bounds` ``strings``); counts over panic locations when those
    were cut; counts over functions when the function origins were cut.  The Markdown report and the JSON export
    both render every count through this list, so none of them can show a cut count as exact.
    """
    bounds = lower_bounds(analysis)
    strings, locations, votes = analysis.strings, analysis.locations, analysis.votes
    writable = writable_counts(analysis, cancelled=cancelled)
    ambiguous = ambiguous_counts(analysis, cancelled=cancelled)
    # the targets whose references were read are the panic locations and path slices kept, and a failed read of
    # code references (functions_partial) may hide more capped ones
    refs_cut = bounds.locations or analysis.functions_partial
    return (
        Count("strings", "String slices (&str)", len(strings.strings), bounds.strings,
              ("strings", "count"), ("strings", "at_least")),
        Count("shared", "Slices sharing bytes with another slice", strings.shared, bounds.strings,
              ("strings", "shared"), ("strings", "shared_at_least")),
        Count("overlapping", "Slices overlapping another slice", strings.overlapping, bounds.strings,
              ("strings", "overlapping"), ("strings", "overlapping_at_least")),
        Count("bytes_uncertain", "char[len] arrays whose bytes overlap another slice's bytes (typed as uncertain)",
              strings.bytes_uncertain, bounds.strings, ("strings", "bytes_uncertain"),
              ("strings", "bytes_uncertain_at_least"),
              "char[len] arrays of string slices overlap the bytes of another string slice: two readings claim the "
              "same bytes, so these arrays are typed as uncertain (they never replace an existing type) and their "
              "string comments and the JSON export (\"bytes_overlap\") say so"),
        Count("rejected_pair_overlap", "Candidates rejected (their bytes overlap a pair; listed in the export)",
              strings.rejected_pair_overlap, bounds.strings,
              ("strings", "rejected_pair_overlap", "count"), ("strings", "rejected_pair_overlap_at_least")),
        Count("alternate_pairs", "Candidates overlapping an accepted pair (not typed)", strings.alternate_pairs,
              bounds.strings, ("strings", "alternate_pairs"), ("strings", "alternate_pairs_at_least")),
        Count("panic_locations", "Panic locations", len(locations.locations), bounds.locations,
              ("panic_locations", "count"), ("panic_locations", "at_least")),
        Count("refs_capped", "Panic locations and .rs path strings whose code references were capped",
              analysis.refs_capped, refs_cut, ("panic_locations", "refs_capped"),
              ("panic_locations", "refs_capped_at_least")),
        Count("ambiguous", "Path slices followed by a pointer (not taken as panic locations)", locations.ambiguous,
              bounds.locations, ("panic_locations", "ambiguous"), ("panic_locations", "ambiguous_at_least"),
              ".rs path slices are followed by bytes that also read as a pointer into the data (or as a &str pair or "
              "string text that was also found there); they were not taken as panic locations (their line and column "
              "would be guesses)"),
        Count("writable_strings", "String slices in data writable at run time (initial values, marked uncertain)",
              writable["strings"], bounds.strings, ("writable", "strings"), ("writable_at_least", "strings"),
              "string slices lie in data writable at run time: only their initial values were read, so they are "
              "marked uncertain (\"writable-initial-value\" in the export) and never replace an existing type"),
        Count("writable_panic_locations",
              "Panic locations in data writable at run time (initial values, marked uncertain)",
              writable["panic_locations"], bounds.locations, ("writable", "panic_locations"),
              ("writable_at_least", "panic_locations"),
              "panic locations lie in data writable at run time: their file, line and column are initial values "
              "only, so they are marked uncertain and never replace an existing type"),
        Count("writable_functions", "Functions labelled only from writable data (marked uncertain)",
              writable["functions"], bounds.functions, ("writable", "functions"), ("writable_at_least", "functions"),
              "function origins would not win on their static evidence alone (writable data decides them), so "
              "their tags are marked uncertain"),
        Count("writable_crates", "Crates named only from writable data (marked uncertain)", writable["crates"],
              bounds.crates, ("writable", "crates"), ("writable_at_least", "crates"),
              "crates are named only through initial values in writable data, so they are marked uncertain"),
        Count("ambiguous_functions", "Functions whose origin ties with another label (marked ambiguous)",
              ambiguous["functions"], bounds.functions, ("ambiguous", "functions"), ("ambiguous_at_least", "functions"),
              "function origins tie with another label that has as much evidence: the alphabetically first is kept "
              "only to stay deterministic, and their tags carry an (ambiguous: ...) note that names the others"),
        Count("ambiguous_strings", "String slices kept only by a tie rule (marked ambiguous)",
              ambiguous["strings"], bounds.strings, ("ambiguous", "strings"), ("ambiguous_at_least", "strings"),
              "string slices were kept only by a tie rule (another reading of the adjacent slots holds as many "
              "pairs), so they are marked ambiguous and never replace an existing type"),
        Count("ambiguous_panic_locations", "Panic locations whose file is a slice kept only by a tie rule "
              "(marked ambiguous)", ambiguous["panic_locations"], bounds.locations, ("ambiguous", "panic_locations"),
              ("ambiguous_at_least", "panic_locations"),
              "panic locations have a file field that is a string slice kept only by a tie rule, so they are marked "
              "ambiguous and never replace an existing type"),
        Count("ambiguous_function_evidence", "Functions whose origin rests on slices kept only by a tie rule "
              "(marked ambiguous)", ambiguous["function_evidence"], bounds.functions,
              ("ambiguous", "function_evidence"), ("ambiguous_at_least", "function_evidence"),
              "function origins rest on string slices kept only by a tie rule, so their tags carry an "
              "(ambiguous: ...) note"),
        Count("ambiguous_crates", "Crates named only through slices kept only by a tie rule (marked ambiguous)",
              ambiguous["crates"], bounds.crates, ("ambiguous", "crates"), ("ambiguous_at_least", "crates"),
              "crates are named only through string slices kept only by a tie rule, so they are marked ambiguous"),
        Count("ambiguous_static_ties", "Functions whose static evidence ties with another label (marked with a "
              "static-tie note)", ambiguous["static_ties"], bounds.functions, ("ambiguous", "static_ties"),
              ("ambiguous_at_least", "static_ties"),
              "function origins tie with another label on their static evidence alone, a tie that writable data or "
              "the name order broke, so their tags carry a (static tie: ...) note that names the others"),
        Count("ambiguous_refs_cut", "Functions referring to a target whose code references were capped (marked "
              "with a cut-evidence note)", ambiguous["refs_cut"], bounds.functions, ("ambiguous", "refs_cut"),
              ("ambiguous_at_least", "refs_cut"),
              "function origins rest on a panic location or path string whose code references a cap stopped (at "
              "least one more exists): which functions got that evidence depends on the order Binary Ninja lists "
              "references in, so their tags carry a (cut evidence: ...) note"),
        Count("ambiguous_crate_registries", "Crates whose paths name more than one registry",
              ambiguous["crate_registries"], bounds.crates, ("ambiguous", "crate_registries"),
              ("ambiguous_at_least", "crate_registries"),
              "crates have paths that name more than one registry, so no single registry is exported for them"),
        Count("voted", "Functions labelled by caller vote", votes.voted, bounds.functions,
              ("functions", "voted"), ("functions", "voted_at_least")),
        Count("too_many_callers", "Functions not voted (more callers than the cap)", votes.too_many_callers,
              bounds.functions, ("functions", "too_many_callers"), ("functions", "too_many_callers_at_least")),
        Count("files_capped", f"Functions whose source file list was capped at {MAX_FILES}",
              files_capped(analysis, cancelled=cancelled), bounds.functions,
              ("functions", "files_capped"), ("functions", "files_capped_at_least")),
    )


@checked
def demotion_warnings(analysis: Analysis, *, cancelled=None) -> Tuple[str, ...]:
    """Exactly one counted warning per demoted class of values: the ONE place that warns about them.

    Every count of :func:`finding_counts` that carries a ``warn`` text (values marked uncertain, ambiguous,
    contested or cut, or left out because two readings conflict) gives one warning when nonzero, worded with its
    own lower-bound flag ("at least N" when a cap or a failed read may have cut it).  A rustc version or commit
    that is not determined because the candidates disagree (or a cut list or input may hide one that does) gives
    one more each, and the determined toolchain values (version, commit) that are marked uncertain because they
    are no static fact give one more, counted by :func:`writable_toolchain_values`.
    """
    texts = [count.warning() for count in finding_counts(analysis, cancelled=cancelled) if count.warning()]
    det = analysis.detection
    if det.version_ambiguous:
        cut = det.chosen_from_cut(KIND_VERSION)
        texts.append(f"{at_least(len(det.versions), cut)} rustc version strings were found and "
                     + ("the list or the searched input was cut, so another one may disagree" if cut else
                        "they disagree") + ": the rustc version and date are not determined (the report and the "
                     "export list the candidates)")
    if det.rustc_commit is None and det.commits:
        cut = det.chosen_from_cut(KIND_COMMIT)
        texts.append(f"{at_least(len(det.commits), cut)} /rustc/ commits were found and none is the one commit "
                     "(they disagree, none or several match the short commit of the version string, the version is "
                     "ambiguous, or the list or the searched input was cut): the rustc commit is not determined (the "
                     "report and the export list the candidates)")
    writable = writable_toolchain_values(det)
    if writable:
        texts.append(f"{at_least(writable, False)} {TOOLCHAIN_WRITABLE_WARN}")
    return tuple(texts)


#: Text of the one warning about rustc toolchain values demoted because they rest on writable data.
TOOLCHAIN_WRITABLE_WARN = ("rustc toolchain values (the version with its date and short commit, the /rustc/ commit) "
                           "rest only on initial values in writable data (or on bytes of a partial input): they are "
                           "marked uncertain (\"writable-initial-value\" in the export)")


@checked
def writable_toolchain_values(det) -> int:
    """How many determined toolchain values are demoted to uncertain because they are no static fact.

    Counts the one rustc version (its date and short commit render with it) when it was not read from static
    bytes, and the one chosen /rustc/ commit when it is not a static fact (:attr:`Detection.commit_static`).
    An undetermined version or commit is not counted here: :func:`demotion_warnings` warns about it apart.
    """
    version = det.rustc_version is not None and not det.version_ambiguous and not det.version_static
    commit = det.rustc_commit is not None and not det.commit_static
    return int(version) + int(commit)


def files_capped_text(count: int, lower_bound: bool = False) -> str:
    """The warning of the functions whose file list was capped; ``lower_bound`` (``lower_bounds(...).functions``)
    words the count "at least N", as the Findings table does."""
    return (f"{at_least(count, lower_bound)} functions refer to more than {MAX_FILES} source files of their origin; "
            "only the first "
            f"{MAX_FILES} (in sorted order) are kept for each, so the groups by file list them under at least "
            f"{MAX_FILES} files, not all of them")


@checked
def first_party_by_file(analysis: Analysis, *, cancelled=None) -> Dict[str, List[int]]:
    """``source file -> sorted function starts`` of first-party functions (voted ones under ``(caller vote)``)."""
    poll = Poller(cancelled, message="cancelled while grouping first-party functions")
    groups: Dict[str, set] = {}
    for function, origin in poll.each(analysis.origins.items()):
        if origin.label != KIND_FIRST_PARTY:
            continue
        # a path known only from initial values in writable data is grouped under its marked name
        files = ("(caller vote)",) if origin.source == SOURCE_VOTE else (origin.rendered_files() or ("(no file)",))
        for path in files:
            groups.setdefault(path, set()).add(function)
    return {path: sorted_polled(list(groups[path]), poll=poll) for path in sorted_polled(list(groups), poll=poll)}


def _row_cap(warn: Optional[Callable[[str], None]], what: str, count: str, unit: str) -> None:
    """Report that a table of the report stopped at :data:`MAX_ROWS` (worded by :func:`cap_text`, "at least N").

    The caller (the plugin) logs it at warn level; the table itself says how many rows it shows.
    """
    if warn is not None:
        warn(cap_text(what, f"{MAX_ROWS} rows", count, unit, "Export JSON lists all of them"))


def _name(analysis: Analysis, function: int) -> str:
    return analysis.function_names.get(function) or f"sub_{function:x}"


def _md(text: str) -> str:
    """Text safe inside a Markdown table cell or inline code."""
    return text.replace("|", "\\|").replace("`", "'").replace("\n", " ")


_at_least = at_least


@checked
def summary_line(analysis: Analysis) -> str:
    det = analysis.detection
    rustc = det.rustc_label()
    bounds = lower_bounds(analysis)
    return (f"Rust detection {det.confidence} ({rustc}); "
            f"{_at_least(len(analysis.strings.strings), bounds.strings)} string slices, "
            f"{_at_least(len(analysis.locations.locations), bounds.locations)} panic locations, "
            f"{_at_least(len(analysis.crates), bounds.crates)} crates, "
            f"{_at_least(len(analysis.origins), bounds.functions)} functions labelled")


@checked
def markdown(analysis: Analysis, applied: Sequence[Tuple[str, str]] = (), *, cancelled=None,
             warn: Optional[Callable[[str], None]] = None) -> str:
    """The Markdown report; ``cancelled`` is polled by every pass over the findings, ``warn`` gets every row cap."""
    det = analysis.detection
    lines = ["# Rust Metadata Recover", ""]
    if not det.is_rust:
        lines += ["**This binary was not detected as Rust** (confidence: " + det.confidence + ").", ""]
    lines += ["## Toolchain", "", "| Field | Value |", "| --- | --- |",
              f"| Detection confidence | {det.confidence} |",
              f"| rustc version | {_md(det.version_text())} |",
              f"| rustc commit | {_md(det.commit_text())} |",
              f"| rustc date | {_md(det.date_text())} |",
              f"| Markers | {_md(', '.join(det.markers) or 'none')} |", ""]
    if det.evidence_capped:
        lines += [f"The evidence list ({_md(', '.join(det.capped_kinds) or 'evidence')}) was cut at its cap; at least "
                  "the listed evidence was found, and a value chosen from a cut list is not determined.", ""]
    if applied:
        lines += ["## Changes", "", "| Change | Count |", "| --- | --- |"]
        lines += [f"| {_md(label)} | {_md(value)} |" for label, value in applied]
        lines.append("")
    bounds = lower_bounds(analysis)
    counts = finding_counts(analysis, cancelled=cancelled)
    lines += ["## Findings", "", "| Item | Count |", "| --- | --- |"]
    lines += [f"| {_md(count.label)} | {count.text()} |" for count in counts if count.key not in _AFTER_ORIGINS]
    for kind, text in origin_count_texts(analysis, cancelled=cancelled).items():
        lines.append(f"| Functions: {kind} | {text} |")
    lines += [f"| {_md(count.label)} | {count.text()} |" for count in counts if count.key in _AFTER_ORIGINS]
    lines.append("")
    lines += ["## Crates", ""]
    if bounds.crates:
        lines += ["Part of the data was not scanned or a cap cut the results (see the warnings): at least "
                  f"{len(analysis.crates)} crates were found, and their file and panic location counts are lower "
                  "bounds.", ""]
    if analysis.crates:
        lines += ["| Kind | Crate | Version | Source files | Panic locations |", "| --- | --- | --- | --- | --- |"]
        for crate in analysis.crates[:MAX_ROWS]:
            note = " (path of the Rust project's own builds; may be a standard library dependency)" \
                if crate.toolchain_build else ""
            lines.append(f"| {crate.kind} | {_md(crate.rendered())}{note} | {_md(crate.version or '-')} | "
                         f"{_at_least(crate.files, bounds.crates)} | {_at_least(crate.locations, bounds.crates)} |")
        if len(analysis.crates) > MAX_ROWS:
            lines.append(f"\nShowing {MAX_ROWS} of {_at_least(len(analysis.crates), bounds.crates)} crates; "
                         "Export JSON lists all.")
            _row_cap(warn, "the crate table of the report", len(analysis.crates), "crates")
    else:
        lines.append("No crate paths were found.")
    lines.append("")
    if analysis.warnings:
        lines += ["## Warnings", ""] + [f"- {_md(w)}" for w in analysis.warnings] + [""]
    return "\n".join(lines)


@checked
def first_party_markdown(analysis: Analysis, *, cancelled=None, warn: Optional[Callable[[str], None]] = None) -> str:
    """The first-party functions by source file; ``cancelled`` is polled by every pass, ``warn`` gets the row cap."""
    poll = Poller(cancelled, message="cancelled while listing first-party functions")
    groups = first_party_by_file(analysis, cancelled=cancelled)
    total = len({f for funcs in poll.each(groups.values()) for f in poll.each(funcs)})
    lines = ["# First-party functions", "",
             f"{_at_least(total, lower_bounds(analysis).functions)} functions are labelled first-party, grouped by the source file of the panic locations they "
             "refer to (a function can be listed under several files). In the Tags list, filter the "
             "\"Rust Origin\" tags by \"first-party\" to browse them.", ""]
    capped = files_capped(analysis, KIND_FIRST_PARTY, cancelled=cancelled)
    if capped:
        lines += [f"**Note:** {_md(files_capped_text(capped, lower_bounds(analysis).functions))}.", ""]
    rows = 0
    total_rows = sum(len(functions) for functions in poll.each(groups.values()))
    for path, functions in groups.items():
        if rows >= MAX_ROWS:  # never an empty heading before the cut-off note
            break
        lines += [f"## {_md(path)}", ""]
        for function in functions:
            if rows >= MAX_ROWS:
                break
            origin = analysis.origins.get(function)
            name = _name(analysis, function)
            # the origin's own notes (uncertain, ambiguous, static tie, cut evidence), as on its tag
            lines.append(f"- `{function:#x}` {_md(origin.qualified(name) if origin is not None else name)}")
            rows += 1
        lines.append("")
    if rows >= MAX_ROWS and total_rows > rows:
        lines.append(f"Showing {MAX_ROWS} rows of {_at_least(total_rows, lower_bounds(analysis).functions)}; "
                     "Export JSON lists all first-party functions.")
        _row_cap(warn, "the first-party list of the report", total_rows, "rows (functions by source file)")
    return "\n".join(lines)


def _entries(value) -> int:
    """Entries (dictionary keys and list items, at every level) of a JSON value; linear in its size."""
    if isinstance(value, dict):
        return len(value) + sum(_entries(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return len(value) + sum(_entries(v) for v in value)
    return 0


class _ExportBudget:
    """The one place the export decides whether an item is listed, so the export never fails on its size.

    Every item list of the export (string slices, rejected candidates, panic locations, functions, crates, the
    first-party files) is built through :meth:`take`: the lists share ``room`` characters (each item costs
    an upper bound of what it adds to the indented document), and the string
    text shares :data:`MAX_EXPORT_TEXT`.  An item past a cap is counted, not listed; :meth:`warnings` words
    every cut with :func:`~.errors.cap_text` ("at least N"), and the counts of the export stay complete.
    """

    __slots__ = ("left", "text_used", "listed", "omitted", "text_omitted")

    def __init__(self, room: int) -> None:
        self.left = max(0, room)
        self.text_used = 0
        self.listed: Counter = Counter()
        self.omitted: Counter = Counter()
        self.text_omitted = 0

    def take(self, section: str, item, text: int = 0) -> bool:
        """True when ``item`` (of ``section``, holding ``text`` characters of string text) is listed."""
        if text:
            self.text_used += text
            if self.text_used > MAX_EXPORT_TEXT:
                self.text_omitted += 1
                return False
        cost = len(json.dumps(item, ensure_ascii=False)) + EXPORT_ENTRY_OVERHEAD * (1 + _entries(item))
        if cost > self.left:
            self.omitted[section] += 1
            return False
        self.left -= cost
        self.listed[section] += 1
        return True

    def warnings(self) -> List[str]:
        texts = [cap_text(f"the JSON export of the {section}", f"{MAX_OUTPUT} characters", self.listed[section],
                          f"{section} were listed", f"{self.omitted[section]} more were counted but not listed")
                 for section in sorted(self.omitted)]
        if self.text_omitted:
            texts.append(cap_text("the string text of the JSON export", f"{MAX_EXPORT_TEXT} characters",
                                  self.listed["string slices"], "string slices were listed",
                                  f"{self.text_omitted} string slices were left out of the export (counted, not listed)"))
        return texts


def _listed(budget: _ExportBudget, section: str, items, poll: Poller, text=None) -> List[object]:
    """The rendered ``items`` that :meth:`_ExportBudget.take` lets into the export (``text``: string text size)."""
    return [item for item in poll.each(items)
            if budget.take(section, item, text(item) if text is not None else 0)]


def _put(data: Dict[str, object], path: Tuple[str, ...], value) -> None:
    """Set ``data[path[0]]...[path[-1]] = value`` (the inner dictionaries exist)."""
    target = data
    for key in path[:-1]:
        target = target[key]  # type: ignore[assignment]
    target[path[-1]] = value


@checked
def to_json(analysis: Analysis, applied: Sequence[Tuple[str, str]] = (), *, cancelled=None) -> Dict[str, object]:
    """The JSON export; ``cancelled`` is polled every :data:`~.errors.POLL_EVERY` listed items.

    The document is first built without its item lists and measured; the item lists then go through
    :class:`_ExportBudget` with what is left of :data:`MAX_OUTPUT` (less :data:`EXPORT_RESERVE` for the
    export's own warnings), so :func:`encode` of the result stays inside the cap: items past the budget are
    counted, named in ``export_omitted`` and in the warnings ("at least N").
    """
    poll = Poller(cancelled, message="cancelled while exporting")
    det = analysis.detection
    origins = analysis.origins
    bounds = lower_bounds(analysis)
    data: Dict[str, object] = {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "rustc": {"version": det.rustc_version, "commit": det.rustc_commit, "short_commit": det.rustc_short_commit,
                  "date": det.rustc_date, "versions": list(det.versions), "version_ambiguous": det.version_ambiguous,
                  "commit_ambiguous": det.rustc_commit is None and bool(det.commits),
                  "version_provenance": provenance_label(det.version_static) if det.rustc_version else None,
                  "commit_provenance": provenance_label(det.commit_static) if det.rustc_commit else None,
                  "rendered": {"version": det.version_text(), "commit": det.commit_text(), "date": det.date_text()}},
        "detection": {"confidence": det.confidence, "is_rust": det.is_rust, "markers": list(det.markers),
                      "commits": list(det.commits), "evidence_capped": det.evidence_capped,
                      "capped_kinds": list(det.capped_kinds),
                      "raw_truncated": det.raw_truncated, "input_partial": det.input_partial,
                      "evidence": [{"kind": e.kind, "where": e.where, "text": e.text,
                                    "provenance": provenance_label(e.static)} for e in det.evidence]},
        "provenance_note": UNCERTAIN_NOTE,
        "writable": writable_counts(analysis, cancelled=cancelled),
        "lower_bounds": {"strings": bounds.strings, "panic_locations": bounds.locations, "crates": bounds.crates,
                         "functions": bounds.functions},
        "crates": [],
        "strings": {"count": len(analysis.strings.strings), "capped": analysis.strings.capped,
                    "at_least": bounds.strings,
                    "text_capped": analysis.strings.text_capped,
                    "decode_capped": analysis.strings.decode_capped,
                    "shared": analysis.strings.shared, "overlapping": analysis.strings.overlapping,
                    "alternate_pairs": analysis.strings.alternate_pairs,
                    "rejected_pair_overlap": {"count": analysis.strings.rejected_pair_overlap, "items": []},
                    "omitted_from_export": 0, "items": []},
        "panic_locations": {
            "count": len(analysis.locations.locations), "capped": analysis.locations.capped,
            "at_least": bounds.locations,
            "refs_capped": analysis.refs_capped,
            "ambiguous": analysis.locations.ambiguous, "ambiguous_at_least": bounds.locations,
            "items": []},
        "functions": {
            "total": analysis.functions_total, "total_known": analysis.functions_total is not None,
            "counts": origin_counts(analysis, cancelled=cancelled),
            "at_least": bounds.functions, "voted": analysis.votes.voted, "vote_capped": analysis.votes.capped,
            "too_many_callers": analysis.votes.too_many_callers,
            "files_capped": files_capped(analysis, cancelled=cancelled),
            "items": []},
        "writable_at_least": {},
        "ambiguous": {},
        "ambiguous_at_least": {},
        "counts": {},
        "first_party_by_file": {},
        "changes": [{"change": label, "count": value} for label, value in applied],
        "export_omitted": {},
        "export_warnings": [],
        "warnings": list(analysis.warnings),
    }
    for count in finding_counts(analysis, cancelled=cancelled):
        # every count of the export carries its lower-bound flag beside it (one decision: finding_counts)
        _put(data, count.path, count.value)
        _put(data, count.flag, count.at_least)
        data["counts"][count.key] = {"count": count.value, "at_least": count.at_least}  # type: ignore[index]
    skeleton = len(json.dumps(data, indent=2, ensure_ascii=False))
    budget = _ExportBudget(MAX_OUTPUT - skeleton - EXPORT_RESERVE)
    data["functions"]["items"] = _listed(budget, "functions", (  # type: ignore[index]
        {"address": f, "name": _name(analysis, f), "origin": display(o.label), "label": o.label,
         "origin_rendered": o.tag_text, "ambiguous": o.ambiguous, "ambiguous_with": list(o.ambiguous_with),
         "static_tied_with": list(o.static_tied_with), "ambiguous_evidence": o.ambiguous_evidence,
         "ambiguous_files": list(o.ambiguous_files), "refs_cut": o.refs_cut,
         "source": o.source, "evidence": o.evidence, "files": list(o.files), "writable_files": list(o.writable_files),
         "files_rendered": list(o.rendered_files()), "files_capped": o.files_capped,
         "toolchain_build": o.toolchain_build, "depth": o.depth, "provenance": provenance_label(not o.uncertain)}
        for f, o in sorted_polled(list(origins.items()), poll=poll)), poll)
    data["panic_locations"]["items"] = _listed(budget, "panic locations", (  # type: ignore[index]
        {"address": loc.address, "file": loc.file, "line": loc.line, "column": loc.column,
         "provenance": provenance_label(loc.static), "ambiguous": loc.ambiguous, "rendered": loc.rendered(),
         "references": [{"function": f, "address": a} for f, a in analysis.location_refs.get(loc.address, ())]}
        for loc in analysis.locations.locations), poll)
    data["crates"] = _listed(budget, "crates", (
        {"kind": c.kind, "name": c.name, "version": c.version, "registry": c.registry,
         "registries": list(c.registries), "registry_ambiguous": c.registry_ambiguous, "files": c.files,
         "locations": c.locations, "toolchain_build": c.toolchain_build, "provenance": provenance_label(c.static),
         "ambiguous": c.ambiguous, "rendered": c.rendered()}
        for c in analysis.crates), poll)
    data["first_party_by_file"] = dict(_listed(  # type: ignore[arg-type]
        budget, "first-party files", first_party_by_file(analysis, cancelled=cancelled).items(), poll))
    strings = data["strings"]
    strings["rejected_pair_overlap"]["items"] = _listed(  # type: ignore[index]
        budget, "rejected candidates", ({"address": r.address, "target": r.target, "length": r.length}
                                        for r in analysis.strings.rejected), poll)
    strings["items"] = _listed(budget, "string slices", (  # type: ignore[index]
        {"address": item.address, "target": item.target, "length": item.length, "text": item.text,
         "provenance": provenance_label(item.static), "ambiguous": item.ambiguous,
         "bytes_overlap": item.bytes_overlap} for item in analysis.strings.strings), poll,
        text=lambda entry: len(entry["text"]))
    strings["omitted_from_export"] = budget.text_omitted + budget.omitted["string slices"]  # type: ignore[index]
    export_warnings = budget.warnings()
    data["export_omitted"] = {section: count for section, count in sorted(budget.omitted.items())}
    data["export_warnings"] = export_warnings
    data["warnings"] = list(analysis.warnings) + export_warnings
    return data


@checked
def encode(data: Mapping[str, object], *, cancelled=None) -> str:
    """``data`` as indented JSON with a trailing newline.

    The text is built chunk by chunk: :class:`ParseError` as soon as it passes :data:`MAX_OUTPUT` (the
    whole document is never built first), and ``cancelled`` is polled every :data:`ENCODE_POLL_EVERY` chunks.
    A document from :func:`to_json` stays inside the cap (its lists are cut first, with a warning); the error
    is only the backstop for other input.
    """
    poll = Poller(cancelled, ENCODE_POLL_EVERY, "cancelled while encoding the export")
    parts: List[str] = []
    size = 0
    for chunk in poll.each(json.JSONEncoder(indent=2, ensure_ascii=False).iterencode(data)):
        size += len(chunk)
        if size > MAX_OUTPUT:
            raise ParseError(f"the export would be larger than {MAX_OUTPUT} characters")
        parts.append(chunk)
    parts.append("\n")
    return "".join(parts)


def plain_text(markdown_text: str) -> str:
    """The Markdown report without table rulers (for the plain-text pane)."""
    return "\n".join(line for line in markdown_text.split("\n") if not line.startswith("| ---"))
