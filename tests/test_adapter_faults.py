"""Fault injection and data-safety properties of the Binary Ninja glue (fake API).

Every view read the analysis makes is made to raise (always, or every other call) and to return
nothing; the analysis must finish, log each failure at warn level and name it in the warnings, and
never label a function from a list it could not read in full.  Applying and removing must leave
what was in place before the run exactly as it was.
"""

from __future__ import annotations

import functools
import json
import sys

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import origin as origin_module
from rust_recover.core.detect import detect
from rust_recover.core.origin import FunctionOrigin
from rust_recover.core.plan import Plan, PlanOptions, TagOp
from rustimage import Builder, MAIN, VERSION_TEXT, CODE, DATA, sample


def _warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


def _raise(*args, **kwargs):
    raise RuntimeError("injected")


def _every_other(fn):
    calls = []

    def wrapper(*args, **kwargs):
        calls.append(1)
        if len(calls) % 2:
            raise RuntimeError("injected")
        return fn(*args, **kwargs)
    return wrapper


class _BadCallees:
    """A function whose callee list cannot be read."""

    def __init__(self, function):
        self.start = function.start
        self.name = function.name

    @property
    def callees(self):
        raise RuntimeError("injected")


def _break_functions(view, mode):
    original = view.get_function_at
    if mode == "always":
        return _raise
    if mode == "callees":
        return lambda addr, plat=None: (lambda f: _BadCallees(f) if f is not None else None)(original(addr))
    return _every_other(original)


#: View reads made by the analysis that are made to fail.
FAULTS = ("read", "get_code_refs", "get_callers")


def _baseline():
    return adapter.analyze(sample(bn)[1]["view"])


@pytest.mark.parametrize("mode", ["always", "every-other"])
@pytest.mark.parametrize("name", FAULTS)
def test_each_view_read_failing(monkeypatch, name, mode):
    _, info = sample(bn)
    view = info["view"]
    original = getattr(view, name)
    monkeypatch.setattr(view, name, _raise if mode == "always" else _every_other(original))
    analysis = adapter.analyze(view)
    assert analysis.warnings, "a failed read must be reported"
    assert _warnings(), "a failed read must be logged at warn level"
    assert any("injected" in w for w in _warnings())
    baseline = _baseline()
    voted = {f for f, o in analysis.origins.items() if o.source == "vote"}
    assert voted <= {f for f, o in baseline.origins.items() if o.source == "vote"}
    if name == "get_callers" and mode == "always":
        assert not voted  # no caller list was read: nothing may be voted
        assert any("reads of callers failed" in w for w in analysis.warnings)
    if name == "get_code_refs" and mode == "always":
        assert not analysis.origins and any("reads of code references failed" in w for w in analysis.warnings)
    # applying and removing still work on what was found
    adapter.apply_plan(view, adapter.plan_for(analysis, PlanOptions()))
    adapter.remove_annotations(view)


@pytest.mark.parametrize("mode", ["always", "every-other", "callees"])
def test_function_lookups_failing(monkeypatch, mode):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "get_function_at", _break_functions(view, mode))
    analysis = adapter.analyze(view)
    kind = "callees" if mode == "callees" else "functions"
    assert any(f"reads of {kind} failed" in w for w in analysis.warnings)
    if mode != "every-other":
        assert not any(o.source == "vote" for o in analysis.origins.values())


def test_function_list_and_raw_file_failing(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    view = builder.view(bn, functions=[CODE], code_refs=[(CODE + 4, DATA)], raw=b"xx" + VERSION_TEXT.encode())
    monkeypatch.setattr(view.parent_view, "read", _raise)
    monkeypatch.setattr(type(view), "functions", property(_raise))
    analysis = adapter.analyze(view)
    # the total is unknown after a failed read (None), never a false "0 functions"
    assert analysis.detection.rustc_version is None and analysis.functions_total is None
    assert any("file behind the view could not be read" in w for w in _warnings())
    assert any("reads of the function list failed" in w for w in analysis.warnings)


def test_empty_answers_are_not_failures(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "get_code_refs", lambda *a, **k: iter(()))
    monkeypatch.setattr(view, "get_callers", lambda addr: iter(()))
    analysis = adapter.analyze(view)
    assert not analysis.origins and analysis.warnings == ()


def test_image_read_failure_is_reported(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "read", _raise)
    img = adapter.image_from_view(view)
    # one aggregated warning with the count names both failed reads
    assert img.regions == () and len(img.warnings) == 1 and all("could not be read" in w for w in img.warnings)
    assert img.warnings[0].startswith("2 pieces") and ".rodata" in img.warnings[0] and \
        ".data.rel.ro" in img.warnings[0]


def test_cancel_inside_a_guarded_read_propagates(monkeypatch):
    from rust_recover.core.errors import Cancelled
    _, info = sample(bn)
    view = info["view"]

    def cancel(*args, **kwargs):
        raise Cancelled("stop")
    monkeypatch.setattr(view, "get_code_refs", cancel)
    with pytest.raises(Cancelled):
        adapter.analyze(view)


def test_failure_logging_is_bounded(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_LOGGED_ERRORS", 1)
    notes = adapter._Notes()
    for _ in range(4):
        assert notes.call("x", _raise, default=7) == 7
    assert notes.failures["x"] == 4
    assert sum("reading x failed" in w for w in _warnings()) == 1
    assert any("only the first 1 are logged" in w for w in _warnings())
    assert notes.finish() == ("4 reads of x failed and were skipped; the results that depend on them are partial "
                              "(counts are lower bounds)",)


# caller vote completeness


def test_vote_never_uses_a_cut_caller_list():
    _, info = sample(bn)
    view = info["view"]
    view.call_edges += [(info["main"], info["lonely"])] * 200 + [(info["std_fn"], info["lonely"])]
    analysis = adapter.analyze(view)
    assert info["lonely"] not in analysis.origins
    assert adapter.callers_of(view, info["lonely"], 32) == [info["main"], info["std_fn"]]
    assert adapter.callers_of(view, info["lonely"], 2, max_refs=100) is None  # too many references to read
    assert adapter.callers_of(view, info["lonely"], 1) is None  # too many distinct callers


def test_vote_with_many_references_from_one_caller():
    _, info = sample(bn)
    view = info["view"]
    view.call_edges += [(info["main"], info["lonely"])] * 3000  # more than 32 * 64 references
    analysis = adapter.analyze(view)
    assert info["lonely"] not in analysis.origins
    assert analysis.votes.too_many_callers == 1
    assert any("were not voted" in w for w in analysis.warnings)
    view.call_edges = [e for e in view.call_edges if e[1] != info["lonely"]] + [(info["main"], info["lonely"])] * 50
    analysis = adapter.analyze(view)
    assert analysis.origins[info["lonely"]] == FunctionOrigin(info["lonely"], "first-party", "vote", depth=1)


def test_a_caller_outside_every_function_blocks_the_vote():
    _, info = sample(bn)
    view = info["view"]
    view.call_edges += [(info["main"], info["lonely"]), (0x99990, info["lonely"])]
    assert adapter.callers_of(view, info["lonely"], 4) == [info["main"], 0x99990]
    assert info["lonely"] not in adapter.analyze(view).origins


# caps are logged and reported


def test_callee_cap_is_logged(monkeypatch):
    _, info = sample(bn)
    monkeypatch.setattr(adapter, "MAX_CALLEES", 1)
    analysis = adapter.analyze(info["view"])
    assert any("more than 1 callees" in w for w in analysis.warnings)
    assert any("more than 1 callees" in w for w in _warnings())
    assert adapter.callees_capped(info["view"].get_function_at(info["main"]), 1) == ([info["helper"]], True)


def test_evidence_cap_is_logged(monkeypatch):
    _, info = sample(bn)
    monkeypatch.setattr(adapter, "detect", functools.partial(detect, max_evidence=1))
    analysis = adapter.analyze(info["view"])
    assert analysis.detection.evidence_capped
    assert any("detection evidence stopped" in w for w in analysis.warnings)
    assert any("detection evidence stopped" in w for w in _warnings())


def test_file_cap_is_logged(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    view.code_refs.append((info["main"] + 0x40, info["path_str"][0]))  # main refers to src/lib.rs too
    monkeypatch.setattr(origin_module, "MAX_FILES", 1)
    analysis = adapter.analyze(view)
    assert analysis.origins[info["main"]].files_capped
    assert any("1 functions refer to more than" in w for w in analysis.warnings)
    assert any("1 functions refer to more than" in w for w in _warnings())


# what was in place stays


@pytest.mark.parametrize("which", ["bytes", "slice", "location"])
def test_remove_keeps_data_the_user_defined_before_the_run(which):
    _, info = sample(bn)
    view = info["view"]
    if which == "bytes":
        address, type_obj = info["hello"][1], bn.Type.array(bn.Type.char(), 14)
    else:
        source = view.parse_types_from_string(adapter.type_source(8)).types
        for name, type_obj in source.items():
            view.define_user_type(name, type_obj)
        name = adapter.STR_TYPE if which == "slice" else adapter.LOCATION_TYPE
        address = info["hello"][0] if which == "slice" else info["loc_main"]
        type_obj = view.parse_type_string(f"struct {name}")[0]
    view.define_user_data_var(address, type_obj)
    before = str(view.get_data_var_at(address).type)
    analysis = adapter.analyze(view)
    summary = adapter.apply_plan(view, adapter.plan_for(analysis, PlanOptions()))
    assert summary.unchanged >= 1
    assert [address, before] not in adapter.load_state(view)["data_vars"]
    adapter.remove_annotations(view)
    kept = view.get_data_var_at(address)
    assert kept is not None and str(kept.type) == before
    assert len(view.data_vars) == 1  # everything the plugin defined is gone, the user's variable stays


def test_remove_after_two_runs_removes_what_the_first_run_defined():
    _, info = sample(bn)
    view = info["view"]
    for _ in range(2):
        adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    adapter.remove_annotations(view)
    assert view.data_vars == {}


def test_text_memory_cap_is_logged(monkeypatch):
    from rust_recover.core import strslice
    _, info = sample(bn)
    monkeypatch.setattr(strslice, "MAX_TEXT_MEMORY", 1)
    analysis = adapter.analyze(info["view"])
    assert analysis.strings.text_capped
    assert any("bytes of decoded text" in w for w in analysis.warnings)
    assert any("bytes of decoded text" in w for w in _warnings())


# applying: every write may fail


#: Calls the apply makes on the view (reads it depends on included).
VIEW_WRITES = ("define_user_data_var", "get_data_var_at", "get_comment_at", "set_comment_at", "get_function_at",
               "create_tag_type", "get_tag_type", "define_user_type", "get_type_by_name", "parse_types_from_string",
               "get_next_data_var_after", "get_previous_data_var_before")
#: Calls the apply makes on functions.
FUNCTION_WRITES = ("get_comment_at", "set_comment_at", "get_function_tags", "add_tag", "remove_user_function_tag")
OWN = "[rust-recover] "


def _counting(fn, mode, calls):
    def wrapper(*args, **kwargs):
        calls.append(1)
        if mode == "always" or len(calls) % 2:
            raise RuntimeError("injected")
        return fn(*args, **kwargs)
    return wrapper


def _stale_tags(view):
    """Tags of an earlier run of this plugin (recorded) on every function, with text the new run replaces."""
    adapter.apply_plan(view, Plan(tags=tuple(TagOp(int(f.start), "stale") for f in view.functions)))


@pytest.mark.parametrize("mode", ["always", "every-other"])
@pytest.mark.parametrize("target, name", [("view", n) for n in VIEW_WRITES] + [("function", n) for n in FUNCTION_WRITES])
def test_each_write_failing_is_isolated(monkeypatch, target, name, mode):
    """A failing write costs that item only: the run finishes, is not undone, and counts the failures."""
    _, info = sample(bn)
    view = info["view"]
    analysis = adapter.analyze(view)
    plan = adapter.plan_for(analysis, PlanOptions(comment_strings=True))
    _stale_tags(view)
    calls = []
    if target == "view":
        monkeypatch.setattr(view, name, _counting(getattr(view, name), mode, calls))
    else:
        monkeypatch.setattr(bn.Function, name, _counting(getattr(bn.Function, name), mode, calls))
    summary = adapter.apply_plan(view, plan)
    monkeypatch.undo()
    assert not summary.cancelled and not summary.reverted and view.reverted == 0
    if mode == "always" and calls:
        assert summary.errors >= 1
        assert any("injected" in w for w in _warnings())
    # invariants: every recorded data variable is in place with its recorded type
    for address, type_text in adapter.load_state(view)["data_vars"]:
        assert str(view.get_data_var_at(address).type) == type_text
    # the other kinds of change still happened unless the failing call is needed by all of them
    if name not in ("define_user_data_var", "get_data_var_at", "define_user_type", "get_type_by_name",
                    "parse_types_from_string", "get_next_data_var_after", "get_previous_data_var_before"):
        assert view.data_vars
    # and Remove Annotations takes everything away again
    adapter.remove_annotations(view)
    assert view.data_vars == {}
    assert not any(OWN in text for text in view.comments.values())
    for function in view.functions:
        assert not any(OWN in text for text in function.comments.values())
        assert not function.get_function_tags(False, adapter.TAG_TYPE)


def test_failed_writes_are_counted_per_item(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    monkeypatch.setattr(bn.Function, "add_tag", _raise)
    summary = adapter.apply_plan(view, plan)
    assert summary.tags == 0 and summary.errors == len(plan.tags) > 0
    assert summary.comments > 0 and summary.string_slices > 0


# the record follows the undo step


def test_record_is_stored_inside_the_undo_step(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    seen = []
    original = view.store_metadata
    monkeypatch.setattr(view, "store_metadata", lambda *a, **k: (seen.append(view.open_undo), original(*a, **k)))
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert seen and all(state is not None for state in seen)


def _metadata_survives_revert(monkeypatch, view):
    """Model a Binary Ninja whose undo does not take metadata back."""
    original = view._restore

    def restore(snap):
        kept = dict(view._metadata)
        original(snap)
        view._metadata = kept
    monkeypatch.setattr(view, "_restore", restore)


@pytest.mark.parametrize("earlier_run", [False, True])
def test_reverted_run_leaves_the_record_as_it_was(monkeypatch, earlier_run):
    _, info = sample(bn)
    view = info["view"]
    analysis = adapter.analyze(view)
    plan = adapter.plan_for(analysis, PlanOptions())
    if earlier_run:
        adapter.apply_plan(view, plan)
        adapter.remove_annotations(view)
        view.store_metadata(adapter.METADATA_KEY, json.dumps({"format": "rust-recover-state", "version": 1,
                                                              "data_vars": [[1, "x"]]}))
    before = view.get_metadata(adapter.METADATA_KEY)
    _metadata_survives_revert(monkeypatch, view)
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    calls = []
    summary = adapter.apply_plan(view, plan, cancelled=lambda: calls.append(1) or len(calls) > 3)
    assert summary.cancelled and summary.reverted and view.data_vars == {}
    assert view.get_metadata(adapter.METADATA_KEY) == before
    # a variable the user then defines with the same type is not removed by a later Remove Annotations
    address = analysis.strings.strings[0].target
    view.define_user_data_var(address, bn.Type.array(bn.Type.char(), analysis.strings.strings[0].length))
    adapter.remove_annotations(view)
    assert view.get_data_var_at(address) is not None


def test_unexpected_error_reverts_and_restores_the_record(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    _metadata_survives_revert(monkeypatch, view)
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)

    def progress(text):
        raise ValueError("progress broke")
    with pytest.raises(ValueError):
        adapter.apply_plan(view, plan, progress=progress)
    assert view.data_vars == {} and view.get_metadata(adapter.METADATA_KEY) is None


def test_restoring_the_record_failure_is_logged(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "remove_metadata", _raise)
    view.store_metadata(adapter.METADATA_KEY, "{}")
    adapter._restore_raw_state(view, adapter._MISSING)
    assert any("could not restore the record" in w for w in _warnings())
    adapter._restore_raw_state(view, "{}")  # already as it was: nothing to write
    view._metadata.clear()
    adapter._restore_raw_state(view, adapter._MISSING)  # nothing stored, nothing to remove


# a cut scan makes every count a lower bound


def test_string_cap_marks_locations_crates_and_origins_as_lower_bounds():
    from rust_recover.core.report import lower_bounds, markdown, summary_line, to_json
    from rust_recover.core.strslice import ScanOptions
    _, info = sample(bn)
    view = info["view"]
    full = adapter.analyze(view)
    analysis = adapter.analyze(view, adapter.AnalyzeOptions(ScanOptions(max_results=4)))
    assert analysis.strings.capped and not analysis.locations.capped
    assert len(analysis.locations.locations) < len(full.locations.locations)
    bounds = lower_bounds(analysis)
    assert bounds.strings and bounds.locations and bounds.crates and bounds.functions
    line = summary_line(analysis)
    assert f"at least {len(analysis.locations.locations)} panic locations" in line
    assert f"at least {len(analysis.crates)} crates" in line
    assert f"| Panic locations | at least {len(analysis.locations.locations)} |" in markdown(analysis)
    data = to_json(analysis)
    assert data["panic_locations"]["at_least"] and data["lower_bounds"]["crates"]


@pytest.mark.parametrize("cut", ["image", "callees", "callers", "code references"])
def test_partial_reads_mark_the_analysis(monkeypatch, cut):
    from rust_recover.core.report import lower_bounds
    _, info = sample(bn)
    view = info["view"]
    assert not any(vars(lower_bounds(adapter.analyze(view))).values())
    if cut == "image":
        monkeypatch.setattr(adapter, "MAX_IMAGE_BYTES", 0x100)
        monkeypatch.setattr(adapter.image_from_view, "__defaults__", (0x100,))
    elif cut == "callees":
        monkeypatch.setattr(adapter, "MAX_CALLEES", 1)
    elif cut == "callers":
        monkeypatch.setattr(view, "get_callers", _raise)
    else:
        monkeypatch.setattr(view, "get_code_refs", _every_other(view.get_code_refs))
    analysis = adapter.analyze(view)
    bounds = lower_bounds(analysis)
    assert bounds.functions and analysis.warnings
    assert bounds.strings == bounds.locations == (cut == "image") == analysis.input_partial


# the rustc version search is reported


def test_raw_file_read_failure_is_in_the_warnings(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    view = builder.view(bn, functions=[CODE], code_refs=[(CODE + 4, DATA)], raw=VERSION_TEXT.encode())
    monkeypatch.setattr(view.parent_view, "read", _raise)
    analysis = adapter.analyze(view)
    assert analysis.detection.rustc_version is None
    assert any("file behind the view could not be read" in w for w in analysis.warnings)
    assert any("file behind the view could not be read" in w for w in _warnings())


def test_raw_file_cap_is_in_the_warnings(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    view = builder.view(bn, functions=[CODE], code_refs=[(CODE + 4, DATA)], raw=b"x" * 32 + VERSION_TEXT.encode())
    monkeypatch.setattr(adapter, "MAX_IMAGE_BYTES", 16)
    analysis = adapter.analyze(view)
    assert analysis.detection.rustc_version is None
    assert any("only the first 0x10 of" in w for w in analysis.warnings)
    assert any("only the first 0x10 of" in w for w in _warnings())


def test_raw_file_size_failure_is_in_the_warnings(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    view = builder.view(bn, functions=[CODE], code_refs=[(CODE + 4, DATA)], raw=VERSION_TEXT.encode())
    class _NoSize:
        start = property(_raise)

        def read(self, start, length):  # pragma: no cover - never reached: the size is unknown
            raise AssertionError("read without a size")
    monkeypatch.setattr(view, "parent_view", _NoSize())
    analysis = adapter.analyze(view)
    assert analysis.detection.rustc_version is None
    assert any("size of the file behind the view could not be read" in w for w in analysis.warnings)
    assert any("size of the file behind the view could not be read" in w for w in _warnings())


def test_raw_file_short_read_is_in_the_warnings(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    raw = b"x" * 8 + VERSION_TEXT.encode()
    view = builder.view(bn, functions=[CODE], code_refs=[(CODE + 4, DATA)], raw=raw)
    original = view.parent_view.read
    monkeypatch.setattr(view.parent_view, "read", lambda start, length: original(start, length)[:4])
    analysis = adapter.analyze(view)
    assert analysis.detection.rustc_version is None
    assert any(f"only 0x4 of {len(raw):#x} file bytes could be read" in w for w in analysis.warnings)
    assert any("file bytes could be read" in w for w in _warnings())


def test_raw_file_full_read_adds_no_warning():
    builder = Builder()
    builder.location(MAIN, 1, 1)
    view = builder.view(bn, functions=[CODE], code_refs=[(CODE + 4, DATA)], raw=VERSION_TEXT.encode())
    warned = []
    assert adapter.raw_file_bytes(view, warn=warned.append) == VERSION_TEXT.encode()
    assert warned == []


@pytest.mark.parametrize("prop", ["start", "name"])
def test_a_function_property_failing_does_not_stop_the_names(monkeypatch, prop):
    _, info = sample(bn)
    view = info["view"]
    baseline = adapter.analyze(view)
    assert baseline.function_names
    functions = list(view.functions)
    bad = functions[0]

    class _Broken:
        def __getattr__(self, attr):
            if attr == prop:
                raise RuntimeError("injected")
            return getattr(bad, attr)
    monkeypatch.setattr(type(view), "functions", property(lambda self: [_Broken()] + functions[1:]))
    analysis = adapter.analyze(view)
    assert any("reads of function names failed" in w for w in analysis.warnings)
    assert analysis.functions_total == len(functions)
    expected = {k: v for k, v in baseline.function_names.items() if k != bad.start}
    assert {k: v for k, v in analysis.function_names.items() if k != bad.start} == expected


def test_string_scan_turned_off_is_reported():
    from rust_recover.core.strslice import ScanOptions
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"], adapter.AnalyzeOptions(ScanOptions(max_results=0)))
    assert analysis.strings.strings == () and analysis.locations.locations == () and not analysis.origins
    assert any("string slice scan is turned off" in w for w in analysis.warnings)
    assert any("string slice scan is turned off" in w for w in _warnings())


# removing: every call may fail


#: Calls Remove Annotations makes on the view and on functions.
REMOVE_VIEW_CALLS = ("get_data_var_at", "undefine_user_data_var", "get_comment_at", "set_comment_at", "get_tag_type")
REMOVE_FUNCTION_CALLS = ("get_comment_at", "set_comment_at", "get_function_tags", "remove_user_function_tag")


def _remaining(view):
    comments = [t for t in view.comments.values() if OWN in t]
    for function in view.functions:
        comments += [t for t in function.comments.values() if OWN in t]
    tags = [f for f in view.functions if f.get_function_tags(False, adapter.TAG_TYPE)]
    return view.data_vars, comments, tags


@pytest.mark.parametrize("mode", ["always", "first", "every-other"])
@pytest.mark.parametrize("target, name", [("view", n) for n in REMOVE_VIEW_CALLS] +
                         [("function", n) for n in REMOVE_FUNCTION_CALLS])
def test_each_removal_failing_is_isolated(monkeypatch, target, name, mode):
    """A failing removal costs that item only: the run finishes, is not undone, counts the failures, and a
    second run (with the fault gone) removes everything."""
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True)))
    owner = view if target == "view" else bn.Function
    original = getattr(owner, name)
    calls = []

    def faulty(*args, **kwargs):
        calls.append(1)
        if mode == "always" or (mode == "first" and len(calls) == 1) or (mode == "every-other" and len(calls) % 2):
            raise RuntimeError("injected")
        return original(*args, **kwargs)
    monkeypatch.setattr(owner, name, faulty)
    summary = adapter.remove_annotations(view)
    monkeypatch.undo()
    assert calls, f"{name} is never called by Remove Annotations"
    assert not summary.cancelled and not summary.reverted and view.reverted == 0
    failures = len(calls) if mode == "always" else 1 if mode == "first" else (len(calls) + 1) // 2
    assert summary.errors >= 1 and summary.errors <= failures
    assert dict(summary.rows())[f"Errors (see the log; the first {adapter.MAX_LOGGED_ERRORS} are listed)"] == \
        str(summary.errors)
    assert any("injected" in w for w in _warnings())
    assert any("run Remove Annotations again" in w for w in _warnings())
    # every data variable still in place is still recorded, so the second run can take it away
    recorded = {item[0] for item in adapter.load_state(view)["data_vars"]}
    assert set(view.data_vars) <= recorded
    adapter.remove_annotations(view)
    assert _remaining(view) == ({}, [], [])
    assert adapter.METADATA_KEY not in view._metadata


def test_keeping_the_record_after_errors_may_fail(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    monkeypatch.setattr(view, "undefine_user_data_var", _raise)
    monkeypatch.setattr(view, "store_metadata", _raise)
    summary = adapter.remove_annotations(view)
    assert summary.errors == len(view.data_vars) > 0
    assert any("could not keep the record" in w for w in _warnings())


def test_listing_failures_while_removing_are_counted(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    monkeypatch.setattr(type(view), "functions", property(_raise))
    summary = adapter.remove_annotations(view)
    assert summary.errors == 1 and summary.data_vars > 0 and not summary.cancelled


def test_cancel_while_cleaning_data_comments(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    for i in range(8):
        view.set_comment_at(0x1000 + i, OWN + "x")
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    phases = []

    def cancelled():
        return bool(phases) and phases[-1] == "cleaning data comments"
    original = adapter._clean_comment
    cleaned = []
    monkeypatch.setattr(adapter, "_clean_comment", lambda *a: (cleaned.append(a[1]), original(*a)))
    summary = adapter.remove_annotations(view, progress=lambda t: phases.append(t.partition(" (")[0]),
                                         cancelled=cancelled)
    assert summary.cancelled and summary.reverted
    assert len(cleaned) <= 1  # stopped inside the data comment loop, not after it
    assert all(OWN in view.comments[0x1000 + i] for i in range(8))


# a user variable inside a new one stays


@pytest.mark.parametrize("where", ["inside", "covering", "auto-inside", "after"])
def test_user_data_inside_a_new_variable_is_kept(where):
    _, info = sample(bn)
    view = info["view"]
    target = info["hello"][1]  # the 14 bytes of a string slice
    if where == "inside":
        view.define_user_data_var(target + 4, bn.Type.int(4))
    elif where == "covering":
        view.define_user_data_var(target - 2, bn.Type.int(4))
    elif where == "auto-inside":
        view.define_auto_data_var(target + 4, bn.Type.int(4))
    else:
        view.define_user_data_var(target + 14, bn.Type.int(4))
    before = dict(view.data_vars)
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    if where in ("inside", "covering"):
        assert target not in view.data_vars and summary.kept_user_data == 1
        assert all(str(view.data_vars[a].type) == str(v.type) for a, v in before.items())
    else:  # an automatic variable inside, or a user variable just past the end, does not block it
        assert str(view.data_vars[target].type) == "char[0xe]"
        assert summary.kept_user_data == (0 if where == "auto-inside" else 1)  # past the end: the next slice's bytes
        if where == "after":
            assert str(view.data_vars[target + 14].type) == "int32_t"


def test_too_many_variables_inside_a_new_one_is_an_error(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    target = info["hello"][1]
    for i in range(1, 6):
        view.define_auto_data_var(target + i, bn.Type.char())
    monkeypatch.setattr(adapter, "MAX_OVERLAP_CHECKS", 2)
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert summary.errors == 1 and target not in view.data_vars
    assert any("more than 2 data variables" in w for w in _warnings())


# view geometry reads (generic harness)


#: Every property of the view, its sections and its segments that building the image reads.
GEOMETRY_FAULTS = [("view", "sections"), ("view", "segments"), ("view", "address_size"), ("view", "endianness"),
                   ("section", "semantics"), ("section", "start"), ("section", "end"),
                   ("segment", "start"), ("segment", "end"), ("segment", "data_length"),
                   ("segment", "executable"), ("segment", "writable"), ("segment", "readable")]


def _owner(view, kind):
    return {"view": type(view), "section": bn.Section, "segment": bn.Segment}[kind]


@pytest.mark.parametrize("mode", ["always", "every-other"])
@pytest.mark.parametrize("kind, name", GEOMETRY_FAULTS)
def test_each_geometry_read_failing_degrades_with_a_warning(monkeypatch, kind, name, mode):
    """A raising property of the view, a section or a segment never aborts the analysis."""
    _, info = sample(bn)
    view = info["view"]
    if kind == "segment" and name in ("executable", "writable", "readable"):
        # the flags are read when the sections do not say what they hold: model a view without sections
        monkeypatch.setattr(type(view), "sections", property(lambda self: {}))
    owner = _owner(view, kind)
    getter = getattr(owner, name).fget
    calls = []

    def faulty(self):
        calls.append(1)
        if mode == "always" or len(calls) % 2:
            raise RuntimeError("injected")
        return getter(self)
    monkeypatch.setattr(owner, name, property(faulty))
    analysis = adapter.analyze(view)
    assert calls, f"{kind}.{name} is never read"
    assert any("injected" in w for w in analysis.warnings), "a failed read must be listed in the warnings"
    assert any("injected" in w for w in _warnings()), "a failed read must be logged at warn level"
    # applying and removing still work on what was found
    monkeypatch.undo()
    adapter.apply_plan(view, adapter.plan_for(analysis, PlanOptions()))
    adapter.remove_annotations(view)


def test_view_without_sections_scans_segments_and_skips_unreadable_ones(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(type(view), "sections", property(lambda self: {}))
    getter = bn.Segment.writable.fget
    monkeypatch.setattr(bn.Segment, "writable",
                        property(lambda self: _raise() if self.start == DATA else getter(self)))
    img = adapter.image_from_view(view)
    assert any("1 segments could not be read" in w for w in img.warnings)
    assert [r.start for r in img.regions] == [info["view"].start]


def test_unreadable_geometry_falls_back_to_defaults(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(type(view), "address_size", property(_raise))
    monkeypatch.setattr(view.arch, "address_size", None)
    monkeypatch.setattr(type(view), "endianness", property(_raise))
    assert adapter.view_arch(view) == (8, True)
    assert sum("injected" in w for w in _warnings()) == 2
    monkeypatch.setattr(type(view), "sections", property(_raise))
    monkeypatch.setattr(type(view), "segments", property(_raise))
    img = adapter.image_from_view(view)
    assert img.regions == () and any("the view's sections failed" in w for w in img.warnings)


def test_cancel_inside_a_geometry_read_propagates(monkeypatch):
    from rust_recover.core.errors import Cancelled
    _, info = sample(bn)
    view = info["view"]

    def cancel(self):
        raise Cancelled("stop")
    monkeypatch.setattr(type(view), "sections", property(cancel))
    with pytest.raises(Cancelled):
        adapter.analyze(view)
    monkeypatch.undo()
    monkeypatch.setattr(bn.Segment, "data_length", property(cancel))
    with pytest.raises(Cancelled):
        adapter.analyze(view)


# the removal record follows the undo step


@pytest.mark.parametrize("fail", [False, True])
def test_removal_record_is_updated_inside_the_undo_step(monkeypatch, fail):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    seen = []
    for name in ("store_metadata", "remove_metadata"):
        original = getattr(view, name)
        monkeypatch.setattr(view, name, lambda *a, _o=original, **k: (seen.append(view.open_undo), _o(*a, **k)))
    if fail:
        monkeypatch.setattr(view, "undefine_user_data_var", _raise)
    adapter.remove_annotations(view)
    assert seen and all(state is not None for state in seen)
    assert (adapter.METADATA_KEY in view._metadata) == fail


def test_undoing_a_removal_brings_the_record_back():
    """The fake models undo by its snapshot: reverting the removal step restores variables and record."""
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    before_vars, before_record = dict(view.data_vars), view._metadata[adapter.METADATA_KEY]
    snap = view._snapshot()
    adapter.remove_annotations(view)
    assert adapter.METADATA_KEY not in view._metadata
    view._restore(snap)  # the user's undo of the whole step
    assert view.data_vars == before_vars and view._metadata[adapter.METADATA_KEY] == before_record
    again = adapter.remove_annotations(view)
    assert again.data_vars == len(before_vars) > 0


def test_removal_reverted_by_an_error_puts_the_record_back(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    record = view._metadata[adapter.METADATA_KEY]
    _metadata_survives_revert(monkeypatch, view)
    monkeypatch.setattr(adapter, "_update_record_after_remove",
                        lambda bv, *a: (bv.remove_metadata(adapter.METADATA_KEY), _raise()))
    with pytest.raises(RuntimeError):
        adapter.remove_annotations(view)
    assert view._metadata[adapter.METADATA_KEY] == record


def test_removal_cancel_puts_the_record_back(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    record = view._metadata[adapter.METADATA_KEY]
    _metadata_survives_revert(monkeypatch, view)
    from rust_recover.core.errors import Cancelled
    monkeypatch.setattr(adapter, "_update_record_after_remove",
                        lambda bv, *a: (bv.remove_metadata(adapter.METADATA_KEY), (_ for _ in ()).throw(Cancelled())))
    summary = adapter.remove_annotations(view)
    assert summary.cancelled and summary.reverted and view._metadata[adapter.METADATA_KEY] == record


# caps of the core reach the warnings


def test_ambiguous_records_and_decode_cap_are_warned(monkeypatch):
    from rust_recover.core import strslice
    b = Builder(4)  # the pointer to "hello" reads as line 0x1000a, column 5
    b.str_pair("src/lib.rs")
    b.str_pair("hello")
    view = b.view(bn)
    analysis = adapter.analyze(view)
    assert analysis.locations.ambiguous == 1
    assert any("1 .rs path slices are followed by bytes that also read as a pointer" in w for w in _warnings())
    assert any("pointer" in w for w in analysis.warnings)
    original = strslice.scan
    monkeypatch.setattr(adapter, "scan", lambda *a, **k: original(*a, max_decode_work=1, **k))
    analysis = adapter.analyze(view)
    assert analysis.strings.decode_capped
    assert any("examined bytes of candidate text: at least" in w for w in analysis.warnings)


# function properties raising


#: Properties of a function that applying or removing reads (outside the methods covered above).
FUNCTION_PROPERTIES = ("start", "comments")


@pytest.mark.parametrize("mode", ["always", "every-other"])
@pytest.mark.parametrize("flow", ["apply", "remove"])
@pytest.mark.parametrize("prop", FUNCTION_PROPERTIES)
def test_a_function_property_raising_never_stops_a_write_run(monkeypatch, prop, flow, mode):
    """A raising property of a function costs that item only: the run finishes, is not undone, never
    raises, and a second Remove Annotations (fault gone) takes everything away."""
    _, info = sample(bn)
    view = info["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True))
    if flow == "remove":
        adapter.apply_plan(view, plan)
    original = getattr(bn.Function, prop, None)
    calls = []

    def getter(self):
        if not sys._getframe(1).f_globals.get("__name__", "").endswith("bn_adapter"):
            # the fake's own undo snapshots read the property too: only the plugin's reads fail
            return original.fget(self) if isinstance(original, property) else self.__dict__[prop]
        calls.append(1)
        if mode == "always" or len(calls) % 2:
            raise RuntimeError("injected")
        return original.fget(self) if isinstance(original, property) else self.__dict__[prop]
    monkeypatch.setattr(bn.Function, prop, property(getter), raising=False)
    summary = adapter.apply_plan(view, plan) if flow == "apply" else adapter.remove_annotations(view)
    monkeypatch.undo()
    assert not summary.cancelled and not summary.reverted and view.reverted == 0
    if calls and mode == "always" and summary.errors == 0:
        # only labels read the property: the run did all of its work
        assert flow == "remove" and prop == "start"
    if summary.errors:
        assert any("injected" in w for w in _warnings())
    adapter.remove_annotations(view)
    assert _remaining(view) == ({}, [], [])


def test_remove_with_unreadable_function_starts_still_removes_everything(monkeypatch):
    """The reported case: Function.start raising while removing must not abort (and undo) the removal."""
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True)))
    monkeypatch.setattr(bn.Function, "start", property(_raise))
    summary = adapter.remove_annotations(view)
    monkeypatch.undo()
    assert not summary.reverted and view.reverted == 0 and summary.errors == 0
    assert summary.tags > 0 and summary.data_vars > 0
    assert _remaining(view) == ({}, [], [])


@pytest.mark.parametrize("value, attribute, expected", [
    (0x1234, None, "0x1234"), ("not a number", None, "an unreadable address"), (None, None, "an unreadable address"),
])
def test_hex_label_never_raises(value, attribute, expected):
    assert adapter._hex_label(value, attribute) == expected


def test_hex_label_of_a_raising_property():
    class _Broken:
        start = property(_raise)
    assert adapter._hex_label(_Broken(), "start") == "an unreadable address"


def test_a_tag_whose_function_is_gone_is_counted_and_logged(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    assert plan.tags
    monkeypatch.setattr(view, "get_function_at", lambda *args, **kwargs: None)
    summary = adapter.apply_plan(view, plan)
    assert summary.tags == 0 and summary.errors >= len(plan.tags)
    assert any("no function there" in w for w in _warnings())
