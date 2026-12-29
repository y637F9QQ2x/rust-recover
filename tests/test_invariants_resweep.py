"""Invariants of the third full-sweep fixes, each asserted for the whole class rather than one call site.

1. Fact provenance: a label is a fact only when the static evidence alone decides it (:func:`origin.winner`
   run twice); writable segment bytes outside every section that hold data make the input partial and a
   version string found only in the file uncertain; a partial analysis never removes or replaces anything an
   earlier run wrote (``Plan.partial``, decided once by :func:`report.is_partial`); the protection check
   covers the width of the type really applied.
2. Bounded and cancellable: the record of earlier runs is read with polling and without an encoding per
   entry; the bytes outside every section are checked in polled pieces under a cap that says "at least N";
   the plugin never writes a record it could not read back (:meth:`_Writer.reserve` before every recorded
   write, with an "at least N" warning).
3. Graceful degradation: every access of the analysis may fail and the plan built from it either equals the
   complete plan or is marked partial, and applying it keeps every annotation of the complete earlier run.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.errors import Cancelled, Poller
from rust_recover.core.origin import assign, rank, winner
from rust_recover.core.plan import PREFIX, CommentOp, Plan, PlanOptions, TagOp
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import Analysis, is_partial, lower_bounds
from rustimage import VERSION_TEXT, sample
from test_fault_every_access import Faults, Proxy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEM, FLAGS = bn.SectionSemantics, bn.SegmentFlag
RW = FLAGS.SegmentReadable | FLAGS.SegmentWritable
RO = FLAGS.SegmentReadable


def _own(view):
    """Every comment line and tag of this plugin in ``view``."""
    lines = [line for text in view.comments.values() for line in text.split("\n") if line.startswith(PREFIX)]
    tags = []
    for function in view.functions:
        lines += [line for text in function.comments.values() for line in text.split("\n") if line.startswith(PREFIX)]
        tags += [(function.start, t.data) for t in function.get_function_tags(False, adapter.TAG_TYPE)]
    return sorted(lines), sorted(tags)


def _warned(fragment: str) -> bool:
    return any(level == "warn" and fragment in text for level, text, _ in bn.LOG)


# 1a. a partial plan is additive


def test_the_finding_a_failed_read_never_removes_annotations_of_an_earlier_run(monkeypatch):
    view = sample(bn)[1]["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    lines, tags = _own(view)
    assert len(lines) == 8 and len(tags) == 6
    record = adapter.load_state(view)

    def broken(*_args, **_kwargs):
        raise RuntimeError("injected")
    monkeypatch.setattr(type(view), "get_code_refs", broken)
    analysis = adapter.analyze(view)
    assert analysis.functions_partial and is_partial(analysis)
    plan = adapter.plan_for(analysis, PlanOptions())
    assert plan.partial
    summary = adapter.apply_plan(view, plan)
    assert _own(view) == (lines, tags)  # nothing of the earlier run was taken away
    assert summary.stale_removed == 0 and summary.stale_kept > 0
    assert adapter.load_state(view) == record  # and nothing was dropped from the record
    assert _warned("the analysis was partial")
    assert ("Comments and tags of earlier runs kept (the analysis was partial)", str(summary.stale_kept)) in \
        summary.rows()


def test_a_complete_plan_still_removes_what_is_no_longer_found():
    view = sample(bn)[1]["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    summary = adapter.apply_plan(view, Plan())  # complete and empty: everything of the earlier run is stale
    assert _own(view) == ([], []) and summary.stale_removed == 14 and summary.stale_kept == 0


def test_a_partial_plan_never_replaces_a_comment_line_or_tag_of_an_earlier_run():
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    before = _own(view)
    site = info["code_refs"][0][0]
    plan = Plan(comments=(CommentOp(site, "panic at elsewhere.rs:1:1", info["main"]),),
                tags=(TagOp(info["main"], "std"),), partial=True)
    summary = adapter.apply_plan(view, plan)
    # 12 entries of the earlier run that the plan lacks are kept, and so are the comment line and the tag it
    # would have replaced
    assert _own(view) == before and summary.stale_kept == 14 and summary.comments == 0 and summary.tags == 0
    # the same plan, complete, replaces both
    summary = adapter.apply_plan(view, Plan(plan.data_vars, plan.comments, plan.tags))
    assert summary.comments == 1 and summary.tags == 1


def test_is_partial_is_every_lower_bound():
    """``Plan.partial`` is decided in one place: any count of the analysis that is a lower bound."""
    view = sample(bn)[1]["view"]
    analysis = adapter.analyze(view)
    assert not is_partial(analysis) and not adapter.plan_for(analysis, PlanOptions()).partial
    for field in ("input_partial", "functions_partial"):
        cut = Analysis(**{**{f: getattr(analysis, f) for f in analysis.__dataclass_fields__}, field: True})
        assert is_partial(cut) and adapter.plan_for(cut, PlanOptions()).partial
        bounds = lower_bounds(cut)
        assert is_partial(cut) == any((bounds.strings, bounds.locations, bounds.crates, bounds.functions))


def test_property_every_failed_analysis_read_gives_the_complete_plan_or_a_partial_one():
    """Fault injection over every access of the analysis: a plan that lost anything says so, and applying it
    over a complete earlier run never takes an annotation of that run away."""
    complete = adapter.plan_for(adapter.analyze(sample(bn)[1]["view"]), PlanOptions(comment_strings=True))
    counting = Faults()
    adapter.analyze(Proxy(sample(bn)[1]["view"], counting, "bv"))
    total = counting.count
    assert total > 100
    for index in range(1, total + 1, 3):
        faults = Faults(index)
        view = sample(bn)[1]["view"]
        adapter.apply_plan(view, complete)
        before = _own(view)
        plan = adapter.plan_for(adapter.analyze(Proxy(view, faults, "bv")), PlanOptions(comment_strings=True))
        if faults.fired is None:
            continue
        assert plan.partial or plan == complete, f"access {index} ({faults.fired}) cut the plan silently"
        adapter.apply_plan(view, plan)
        lines, tags = _own(view)
        assert set(before[0]) <= set(lines) and set(before[1]) <= set(tags), faults.fired


# 1b. origin labels


def _ev(label, n_static, n_writable):
    return [(label, f"/p/{label}/{i}.rs", True) for i in range(n_static)] + \
        [(label, f"/p/{label}/w{i}.rs", False) for i in range(n_writable)]


def test_the_finding_writable_evidence_that_flips_the_winner_is_uncertain():
    a, b = "registry:aaa@1.0.0", "registry:bbb@1.0.0"
    origin = assign({1: tuple(_ev(a, 1, 2) + _ev(b, 2, 0))})[1]
    assert origin.label == a and origin.uncertain and UNCERTAIN_NOTE in origin.tag_text
    assert winner([a, b, b]) == b  # the static evidence alone picks the other label
    # the same counts, all static: a fact
    origin = assign({1: tuple(_ev(a, 3, 0) + _ev(b, 2, 0))})[1]
    assert origin.label == a and not origin.uncertain and origin.tag_text == "aaa@1.0.0"
    # writable evidence that only adds weight to the static winner keeps it a fact
    origin = assign({1: tuple(_ev(a, 2, 5) + _ev(b, 1, 0))})[1]
    assert origin.label == a and not origin.uncertain


def test_writable_evidence_of_a_higher_rank_is_uncertain():
    origin = assign({1: tuple(_ev("first-party", 0, 1) + _ev("std", 3, 0))})[1]
    assert origin.label == "first-party" and origin.uncertain


LABELS = ("first-party", "std", "registry:aaa@1.0.0", "registry:bbb@2.0.0", "git:ccc", "unknown-kind")


@pytest.mark.parametrize("seed", range(40))
def test_property_a_label_is_a_fact_only_when_the_static_evidence_alone_decides_it(seed):
    rng = random.Random(seed)
    evidence = {}
    for function in range(20):
        items = []
        for _ in range(rng.randint(1, 8)):
            label = rng.choice(LABELS)
            items.append((label, f"/x/{rng.randint(0, 9)}.rs", rng.random() < 0.5))
        evidence[function] = tuple(items)
    for function, origin in assign(evidence).items():
        usable = [item for item in evidence[function] if rank(item[0]) > 0]
        static_winner = winner(label for label, _, static in usable if static)
        assert origin.label == winner(label for label, _, _ in usable)
        assert origin.uncertain == (static_winner != origin.label)
        if not origin.uncertain:
            assert UNCERTAIN_NOTE not in origin.tag_text


# 1c. bytes outside every section


V175 = VERSION_TEXT.encode("ascii")


def _outside_view(gap=b"", *, flags=RW):
    blob = bytearray(0x2000)
    blob[0x1800:0x1800 + len(gap)] = gap
    parent = bn.BinaryView(bytes(blob), view_type="Raw")
    return bn.BinaryView(bytes(blob), start=0x1000, parent_view=parent,
                         segments=[bn.Segment(0x1000, 0x2000, flags)],
                         sections=[bn.Section(".data", 0x1000, 0x400, SEM.ReadWriteDataSectionSemantics)])


def test_the_finding_a_version_in_writable_bytes_outside_every_section_is_not_a_fact():
    analysis = adapter.analyze(_outside_view(V175))
    det = analysis.detection
    assert not (det.rustc_version == "1.75.0" and det.version_static)
    assert UNCERTAIN_NOTE in det.version_text() or AMBIGUOUS_PREFIX in det.version_text()
    assert any("outside every section hold data" in w for w in analysis.warnings)
    assert analysis.input_partial and lower_bounds(analysis).strings


def test_zero_padding_outside_every_section_is_not_named():
    analysis = adapter.analyze(_outside_view())
    assert not any("outside every section" in w for w in analysis.warnings) and not analysis.input_partial
    # nor are the gaps of the sample view (zero padding after its sections)
    analysis = adapter.analyze(sample(bn)[1]["view"])
    assert not any("outside every section" in w for w in analysis.warnings)


def test_read_only_bytes_outside_every_section_cannot_make_a_value_uncertain():
    analysis = adapter.analyze(_outside_view(V175, flags=RO))
    assert not any("outside every section" in w for w in analysis.warnings)


def test_an_unreadable_gap_counts_as_holding_data(monkeypatch):
    view = _outside_view()
    real = view.read

    def read(addr, length):
        if addr >= 0x1400:
            raise RuntimeError("injected")
        return real(addr, length)
    monkeypatch.setattr(view, "read", read)
    analysis = adapter.analyze(view)
    assert any("outside every section hold data, could not be read" in w for w in analysis.warnings)
    assert any("reads of the bytes outside every section failed" in w for w in analysis.warnings)
    assert analysis.input_partial


def test_the_outside_check_is_capped_with_at_least_n_and_polls(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_OUTSIDE_BYTES", 0x100)
    analysis = adapter.analyze(_outside_view())
    assert any("checking the bytes outside every section stopped at its cap" in w and "at least" in w
               for w in analysis.warnings)
    assert analysis.input_partial
    notes = adapter._Notes()
    with pytest.raises(Cancelled):
        adapter._outside_holds_data(_outside_view(), [(0x1400, 0x3000)], notes, lambda: True)


@pytest.mark.parametrize("seed", range(30))
def test_property_uncovered_is_the_exact_complement(seed):
    rng = random.Random(seed)
    sections = [(lo, lo + rng.randint(0, 40)) for lo in (rng.randint(0, 200) for _ in range(rng.randint(0, 8)))]
    covered = adapter._merged(sections)
    start = rng.randint(0, 100)
    end = start + rng.randint(0, 150)
    gaps = adapter._uncovered(covered, [lo for lo, _ in covered], start, end)
    expected = [a for a in range(start, end) if not any(lo <= a < hi for lo, hi in sections)]
    assert [a for lo, hi in gaps for a in range(lo, hi)] == expected
    assert all(hi > lo for lo, hi in gaps)


# 1d. protection width


def test_the_finding_the_overlap_check_uses_the_width_of_the_applied_type():
    _, info = sample(bn)
    view = info["view"]
    pair = info["hello"][0]
    view.define_user_type("RustStr", view.parse_types_from_string(
        "struct RustStr { char* ptr; uint64_t len; uint64_t extra; };").types["RustStr"])
    view.define_user_data_var(pair + 16, bn.Type.int(8))  # protected, past the assumed 16 bytes
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert str(view.data_vars[pair + 16].type) == "int64_t"
    assert pair not in view.data_vars or "RustStr" not in str(view.data_vars[pair].type)
    assert summary.kept_user_data >= 2 and summary.errors == 0


# 2. the record


def test_the_finding_the_plugin_never_writes_a_record_it_cannot_read_back(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_RECORD_CHARS", 300)
    view = sample(bn)[1]["view"]
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert summary.unrecorded > 0 and _warned("stopped at its cap") and _warned("at least")
    raw = view.get_metadata(adapter.METADATA_KEY)
    assert len(raw) <= adapter.MAX_RECORD_CHARS and adapter._parse_state(raw) is not adapter._UNREADABLE
    applied = set(view.data_vars)
    assert applied and {address for address, _ in adapter.load_state(view)["data_vars"]} == applied
    removed = adapter.remove_annotations(view)
    assert removed.errors == 0 and view.data_vars == {} and _own(view) == ([], [])


def test_entries_already_recorded_cost_nothing_on_a_second_run(monkeypatch):
    view = sample(bn)[1]["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True))
    adapter.apply_plan(view, plan)
    monkeypatch.setattr(adapter, "MAX_RECORD_CHARS", len(view.get_metadata(adapter.METADATA_KEY)) + 8)
    summary = adapter.apply_plan(view, plan)
    assert summary.unrecorded == 0 and summary.errors == 0


def test_a_record_over_the_limit_is_never_stored(monkeypatch):
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, json.dumps({"format": adapter.STATE_FORMAT,
                                                          "version": adapter.STATE_VERSION}))
    before = view.get_metadata(adapter.METADATA_KEY)
    monkeypatch.setattr(adapter, "MAX_RECORD_CHARS", len(before) + 20)
    adapter._save_state(view, {**adapter._empty_state(), "data_comments": list(range(100))})
    assert view.get_metadata(adapter.METADATA_KEY) == before and _warned("can be read back")


def _big_record(entries: int) -> str:
    return json.dumps({"format": adapter.STATE_FORMAT, "version": adapter.STATE_VERSION,
                       "data_vars": [[i, "char[0x2]"] for i in range(entries)], "function_comments": [],
                       "data_comments": list(range(entries)), "tagged": [[i, "std"] for i in range(entries)]})


def test_reading_the_record_polls_cancellation():
    state = adapter._parse_state(_big_record(5000))
    for run in (lambda poll: adapter._parse_state(_big_record(5000), poll.each),
                lambda poll: adapter._owned_tags(state, poll),
                lambda poll: adapter._record_keys(state, poll)):
        with pytest.raises(Cancelled):
            run(Poller(lambda: True, 1024))
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, _big_record(5000))
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()),
                                 cancelled=lambda: True)
    assert summary.cancelled and view.data_vars == {} and _own(view) == ([], [])
    assert view.get_metadata(adapter.METADATA_KEY) == _big_record(5000)
    removed = adapter.remove_annotations(view, cancelled=lambda: True)
    assert removed.cancelled and view.get_metadata(adapter.METADATA_KEY) == _big_record(5000)


def test_the_stale_pass_polls_cancellation():
    view = sample(bn)[1]["view"]
    writer = adapter._Writer(view, adapter.ApplySummary(), lambda: True, None)
    state = adapter._parse_state(_big_record(5000))
    with pytest.raises(Cancelled):
        adapter._stale_entries(Plan(), state, writer)


_RECORD_PASSES = ("_parse_state", "_owned_tags", "_record_keys", "_merge_unique", "_save_state", "_stale_entries",
                  "_clear_stale")


def _loops(node):
    return [n for n in ast.walk(node) if isinstance(n, (ast.For, ast.ListComp, ast.SetComp, ast.DictComp,
                                                        ast.GeneratorExp))]


def _calls(node, attr):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
            n.func.attr == attr]


def _adapter_functions():
    tree = ast.parse(inspect.getsource(adapter))
    return {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def test_no_record_pass_encodes_an_entry_inside_a_loop():
    """The record passes are linear with O(1) keys: no ``json.dumps`` / ``json.loads`` per entry."""
    functions = _adapter_functions()
    for name in _RECORD_PASSES:
        for loop in _loops(functions[name]):
            assert not _calls(loop, "dumps") and not _calls(loop, "loads"), name


def test_every_recorded_write_reserves_room_in_the_record_first():
    """A function that appends to the record calls ``reserve`` (so no write can outgrow MAX_RECORD_CHARS)."""
    for name, node in _adapter_functions().items():
        appends = [call for call in _calls(node, "append") if isinstance(call.func.value, (ast.Name, ast.Subscript))
                   and "record" in ast.unparse(call.func.value)]
        if appends and name not in ("_save_state", "_update_record_after_remove"):
            assert _calls(node, "reserve"), f"{name} records a write without reserving room for it"


def test_the_readme_states_the_new_rules():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        text = " ".join(handle.read().split())
    assert "the run only adds, it never removes or replaces" in text
    assert "whatever its format (ELF, PE, Mach-O or raw)" in text
    assert "reads the ELF `.comment` section from the file behind the view; other formats" not in text
    assert "Bytes of a writable segment that no section covers are not scanned" in text
    assert "never makes its own record longer than 64 Mi characters" in text
