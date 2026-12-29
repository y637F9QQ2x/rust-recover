"""Invariants of the closing fixes, each asserted for the whole defect class rather than one call site.

1. Fact provenance: any failure of the search of the file behind the view (a property that raises, a read that
   fails) makes the detection partial, so no rustc commit is shown as a confident fact from the image alone.
2. Records: the plugin never writes an annotation it cannot record.  While the record of earlier runs cannot be
   read, a run is recorded beside it, so Remove Annotations takes it back; when no record can be read at all,
   nothing is written.
3. Partial analyses: a string slice scan turned off (``maxStrings`` 0) counts as partial, so Recover All never
   takes away what an earlier run wrote.
"""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.plan import PlanOptions
from rust_recover.core.report import is_partial
from rust_recover.core.strslice import ScanOptions, scan
from rustimage import sample

F = bn.SegmentFlag
COMMIT_A = "a" * 40


class _BrokenParent(bn.BinaryView):
    """A view whose ``parent_view`` property raises (the file behind it cannot be found)."""

    @property
    def parent_view(self):
        raise RuntimeError("injected parent_view failure")

    @parent_view.setter
    def parent_view(self, value) -> None:
        pass


class _ParentReadFails(bn.BinaryView):
    """A view whose file behind it raises on every read."""

    @property
    def parent_view(self):
        parent = bn.BinaryView(b"x" * 0x100, view_type="Raw")
        parent.read = lambda *a: (_ for _ in ()).throw(RuntimeError("injected read failure"))
        return parent

    @parent_view.setter
    def parent_view(self, value) -> None:
        pass


def _commit_blob() -> bytes:
    return f"/rustc/{COMMIT_A}/library/core/src/x.rs".encode().ljust(0x100, b"\x00")


@pytest.mark.parametrize("cls", [_BrokenParent, _ParentReadFails])
def test_the_finding_a_failed_search_of_the_file_never_shows_a_confident_commit(cls):
    view = cls(_commit_blob(), start=0x1000, segments=[bn.Segment(0x1000, 0x100, F.SegmentReadable)])
    detection = adapter.analyze(view).detection
    assert detection.rustc_commit is None and detection.input_partial
    assert COMMIT_A in detection.commit_text() and "not determined" in detection.commit_text()


def test_a_view_without_a_file_behind_it_still_shows_the_commit():
    """No file behind the view is not a failure: the image alone was searched whole."""
    view = bn.BinaryView(_commit_blob(), start=0x1000, segments=[bn.Segment(0x1000, 0x100, F.SegmentReadable)])
    detection = adapter.analyze(view).detection
    assert detection.rustc_commit == COMMIT_A and not detection.input_partial


def test_raw_file_bytes_reports_a_failing_parent_view_and_returns_none():
    view = _BrokenParent(b"x" * 0x10)
    seen = []
    assert adapter.raw_file_bytes(view, warn=seen.append) is None
    assert seen and "could not be found" in seen[0] and "no single rustc version" in seen[0]


# 2. the record


def _tags(view):
    return [(start, str(tag.data)) for start, function in view._functions.items()
            for tag in function.get_function_tags(False, adapter.TAG_TYPE)]


@pytest.mark.parametrize("record", ["{not json", json.dumps({"format": "other", "version": 9})])
def test_the_finding_a_run_over_an_unreadable_record_is_taken_back_by_remove(record):
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, record)
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert summary.unrecorded == 0 and view.data_vars and _tags(view)
    assert view.get_metadata(adapter.METADATA_KEY) == record  # never overwritten
    side = adapter._parse_state(view.get_metadata(adapter.SIDE_METADATA_KEY))
    assert {address for address, _ in side["data_vars"]} == set(view.data_vars)
    assert sorted(map(tuple, side["tagged"])) == sorted(_tags(view))
    assert adapter.load_state(view) == side
    # a second run sees its own tags in the side record: they are its own, not the user's
    again = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert again.kept_user_tags == 0 and again.unrecorded == 0
    removed = adapter.remove_annotations(view)
    assert removed.errors >= 1  # the unreadable record is reported and kept
    assert view.data_vars == {} and _tags(view) == []
    assert view.get_metadata(adapter.METADATA_KEY) == record
    assert adapter.SIDE_METADATA_KEY not in view._metadata


def test_with_no_readable_record_nothing_is_written():
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, "{not json")
    view.store_metadata(adapter.SIDE_METADATA_KEY, "{also not json")
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert summary.unrecorded > 0 and view.data_vars == {} and _tags(view) == []
    assert summary.string_slices == 0 and summary.tags == 0 and summary.comments == 0
    assert view.get_metadata(adapter.METADATA_KEY) == "{not json"
    assert view.get_metadata(adapter.SIDE_METADATA_KEY) == "{also not json"
    removed = adapter.remove_annotations(view)
    assert removed.errors >= 2
    assert view.get_metadata(adapter.SIDE_METADATA_KEY) == "{also not json"


def test_a_reverted_run_over_an_unreadable_record_leaves_no_side_record(monkeypatch):
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, "{not json")
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    calls = []
    summary = adapter.apply_plan(view, plan, cancelled=lambda: calls.append(1) or len(calls) > 5)
    assert summary.cancelled and summary.reverted and view.data_vars == {}
    assert adapter.SIDE_METADATA_KEY not in view._metadata
    assert view.get_metadata(adapter.METADATA_KEY) == "{not json"


def test_remove_splits_what_is_left_between_both_records(monkeypatch):
    """With both records readable, an entry whose removal failed stays in the record that held it."""
    view = sample(bn)[1]["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    main = adapter.load_state(view)
    first, rest = main["data_vars"][:1], main["data_vars"][1:]
    empty = adapter._empty_state()
    view.store_metadata(adapter.METADATA_KEY, json.dumps({"format": adapter.STATE_FORMAT,
                                                          "version": adapter.STATE_VERSION,
                                                          **{**empty, "data_vars": first}}))
    view.store_metadata(adapter.SIDE_METADATA_KEY, json.dumps({"format": adapter.STATE_FORMAT,
                                                               "version": adapter.STATE_VERSION,
                                                               **{**empty, "data_vars": rest}}))
    monkeypatch.setattr(view, "undefine_user_data_var",
                        lambda address: (_ for _ in ()).throw(RuntimeError("injected")))
    removed = adapter.remove_annotations(view)
    assert removed.errors == len(first) + len(rest)
    assert adapter._parse_state(view.get_metadata(adapter.METADATA_KEY))["data_vars"] == first
    assert adapter._parse_state(view.get_metadata(adapter.SIDE_METADATA_KEY))["data_vars"] == rest


# 3. a scan turned off is partial


def test_the_finding_a_scan_turned_off_never_removes_earlier_annotations():
    view = sample(bn)[1]["view"]
    first = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert first.comments and first.tags
    tags_before = sorted(_tags(view))
    analysis = adapter.analyze(view, adapter.AnalyzeOptions(ScanOptions(max_results=0)))
    assert is_partial(analysis)
    assert any("counts as partial" in warning for warning in analysis.warnings)
    plan = adapter.plan_for(analysis, PlanOptions())
    assert plan.partial
    summary = adapter.apply_plan(view, plan)
    assert summary.stale_removed == 0 and summary.stale_kept > 0
    assert sorted(_tags(view)) == tags_before


def test_the_core_scan_turned_off_is_cut():
    view = sample(bn)[1]["view"]
    image = adapter.image_from_view(view)
    result = scan(image, ScanOptions(max_results=0))
    assert result.strings == () and result.capped
