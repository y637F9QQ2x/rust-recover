"""Invariants of the overlap and naming fixes, each asserted for the whole defect class rather than one call site.

1. Fact provenance: where segments overlap (a crafted ELF with overlapping ``PT_LOAD`` entries, or a segment a
   user added inside another), every byte gets the weakest flags of every segment that holds it, so a read-only
   segment nested in a writable one never makes the outer segment's bytes static, whatever the section's start;
   a function name that could not be read is shown unresolved, never as a made-up ``sub_<addr>``.
2. At least N: every row cap of the report is handed to the caller's ``warn`` (the plugin logs it at warn level)
   and worded by ``cap_text``; the first-party list never ends with an empty heading before its cut-off note.
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover import plugin
from rust_recover.core import report as report_module
from rust_recover.core.image import KIND_DATA, KIND_RODATA
from rust_recover.core.report import NAME_NOT_READ, first_party_markdown, markdown, to_json
from rustimage import sample

SEM = bn.SectionSemantics
F = bn.SegmentFlag
R = F.SegmentReadable
RW = F.SegmentReadable | F.SegmentWritable
RX = F.SegmentReadable | F.SegmentExecutable


def _kinds(index, start: int, end: int, semantics=SEM.ReadOnlyDataSectionSemantics):
    spans = adapter._section_span(".rodata", bn.Section(".rodata", start, end - start, semantics), index)
    return {(lo, hi): kind for lo, hi, _, kind in spans}


# 1a. overlapping segments


@pytest.mark.parametrize("section_start", [0x1300, 0x1600, 0x1000, 0x1450])
def test_the_finding_bytes_of_a_writable_segment_around_a_read_only_one_are_never_static(section_start):
    outer, inner = bn.Segment(0x1000, 0x1000, RW), bn.Segment(0x1400, 0x100, R)
    for order in ([outer, inner], [inner, outer]):
        index = adapter._SegmentIndex(order)
        kinds = _kinds(index, section_start, section_start + 0x100)
        assert kinds and set(kinds.values()) == {KIND_DATA}, kinds
        assert index.at(0x1600) is outer and index.at(0x1450).writable is True
        assert index.start_at(0x1000) == 0x1000 and index.start_at(0x1400) == 0x1400 and index.start_at(0x1600) is None


def test_overlapping_read_only_segments_stay_static_and_a_flag_that_cannot_be_read_counts_as_writable():
    index = adapter._SegmentIndex([bn.Segment(0x1000, 0x200, R), bn.Segment(0x1100, 0x200, R)])
    assert set(_kinds(index, 0x1000, 0x1300).values()) == {KIND_RODATA}

    class Broken(bn.Segment):
        @property
        def writable(self):
            raise RuntimeError("no flags")

    del bn.LOG[:]
    index = adapter._SegmentIndex([bn.Segment(0x1000, 0x300, R), Broken(0x1100, 0x100, R)])
    assert _kinds(index, 0x1000, 0x1300) == {(0x1000, 0x1100): KIND_RODATA, (0x1100, 0x1200): KIND_DATA,
                                             (0x1200, 0x1300): KIND_RODATA}
    held = index.at(0x1150)
    assert isinstance(held, adapter._Overlap) and held.writable is True and held.data_length == 0x400
    # the failed read is recorded (warn level), never silently taken as read-only
    assert any(level == "warn" and "writable flag" in text for level, text, _ in bn.LOG)


def test_an_overlap_is_executable_when_any_segment_is_and_unbacked_only_when_every_one_is():
    held = adapter._SegmentIndex([bn.Segment(0, 0x10, RW, 0), bn.Segment(0, 0x10, RX, 0)]).at(0)
    assert held.executable is True and held.writable is True and held.data_length == 0 and held.count == 2
    held = adapter._SegmentIndex([bn.Segment(0, 0x10, R, 0), bn.Segment(0, 0x10, R)]).at(8)
    assert held.writable is False and held.executable is False and held.data_length == 0x10
    # a non-overlapping list is taken as it is: no flag is read, every piece is the segment itself
    segments = [bn.Segment(0x1000 * i, 0x1000, R) for i in range(1, 5)]
    index = adapter._SegmentIndex(segments)
    assert index.piece_segments == segments and all(index.at(s.start) is s for s in segments)


@pytest.mark.parametrize("seed", range(80))
def test_property_every_byte_is_static_only_when_no_segment_holding_it_is_writable(seed):
    """Random (often overlapping, nested or equal) segments: the kind of each byte of a read-only data section is
    static exactly when at least one segment holds it and none of those is writable; no byte is in two pieces."""
    rng = random.Random(seed)
    segments = []
    for _ in range(rng.randint(1, 6)):
        start = rng.randrange(0, 0x40) * 0x10
        segments.append(bn.Segment(start, rng.randrange(0, 0x30) * 0x10, rng.choice([R, RW])))
    index = adapter._SegmentIndex(rng.sample(segments, len(segments)))
    lo, hi = sorted(rng.sample(range(0, 0x800, 0x8), 2))
    spans = adapter._section_span(".rodata", bn.Section(".rodata", lo, hi - lo, SEM.ReadOnlyDataSectionSemantics),
                                  index)
    covered = []
    for start, end, _, kind in spans:
        covered.extend(range(start, end))
        for byte in (start, end - 1):
            holders = [s for s in segments if s.start <= byte < s.end]
            # a byte in no segment of a complete list is not mapped at run time: its section semantics decide
            static = not any(s.writable for s in holders)
            assert (kind == KIND_RODATA) == static, (hex(byte), kind, holders)
    assert covered == list(range(lo, hi))


def test_the_cover_is_linear_in_pieces_for_many_nested_segments():
    segments = [bn.Segment(0x1000 + i * 0x10, 0x10000 - i * 0x20, R if i % 2 else RW) for i in range(2000)]
    index = adapter._SegmentIndex(segments)
    assert len(index.piece_starts) <= 2 * len(segments)
    assert set(_kinds(index, 0x1000, 0x1000 + 0x10 * 2000).values()) == {KIND_DATA}


# 1b. names that could not be read


class _Unreadable:
    """A function of the function list whose start and name cannot be read."""

    @property
    def start(self):
        raise RuntimeError("no start")

    @property
    def name(self):
        raise RuntimeError("no name")


def _break(monkeypatch, view, attribute: str, broken: int):
    """Make the ``attribute`` of the function at ``broken`` unreadable in the function list only."""
    listed = list(view.functions)
    if attribute == "name":
        original = bn.Function.name

        def read(self):
            if self._start == broken:
                raise RuntimeError("no name")
            return original.fget(self)
        monkeypatch.setattr(bn.Function, "name", property(read, original.fset))
    else:
        listed = [_Unreadable() if f.start == broken else f for f in listed]
    monkeypatch.setattr(type(view), "functions", property(lambda self: listed))


@pytest.mark.parametrize("attribute", ["name", "start"])
def test_the_finding_a_name_that_cannot_be_read_is_shown_unresolved(monkeypatch, attribute):
    _, info = sample(bn)
    view = info["view"]
    view.get_function_at(info["main"]).name = "user_main"
    _break(monkeypatch, view, attribute, info["main"])
    analysis = adapter.analyze(view)
    assert analysis.function_names[info["main"]] == NAME_NOT_READ
    assert f"sub_{info['main']:x}" not in first_party_markdown(analysis)
    assert NAME_NOT_READ in first_party_markdown(analysis)
    names = {row["address"]: row["name"] for row in to_json(analysis)["functions"]["items"]}
    assert names[info["main"]] == NAME_NOT_READ
    assert any("function names" in w for w in analysis.warnings)


def test_a_failed_function_list_leaves_every_labelled_name_unresolved(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(type(view), "functions", property(lambda self: (_ for _ in ()).throw(RuntimeError("x"))))
    analysis = adapter.analyze(view)
    assert analysis.origins and all(analysis.function_names.get(f) == NAME_NOT_READ for f in analysis.origins)


def test_names_read_without_failure_are_kept():
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    assert NAME_NOT_READ not in analysis.function_names.values()


# 2. row caps reach warn


def test_every_row_cap_of_the_report_is_handed_to_warn(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_ROWS", 1)
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    assert len(analysis.crates) > 1
    warned = []
    markdown(analysis, warn=warned.append)
    first = first_party_markdown(analysis, warn=warned.append)
    assert len(warned) == 2 and all("stopped at its cap of 1 rows: at least" in w for w in warned)
    # no empty heading right before the cut-off note
    lines = [line for line in first.splitlines() if line]
    for here, after in zip(lines, lines[1:]):
        assert not (here.startswith("## ") and after.startswith("Showing ")), first


def test_no_row_cap_is_warned_when_nothing_is_cut(monkeypatch):
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    warned = []
    markdown(analysis, warn=warned.append)
    first_party_markdown(analysis, warn=warned.append)
    assert warned == [] and "Showing" not in first_party_markdown(analysis)


def test_the_plugin_logs_the_row_caps_at_warn(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_ROWS", 1)
    _, info = sample(bn)
    del bn.LOG[:]
    assert plugin.show_report_command(info["view"]).outcome == "done"
    assert plugin.first_party_command(info["view"]).outcome == "done"
    caps = [text for level, text, _ in bn.LOG if level == "warn" and "of the report stopped at its cap" in text]
    assert len(caps) == 2
