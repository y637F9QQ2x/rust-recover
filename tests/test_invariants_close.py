"""Invariants of the final close: the last sites routed through the single provenance and warning helpers.

1. Fact provenance on Mach-O: a writable section is static (``KIND_RELRO``) only when the file's segment load
   commands mark the segment holding it ``SG_READ_ONLY``, no other segment command claims those bytes, and the
   section's own segment name is that segment's name (:func:`bn_adapter._is_relro`).  Every section whose
   read-only claim is refused is counted in exactly one warning.
2. A function origin is rendered through one helper (``FunctionOrigin.qualified``): the first-party list carries
   the same notes as the tag (the cut-evidence note included).
3. The files-capped warning says "at least N" whenever the function counts are lower bounds.
4. A ``&str`` pair or a panic location record whose bytes cross into an adjacent region is read, never dropped,
   and is as static as the weakest region holding it.
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.detect import detect
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, Image, Region
from rust_recover.core.location import match_locations
from rust_recover.core.origin import FunctionOrigin, VoteResult, display
from rust_recover.core.provenance import CUT_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import Analysis, files_capped_text, first_party_markdown, lower_bounds
from rust_recover.core.strslice import ScanOptions, scan
from rustimage import SG_READ_ONLY, macho_headers, macho_parent, sample

SEM = bn.SectionSemantics
RW = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
RX = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentExecutable
DEMOTED = "Mach-O sections in writable segments are not proven read-only"


def _macho_view(parent_bytes, segments, sections, size=0x200, start=0x1000):
    parent = None if parent_bytes is None else bn.BinaryView(parent_bytes, view_type="Raw")
    return bn.BinaryView(b"x" * size, start=start, view_type="Mach-O", parent_view=parent, segments=segments,
                         sections=sections)


def _demoted(warnings):
    return [w for w in warnings if DEMOTED in w]


# 1. Mach-O __DATA_CONST


@pytest.mark.parametrize("parent", ["data", "none"])
def test_the_finding_a_data_const_section_in_a_writable_data_segment_is_writable_and_warned(parent):
    """The probe of the finding: one RW segment holding __DATA.__data and __DATA_CONST.__const."""
    sections = [bn.Section("__DATA.__data", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics),
                bn.Section("__DATA_CONST.__const", 0x1100, 0x100, SEM.ReadWriteDataSectionSemantics)]
    view = _macho_view(macho_parent("__DATA", 0x1000, 0x200, read_only=False) if parent == "data" else None,
                       [bn.Segment(0x1000, 0x200, RW)], sections)
    image = adapter.image_from_view(view)
    assert {r.kind for r in image.regions} == {KIND_DATA}
    assert not image.is_static(0x1100) and not image.is_static(0x11F0)
    warned = _demoted(image.warnings)
    assert len(warned) == 1 and warned[0].startswith("1 Mach-O sections") and "__DATA_CONST.__const" in warned[0]
    assert "__DATA.__data" not in warned[0]  # a writable section that claims nothing is not a demotion
    analysis = adapter.analyze(view)
    assert len(_demoted(analysis.warnings)) == 1  # exactly one counted warning, also through analyze


def test_a_segment_without_sg_read_only_proves_nothing():
    sections = [bn.Section("__DATA_CONST.__const", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)]
    view = _macho_view(macho_parent("__DATA_CONST", 0x1000, 0x100, read_only=False), [bn.Segment(0x1000, 0x100, RW)],
                       sections)
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA] and len(_demoted(image.warnings)) == 1


def test_a_proven_segment_holding_a_section_of_another_segment_is_a_disagreement():
    sections = [bn.Section("__DATA.__data", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)]
    view = _macho_view(macho_parent("__DATA_CONST", 0x1000, 0x100), [bn.Segment(0x1000, 0x100, RW)], sections)
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    warned = _demoted(image.warnings)
    assert len(warned) == 1 and "__DATA.__data" in warned[0]


@pytest.mark.parametrize("order", [0, 1])
def test_overlapping_segment_commands_prove_nothing_whatever_their_order(order):
    commands = [("__DATA_CONST", 0x1000, 0x100, 0, 0x100, 3, SG_READ_ONLY), ("__DATA", 0x1080, 0x100, 0, 0x100, 3, 0)]
    sections = [bn.Section("__DATA_CONST.__const", 0x1000, 0x80, SEM.ReadWriteDataSectionSemantics)]
    view = _macho_view(macho_headers(commands if order == 0 else commands[::-1]), [bn.Segment(0x1000, 0x180, RW)],
                       sections)
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    assert sum("overlapped by another segment command" in w for w in image.warnings) == 1
    assert len(_demoted(image.warnings)) == 1


@pytest.mark.parametrize("pagezero", [False, True])
def test_a_rebased_view_is_matched_through_the_segment_holding_the_header(pagezero):
    base = 0x100000000
    commands = [("__TEXT", base, 0x1000, 0, 0x1000, 5, 0),
                ("__DATA_CONST", base + 0x1000, 0x1000, 0x1000, 0x1000, 3, SG_READ_ONLY)]
    if pagezero:
        commands.insert(0, ("__PAGEZERO", 0, base, 0, 0, 0, 0))
    sections = [bn.Section("__DATA_CONST.__const", 0x6000, 0x100, SEM.ReadWriteDataSectionSemantics)]
    view = _macho_view(macho_headers(commands), [bn.Segment(0x5000, 0x1000, RX), bn.Segment(0x6000, 0x1000, RW)],
                       sections, size=0x2000, start=0x5000)
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_RELRO] and not _demoted(image.warnings)
    # a view whose segments do not line up with the load commands proves nothing (warned, then demoted)
    view = _macho_view(macho_headers(commands), [bn.Segment(0x5000, 0x1000, RX), bn.Segment(0x6100, 0x1000, RW)],
                       [bn.Section("__DATA_CONST.__const", 0x6100, 0x100, SEM.ReadWriteDataSectionSemantics)],
                       size=0x2000, start=0x5000)
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    assert sum("could not be matched to a segment of the view" in w for w in image.warnings) == 1
    assert len(_demoted(image.warnings)) == 1


def test_a_failed_read_of_the_load_commands_proves_nothing():
    class _Parent:
        start = 0

        def read(self, addr, length):
            raise RuntimeError("no file")

    view = bn.BinaryView(b"x" * 0x100, start=0x1000, view_type="Mach-O", parent_view=_Parent(),
                         segments=[bn.Segment(0x1000, 0x100, RW)],
                         sections=[bn.Section("__DATA_CONST.__const", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)])
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    assert any("Mach-O header" in w for w in image.warnings) and len(_demoted(image.warnings)) == 1


@pytest.mark.parametrize("view_type", ["ELF", "PE", "Raw"])
def test_no_mach_o_warning_outside_a_mach_o_view(view_type):
    view = bn.BinaryView(b"x" * 0x100, start=0x1000, view_type=view_type, segments=[bn.Segment(0x1000, 0x100, RW)],
                         sections=[bn.Section("__DATA_CONST.__const", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)])
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA] and not _demoted(image.warnings)


NAMES = ("__DATA_CONST.__const", "__DATA.__data", "__AUTH_CONST.__got", "__const", "__DATA_CONST.__got")
SEGMENT_NAMES = ("__DATA", "__DATA_CONST", "__AUTH_CONST")


def _oracle_static(commands, segment, lo, hi):
    """True when the load commands prove ``[lo, hi)`` read-only for a section of ``segment``."""
    for name, vmaddr, vmsize, _, _, _, flags in commands:
        if vmaddr <= lo and hi <= vmaddr + vmsize and flags & SG_READ_ONLY and name == segment:
            others = [c for c in commands if c is not None and c[2] and c[1] < vmaddr + vmsize and vmaddr < c[1] + c[2]]
            return len(others) == 1
    return False


@pytest.mark.parametrize("seed", range(60))
def test_property_a_mach_o_section_is_static_only_when_both_records_prove_it(seed):
    rng = random.Random(seed)
    commands = []
    for slot in rng.sample(range(8), rng.randint(1, 5)):
        start = 0x1000 + slot * 0x1000
        size = rng.choice([0x1000, 0x1000, 0x1800])
        commands.append((rng.choice(SEGMENT_NAMES), start, size, 0, size, 3, rng.choice([0, SG_READ_ONLY])))
    sections = []
    for number, slot in enumerate(rng.sample(range(32), rng.randint(1, 6))):
        start = 0x1000 + slot * 0x400
        name = f"{rng.choice(NAMES)}{number}"
        sections.append(bn.Section(name, start, rng.choice([0x100, 0x400]), SEM.ReadWriteDataSectionSemantics))
    view = _macho_view(macho_headers(commands), [bn.Segment(c[1], c[2], RW) for c in commands], sections,
                       size=0xA000)
    image = adapter.image_from_view(view)
    for region in image.regions:
        if region.kind == KIND_RELRO:  # never a false fact
            assert _oracle_static(commands, region.name.partition(".")[0], region.start, region.end), region
    # a section that claims a read-only segment and still has writable bytes is never silent
    claimed = {r.name for r in image.regions if r.kind == KIND_DATA and r.name.partition(".")[0] in
               ("__DATA_CONST", "__AUTH_CONST")}
    warned = _demoted(image.warnings)
    assert len(warned) <= 1
    if claimed:
        assert len(warned) == 1 and int(warned[0].split()[0]) >= len(claimed)
        assert all(name in warned[0] for name in sorted(claimed)[:adapter.MAX_LOGGED_ERRORS])


# 2. one origin rendering


def _origin_analysis(origin, functions_partial=False):
    image = Image([])
    strings = scan(image)
    return Analysis(detect(image), strings, match_locations(image, strings), VoteResult({origin.function: origin}),
                    function_names={origin.function: "main"}, functions_partial=functions_partial)


@pytest.mark.parametrize("uncertain", [False, True])
@pytest.mark.parametrize("ambiguous", [False, True])
@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("tie", [(), ("std",)])
def test_property_the_first_party_list_carries_the_notes_of_the_tag(uncertain, ambiguous, cut, tie):
    origin = FunctionOrigin(0x30000, "first-party", files=("src/main.rs",), evidence=2, uncertain=uncertain,
                            ambiguous_evidence=ambiguous, refs_cut=cut, static_tied_with=tie)
    text = first_party_markdown(_origin_analysis(origin))
    line = next(line for line in text.splitlines() if line.startswith("- `0x30000`"))
    notes = origin.tag_text[len(display(origin.label)):]
    assert line == f"- `0x30000` main{notes}"
    assert (CUT_PREFIX in line) == cut and (UNCERTAIN_NOTE in line) == uncertain


# 3. files capped, "at least"


@pytest.mark.parametrize("partial", [False, True])
def test_the_files_capped_warning_says_at_least_when_the_function_counts_are_lower_bounds(partial):
    origin = FunctionOrigin(0x30000, "first-party", files=("src/main.rs",), evidence=2, files_capped=True)
    analysis = _origin_analysis(origin, functions_partial=partial)
    assert lower_bounds(analysis).functions == partial
    text = files_capped_text(1, lower_bounds(analysis).functions)
    assert text.startswith("at least 1 functions" if partial else "1 functions")
    assert ("**Note:** at least 1 functions" in first_party_markdown(analysis)) == partial


def test_the_adapter_words_the_files_capped_warning_through_the_lower_bound(monkeypatch):
    from rust_recover.core import origin as origin_module

    _, info = sample(bn)
    view = info["view"]
    view.code_refs.append((info["main"] + 0x40, info["path_str"][0]))  # main refers to src/lib.rs too
    monkeypatch.setattr(origin_module, "MAX_FILES", 1)
    # a failed read of the function list makes the function counts lower bounds
    monkeypatch.setattr(type(view), "functions", property(lambda self: (_ for _ in ()).throw(RuntimeError("x"))))
    analysis = adapter.analyze(view)
    assert lower_bounds(analysis).functions
    warned = [w for w in analysis.warnings if "refer to more than" in w]
    assert len(warned) == 1 and warned[0].startswith("at least 1 functions")


# 4. values across a region boundary


def _pair(target, length, ps=8):
    return target.to_bytes(ps, "little") + length.to_bytes(ps, "little")


@pytest.mark.parametrize("second", [KIND_DATA, KIND_RELRO])
def test_the_finding_a_pair_across_a_region_split_is_found(second):
    rodata = Region(0x1000, b"hello world!", "r", KIND_RODATA)
    blob = bytes(0x40) + _pair(0x1000, 12) + bytes(0x38)
    split = 0x48  # the pair at 0x2040 crosses the split at 0x2048
    image = Image([rodata, Region(0x2000, blob[:split], "a", KIND_RELRO), Region(0x2000 + split, blob[split:], "b",
                                                                                     second)])
    found = scan(image, ScanOptions(min_length=2, max_length=64))
    assert [(s.address, s.text) for s in found.strings] == [(0x2040, "hello world!")]
    assert found.strings[0].static == (second == KIND_RELRO)  # the weakest region holding it decides


@pytest.mark.parametrize("seed", range(40))
def test_property_splitting_a_region_never_changes_the_slices_found(seed):
    rng = random.Random(seed)
    text = b"src/main.rs" + b"library/core/src/x.rs" + b"hello"
    rodata = Region(0x1000, text, "r", KIND_RODATA)
    slots = bytearray(0x200)
    for at in rng.sample(range(0, 0x200 - 24, 8), 8):
        start, length = rng.choice([(0x1000, 11), (0x100B, 21), (0x1020, 5)])
        slots[at:at + 16] = _pair(start, length)
        slots[at + 16:at + 24] = rng.choice([(7).to_bytes(4, "little") + (3).to_bytes(4, "little"), bytes(8)])
    whole = Image([rodata, Region(0x2000, bytes(slots), "d", KIND_RELRO)])
    cuts = sorted(rng.sample(range(1, 0x200), rng.randint(1, 6)))
    pieces = [Region(0x2000 + lo, bytes(slots[lo:hi]), f"d{n}", KIND_RELRO)
              for n, (lo, hi) in enumerate(zip([0] + cuts, cuts + [0x200]))]
    split = Image([rodata] + pieces)
    options = ScanOptions(min_length=2, max_length=64)
    a, b = scan(whole, options), scan(split, options)
    assert [(s.address, s.target, s.length, s.static) for s in a.strings] == \
        [(s.address, s.target, s.length, s.static) for s in b.strings]
    la, lb = match_locations(whole, a), match_locations(split, b)
    assert [(x.address, x.line, x.column, x.static) for x in la.locations] == \
        [(x.address, x.line, x.column, x.static) for x in lb.locations]


def test_a_value_across_a_gap_is_not_read():
    image = Image([Region(0x2000, bytes(8), "a", KIND_RELRO), Region(0x2010, bytes(8), "b", KIND_RELRO)])
    assert image.read_across(0x2004, 8) is None and not image.is_static(0x2004, 8)
    assert image.read_across(0x2000, -1) is None and image.read_across(0x1000, 1) is None
    joined = Image([Region(0x2000, b"ab", "a", KIND_RODATA), Region(0x2002, b"cd", "b", KIND_DATA)])
    assert joined.read_across(0x2001, 2) == (b"bc", KIND_DATA) and not joined.is_static(0x2001, 2)
    assert joined.is_static(0x2000, 2)
