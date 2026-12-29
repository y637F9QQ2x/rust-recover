"""Invariant: the line and column bytes of a panic location carry no second reading that is also kept.

A ``core::panic::Location`` record is ``file: &str`` followed by 8 line and column bytes.  When an accepted
``&str`` pair starts at any pointer-aligned slot among those bytes (on 32-bit images also the column slot),
when one of their pointer-sized words points into a data region, or when the text bytes of an accepted slice
overlap them, the same bytes have two readings.  Neither may then be a fact on its own: the record is not
reported (it is counted in ``LocationResult.ambiguous``), whatever the address order.  At plan level: no two
certain data variables of a plan overlap.
"""

from __future__ import annotations

import random

import pytest

from rust_recover.core.image import KIND_RODATA, Image, Region
from rust_recover.core.location import LINE_COLUMN_BYTES, match_locations, pointer_like, record_size, text_cover
from rust_recover.core.plan import VAR_BYTES, VAR_LOCATION, VAR_STR, PlanOptions, build_plan
from rust_recover.core.strslice import scan
from rustimage import Builder


def _size(op, ps):
    if op.kind == VAR_LOCATION:
        return record_size(ps)
    if op.kind == VAR_STR:
        return 2 * ps
    assert op.kind == VAR_BYTES
    return op.length


def _assert_no_certain_overlap(strings, locations, ps):
    plan = build_plan(strings, locations, {}, {}, PlanOptions())
    certain = sorted((op.address, op.address + _size(op, ps), op.kind) for op in plan.data_vars if op.static)
    for (start, end, kind), (next_start, _, next_kind) in zip(certain, certain[1:]):
        assert next_start >= end, f"certain {kind} at {start:#x} overlaps certain {next_kind} at {next_start:#x}"


def _assert_locations_have_one_reading(img, strings, locations):
    ps = img.pointer_size
    cover = text_cover(strings)
    for loc in locations.locations:
        tail = loc.address + 2 * ps
        assert not pointer_like(img, strings, tail, cover)
        for offset in range(0, LINE_COLUMN_BYTES, ps):
            assert strings.at(tail + offset) is None


def test_the_finding_32_bit_column_slot_pair_based_at_zero():
    """The reported case: a 32-bit image based at 0, a pair accepted at the column slot of a record."""
    blob = bytearray(0x800)
    blob[0x100:0x10b] = b"src/main.rs"
    blob[0x60:0x6d] = b"hello world!!"
    for offset, value in ((0x400, 0x100), (0x404, 11), (0x408, 5000), (0x40c, 0x60), (0x410, 13)):
        blob[offset:offset + 4] = value.to_bytes(4, "little")
    img = Image([Region(0, bytes(blob), ".rodata")], pointer_size=4)
    strings = scan(img)
    assert strings.at(0x40c) is not None and strings.at(0x40c).text == "hello world!!"  # precondition
    locations = match_locations(img, strings)
    assert locations.at(0x400) is None and locations.ambiguous == 1
    assert all(not loc.certain for loc in locations.locations if loc.address == 0x400)
    _assert_no_certain_overlap(strings, locations, 4)


@pytest.mark.parametrize("ps, slot", [(ps, slot) for ps in (4, 8) for slot in range(0, LINE_COLUMN_BYTES, ps)])
def test_a_pair_at_every_pointer_aligned_slot_of_the_line_and_column(ps, slot):
    # rodata low enough that a pointer passes as a column on 32-bit, and as line + column 1 on 64-bit
    rodata = 0x1000 if ps == 4 else 0x1_0000_1000
    b = Builder(ps, rodata=rodata, data=rodata + 0x8000)
    record, _ = b.str_pair("src/lib.rs")
    if slot:
        b.u32(77)  # line; the pair starts at the column
    b.pair(b.string("text that follows"), len("text that follows"))
    b.filler(2)
    img = b.image()
    strings = scan(img)
    assert strings.at(record + 2 * ps + slot) is not None  # precondition: the pair is accepted there
    locations = match_locations(img, strings)
    assert locations.at(record) is None
    _assert_locations_have_one_reading(img, strings, locations)
    _assert_no_certain_overlap(strings, locations, ps)


def test_text_that_overlaps_the_line_bytes_demotes_the_record():
    """A short printable string whose bytes are the record's line (the second, contrived finding)."""
    b = Builder(8, rodata=0x400000, data=0x600000, data_kind=KIND_RODATA)  # text lies in read-only data
    record, _ = b.str_pair("src/lib.rs")
    b.u32(0x202020)  # line 2105376, whose low bytes read as "   "
    b.u32(7)
    b.filler()
    b.pair(record + 16, 3)
    b.filler()
    img = b.image()
    strings = scan(img)
    assert [s.text for s in strings.strings if s.target == record + 16] == ["   "]  # precondition
    locations = match_locations(img, strings)
    assert locations.at(record) is None and locations.ambiguous == 1
    _assert_no_certain_overlap(strings, locations, 8)


def test_a_genuine_record_is_still_reported():
    for ps in (4, 8):
        b = Builder(ps)
        record = b.location("src/lib.rs", 120, 9)
        b.filler()
        img = b.image()
        strings = scan(img)
        locations = match_locations(img, strings)
        assert locations.at(record) is not None and locations.at(record).certain and locations.ambiguous == 0


def test_text_cover_merges_and_queries():
    from rust_recover.core.location import _covers
    b = Builder(8)
    b.str_pair("abcdef")
    b.str_pair("cdefgh")  # distinct text, separate range
    img = b.image()
    cover = text_cover(scan(img))
    starts, ends = cover
    assert starts == sorted(starts) and all(s < e for s, e in zip(starts, ends))
    assert all(e < s for e, s in zip(ends, starts[1:]))  # merged: no two ranges touch
    assert _covers(cover, starts[0], 1) and not _covers(cover, ends[-1], 8)
    assert not _covers(cover, starts[0] - 8, 8) and _covers(cover, starts[0] - 7, 8)
    assert text_cover(scan(Builder(8).image())) == ([], [])


@pytest.mark.parametrize("seed", range(120))
def test_property_no_two_certain_data_variables_overlap(seed):
    rng = random.Random(seed)
    ps = rng.choice((4, 8))
    base = rng.choice((0x0, 0x100, 0x1000, 0x400000) if ps == 4 else (0x1000, 0x400000, 0x1_0000_1000))
    blob = bytearray(rng.choice((0x400, 0x800)))
    texts = ["src/main.rs", "src/lib.rs", "hello world!!", "abc", "  ", "core/src/x.rs"]
    placed = []
    cursor = 0x40
    for text in texts:
        blob[cursor:cursor + len(text)] = text.encode()
        placed.append((base + cursor, len(text)))
        cursor += len(text) + rng.randrange(1, 9)
    slot = (cursor + ps - 1) // ps * ps
    while slot + ps <= len(blob):
        choice = rng.randrange(6)
        if choice <= 1:
            target, length = rng.choice(placed)
            value = target if choice == 0 else length
        elif choice == 2:
            value = rng.randrange(1, 5000)
        elif choice == 3:
            value = (rng.randrange(1, 300) << 32 | rng.randrange(1, 5000)) if ps == 8 else rng.randrange(1, 300)
        elif choice == 4:
            value = int.from_bytes(b"  \x00\x00", "little") if ps == 4 else 0x2020
        else:
            value = 0
        blob[slot:slot + ps] = value.to_bytes(ps, "little")
        slot += ps
    img = Image([Region(base, bytes(blob), ".rodata")], pointer_size=ps)
    strings = scan(img)
    locations = match_locations(img, strings)
    _assert_locations_have_one_reading(img, strings, locations)
    _assert_no_certain_overlap(strings, locations, ps)
    # order of reads never decides: the same bytes scanned twice give the same facts
    again = match_locations(img, scan(img))
    assert again.locations == locations.locations and again.ambiguous == locations.ambiguous
