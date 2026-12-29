from __future__ import annotations

import pytest

from rust_recover.core.errors import Cancelled, ParseError
from rust_recover.core.image import Image, Region
from rust_recover.core.location import MAX_COLUMN, MAX_LINE, match_locations, record_size
from rust_recover.core.strslice import ScanResult, scan
from rustimage import MAIN, STD_OPTION, Builder, sample


def test_sample_locations():
    builder, info = sample()
    img = builder.image()
    result = match_locations(img, scan(img))
    by_address = {loc.address: loc for loc in result.locations}
    main = by_address[info["loc_main"]]
    assert (main.file, main.line, main.column) == (MAIN, 10, 5)
    assert main.text() == "src/main.rs:10:5"
    assert by_address[info["loc_option"]].file == STD_OPTION
    assert len(result.locations) == 7 and not result.capped
    assert info["path_str"][0] not in by_address  # a path string not followed by line and column
    assert result.at(info["loc_serde"]).line == 1100 and result.at(0) is None
    assert record_size(8) == 24 and record_size(4) == 16


@pytest.mark.parametrize("pointer_size, little", [(4, True), (8, False), (4, False)])
def test_other_layouts(pointer_size, little):
    b = Builder(pointer_size, little)
    address = b.location("src/lib.rs", 77, 3)
    img = b.image()
    [loc] = match_locations(img, scan(img)).locations
    assert (loc.address, loc.line, loc.column) == (address, 77, 3)


@pytest.mark.parametrize("line, column", [(0, 5), (5, 0), (MAX_LINE + 1, 1), (1, MAX_COLUMN + 1)])
def test_invalid_line_and_column(line, column):
    b = Builder()
    b.location("src/lib.rs", line, column)
    img = b.image()
    assert match_locations(img, scan(img)).locations == ()


def test_non_paths_and_records_cut_by_the_region_end():
    b = Builder()
    b.location("not a path", 1, 1)
    b.str_pair("src/at_end.rs")  # nothing follows: the record would cross the region end
    img = b.image()
    assert match_locations(img, scan(img)).locations == ()


def test_cap_cancel_and_bad_inputs():
    b = Builder()
    for line in range(1, 6):
        b.location(f"src/m{line}.rs", line, 1)
    img = b.image()
    strings = scan(img)
    capped = match_locations(img, strings, max_results=2)
    assert len(capped.locations) == 2 and capped.capped
    with pytest.raises(Cancelled):
        match_locations(img, strings, cancelled=lambda: True)
    with pytest.raises(ParseError):
        match_locations(img, "strings")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        match_locations(img, strings, max_results=-1)
    assert match_locations(Image([Region(0, b"")]), ScanResult()).locations == ()


# a .rs slice followed by a pointer


def test_path_followed_by_a_pointer_on_a_high_64_bit_image_is_ambiguous():
    """Mach-O 64-bit default base: a pointer reads as column 1 and a line that is its offset."""
    b = Builder(8, rodata=0x100004000, data=0x100008000)
    b.str_pair("src/main.rs")
    names, _ = b.str_pair("message")
    b.word(names)
    b.word(1)
    genuine = b.location("src/lib.rs", 12, 9)
    img = b.image()
    result = match_locations(img, scan(img))
    assert [loc.text() for loc in result.locations] == ["src/lib.rs:12:9"]
    assert result.locations[0].address == genuine and result.ambiguous == 1


def test_path_followed_by_a_pointer_on_a_low_32_bit_image_is_ambiguous():
    """PE32 at 0x400000: the pointer itself is the line and the next length the column."""
    b = Builder(4, rodata=0x400000, data=0x500000)
    b.str_pair("src/lib.rs")
    b.str_pair("hello")
    img = b.image()
    result = match_locations(img, scan(img))
    assert result.locations == () and result.ambiguous == 1


def test_path_followed_by_a_data_pointer_that_starts_no_pair_is_ambiguous():
    b = Builder(4, rodata=0x400000, data=0x500000)
    b.str_pair("src/lib.rs")
    b.word(0x500000)  # a pointer into the data itself, followed by a small count
    b.word(3)
    img = b.image()
    result = match_locations(img, scan(img))
    assert result.locations == () and result.ambiguous == 1


def test_property_no_location_reads_as_a_pointer():
    """Seeded random records after .rs paths: every reported location's line/column word is no pointer."""
    import random
    from rust_recover.core.location import pointer_like
    rng = random.Random(4127)
    for _ in range(200):
        ps = rng.choice((4, 8))
        base = rng.choice((0x10000, 0x400000, 0x100004000 if ps == 8 else 0x10000000))
        b = Builder(ps, rodata=base, data=base + 0x8000)
        strings = []
        for k in range(rng.randrange(1, 12)):
            b.str_pair(f"src/m{k}.rs")
            choice = rng.randrange(3)
            if choice == 0:
                b.u32(rng.randrange(1, 5000))
                b.u32(rng.randrange(1, 200))
            elif choice == 1:
                strings.append(b.str_pair(f"text{k}")[0])
            else:
                b.word(base + rng.randrange(0, 0x40))
                b.word(rng.randrange(1, 64))
        img = b.image()
        found = scan(img)
        result = match_locations(img, found)
        for loc in result.locations:
            assert not pointer_like(img, found, loc.address + 2 * ps)
            assert found.at(loc.address + 2 * ps) is None


def test_pointer_like_at_the_region_end():
    from rust_recover.core.location import pointer_like
    img = Image([Region(0x1000, b"\x00" * 4)], pointer_size=8)
    assert not pointer_like(img, ScanResult(), 0x1000)  # fewer than 8 bytes left
