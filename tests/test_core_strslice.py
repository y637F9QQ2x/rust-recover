from __future__ import annotations

import os
import time

import pytest

from rust_recover.core import strslice
from rust_recover.core.errors import Cancelled, ParseError
from rust_recover.core.image import KIND_DATA, KIND_RODATA, Image, Region
from rust_recover.core.strslice import ScanOptions, decode_text, scan
from rustimage import DATA, RODATA, Builder, sample


def test_sample_strings():
    builder, info = sample()
    result = scan(builder.image())
    texts = {s.address: s.text for s in result.strings}
    assert texts[info["hello"][0]] == "Hello, world!\n"
    assert texts[info["loc_main"]] == "src/main.rs"
    assert texts[info["path_str"][0]] == "src/lib.rs"
    assert len(result.strings) == 10 and not result.capped
    assert result.shared == 1  # the two src/main.rs locations share one file string
    assert result.overlapping == 0 and result.rejected_pair_overlap == 0
    assert result.at(info["hello"][0]).target == info["hello"][1]
    assert result.at(12345) is None
    assert len([s for s in result.strings if s.define_bytes]) == 9
    assert result.scanned_bytes > 0


@pytest.mark.parametrize("pointer_size, little", [(8, True), (4, True), (8, False), (4, False)])
def test_pointer_sizes_and_byte_orders(pointer_size, little):
    b = Builder(pointer_size, little)
    pair, target = b.str_pair("h\u00e9llo w\u00f6rld")
    result = scan(b.image())
    assert [(s.address, s.target, s.text) for s in result.strings] == [(pair, target, "h\u00e9llo w\u00f6rld")]
    assert result.strings[0].length == len("h\u00e9llo w\u00f6rld".encode())


def test_edge_cases_are_rejected():
    b = Builder()
    good = b.string("abcdef")
    bad_utf8 = b.raw_rodata(b"\xff\xfe")
    nul = b.raw_rodata(b"bad\x00nul")
    ctl = b.raw_rodata(b"ctl\x01x")
    b.pair(good, 6)  # the one good slice
    b.pair(good, 0)  # length 0
    b.pair(good, 1)  # below the minimum length
    b.pair(RODATA + len(b.rodata) - 2, 4)  # crosses the section end
    b.pair(bad_utf8, 2)  # invalid UTF-8
    b.pair(nul, 7)  # contains NUL
    b.pair(ctl, 5)  # control character
    b.pair(DATA, 8)  # target in writable data
    b.pair(0x99999999, 4)  # target outside every region
    b.pair(good, 5000)  # longer than the maximum
    result = scan(b.image())
    assert [(s.target, s.length) for s in result.strings] == [(good, 6)]


def test_overlapping_and_shared_bytes():
    b = Builder()
    base = b.string("hello world")
    first = b.pair(base, 11)
    inner = b.pair(base + 6, 5)  # "world", inside "hello world"
    again = b.pair(base, 11)  # the same bytes again
    result = scan(b.image())
    flags = {s.address: s.define_bytes for s in result.strings}
    assert flags == {first: True, inner: False, again: False}
    assert result.overlapping == 1 and result.shared == 1


def test_string_bytes_overlapping_a_pair_are_rejected():
    base = 0x41414000
    blob = bytearray(b"z" * 0x200)
    # pair A at base+0x100: pointer 0x41414141 (the bytes "AAAA") and length 4: a valid slice of "zzzz"
    blob[0x100:0x108] = (0x41414141).to_bytes(4, "little") + (4).to_bytes(4, "little")
    # pair B at base+0x108 points at pair A's pointer bytes, which read as the text "AAAA"
    blob[0x108:0x110] = (base + 0x100).to_bytes(4, "little") + (4).to_bytes(4, "little")
    img = Image([Region(base, bytes(blob), "ro", KIND_RODATA)], pointer_size=4)
    result = scan(img, ScanOptions(min_length=1))
    assert [(s.address, s.text) for s in result.strings] == [(base + 0x100, "zzzz")]
    assert result.rejected_pair_overlap == 1


def test_caps_and_options():
    b = Builder()
    for i in range(10):
        b.str_pair(f"string number {i}")
    capped = scan(b.image(), ScanOptions(max_results=3))
    assert len(capped.strings) == 3 and capped.capped
    assert scan(b.image(), ScanOptions(max_results=0)).strings == ()
    for bad in (ScanOptions(min_length=0), ScanOptions(min_length=5, max_length=4),
                ScanOptions(max_length=strslice.MAX_LENGTH_LIMIT + 1), ScanOptions(max_results=-1),
                ScanOptions(min_length="2")):  # type: ignore[arg-type]
        with pytest.raises(ParseError):
            scan(b.image(), bad)
    with pytest.raises(ParseError):
        scan("image")  # type: ignore[arg-type]


def test_cancel_and_progress(monkeypatch):
    b, _ = sample()
    messages = []
    scan(b.image(), progress=messages.append)
    assert messages and all("string slices" in m for m in messages)
    with pytest.raises(Cancelled):
        scan(b.image(), cancelled=lambda: True)
    monkeypatch.setattr(strslice, "CHECK_EVERY", 1)
    calls = []

    def later():
        calls.append(1)
        return len(calls) > 3
    with pytest.raises(Cancelled):
        scan(b.image(), cancelled=later)


def test_block_boundaries(monkeypatch):
    monkeypatch.setattr(strslice, "BLOCK", 3)
    b = Builder()
    pairs = [b.str_pair(f"value {i}")[0] for i in range(7)]
    b.filler()
    pairs.append(b.str_pair("last one")[0])
    assert [s.address for s in scan(b.image()).strings] == pairs


@pytest.mark.parametrize("data, text", [
    (b"plain", "plain"), (b"tab\tnl\ncr\r", "tab\tnl\ncr\r"), ("\u65e5\u672c".encode(), "\u65e5\u672c"),
    (b"", None), (b"a\x00b", None), (b"\xc3", None), (b"bell\x07", None), ("\u200b".encode(), None),
])
def test_decode_text(data, text):
    assert decode_text(data) == text


def test_large_region_is_scanned_in_blocks():
    """Functional: a 4 MiB data region with a pair every 4 KiB; the timing is only checked with RUST_RECOVER_PERF."""
    rodata = b"x" * 64
    data = bytearray(4 << 20)
    for offset in range(0, len(data), 4096):
        data[offset:offset + 16] = (0x1000).to_bytes(8, "little") + (64).to_bytes(8, "little")
    img = Image([Region(0x1000, rodata), Region(0x100000, bytes(data), "d", KIND_DATA)])
    started = time.perf_counter()
    result = scan(img)
    elapsed = time.perf_counter() - started
    assert len(result.strings) == 1024 and result.shared == 1023
    if os.environ.get("RUST_RECOVER_PERF"):
        assert elapsed < 10.0


# memory bound of the decoded text


def _distinct_texts(result):
    return {id(s.text): s.text for s in result.strings + result.rejected}.values()


def test_pairs_to_the_same_bytes_share_one_text():
    """The inspection repro, scaled down: many pairs to one long text keep one decoded copy."""
    data = b"".join((0x1000).to_bytes(8, "little") + (4096).to_bytes(8, "little") for _ in range(5000))
    img = Image([Region(0x1000, b"A" * 4096), Region(0x100000, data, "d", KIND_DATA)])
    result = scan(img)
    assert len(result.strings) == 5000 and not result.capped and not result.text_capped
    assert len({id(s.text) for s in result.strings}) == 1
    assert result.shared == 4999


def test_failed_decodes_are_remembered(monkeypatch):
    calls = []
    original = strslice.decode_text

    def counting(data):
        calls.append(len(data))
        return original(data)
    monkeypatch.setattr(strslice, "decode_text", counting)
    data = b"".join((0x1000).to_bytes(8, "little") + (64).to_bytes(8, "little") for _ in range(1000))
    img = Image([Region(0x1000, b"\xff" * 64), Region(0x100000, data, "d", KIND_DATA)])
    assert scan(img).strings == () and len(calls) == 1
    # a full memory of failures is cleared and the scan goes on
    monkeypatch.setattr(strslice, "MAX_FAILED_CACHE", 1)
    calls.clear()
    data = b"".join(t.to_bytes(8, "little") + (16).to_bytes(8, "little") for t in (0x1000, 0x1010) * 4)
    img = Image([Region(0x1000, b"\xff" * 64), Region(0x100000, data, "d", KIND_DATA)])
    assert scan(img).strings == () and len(calls) == 8


def test_text_memory_cap_stops_the_scan(monkeypatch):
    """Distinct overlapping slices of one text: the kept text stays under the cap, and the cut is reported."""
    monkeypatch.setattr(strslice, "MAX_TEXT_MEMORY", 64 * 1024)
    rodata = b"B" * 8192
    data = b"".join((0x1000 + k).to_bytes(8, "little") + (4096).to_bytes(8, "little") for k in range(2000))
    img = Image([Region(0x1000, rodata), Region(0x100000, data, "d", KIND_DATA)])
    result = scan(img)
    assert result.capped and result.text_capped
    assert 0 < len(result.strings) < 2000
    assert sum(strslice.sys.getsizeof(t) for t in _distinct_texts(result)) <= 64 * 1024


def test_property_decoded_text_memory_is_bounded(monkeypatch):
    """Seeded random images: the distinct decoded text never exceeds MAX_TEXT_MEMORY."""
    import random
    rng = random.Random(1228)
    limit = 16 * 1024
    monkeypatch.setattr(strslice, "MAX_TEXT_MEMORY", limit)
    for _ in range(60):
        rodata = bytes(rng.choice(b"abc \xc3\xa9\xe6\x97\xa5") for _ in range(rng.randrange(64, 4096)))
        pairs = bytearray()
        for _ in range(rng.randrange(1, 400)):
            target = 0x1000 + rng.randrange(0, len(rodata))
            pairs += target.to_bytes(8, "little") + rng.randrange(1, 2048).to_bytes(8, "little")
        img = Image([Region(0x1000, rodata), Region(0x100000, bytes(pairs), "d", KIND_DATA)])
        result = scan(img, ScanOptions(min_length=1))
        assert sum(strslice.sys.getsizeof(t) for t in _distinct_texts(result)) <= limit
        if not result.text_capped:
            assert not result.capped


# every slot is a pair start


def _small_pointer_image():
    """Slots [0x1008][0xC][4] at 0x2000 (pointer size 4).

    Pair A at 0x2000 points at 12 bytes ending in the pointer bytes of pair P (so A is rejected);
    the slot after it starts pair B, ``(0xC, 4)``, a valid slice of the region at address 0.
    """
    low = Region(0, b"z" * 0x20, "low", KIND_RODATA)
    text = b"z" * 0x10 + (0x41414141).to_bytes(4, "little") + (4).to_bytes(4, "little")
    rodata = Region(0x1000, text, "ro", KIND_RODATA)
    high = Region(0x41414000, b"y" * 0x200, "high", KIND_RODATA)
    data = Region(0x2000, (0x1008).to_bytes(4, "little") + (0xC).to_bytes(4, "little") + (4).to_bytes(4, "little"),
                  "d", KIND_DATA)
    return Image([low, rodata, data, high], pointer_size=4)


def test_a_rejected_candidate_does_not_hide_the_next_slot():
    result = scan(_small_pointer_image())
    assert [(s.address, s.target, s.text) for s in result.strings] == [
        (0x1010, 0x41414141, "yyyy"), (0x2004, 0xC, "zzzz")]
    assert result.rejected_pair_overlap == 1
    assert [(r.address, r.target, r.length) for r in result.rejected] == [(0x2000, 0x1008, 12)]
    assert result.alternate_pairs == 0


def test_alternate_parse_of_an_accepted_pair_is_counted():
    low = Region(0, b"z" * 0x20, "low", KIND_RODATA)
    rodata = Region(0x1000, b"w" * 0x40, "ro", KIND_RODATA)
    data = Region(0x2000, (0x1000).to_bytes(4, "little") + (0xC).to_bytes(4, "little") + (4).to_bytes(4, "little"),
                  "d", KIND_DATA)
    result = scan(Image([low, rodata, data], pointer_size=4))
    assert [(s.address, s.text) for s in result.strings] == [(0x2000, "w" * 12)]
    assert result.alternate_pairs == 1 and result.rejected_pair_overlap == 0


# bounded decode work


def _long_failing_image(count, length=1 << 16, nul_every=1 << 16):
    """``count`` pairs (RO + i, ``length``) over text with a NUL every ``nul_every`` bytes: every decode fails late."""
    chunk = b"a" * (nul_every - 1) + b"\x00"
    rodata = chunk * (2 * length // nul_every + 1)
    data = b"".join((0x1000 + i).to_bytes(8, "little") + length.to_bytes(8, "little") for i in range(count))
    return Image([Region(0x1000, rodata), Region(0x10000000, data, "d", KIND_DATA)])


def test_decode_work_cap_stops_the_scan():
    img = _long_failing_image(400)
    limit = 4 << 20
    result = scan(img, ScanOptions(1, 1 << 16, 200_000), max_decode_work=limit)
    assert result.capped and result.decode_capped and not result.text_capped
    assert result.examined_bytes <= limit
    free = scan(img, ScanOptions(1, 1 << 16, 200_000))
    assert not free.decode_capped and not free.capped and free.strings == ()
    assert free.examined_bytes > limit


def test_nul_search_stops_at_the_first_nul():
    """A candidate failing on an early NUL costs the bytes up to it, not its whole length."""
    rodata = b"ab\x00" + b"c" * 5000
    data = (0x1000).to_bytes(8, "little") + (4096).to_bytes(8, "little")
    img = Image([Region(0x1000, rodata), Region(0x10000000, data, "d", KIND_DATA)])
    result = scan(img, ScanOptions(1, 4096, 10))
    assert result.strings == () and result.examined_bytes == 3


def test_cancellation_is_polled_by_examined_bytes(monkeypatch):
    """Long candidates are polled every CHECK_WORK examined bytes, not only every CHECK_EVERY slots."""
    monkeypatch.setattr(strslice, "CHECK_WORK", 1 << 18)
    img = _long_failing_image(64)
    polls = []

    def cancelled():
        polls.append(1)
        return len(polls) > 3
    with pytest.raises(Cancelled):
        scan(img, ScanOptions(1, 1 << 16, 200_000), cancelled=cancelled)
    assert len(polls) == 4  # far fewer than 64 slots between checks: the work poll fired


@pytest.mark.parametrize("bad", [0, -1, True, "1", strslice.MAX_DECODE_WORK + 1])
def test_bad_decode_work_limit(bad):
    with pytest.raises(ParseError):
        scan(Image([]), max_decode_work=bad)


def test_property_examined_bytes_are_bounded():
    """Seeded random images and limits: the bytes examined never exceed the limit, and a cut is reported."""
    import random
    rng = random.Random(9091)
    for _ in range(80):
        rodata = bytes(rng.choice(b"ab\x00\xff ") for _ in range(rng.randrange(64, 8192)))
        pairs = bytearray()
        for _ in range(rng.randrange(1, 300)):
            target = 0x1000 + rng.randrange(0, len(rodata))
            pairs += target.to_bytes(8, "little") + rng.randrange(1, 4096).to_bytes(8, "little")
        img = Image([Region(0x1000, rodata), Region(0x100000, bytes(pairs), "d", KIND_DATA)])
        limit = rng.randrange(1, 1 << 16)
        result = scan(img, ScanOptions(min_length=1), max_decode_work=limit)
        assert result.examined_bytes <= limit
        assert result.decode_capped == (result.capped and not result.text_capped and
                                        len(result.strings) < 200_000)
        unbounded = scan(img, ScanOptions(min_length=1))
        if not result.decode_capped:
            assert result.strings == unbounded.strings


# the parse with the most pairs wins


def _pair(a, b):
    return a.to_bytes(8, "little") + b.to_bytes(8, "little")


def test_two_genuine_pairs_never_lose_to_one_straddling_pair():
    # rodata starts below max_length: the shifted reading (L1, P2) decodes too, and the first genuine pair's
    # length points into its own text, so the give-way rule alone would keep only the false middle pair
    ro = bytearray(b"x" * 0x800)
    ro[0x50:0x5a] = b"short-text"
    ro[0x100:0x400] = b"U" * 0x300
    image = Image([Region(0x100, bytes(ro), "ro", KIND_RODATA),
                   Region(0x10000, _pair(0x200, 0x300) + _pair(0x150, 10), "d", KIND_DATA)], pointer_size=8)
    result = scan(image)
    assert [(s.address, s.target, s.length) for s in result.strings] == [(0x10000, 0x200, 0x300),
                                                                         (0x10010, 0x150, 10)]
    assert result.alternate_pairs == 1


def _greedy(usable, ps):
    """The address-order walk with the give-way rule (the previous resolver), as the tie-break reference."""
    gives_way = [False] * len(usable)
    for p in range(len(usable) - 2, -1, -1):
        gives_way[p] = not gives_way[p + 1] and strslice._length_is_pointer(usable[p], usable[p + 1], ps)
    kept, end = [], -1
    for p, item in enumerate(usable):
        if item.address < end or gives_way[p]:
            continue
        kept.append(item)
        end = item.address + 2 * ps
    return kept


def _most_pairs(usable, ps):
    best = 0
    for mask in range(1 << len(usable)):
        chosen = [usable[i] for i in range(len(usable)) if mask >> i & 1]
        if all(b.address >= a.address + 2 * ps for a, b in zip(chosen, chosen[1:])):
            best = max(best, len(chosen))
    return best


@pytest.mark.parametrize("seed", range(300))
def test_selection_holds_the_most_pairs_and_keeps_the_old_choice_on_ties(seed):
    import random
    from rust_recover.core.errors import Poller
    rng = random.Random(seed)
    ps = rng.choice((4, 8))
    usable, slot = [], 0
    for _ in range(rng.randint(0, 11)):
        slot += rng.choice((1, 1, 1, 2, 3))
        usable.append(strslice.RustStr(0x1000 + slot * ps, rng.randint(1, 0x40), rng.randint(1, 0x40), "t"))
    kept = strslice._select_pairs(usable, ps, Poller(None))
    # non-overlapping, in address order, a subset of the candidates
    assert all(b.address >= a.address + 2 * ps for a, b in zip(kept, kept[1:]))
    assert all(item in usable for item in kept)
    assert len(kept) == _most_pairs(usable, ps)
    old = _greedy(usable, ps)
    if len(old) == len(kept):
        assert kept == old


def test_selection_polls_for_cancellation():
    from rust_recover.core.errors import Poller
    usable = [strslice.RustStr(0x1000 + i * 8, 0x10, 0x10, "t") for i in range(4)]
    with pytest.raises(Cancelled):
        strslice._select_pairs(usable, 8, Poller(lambda: True))


def _old_printable(text):
    if text.isprintable():
        return True
    return all(ch.isprintable() or ch in "\t\n\r" for ch in text)


@pytest.mark.parametrize("seed", range(50))
def test_printable_matches_its_definition(seed):
    import random
    rng = random.Random(seed)
    alphabet = "ab \t\n\r\x00\x01\x7f\u00e9\u200b\u2028\ufeff\U0001f600"
    for _ in range(200):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        assert strslice._printable(text) == _old_printable(text)


def test_printable_on_long_rejected_text_is_linear_c_work():
    # functional bound: the result is right for megabyte inputs that fail str.isprintable
    text = ("A" * 4095 + "\x01") * 256
    assert not strslice._printable(text)
    assert strslice._printable(("A" * 4095 + "\n") * 256)
