"""Invariants of the full-sweep findings on tie-decided ``&str`` pairs and shared string bytes.

1. Fact provenance, tie-decided: the give-way rule breaks a tie between two readings of adjacent slots, it does
   not make the pair it keeps a fact.  Every kept pair for which another reading of the same slots holds as
   many pairs is marked ambiguous, whichever tie rule (address order or give-way) chose it.
2. Fact provenance, order of reads: whether the ``char[len]`` bytes that several pairs share are typed as a fact
   depends only on whether some pair naming them is certain, never on which pair lies at the lower address.
3. Parser fuzz: the ELF dynamic-table readers (``dynamic_flags``, ``dynamic_flags_1``, ``relro_applied``) get
   seeded mutation fuzz of at least 2000 rounds and raise only ``ParseError``.
"""

from __future__ import annotations

import itertools
import random
import struct

import pytest

from rust_recover.core import elf, strslice
from rust_recover.core.errors import ParseError, Poller
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, Image, Region
from rust_recover.core.location import LocationResult
from rust_recover.core.plan import VAR_BYTES, PlanOptions, build_plan
from rust_recover.core.provenance import AMBIGUOUS_PAIR_NOTE, AMBIGUOUS_PREFIX
from rust_recover.core.strslice import RustStr, ScanOptions, scan
from rustimage import elf_headers

FUZZ_ROUNDS = 2000


# 1. give-way ties


def _finding_image(first_word: int) -> Image:
    words = [first_word, 0x120, 0x10, 0xFFFFFFFFFFFF]
    data = b"".join(struct.pack("<Q", w) for w in words)
    return Image([Region(0, b"A" * 0x1000, ".rodata", KIND_RODATA), Region(0x10000, data, ".data.rel.ro", KIND_RELRO)],
                 pointer_size=8)


def test_the_finding_a_pair_kept_by_the_give_way_rule_is_marked_ambiguous():
    result = scan(_finding_image(0x100))
    pair = result.at(0x10008)
    assert pair is not None and (pair.target, pair.length) == (0x120, 0x10)
    assert result.at(0x10000) is None and result.alternate_pairs == 1
    assert pair.static and pair.ambiguous and not pair.certain
    assert pair.ambiguity() == AMBIGUOUS_PAIR_NOTE and result.ambiguous_pairs == 1
    plan = build_plan(result, LocationResult(), {}, {}, PlanOptions(comment_strings=True))
    assert plan.data_vars and all(not op.static for op in plan.data_vars)
    assert all(AMBIGUOUS_PREFIX in op.text and AMBIGUOUS_PAIR_NOTE in op.text for op in plan.comments)


def test_the_same_tie_decided_by_address_order_is_marked_too():
    result = scan(_finding_image(0x200))  # 0x200 > 0x100: the give-way rule does not apply
    kept = [s for s in result.strings]
    assert len(kept) == 1 and kept[0].ambiguous and result.ambiguous_pairs == 1


def _readings(items, ps):
    """Every reading (set of indices of non-overlapping candidates) that holds the most pairs."""
    for size in range(len(items), -1, -1):
        found = [set(c) for c in itertools.combinations(range(len(items)), size)
                 if all(items[b].address >= items[a].address + 2 * ps for a, b in zip(c, c[1:]))]
        if found:
            return found
    return [set()]  # pragma: no cover - the empty reading always exists


def _chain(rng: random.Random, ps: int):
    items, slot = [], 0
    for _ in range(rng.randint(0, 9)):
        slot += rng.choice((1, 1, 1, 1, 2, 3))
        length = rng.randint(1, 0x40)
        # often a "pointer" that passes as the length before it (0 < target <= length): the give-way rule applies
        target = rng.randint(1, length) if rng.random() < 0.6 else 0x100000
        items.append(RustStr(0x1000 + slot * ps, target, length, "t"))
    return items


@pytest.mark.parametrize("seed", range(300))
def test_property_a_kept_pair_is_unmarked_only_when_no_equally_good_reading_skips_it(seed):
    """For every kept pair: it is marked ambiguous exactly when a reading that agrees with the kept choices
    before it (apart from the one candidate that conflicts with it) holds as many pairs without it.  So neither
    address order nor the give-way rule turns a tie into a fact."""
    rng = random.Random(seed)
    ps = rng.choice((4, 8))
    usable = _chain(rng, ps)
    marked: set = set()
    kept = strslice._select_pairs(usable, ps, Poller(None), marked)
    index_of = {item.address: i for i, item in enumerate(usable)}
    readings = _readings(usable, ps)
    chosen = {index_of[item.address] for item in kept}
    assert chosen in readings
    assert marked <= {item.address for item in kept}
    for item in kept:
        i = index_of[item.address]
        conflicting = {j for j in range(i) if usable[i].address < usable[j].address + 2 * ps}
        prefix = {j for j in chosen if j < i} - conflicting
        compatible = [r for r in readings if {j for j in r if j < i} - conflicting == prefix]
        without = [r for r in compatible if i not in r]
        assert (item.address in marked) == bool(without), (seed, i, chosen, without)


def test_property_runs_exercise_the_give_way_rule():
    """The randomized chains above do reach the give-way branch (the property is not vacuous)."""
    hits = 0
    for seed in range(300):
        rng = random.Random(seed)
        ps = rng.choice((4, 8))
        usable = _chain(rng, ps)
        marked: set = set()
        kept = strslice._select_pairs(usable, ps, Poller(None), marked)
        kept_addresses = {k.address for k in kept}
        for a, b in zip(usable, usable[1:]):
            if strslice._length_is_pointer(a, b, ps) and a.address not in kept_addresses and \
                    b.address in kept_addresses and b.address in marked:
                hits += 1
    assert hits > 10


# 2. shared bytes


def _shared_image(writable_at: int, static_at: int) -> Image:
    text = b"hello world"
    pair = struct.pack("<QQ", 0x10000, len(text))
    regions = [Region(0x10000, text + b"\x00" * 5, ".rodata", KIND_RODATA)]
    regions.append(Region(writable_at, pair, ".data", KIND_DATA))
    regions.append(Region(static_at, pair, ".data.rel.ro", KIND_RELRO))
    return Image(sorted(regions, key=lambda r: r.start), pointer_size=8)


def _bytes_static(result) -> bool:
    plan = build_plan(result, LocationResult(), {}, {}, PlanOptions())
    (op,) = [op for op in plan.data_vars if op.kind == VAR_BYTES]
    return op.static


def test_the_finding_shared_bytes_are_a_fact_whatever_the_address_order_of_their_pairs():
    low_writable = scan(_shared_image(0x20000, 0x30000))
    low_static = scan(_shared_image(0x30000, 0x20000))
    for result in (low_writable, low_static):
        assert len(result.strings) == 2 and result.shared == 1
        assert sum(s.define_bytes for s in result.strings) == 1
        assert _bytes_static(result) is True


@pytest.mark.parametrize("seed", range(200))
def test_property_permuting_pair_addresses_never_changes_the_bytes_fact(seed):
    """Pairs sharing the same bytes, some in writable data: whichever of them lies at the lower address, the
    bytes op is static exactly when one of them is certain."""
    rng = random.Random(seed)
    ps = 8
    statics = [rng.random() < 0.5 for _ in range(rng.randint(1, 5))]
    seen = set()
    for _ in range(6):
        rng.shuffle(statics)
        found = [RustStr(0x1000 + 4 * ps * n, 0x100000, 0x10, "t", True, static) for n, static in enumerate(statics)]
        result = strslice._resolve(found, ps, False, 0, False)
        assert sum(s.define_bytes for s in result.strings) == 1
        seen.add(_bytes_static(result))
    assert seen == {any(statics)}


@pytest.mark.parametrize("seed", range(200))
def test_property_the_bytes_owner_is_certain_whenever_a_sharing_pair_is(seed):
    """End to end through the selection: shared pairs in adjacent-slot runs (some ambiguous by a tie) and in
    writable or static data, in random address order; the bytes op is static exactly when some kept pair
    sharing the bytes is certain."""
    rng = random.Random(seed)
    ps = rng.choice((4, 8))
    found, slot = [], 0
    for _ in range(rng.randint(1, 8)):
        slot += rng.choice((1, 2, 3))
        found.append(RustStr(0x1000 + slot * ps, 0x100000, 0x10, "t", True, rng.random() < 0.5))
    result = strslice._resolve(found, ps, False, 0, False)
    assert sum(s.define_bytes for s in result.strings) == 1
    assert _bytes_static(result) == any(s.certain for s in result.strings)


# 3. ELF dynamic-table fuzz


def _mutate(rng: random.Random, blob: bytes) -> bytes:
    data = bytearray(blob)
    choice = rng.randrange(4)
    if choice == 0 and data:
        for _ in range(rng.randint(1, 8)):
            data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
    elif choice == 1:
        del data[rng.randrange(len(data) + 1):]
    elif choice == 2 and len(data) >= 8:
        at = rng.randrange(0, len(data) - 7)
        data[at:at + 8] = rng.choice((0, 1, elf.DF_1_PIE, (1 << 64) - 1, rng.randrange(1 << 64))).to_bytes(8, "little")
    else:
        at = rng.randrange(len(data) + 1)
        data[at:at] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 24)))
    return bytes(data)


def test_dynamic_table_readers_on_mutated_input():
    rng = random.Random(20261229)
    known = 0
    for round_ in range(FUZZ_ROUNDS):
        ps = 8 if round_ % 2 else 4
        head = elf_headers(ps, True, [(0, 0x4000)], [(0x2000, 0x2000)], interp=rng.random() < 0.3,
                           e_type=elf.ET_DYN, dynamic=(0x800, 0x40))
        fmt = "<QQ" if ps == 8 else "<II"
        entries = [(rng.choice((elf.DT_FLAGS_1, 5, 6, 0x6FFFFEF5)), rng.randrange(1 << 16))
                   for _ in range(rng.randint(0, 6))]
        table = b"".join(struct.pack(fmt, t, v) for t, v in entries) + struct.pack(fmt, elf.DT_NULL, 0)
        head, table = (_mutate(rng, head), table) if rng.random() < 0.5 else (head, _mutate(rng, table))
        try:
            flags = elf.dynamic_flags(head, table, declared_size=rng.choice((None, len(table), 1 << 30)))
            assert flags.value is None or flags.value >= 0
            assert flags.unknown in ("", elf.UNKNOWN_CAPPED, elf.UNKNOWN_TRUNCATED, elf.UNKNOWN_CONFLICT)
            assert (flags.value is None) == bool(flags.unknown)
            assert list(flags.values) == sorted(set(flags.values))
            assert elf.dynamic_flags_1(head, table) == flags.value
        except ParseError:
            continue
        try:
            headers = elf.program_headers(head)
        except ParseError:
            continue
        assert elf.relro_applied(headers, flags.value) in (True, False)
        known += 1
    assert known >= FUZZ_ROUNDS // 4


def test_relro_applied_rejects_anything_but_program_headers():
    with pytest.raises(ParseError):
        elf.relro_applied(object(), 0)
