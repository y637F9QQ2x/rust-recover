"""Invariants of the last full-sweep fixes, each asserted for the whole class rather than one call site.

1. Fact provenance, duplicate metadata: duplicate or conflicting ELF entries never widen the proven-static
   set (only the last ``PT_GNU_RELRO`` entry, the one glibc and musl apply, is proven; disagreeing
   ``PT_DYNAMIC`` or ``DT_FLAGS_1`` entries are unknown, so no decision rests on entry order).
2. Fact provenance, ties: a function origin is rendered without a note only when it wins the static
   evidence alone without a tie; a ``&str`` pair kept only by address order is marked ambiguous wherever it
   is rendered (comment, export).
3. No retype on an uncertain inference: a variable resting on an initial value in writable data never
   replaces an existing data variable, not even an auto-discovered one.
4. Bounded: the code references of one analysis have a run-wide cap that says "at least N".
"""

from __future__ import annotations

import itertools
import random
import struct

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import elf, strslice
from rust_recover.core.errors import Poller
from rust_recover.core.origin import assign, rank, vote, winner
from rust_recover.core.plan import PlanOptions, build_plan
from rust_recover.core.location import LocationResult
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, STATIC_TIE_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import ambiguous_counts, finding_counts, to_json
from rust_recover.core.strslice import AMBIGUOUS_PAIR_NOTE, RustStr
from rustimage import elf_headers, sample

LOADS = [(0x1000, 0x10000)]


# 1. duplicate ELF metadata


def _relro_entries_in_order(data):
    """``(vaddr, memsz)`` of every PT_GNU_RELRO entry in header order (independent re-read of the table)."""
    phoff = struct.unpack_from("<Q", data, 0x20)[0]
    size, count = struct.unpack_from("<HH", data, 0x36)
    found = []
    for index in range(count):
        base = phoff + index * size
        if struct.unpack_from("<I", data, base)[0] == elf.PT_GNU_RELRO:
            found.append((struct.unpack_from("<Q", data, base + 0x10)[0], struct.unpack_from("<Q", data, base + 0x28)[0]))
    return found


def test_the_finding_two_relro_headers_prove_only_the_last_range():
    headers = elf.program_headers(elf_headers(8, True, LOADS, [(0x2000, 0x2000), (0x6000, 0x2000)]))
    assert headers.relro == ((0x2000, 0x4000), (0x6000, 0x8000))  # every requested range is still listed
    assert headers.protected == ((0x6000, 0x8000),) and headers.relro_entries == 2
    reversed_order = elf.program_headers(elf_headers(8, True, LOADS, [(0x6000, 0x2000), (0x2000, 0x2000)]))
    assert reversed_order.protected == ((0x2000, 0x4000),)
    # a last entry shorter than a page leaves nothing protected (the loader still replaces the earlier range)
    short_last = elf.program_headers(elf_headers(8, True, LOADS, [(0x2000, 0x2000), (0x6000, 0x10)]))
    assert short_last.relro == ((0x2000, 0x4000),) and short_last.protected == ()


@pytest.mark.parametrize("seed", range(200))
def test_property_duplicate_relro_entries_never_widen_the_proven_set(seed):
    rng = random.Random(seed)
    relro = [(rng.randrange(0x1000, 0x20000, 0x100), rng.randrange(0, 0x6000, 0x80)) for _ in range(rng.randint(0, 6))]
    data = elf_headers(8, True, LOADS, relro)
    headers = elf.program_headers(data)
    in_order = _relro_entries_in_order(data)
    assert headers.relro_entries == len(in_order)
    assert len(headers.protected) <= 1
    if in_order:
        vaddr, memsz = in_order[-1]
        end = (vaddr + memsz) & ~(elf.RELRO_PAGE - 1)
        assert headers.protected == (((vaddr, end),) if end > vaddr else ())
    else:
        assert headers.protected == ()
    # the protected range is always one of the requested ranges: duplicates never add a byte
    assert set(headers.protected) <= set(headers.relro)


def _dynamic(*entries):
    return b"".join(struct.pack("<QQ", tag, value) for tag, value in entries) + struct.pack("<QQ", elf.DT_NULL, 0)


def test_the_finding_conflicting_dt_flags_1_are_unknown_whatever_their_order():
    head = elf_headers(8, True, LOADS, [(0x2000, 0x2000)], interp=False, e_type=elf.ET_DYN, dynamic=(0x800, 0x40))
    headers = elf.program_headers(head)
    for order in ((elf.DF_1_PIE, 0), (0, elf.DF_1_PIE)):
        flags = elf.dynamic_flags_1(head, _dynamic(*((elf.DT_FLAGS_1, value) for value in order)))
        assert flags is None
        assert elf.relro_applied(headers, flags) is False
    # equal duplicates agree, so they are known
    assert elf.dynamic_flags_1(head, _dynamic((elf.DT_FLAGS_1, 0), (elf.DT_FLAGS_1, 0))) == 0
    assert elf.dynamic_flags_1(head, _dynamic((elf.DT_FLAGS_1, elf.DF_1_PIE), (elf.DT_FLAGS_1, elf.DF_1_PIE))) == \
        elf.DF_1_PIE


@pytest.mark.parametrize("seed", range(100))
def test_property_relro_applied_never_depends_on_dynamic_entry_order(seed):
    rng = random.Random(seed)
    head = elf_headers(8, True, LOADS, [(0x2000, 0x2000)], interp=False, e_type=elf.ET_DYN, dynamic=(0x800, 0x40))
    headers = elf.program_headers(head)
    entries = [(elf.DT_FLAGS_1, rng.choice((0, elf.DF_1_PIE, 1))) for _ in range(rng.randint(0, 4))]
    entries += [(rng.choice((5, 6, 0x6FFFFEF5)), rng.randrange(1, 1 << 20)) for _ in range(rng.randint(0, 3))]
    results = set()
    for _ in range(6):
        rng.shuffle(entries)
        results.add(elf.relro_applied(headers, elf.dynamic_flags_1(head, _dynamic(*entries))))
    assert len(results) == 1


def _two_dynamic_headers(first, second):
    data = bytearray(elf_headers(8, True, LOADS, [(0x2000, 0x2000)], interp=False, e_type=elf.ET_DYN,
                                 dynamic=first))
    entry = bytearray(56)
    entry[0:4] = elf.PT_DYNAMIC.to_bytes(4, "little")
    entry[0x08:0x10] = second[0].to_bytes(8, "little")
    entry[0x20:0x28] = second[1].to_bytes(8, "little")
    count = struct.unpack_from("<H", data, 0x38)[0]
    struct.pack_into("<H", data, 0x38, count + 1)
    return bytes(data + entry)


def test_conflicting_pt_dynamic_headers_are_unknown_and_named_in_a_warning():
    agreeing = elf.program_headers(_two_dynamic_headers((0x800, 0x40), (0x800, 0x40)))
    assert agreeing.dynamic == (0x800, 0x40) and not agreeing.dynamic_conflict
    for first, second in (((0x800, 0x40), (0x900, 0x40)), ((0x900, 0x40), (0x800, 0x40))):
        headers = elf.program_headers(_two_dynamic_headers(first, second))
        assert headers.dynamic is None and headers.dynamic_conflict
        assert elf.relro_applied(headers, 0) is False
    warnings = []
    raw = _two_dynamic_headers((0x800, 0x40), (0x900, 0x40))
    parent = bn.BinaryView(raw + bytes(0x1000), view_type="Raw")
    assert adapter._loader_applies_relro(parent, 0, raw[:elf.IDENT_BYTES], elf.program_headers(raw),
                                         warnings.append, "kept writable") is False
    assert len(warnings) == 1 and "PT_DYNAMIC" in warnings[0]


def test_the_adapter_proves_only_the_last_relro_range_with_a_warning():
    sem, flags = bn.SectionSemantics, bn.SegmentFlag
    rw = flags.SegmentReadable | flags.SegmentWritable
    parent = bn.BinaryView(elf_headers(8, True, [(0x1000, 0x8000)], [(0x2000, 0x1000), (0x5000, 0x1000)]),
                           view_type="Raw")
    view = bn.BinaryView(b"x" * 0x8000, start=0x1000, parent_view=parent, segments=[bn.Segment(0x1000, 0x8000, rw)],
                         sections=[bn.Section(".data.rel.ro", 0x2000, 0x1000, sem.ReadWriteDataSectionSemantics),
                                   bn.Section(".got", 0x5000, 0x1000, sem.ReadWriteDataSectionSemantics)])
    warnings = []
    proof = adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append)
    assert proof.ranges == [(0x5000, 0x6000)]
    assert not proof.covers(0x2000, 0x3000)
    assert len(warnings) == 1 and "only the range of the last one" in warnings[0] and "0x2000-0x3000" in warnings[0]


# 2a. origin ties


AAA, BBB, CCC = "registry:aaa@1.0.0", "registry:bbb@1.0.0", "registry:ccc@1.0.0"


def test_the_finding_a_static_tie_broken_by_writable_evidence_is_never_a_fact():
    for writable in (AAA, BBB):
        origin = assign({1: ((AAA, "/a.rs", True), (BBB, "/b.rs", True), (writable, "/w.rs", False))})[1]
        assert origin.label == writable
        assert origin.tag_text != "aaa@1.0.0" and origin.tag_text != "bbb@1.0.0"
    origin = assign({1: ((AAA, "/a.rs", True), (BBB, "/b.rs", True), (AAA, "/w.rs", False))})[1]
    assert not origin.uncertain and origin.static_tied_with == (BBB,)
    assert STATIC_TIE_PREFIX in origin.tag_text and "bbb@1.0.0" in origin.tag_text
    # a plain static tie stays an ambiguity note only (no second note naming the same labels)
    origin = assign({1: ((AAA, "/a.rs", True), (BBB, "/b.rs", True))})[1]
    assert origin.ambiguous_with == (BBB,) and origin.static_tied_with == ()


@pytest.mark.parametrize("seed", range(150))
def test_property_a_label_without_a_note_wins_the_static_evidence_alone_without_a_tie(seed):
    rng = random.Random(seed)
    labels = ("first-party", "std", AAA, BBB, CCC, "git:ddd")
    evidence = {}
    for function in range(20):
        evidence[function] = tuple((rng.choice(labels), f"/x/{rng.randint(0, 5)}.rs", rng.random() < 0.6)
                                   for _ in range(rng.randint(1, 7)))
    origins = assign(evidence)
    for function, origin in origins.items():
        static = [label for label, _, is_static in evidence[function] if is_static and rank(label) > 0]
        text = origin.tag_text
        noted = UNCERTAIN_NOTE in text or AMBIGUOUS_PREFIX in text or STATIC_TIE_PREFIX in text
        if not noted:
            counts = {label: static.count(label) for label in set(static)}
            best = winner(static)
            assert best == origin.label
            assert not [label for label in counts if label != best and rank(label) == rank(best)
                        and counts[label] == counts[best]]
    # a vote over callers inherits the static-tie note
    callers = {100 + f: [f] for f in origins}
    result = vote(origins, callers)
    for f, origin in origins.items():
        if origin.static_tied_with:
            assert STATIC_TIE_PREFIX in result.origins[100 + f].tag_text


# 2b. ambiguous pair selection


def _max_selections(items, ps):
    best, found = 0, []
    for size in range(len(items), -1, -1):
        for combo in itertools.combinations(range(len(items)), size):
            if all(items[b].address >= items[a].address + 2 * ps for a, b in zip(combo, combo[1:])):
                found.append(set(combo))
        if found:
            best = size
            break
    return best, found


@pytest.mark.parametrize("seed", range(150))
def test_property_a_pair_without_the_ambiguous_mark_is_in_every_equally_good_reading(seed):
    rng = random.Random(seed)
    ps = rng.choice((4, 8))
    usable, slot = [], 0
    for _ in range(rng.randint(0, 9)):
        slot += rng.choice((1, 1, 1, 2, 3))
        # targets far above the lengths: the give-way rule never applies, so address order alone breaks ties
        usable.append(RustStr(0x1000 + slot * ps, 0x100000, rng.randint(1, 0x40), "t"))
    marked = set()
    kept = strslice._select_pairs(usable, ps, Poller(None), marked)
    index_of = {item.address: i for i, item in enumerate(usable)}
    _, readings = _max_selections(usable, ps)
    chosen = {index_of[item.address] for item in kept}
    assert chosen in readings
    for item in kept:
        i = index_of[item.address]
        earlier = {j for j in chosen if j < i}
        compatible = [r for r in readings if {j for j in r if j < i} == earlier]
        if item.address in marked:
            assert any(i not in r for r in compatible)  # another equally good reading leaves it out
        else:
            assert all(i in r for r in compatible)


def test_the_finding_an_ambiguous_pair_is_marked_in_its_comment_and_the_export():
    ps = 8
    first = RustStr(0x1000, 0x100000, 0x10, "aaaa")
    second = RustStr(0x1008, 0x200000, 0x10, "bbbb")
    result = strslice._resolve([first, second], ps, False, 0, False)
    assert [s.address for s in result.strings] == [0x1000] and result.strings[0].ambiguous
    assert result.ambiguous_pairs == 1 and result.strings[0].ambiguity() == AMBIGUOUS_PAIR_NOTE
    plan = build_plan(result, LocationResult(), {}, {}, PlanOptions(comment_strings=True))
    assert any(AMBIGUOUS_PREFIX in op.text and AMBIGUOUS_PAIR_NOTE in op.text for op in plan.comments)
    clear = strslice._resolve([first], ps, False, 0, False)
    assert not clear.strings[0].ambiguous
    plan = build_plan(clear, LocationResult(), {}, {}, PlanOptions(comment_strings=True))
    assert all(AMBIGUOUS_PREFIX not in op.text for op in plan.comments)


def test_ambiguous_pairs_are_counted_and_exported():
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    item = analysis.strings.strings[0]
    marked = type(analysis.strings)(
        tuple(RustStr(s.address, s.target, s.length, s.text, s.define_bytes, s.static, s is item)
              for s in analysis.strings.strings))
    from dataclasses import replace
    analysis = replace(analysis, strings=marked)
    assert ambiguous_counts(analysis)["strings"] == 1
    assert {c.key: c.value for c in finding_counts(analysis)}["ambiguous_strings"] == 1
    data = to_json(analysis)
    flags = [entry["ambiguous"] for entry in data["strings"]["items"]]
    assert flags.count(True) == 1 and data["ambiguous"]["strings"] == 1


# 3. no retype on uncertain data


def _writable_sample():
    builder, info = sample()
    view = builder.view(bn, functions=[info[k] for k in ("main", "serde_fn", "std_fn", "helper", "shared", "deep",
                                                           "git_fn", "lonely")],
                        code_refs=info["code_refs"], call_edges=info["call_edges"], relro=False)
    return view, info


@pytest.mark.parametrize("static", [True, False])
def test_the_finding_an_auto_variable_is_retyped_only_on_a_static_pair(static):
    if static:
        _, info = sample(bn)
        view = info["view"]
    else:
        view, info = _writable_sample()
    pair = info["hello"][0]
    view.define_auto_data_var(pair, bn.Type.int(4))
    view.define_auto_data_var(pair + 8, bn.Type.int(4))  # inside the new variable's range
    analysis = adapter.analyze(view)
    assert analysis.strings.at(pair).static is static
    summary = adapter.apply_plan(view, adapter.plan_for(analysis, PlanOptions()))
    if static:
        assert str(view.data_vars[pair].type) != "int32_t" and summary.kept_uncertain == 0
    else:
        assert str(view.data_vars[pair].type) == "int32_t" and str(view.data_vars[pair + 8].type) == "int32_t"
        assert summary.kept_uncertain >= 1
        assert dict(summary.rows())["Existing data not retyped (the new type rests on an uncertain inference: an "
                                    "initial value in writable data, a pair kept only by a tie rule, or bytes that "
                                    "overlap another slice's bytes)"] == str(summary.kept_uncertain)


def test_property_uncertain_variables_never_replace_any_existing_variable():
    view, info = _writable_sample()
    rng = random.Random(7)
    analysis = adapter.analyze(view)
    plan = adapter.plan_for(analysis, PlanOptions())
    uncertain = [op for op in plan.data_vars if not op.static]
    assert uncertain
    for op in rng.sample(uncertain, min(6, len(uncertain))):
        view.define_auto_data_var(op.address, bn.Type.int(2))
    before = {a: str(v.type) for a, v in view.data_vars.items()}
    adapter.apply_plan(view, plan)
    for address, text in before.items():
        assert address in view.data_vars and str(view.data_vars[address].type) == text


# 4. run-wide code reference cap


def test_the_finding_code_references_have_a_run_wide_cap_that_says_at_least(monkeypatch):
    _, info = sample(bn)
    full = adapter.analyze(info["view"])
    total = sum(len(refs) for refs in full.location_refs.values())
    assert total > 3 and not full.functions_partial
    monkeypatch.setattr(adapter, "MAX_TOTAL_REFS", 3)
    _, info = sample(bn)
    cut = adapter.analyze(info["view"])
    assert sum(len(refs) for refs in cut.location_refs.values()) <= 3
    assert cut.functions_partial
    capped = [w for w in cut.warnings if "the code references of the analysis" in w]
    assert len(capped) == 1 and "at least 3" in capped[0]
    plan = adapter.plan_for(cut, PlanOptions())
    assert plan.partial  # a cut plan never takes away what an earlier run wrote
