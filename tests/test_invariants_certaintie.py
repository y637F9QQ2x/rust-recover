"""Invariants of the certain-evidence tie fix and its companions, each asserted for the whole class.

1. Fact provenance, certain-evidence tie: a function origin is rendered without a note only when its label is
   the UNIQUE winner of the certain (static, unambiguous) evidence, never a winner by the alphabetical
   tie-break of ``winner()``; so identical evidence gets a note or not whatever the crate names are.
2. A dynamic table whose ``DT_FLAGS_1`` is not known (cap, truncation, disagreeing entries) is named at warn
   level with its real reason, never by the info line of a statically linked program.
3. One classification memo per analysis: a path is classified once for the origins and the crate inventory.
4. A failing message box never escapes a failed command.
"""

from __future__ import annotations

import random
import struct

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover import plugin
from rust_recover.core import elf
from rust_recover.core import origin as origin_module
from rust_recover.core import report as report_module
from rust_recover.core.errors import ParseError
from rust_recover.core.origin import _tied_with, assign, evidence_from_paths, rank, vote, winner
from rust_recover.core.paths import SourcePathMemo
from rust_recover.core.provenance import AMBIGUOUS_PAIR_NOTE, AMBIGUOUS_PREFIX, STATIC_TIE_PREFIX, UNCERTAIN_NOTE, \
    certain
from rust_recover.core.report import crate_inventory
from rustimage import GIT, HASHBROWN, MAIN, SERDE, STD_OPTION, elf_headers, sample

NOTES = (UNCERTAIN_NOTE, AMBIGUOUS_PREFIX, STATIC_TIE_PREFIX)
AAA, BBB, CCC = "registry:aaa@1.0.0", "registry:bbb@1.0.0", "registry:ccc@1.0.0"


def _plain(text: str) -> bool:
    return not any(note in text for note in NOTES)


def _sole(labels, label) -> bool:
    return winner(labels) == label and not _tied_with(labels)


# 1. the finding


@pytest.mark.parametrize("favoured", [AAA, BBB])
def test_the_finding_a_certain_tie_broken_by_an_ambiguous_pair_carries_the_note(favoured):
    """One certain path each for aaa and bbb, and one ambiguous pair for ``favoured``: the label rests on that
    pair whichever name sorts first, so both orders get the note (before the fix only bbb did)."""
    evidence = {1: ((AAA, "a.rs", True), (BBB, "b.rs", True), (favoured, "pair.rs", True, True))}
    origin = assign(evidence)[1]
    assert origin.label == favoured
    assert not origin.uncertain and not origin.ambiguous_with and not origin.static_tied_with
    assert origin.ambiguous_evidence
    assert AMBIGUOUS_PAIR_NOTE in origin.tag_text and not _plain(origin.tag_text)


def test_a_unique_certain_winner_with_ambiguous_extra_evidence_stays_plain():
    evidence = {1: ((AAA, "a.rs", True), (AAA, "a2.rs", True), (BBB, "b.rs", True), (AAA, "pair.rs", True, True))}
    origin = assign(evidence)[1]
    assert origin.label == AAA and not origin.ambiguous_evidence and _plain(origin.tag_text)


# 1b. property


LABELS = (AAA, BBB, CCC, "first-party", "std", "git:ggg@r1")


def _random_evidence(rng):
    pool = rng.sample(LABELS, rng.randint(1, 3))
    items = []
    for index in range(rng.randint(1, 7)):
        label = rng.choice(pool)
        static, ambiguous = rng.random() < 0.7, rng.random() < 0.35
        items.append((label, f"p{index}.rs", static, True) if ambiguous else (label, f"p{index}.rs", static))
    return tuple(items)


def _renamed(items, mapping):
    return tuple((mapping.get(item[0], item[0]),) + tuple(item[1:]) for item in items)


@pytest.mark.parametrize("seed", range(300))
def test_property_a_plain_tag_is_the_unique_winner_of_the_certain_evidence(seed):
    rng = random.Random(seed)
    evidence = {f: _random_evidence(rng) for f in range(10)}
    origins = assign(evidence)
    for function, origin in origins.items():
        usable = [(item[0], item[2], item[3] if len(item) > 3 else False)
                  for item in evidence[function] if rank(item[0]) > 0]
        every = [label for label, _, _ in usable]
        static = [label for label, s, _ in usable if s]
        sure = [label for label, s, a in usable if certain(s, a)]
        used_ambiguous = any(a for _, _, a in usable)
        expected_plain = _sole(every, origin.label) and _sole(static, origin.label) and \
            (not used_ambiguous or _sole(sure, origin.label))
        assert _plain(origin.tag_text) == expected_plain
        if _plain(origin.tag_text) and used_ambiguous:
            assert _sole(sure, origin.label)  # never an alphabetical win
        # the decision never depends on the crate names: swapping two names of the same layer keeps it
        swapped = {AAA: BBB, BBB: AAA}
        renamed = assign({function: _renamed(evidence[function], swapped)})[function]
        assert renamed.label == swapped.get(origin.label, origin.label) or not _plain(origin.tag_text)
        assert _plain(renamed.tag_text) == _plain(origin.tag_text)
    # a vote is plain only over plain callers
    callers = {100 + f: [f] for f in origins}
    for function, voted in vote(origins, callers, max_depth=1).origins.items():
        if function >= 100 and _plain(voted.tag_text):
            assert _plain(origins[callers[function][0]].tag_text)


# 2. unknown DT_FLAGS_1


def _dynamic(*entries, null=True):
    return b"".join(struct.pack("<QQ", tag, value) for tag, value in entries) + \
        (struct.pack("<QQ", elf.DT_NULL, 0) if null else b"")


HEAD = elf_headers(8, True, [(0x1000, 0x10000)], [(0x2000, 0x2000)], interp=False, e_type=elf.ET_DYN,
                   dynamic=(0x800, 0x40))


def test_dynamic_flags_names_why_the_flags_are_not_known():
    assert elf.dynamic_flags(HEAD, _dynamic((elf.DT_FLAGS_1, 7))) == elf.DynamicFlags(7, "", (7,))
    assert elf.dynamic_flags(HEAD, _dynamic((1, 2))) == elf.DynamicFlags(0, "", ())
    conflict = elf.dynamic_flags(HEAD, _dynamic((elf.DT_FLAGS_1, elf.DF_1_PIE), (elf.DT_FLAGS_1, 0)))
    assert conflict.value is None and conflict.unknown == elf.UNKNOWN_CONFLICT and conflict.values == (0, elf.DF_1_PIE)
    short = elf.dynamic_flags(HEAD, _dynamic((1, 2), null=False))
    assert short.value is None and short.unknown == elf.UNKNOWN_TRUNCATED
    full = _dynamic(*[(1, 2)] * (elf.MAX_DYNAMIC_BYTES // 16), null=False)
    assert len(full) == elf.MAX_DYNAMIC_BYTES
    assert elf.dynamic_flags(HEAD, full, declared_size=elf.MAX_DYNAMIC_BYTES + 16).unknown == elf.UNKNOWN_CAPPED
    assert elf.dynamic_flags(HEAD, full + _dynamic((1, 2))).unknown == elf.UNKNOWN_CAPPED
    # exactly the declared size and no DT_NULL: the table itself ends, nothing was cut
    assert elf.dynamic_flags(HEAD, full, declared_size=elf.MAX_DYNAMIC_BYTES).unknown == elf.UNKNOWN_TRUNCATED
    # a short read of a long table is a truncation, not the cap
    assert elf.dynamic_flags(HEAD, _dynamic((1, 2), null=False),
                             declared_size=elf.MAX_DYNAMIC_BYTES * 2).unknown == elf.UNKNOWN_TRUNCATED
    for table in (_dynamic((elf.DT_FLAGS_1, 7)), _dynamic((1, 2), null=False), full):
        assert elf.dynamic_flags_1(HEAD, table) == elf.dynamic_flags(HEAD, table).value
    with pytest.raises(ParseError):
        elf.dynamic_flags(b"MZ", b"")


def _relro_view(table: bytes, size: int):
    """A shared object (``ET_DYN``, no ``PT_INTERP``) whose ``PT_DYNAMIC`` table of ``size`` bytes at 0x800 holds
    ``table``, and the view of its one segment."""
    head = elf_headers(8, True, [(0x1000, 0x8000)], [(0x2000, 0x1000)], interp=False, e_type=elf.ET_DYN,
                       dynamic=(0x800, size))
    raw = bytearray(max(0x800 + len(table), 0x1000))
    raw[:len(head)] = head
    raw[0x800:0x800 + len(table)] = table
    parent = bn.BinaryView(bytes(raw), view_type="Raw")
    rw = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
    view = bn.BinaryView(b"x" * 0x8000, start=0x1000, parent_view=parent, segments=[bn.Segment(0x1000, 0x8000, rw)],
                         sections=[bn.Section(".data.rel.ro", 0x2000, 0x1000,
                                              bn.SectionSemantics.ReadWriteDataSectionSemantics)])
    return view


STATIC_LINE = "no dynamic loader is known to load"


@pytest.mark.parametrize("case", ["conflict", "truncated", "capped"])
def test_an_unknown_dynamic_table_is_a_warning_with_its_real_reason(case):
    if case == "conflict":
        table = _dynamic((elf.DT_FLAGS_1, elf.DF_1_PIE), (elf.DT_FLAGS_1, 0))
        size, word = len(table), "disagree"
    elif case == "truncated":
        table = _dynamic((1, 2), null=False)
        size, word = len(table), "ends before its DT_NULL"
    else:
        table = _dynamic(*[(1, 2)] * (elf.MAX_DYNAMIC_BYTES // 16 + 4), null=False)
        size, word = len(table), "stopped at its cap"
    view = _relro_view(table, size)
    warnings = []
    proof = adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append)
    assert proof.ranges == []  # nothing is proven on unknown flags
    assert len(warnings) == 1 and word in warnings[0] and "static-pie" in warnings[0]
    if case == "capped":
        assert "at least" in warnings[0]
    assert not any(STATIC_LINE in text for _, text, _ in bn.LOG)  # no false "statically linked" reason


def test_known_flags_prove_the_range_or_give_the_static_reason():
    shared = _dynamic((elf.DT_FLAGS_1, 0))
    view = _relro_view(shared, len(shared))
    warnings = []
    assert adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append).ranges == \
        [(0x2000, 0x3000)]
    assert warnings == []
    pie = _dynamic((elf.DT_FLAGS_1, elf.DF_1_PIE))
    view = _relro_view(pie, len(pie))
    assert adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append).ranges == []
    assert warnings == [] and any(level == "info" and STATIC_LINE in text for level, text, _ in bn.LOG)


# 3. one classification memo


def test_one_memo_classifies_each_path_once_for_origins_and_crates(monkeypatch):
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    memo = analysis.strings.source_paths
    assert memo.classified == len(memo.sources) > 0
    calls = []
    original = origin_module.classify
    monkeypatch.setattr(origin_module, "classify", lambda path: (calls.append(path), original(path))[1])
    monkeypatch.setattr(report_module, "classify", lambda path: (calls.append(path), original(path))[1])
    shared = SourcePathMemo()
    paths = (MAIN, STD_OPTION, SERDE, HASHBROWN, GIT)
    evidence_from_paths({f: list(paths) for f in range(50)}, memo=shared)
    assert sorted(calls) == sorted(paths) and shared.classified == len(paths)
    # the crate inventory of a scan reuses the memo the scan carries (already filled by the origins pass)
    calls.clear()
    before = memo.classified
    crate_inventory(analysis.strings, analysis.locations)
    assert calls == [] and memo.classified == before
    with pytest.raises(ParseError):
        evidence_from_paths({1: [MAIN]}, memo=object())


def test_memo_classify_matches_classify():
    from rust_recover.core.paths import classify
    memo = SourcePathMemo()
    for path in (MAIN, STD_OPTION, SERDE, HASHBROWN, GIT, "not a path", MAIN):
        assert memo.classify(path) == classify(path)
    assert memo.classified == 6


# 4. guarded error box


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    yield
    plugin._RUNNING.clear()


def test_a_failing_error_box_never_escapes_a_failed_command(registered, monkeypatch):
    view = sample(bn)[1]["view"]

    def broken(*args, **kwargs):
        raise ParseError("broken image")

    def no_box(*args, **kwargs):
        raise RuntimeError("no box")
    monkeypatch.setattr(adapter, "analyze", broken)
    monkeypatch.setattr(bn, "show_message_box", no_box)
    task = plugin.show_report_command(view)  # never raises
    assert task.outcome == "failed" and task.error == "broken image"
    assert any(level == "error" and "broken image" in text for level, text, _ in bn.LOG)
    assert any(level == "warn" and text.startswith("could not show the error") for level, text, _ in bn.LOG)
    assert id(view) not in plugin._RUNNING
