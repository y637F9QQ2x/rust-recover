"""Invariant of the overlapping-bytes fix: no ``char[len]`` is a fact when another kept slice claims overlapping bytes.

Fact provenance: slices whose byte ranges overlap without being the same are two readings of the same bytes.
Which one defines its ``char[len]`` used to be decided by target order alone, so whether a certain pair's bytes
were typed as a fact depended on where an uncertain overlapping pair pointed.  Now every slice of a cluster of
chained overlaps is ``bytes_overlap`` (one decision: :func:`.provenance.certain` with ``contested``), the plan
types its bytes as uncertain, its comment carries the note, the report counts it and the adapter warns.
"""

from __future__ import annotations

import itertools
import random

import binaryninja as bn

from rust_recover import bn_adapter as adapter
from rust_recover.core.detect import detect
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, Image, Region
from rust_recover.core.location import LocationResult
from rust_recover.core.origin import vote
from rust_recover.core.plan import VAR_BYTES, PlanOptions, build_plan
from rust_recover.core.provenance import DOUBT_PREFIX, OVERLAPPING_BYTES_NOTE, certain
from rust_recover.core.report import Analysis, finding_counts, to_json
from rust_recover.core.strslice import scan
from rustimage import Builder

TEXT = bytes(range(0x41, 0x5B)) * 8  # "ABC...Z" repeated: printable everywhere
RODATA, RELRO, DATA = 0x1000, 0x4000, 0x8000


def _image(certain_targets, uncertain_targets):
    """Certain ``(target, length)`` pairs in relocation read-only data, uncertain ones in writable data.

    Every pair is followed by a zero word, so no two candidates share a slot and no tie rule applies."""
    def region(start, kind, pairs):
        blob = bytearray()
        addresses = []
        for target, length in pairs:
            addresses.append(start + len(blob))
            blob += target.to_bytes(8, "little") + length.to_bytes(8, "little") + bytes(8)
        return Region(start, bytes(blob or bytes(8)), kind, kind), addresses
    relro, sure = region(RELRO, KIND_RELRO, certain_targets)
    data, unsure = region(DATA, KIND_DATA, uncertain_targets)
    return Image([Region(RODATA, TEXT, ".rodata", KIND_RODATA), relro, data], pointer_size=8), sure, unsure


def _certain_bytes(result):
    plan = build_plan(result, LocationResult(), {}, {}, PlanOptions())
    return {(op.address, op.length) for op in plan.data_vars if op.kind == VAR_BYTES and op.static}, plan


def _overlaps(a, b):
    return a != b and a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


def test_the_finding_a_writable_overlapping_pair_never_decides_whether_certain_bytes_are_a_fact():
    for writable_target in (RODATA, RODATA + 8):
        image, sure, unsure = _image([(RODATA + 4, 10)], [(writable_target, 10)])
        result = scan(image)
        assert len(result.strings) == 2
        facts, plan = _certain_bytes(result)
        assert facts == set()  # neither reading of the contested bytes is a fact, whatever the order
        assert all(s.bytes_overlap and not s.bytes_certain for s in result.strings)
        assert result.bytes_uncertain == 1  # exactly one char[len] is defined, as uncertain
        assert [op for op in plan.data_vars if op.kind == VAR_BYTES and not op.static]


def test_property_permuting_overlapping_targets_never_changes_the_certain_bytes():
    # a cluster of chained overlaps, plus an isolated certain range and an isolated uncertain range
    cluster = [(RODATA, 10), (RODATA + 4, 10), (RODATA + 12, 6), (RODATA + 2, 3)]
    alone_sure, alone_unsure = (RODATA + 100, 12), (RODATA + 150, 9)
    seen = set()
    for order in itertools.permutations(cluster):
        for split in range(len(cluster) + 1):
            image, _, _ = _image([alone_sure, *order[:split]], [*order[split:], alone_unsure])
            result = scan(image)
            assert len(result.strings) == len(cluster) + 2
            facts, _ = _certain_bytes(result)
            seen.add(frozenset(facts))
            kept = {(s.target, s.length) for s in result.strings}
            for address, length in facts:
                assert not any(_overlaps((address, length), other) for other in kept)
    assert seen == {frozenset({alone_sure})}


def test_property_random_slices_certain_bytes_never_overlap_another_slice_and_follow_the_oracle():
    rng = random.Random(20261229)
    for _ in range(300):
        ranges = [(RODATA + rng.randrange(0, 120), rng.randrange(2, 24)) for _ in range(rng.randrange(1, 7))]
        sure = [r for r in ranges if rng.random() < 0.5]
        unsure = [r for r in ranges if r not in sure] + [r for r in ranges if rng.random() < 0.2]
        image, _, _ = _image(sure, unsure)
        result = scan(image)
        kept = {(s.target, s.length) for s in result.strings}
        facts, plan = _certain_bytes(result)
        for fact in facts:
            assert not any(_overlaps(fact, other) for other in kept)
        oracle = {k for k in set(sure) if not any(_overlaps(k, other) for other in kept)}
        assert facts == oracle
        for item in result.strings:
            assert item.bytes_overlap == any(_overlaps((item.target, item.length), o) for o in kept)
            assert item.bytes_certain == certain(item.static, item.ambiguous, item.bytes_overlap)
        # bytes are typed once per range
        defined = [op for op in plan.data_vars if op.kind == VAR_BYTES]
        assert len({(op.address, op.length) for op in defined}) == len(defined)
        assert result.bytes_uncertain == sum(1 for s in result.strings if s.bytes_overlap and s.define_bytes)


def test_contested_bytes_are_noted_in_comments_counted_and_exported():
    image, sure, _ = _image([(RODATA + 4, 10), (RODATA + 100, 5)], [(RODATA, 10)])
    result = scan(image)
    plan = build_plan(result, LocationResult(), {}, {}, PlanOptions(comment_strings=True))
    notes = {c.address: c.text for c in plan.comments}
    assert f"{DOUBT_PREFIX}{OVERLAPPING_BYTES_NOTE})" in notes[sure[0]]
    assert DOUBT_PREFIX not in notes[sure[1]]
    analysis = Analysis(detect(image), result, LocationResult(), vote({}, {}))
    counts = {c.key: c.value for c in finding_counts(analysis)}
    assert counts["bytes_uncertain"] == 1
    data = to_json(analysis)
    assert data["strings"]["bytes_uncertain"] == 1 and data["strings"]["bytes_uncertain_at_least"] is False
    flags = {item["address"]: item["bytes_overlap"] for item in data["strings"]["items"]}
    assert flags[sure[0]] is True and flags[sure[1]] is False


def test_adapter_warns_counts_and_never_retypes_for_contested_bytes():
    b = Builder()
    base = b.string("overlapping text here")
    b.pair(base, 11)
    b.filler()
    b.pair(base + 4, 11)  # both certain (relocation read-only), the bytes overlap
    b.filler()
    view = b.view(bn)
    analysis = adapter.analyze(view)
    assert analysis.strings.bytes_uncertain == 1
    warnings = [text for level, text, _ in bn.LOG if level == "warn" and "overlap the bytes of another" in text]
    assert len(warnings) == 1 and warnings[0].startswith("1 char[len] arrays")
    assert any("overlap the bytes of another" in w for w in analysis.warnings)
    plan = adapter.plan_for(analysis, PlanOptions())
    assert not any(op.static for op in plan.data_vars if op.kind == VAR_BYTES)
    view.define_auto_data_var(base, bn.Type.int(4))
    summary = adapter.apply_plan(view, plan)
    assert str(view.data_vars[base].type) == "int32_t" and summary.kept_uncertain >= 1
