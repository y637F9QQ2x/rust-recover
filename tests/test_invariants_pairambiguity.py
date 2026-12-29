"""Invariants of the closing fixes, each asserted for the whole class rather than one call site.

1. Fact provenance, derived values: a ``&str`` pair kept only by address order (``RustStr.ambiguous``) is no
   fact, and neither is anything built on it.  Every value derived from such a pair (the panic location whose
   file it is, the function origin and the files it gives evidence for, the crate it names, the comments, tags
   and export entries) carries the ambiguity note; a value rendered without a note always has a certain
   (static, unambiguous) source.
2. No retype on an uncertain inference: a data variable resting on an ambiguous pair is applied like an
   initial value in writable data, so it never retypes or undefines an existing variable, auto-discovered
   ones included.
3. Graceful per element: a module-level Binary Ninja call (``bn.Type.array``, ``bn.Type.char``, ...) that fails
   skips its element; the fault harness injects a failure into each of them as well as into the view.
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.detect import detect
from rust_recover.core.image import Image
from rust_recover.core.location import LocationResult, PanicLocation
from rust_recover.core.paths import classify
from rust_recover.core.origin import VoteResult, _tied_with, assign, evidence_from_paths, rank, vote, winner
from rust_recover.core.plan import VAR_BYTES, VAR_LOCATION, VAR_STR, PlanOptions, build_plan
from rust_recover.core.provenance import (AMBIGUOUS_PAIR_NOTE, AMBIGUOUS_PREFIX, STATIC_TIE_PREFIX, UNCERTAIN_NOTE,
                                          certain, merged_ambiguous)
from rust_recover.core.report import Analysis, ambiguous_counts, crate_inventory, first_party_markdown, markdown, to_json
from rust_recover.core.strslice import RustStr, ScanResult
from rustimage import CODE, GIT, HASHBROWN, MAIN, SERDE, STD_OPTION, Builder, sample

PATH = "src/server/handlers/http_conn.rs"
NOTES = (UNCERTAIN_NOTE, AMBIGUOUS_PREFIX, STATIC_TIE_PREFIX)


def _plain(text: str) -> bool:
    return not any(note in text for note in NOTES)


# 1. the finding, end to end


def _finding_view():
    """The probe of the finding: a 32-bit image whose RELRO pair (0x100, 0x20) at 0x1000 is followed by line 8
    and column 5, while the adjacent reading (pointer 0x20, length 8) holds as many pairs."""
    assert len(PATH) == 32
    b = Builder(4, rodata=0x10, data=0x1000)
    b.raw_rodata(b"x" * 0xF0)
    assert b.string(PATH) == 0x100
    b.raw_rodata(b"x" * 0xE0)
    assert b.pair(0x100, 0x20) == 0x1000
    b.u32(8)
    b.u32(5)
    return b.view(bn, functions=[CODE], code_refs=[(CODE + 0x10, 0x1000)])


def test_the_finding_every_value_built_on_an_ambiguous_pair_carries_the_note():
    analysis = adapter.analyze(_finding_view())
    pair = analysis.strings.at(0x1000)
    assert pair is not None and pair.ambiguous and pair.static
    location = analysis.locations.at(0x1000)
    assert location is not None and location.ambiguous and not location.certain
    assert location.rendered() == f"{PATH}:8:5 (ambiguous: {AMBIGUOUS_PAIR_NOTE})"
    origin = analysis.origins[CODE]
    assert origin.label == "first-party" and origin.ambiguous_evidence and not origin.uncertain
    assert AMBIGUOUS_PAIR_NOTE in origin.tag_text and origin.tag_text.startswith("first-party (ambiguous: ")
    assert origin.ambiguous_files == (PATH,) and AMBIGUOUS_PAIR_NOTE in origin.rendered_files()[0]
    (crate,) = analysis.crates
    assert crate.ambiguous and crate.static and AMBIGUOUS_PAIR_NOTE in crate.rendered()

    plan = adapter.plan_for(analysis, PlanOptions())
    (comment,) = plan.comments
    assert comment.text == f"panic at {PATH}:8:5 (ambiguous: {AMBIGUOUS_PAIR_NOTE})"
    (tag,) = plan.tags
    assert tag.text == origin.tag_text
    assert plan.data_vars and all(not op.static for op in plan.data_vars)

    data = to_json(analysis)
    (item,) = data["panic_locations"]["items"]
    assert item["ambiguous"] is True and item["provenance"] == "static" and AMBIGUOUS_PAIR_NOTE in item["rendered"]
    (exported,) = data["crates"]
    assert exported["ambiguous"] is True and AMBIGUOUS_PAIR_NOTE in exported["rendered"]
    (function,) = data["functions"]["items"]
    assert function["ambiguous_evidence"] is True and function["ambiguous_files"] == [PATH]
    assert AMBIGUOUS_PAIR_NOTE in function["origin_rendered"]
    assert data["ambiguous"]["panic_locations"] == 1 and data["ambiguous"]["function_evidence"] == 1
    assert data["ambiguous"]["crates"] == 1
    assert AMBIGUOUS_PAIR_NOTE in markdown(analysis)
    assert AMBIGUOUS_PAIR_NOTE in first_party_markdown(analysis)


def test_an_unambiguous_pair_stays_a_plain_fact():
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    assert not any(item.ambiguous for item in analysis.strings.strings)
    assert all(not loc.ambiguous and AMBIGUOUS_PREFIX not in loc.rendered() for loc in analysis.locations.locations)
    assert all(not crate.ambiguous for crate in analysis.crates)
    assert all(not origin.ambiguous_evidence for origin in analysis.origins.values())
    counts = ambiguous_counts(analysis)
    assert counts["panic_locations"] == counts["function_evidence"] == counts["crates"] == 0


# 1b. property over random findings


def _crate_key(path):
    """``(kind, name, version)`` of the crate a path names, as the crate inventory groups it."""
    source = classify(path)
    default = {"std": "std", "first-party": "(workspace)"}.get(source.kind, "unknown")
    return source.kind, source.crate or default, source.version


PATHS = (MAIN, "src/lib.rs", STD_OPTION, SERDE, HASHBROWN, GIT, "src/bin/tool.rs")


def _random_findings(rng):
    strings, locations = [], []
    address = 0x1000
    for _ in range(rng.randint(0, 14)):
        static, ambiguous = rng.random() < 0.6, rng.random() < 0.5
        path = rng.choice(PATHS)
        item = RustStr(address, 0x100 + rng.randrange(64), len(path), path, True, static, ambiguous)
        strings.append(item)
        if rng.random() < 0.6:
            locations.append(PanicLocation(address, path, rng.randint(1, 99), rng.randint(1, 99), item.target,
                                           static and rng.random() < 0.8, ambiguous))
        address += 0x20
    scan = ScanResult(tuple(strings), by_address={s.address: s for s in strings})
    found = LocationResult(tuple(locations), by_address={loc.address: loc for loc in locations})
    return scan, found


@pytest.mark.parametrize("seed", range(150))
def test_property_every_value_derived_from_an_ambiguous_pair_carries_the_note(seed):
    rng = random.Random(seed)
    scan, found = _random_findings(rng)
    # panic locations: the note exactly when the file field is an ambiguous pair
    for loc in found.locations:
        assert (AMBIGUOUS_PAIR_NOTE in loc.rendered()) == loc.ambiguous
        assert _plain(loc.rendered()) == loc.certain
    # crates: rendered as a plain fact only when a certain source names one of its paths
    sources = [(s.text, s.static, s.ambiguous) for s in scan.strings] + \
        [(loc.file, loc.static, loc.ambiguous) for loc in found.locations]
    for crate in crate_inventory(scan, found):
        own = [(static, ambiguous) for path, static, ambiguous in sources
               if _crate_key(path) == (crate.kind, crate.name, crate.version)]
        assert own
        if _plain(crate.rendered()):
            assert any(certain(static, ambiguous) for static, ambiguous in own)
        if all(ambiguous for _, ambiguous in own):
            assert AMBIGUOUS_PAIR_NOTE in crate.rendered()
        assert crate.ambiguous == (AMBIGUOUS_PAIR_NOTE in crate.rendered())
    # function origins: a tag (or file) without a note always wins (or is named by) the certain evidence alone
    refs = {}
    for function in range(12):
        refs[function] = [(rng.choice(PATHS), rng.random() < 0.6, rng.random() < 0.4)
                          for _ in range(rng.randint(1, 6))]
    evidence = evidence_from_paths(refs)
    origins = assign(evidence)
    for function, origin in origins.items():
        usable = [(item[0], item[1], item[2], item[3] if len(item) > 3 else False)
                  for item in evidence[function] if rank(item[0]) > 0]
        sure = [label for label, _, static, ambiguous in usable if certain(static, ambiguous)]
        if _plain(origin.tag_text):
            assert winner(sure) == origin.label
            assert not _tied_with(sure)  # the unique winner: never decided by the alphabetical tie-break
        if origin.ambiguous_evidence:
            assert AMBIGUOUS_PAIR_NOTE in origin.tag_text
        for path, shown in zip(origin.files, origin.rendered_files()):
            named = [(static, ambiguous) for label, p, static, ambiguous in usable
                     if label == origin.label and p == path]
            assert named
            if shown == path:
                assert any(certain(static, ambiguous) for static, ambiguous in named)
    # a vote over a caller resting on an ambiguous pair inherits the note
    callers = {100 + f: [f] for f in origins}
    voted = vote(origins, callers, max_depth=1).origins
    for function, caller_list in callers.items():
        if function in voted:
            assert voted[function].ambiguous_evidence == origins[caller_list[0]].ambiguous_evidence
            if voted[function].ambiguous_evidence:
                assert AMBIGUOUS_PAIR_NOTE in voted[function].tag_text
    # the plan: data variables are certain only on certain items; panic comments carry the note of each location
    refs_by_location = {loc.address: ((7, 0x5000 + loc.address),) for loc in found.locations}
    plan = build_plan(scan, found, origins, refs_by_location, PlanOptions(comment_strings=True))
    by_target = {}
    for item in scan.strings:
        by_target.setdefault(item.target, []).append(item)
    for op in plan.data_vars:
        if op.kind == VAR_LOCATION:
            assert op.static == found.at(op.address).certain
        elif op.kind == VAR_STR:
            assert op.static == scan.at(op.address).certain
        else:
            assert op.kind == VAR_BYTES
            assert op.static in {item.certain for item in by_target[op.address]}
    for comment in plan.comments:
        if comment.function is None:
            item = scan.at(comment.address)
            assert (AMBIGUOUS_PAIR_NOTE in comment.text) == item.ambiguous
        else:
            loc = found.at(comment.address - 0x5000)
            assert loc.rendered() in comment.text
    data = to_json_safe(scan, found, origins)
    for exported in data:
        assert exported["ambiguous"] == (AMBIGUOUS_PAIR_NOTE in exported["rendered"])


def to_json_safe(scan, found, origins):
    """The exported panic locations and crates of an analysis made of ``scan`` and ``found``."""
    analysis = Analysis(detect(Image([])), scan, found, VoteResult(dict(origins)), crate_inventory(scan, found))
    data = to_json(analysis)
    return data["panic_locations"]["items"] + data["crates"]


@pytest.mark.parametrize("any_static", [False, True])
@pytest.mark.parametrize("any_certain", [False, True])
@pytest.mark.parametrize("any_unambiguous", [False, True])
def test_property_a_merged_value_without_a_note_has_a_certain_source(any_static, any_certain, any_unambiguous):
    if any_certain and not (any_static and any_unambiguous):
        return  # a certain source is static and unambiguous: impossible combination
    ambiguous = merged_ambiguous(any_static, any_certain, any_unambiguous)
    if any_static and not ambiguous:
        assert any_certain


# 2. no retype on an ambiguous pair


@pytest.mark.parametrize("ambiguous", [True, False])
def test_the_finding_no_auto_variable_is_retyped_by_an_ambiguous_pair(ambiguous):
    if ambiguous:
        view = _finding_view()
        pair, target = 0x1000, 0x100
    else:
        _, info = sample(bn)
        view = info["view"]
        pair = info["loc_main"]
        target = view.read(pair, 8)
        target = int.from_bytes(target, "little")
    before = {}
    for address in (pair, pair + 4, target):
        view.define_auto_data_var(address, bn.Type.int(4))
        before[address] = str(view.data_vars[address].type)
    analysis = adapter.analyze(view)
    assert analysis.locations.at(pair).ambiguous is ambiguous
    summary = adapter.apply_plan(view, adapter.plan_for(analysis, PlanOptions()))
    if ambiguous:
        for address, text in before.items():
            assert address in view.data_vars and str(view.data_vars[address].type) == text
        assert summary.kept_uncertain >= 2 and summary.errors == 0
    else:
        assert str(view.data_vars[pair].type) != before[pair]


# 3. module-level calls may fail


def test_the_finding_a_failing_char_array_skips_only_that_string(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    original = bn.Type.array
    calls = {"n": 0}

    def faulty(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("refused")
        return original(*args, **kwargs)
    monkeypatch.setattr(bn.Type, "array", staticmethod(faulty))
    summary = adapter.apply_plan(view, plan)  # never raises
    assert not summary.reverted and not summary.cancelled
    assert summary.errors >= 1
    assert summary.string_bytes >= 1 and summary.panic_locations >= 1
