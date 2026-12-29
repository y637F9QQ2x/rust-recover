"""Invariants of the demotion warnings and of evidence cut by the code-reference caps.

1. No silent data loss: every class of demoted values (marked uncertain, ambiguous, contested or cut, or left out
   because two readings conflict) surfaces exactly one counted warning, worded "at least N" when a cap or a
   failed read may have cut the count.  The one place is :func:`~rust_recover.core.report.demotion_warnings`,
   which turns every nonzero count of :func:`~rust_recover.core.report.finding_counts` that carries a ``warn``
   text (every ``ambiguous_*`` and ``writable_*`` count among them) into one warning, plus one each for a rustc
   version or commit that is not determined, plus one that counts the determined version and commit marked
   uncertain because they are no static fact (initial values in writable data, or bytes of a partial input).
   The adapter has no warning of its own for these classes.
2. Fact provenance under the reference caps: a function that refers to a panic location or path string whose
   code references were cut at a cap is marked ``refs_cut`` and its tag carries the cut-evidence note (a vote
   over it inherits the note), whatever order Binary Ninja lists the references in.
"""

from __future__ import annotations

import dataclasses
import inspect
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.origin import REFS_CUT_NOTE, FunctionOrigin, VoteResult, assign, evidence_from_paths, vote
from rust_recover.core.provenance import CUT_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import (TOOLCHAIN_WRITABLE_WARN, ambiguous_counts, demotion_warnings, finding_counts,
                                      to_json, writable_toolchain_values)
from rustimage import CODE, GIT, HASHBROWN, MAIN, SERDE, STD_OPTION, Builder

FILES = (MAIN, "src/net/conn.rs", STD_OPTION, SERDE, GIT, HASHBROWN,
         "/build/.cargo/registry/src/index.crates.io-6f17d22bba15001f/tokio-1.35.0/src/lib.rs")
VERSIONS = ("rustc version 1.75.0 (82e1608df 2023-12-21)", "rustc version 1.76.0 (07dca489a 2024-02-04)")
VERSION_WARN = "rustc version strings were found and"
COMMIT_WARN = "/rustc/ commits were found and none is the one commit"
#: Counts that are no demotion (totals, caps, and counts whose cap already warns through ``notes.cap``).
NOT_DEMOTIONS = {"strings", "shared", "overlapping", "rejected_pair_overlap", "alternate_pairs", "panic_locations",
                 "refs_capped", "voted", "too_many_callers", "files_capped"}


def _warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


def _random_view(rng: random.Random):
    b = Builder()
    b.raw_rodata(b"\x00" * 8)
    for version in rng.sample(VERSIONS, rng.randint(0, 2)):
        b.raw_rodata(version.encode("ascii") + b"\x00")
    locations = [b.location(rng.choice(FILES), rng.randint(1, 999), rng.randint(1, 99))
                 for _ in range(rng.randint(1, 6))]
    if rng.random() < 0.3:
        base = b.string("overlapping text here")
        b.pair(base, 11)
        b.filler()
        b.pair(base + 4, 11)
    b.filler()
    functions = [CODE + 0x100 * i for i in range(rng.randint(1, 6))]
    refs = []
    for function in functions:
        offset = 0x10
        for location in rng.sample(locations, rng.randint(0, len(locations))):
            for _ in range(rng.randint(1, 3)):
                refs.append((function + offset, location))
                offset += 8
    rng.shuffle(refs)
    edges = [(rng.choice(functions), rng.choice(functions)) for _ in range(rng.randint(0, 4))]
    relro = rng.random() < 0.7
    if rng.random() < 0.3:
        # a rustc version string among the initial values of the data (writable unless RELRO proves it read-only)
        b.align()
        b.data += rng.choice(VERSIONS).encode("ascii") + b"\x00"
        b.filler()
    return b.view(bn, functions=functions, code_refs=refs, call_edges=edges, relro=relro)


def _check_one_warning_per_demoted_count(analysis):
    logged = _warnings()
    nonzero = set()
    for count in finding_counts(analysis):
        hits = [text for text in analysis.warnings if count.warn and count.warn in text]
        if count.warn and count.value:
            nonzero.add(count.key)
            assert hits == [count.warning()], count.key
            assert logged.count(count.warning()) == 1, count.key
            assert count.warning().startswith(f"{count.text()} "), count.key
            assert count.warning().startswith("at least ") == count.at_least, count.key
        else:
            assert hits == [], count.key
    det = analysis.detection
    versions = [text for text in analysis.warnings if VERSION_WARN in text]
    commits = [text for text in analysis.warnings if COMMIT_WARN in text]
    assert len(versions) == int(det.version_ambiguous)
    assert len(commits) == int(det.rustc_commit is None and bool(det.commits))
    if det.version_ambiguous:
        nonzero.add("version_ambiguous")
        assert versions[0].startswith(("at least " if det.chosen_from_cut("version") else "") + f"{len(det.versions)} ")
    if commits:
        nonzero.add("commit_ambiguous")
    # a determined version or commit marked uncertain (no static fact) is warned once, with its count
    toolchain = [text for text in analysis.warnings if TOOLCHAIN_WRITABLE_WARN in text]
    demoted = (int(det.rustc_version is not None and not det.version_static)
               + int(det.rustc_commit is not None and not det.commit_static))
    assert writable_toolchain_values(det) == demoted
    assert toolchain == ([f"{demoted} {TOOLCHAIN_WRITABLE_WARN}"] if demoted else [])
    assert logged.count(toolchain[0]) == 1 if toolchain else True
    if demoted:
        nonzero.add("writable_toolchain")
        if det.rustc_version is not None and not det.version_static:
            assert UNCERTAIN_NOTE in det.version_text() and UNCERTAIN_NOTE in det.date_text()
            assert UNCERTAIN_NOTE in det.rustc_label()
        if det.rustc_commit is not None and not det.commit_static:
            assert UNCERTAIN_NOTE in det.commit_text()
    # the export carries the same counts as the warnings
    data = to_json(analysis)
    for count in finding_counts(analysis):
        assert data["counts"][count.key] == {"count": count.value, "at_least": count.at_least}
    return nonzero


def test_every_ambiguous_and_writable_count_is_a_demotion_with_its_own_warning_text():
    view = _random_view(random.Random(0))
    counts = finding_counts(adapter.analyze(view))
    for count in counts:
        if count.key.startswith(("ambiguous_", "writable_")) or count.key in ("bytes_uncertain", "ambiguous"):
            assert count.warn, count.key
        else:
            assert count.key in NOT_DEMOTIONS and not count.warn, count.key
    texts = [count.warn for count in counts if count.warn]
    assert len(texts) == len(set(texts))  # each warning names exactly one class
    # every key of ambiguous_counts has its finding count (so a new demoted class cannot skip the warning)
    keys = {count.key for count in counts}
    assert all(f"ambiguous_{key}" in keys for key in ambiguous_counts(adapter.analyze(view)))


@pytest.mark.parametrize("cap", [256, 2, 1])
def test_property_every_nonzero_demotion_count_has_exactly_one_counted_warning(monkeypatch, cap):
    monkeypatch.setattr(adapter, "MAX_REFS_PER_ADDRESS", cap)
    seen = set()
    for seed in range(60):
        del bn.LOG[:]
        analysis = adapter.analyze(_random_view(random.Random(seed * 7 + cap)))
        seen |= _check_one_warning_per_demoted_count(analysis)
    # the random images exercise the classes the property is about
    expected = {"writable_strings", "writable_panic_locations", "writable_functions", "writable_crates",
                "ambiguous_functions", "version_ambiguous", "writable_toolchain"}
    if cap < 3:
        expected.add("ambiguous_refs_cut")
    assert expected <= seen, expected - seen


def _ambiguous_pair_view():
    """A 32-bit image whose RELRO pair is kept only by a tie rule (see test_invariants_pairambiguity)."""
    path = "src/server/handlers/http_conn.rs"
    b = Builder(4, rodata=0x10, data=0x1000)
    b.raw_rodata(b"x" * 0xF0)
    b.string(path)
    b.raw_rodata(b"x" * 0xE0)
    b.pair(0x100, 0x20)
    b.u32(8)
    b.u32(5)
    return b.view(bn, functions=[CODE], code_refs=[(CODE + 0x10, 0x1000)])


def test_the_finding_ambiguous_pairs_and_what_rests_on_them_are_warned_once_each():
    del bn.LOG[:]
    analysis = adapter.analyze(_ambiguous_pair_view())
    seen = _check_one_warning_per_demoted_count(analysis)
    assert {"ambiguous_strings", "ambiguous_panic_locations", "ambiguous_function_evidence"} <= seen


def test_the_finding_contested_bytes_and_a_static_tie_are_warned_once_each():
    b = Builder()
    base = b.string("overlapping text here")
    b.pair(base, 11)
    b.filler()
    b.pair(base + 4, 11)
    b.filler()
    static = b.location(MAIN, 1, 1)
    b.filler()
    view = b.view(bn, functions=[CODE], code_refs=[(CODE + 0x10, static)])
    del bn.LOG[:]
    seen = _check_one_warning_per_demoted_count(adapter.analyze(view))
    assert "bytes_uncertain" in seen
    # a static tie that writable evidence broke, counted and warned through the same counts and helper
    origins = assign({1: (("registry:a@1.0.0", "x.rs", True), ("registry:b@1.0.0", "y.rs", True),
                          ("registry:a@1.0.0", "z.rs", False))})
    assert origins[1].static_tied_with == ("registry:b@1.0.0",) and not origins[1].ambiguous_with
    tied = dataclasses.replace(adapter.analyze(view), votes=VoteResult(origins))
    warned = [text for text in demotion_warnings(tied) if "on their static evidence alone" in text]
    assert len(warned) == 1 and warned[0].startswith("1 function origins tie")


def test_the_adapter_has_no_warning_of_its_own_for_a_demoted_class():
    """Static check: the demoted classes are warned only by demotion_warnings (one loop, one place)."""
    source = inspect.getsource(adapter.analyze)
    assert "demotion_warnings(" in source
    for fragment in ("bytes_uncertain", "locations.ambiguous", "overlap the bytes of another",
                     "followed by bytes that also read", "version_ambiguous"):
        assert fragment not in source, fragment


def test_demotion_warnings_cover_an_undetermined_version_and_commit():
    b = Builder()
    for version in VERSIONS:
        b.raw_rodata(version.encode("ascii") + b"\x00")
    b.location(STD_OPTION, 1, 1)
    b.location("/rustc/" + "c" * 40 + "/library/core/src/result.rs", 2, 2)
    b.filler()
    del bn.LOG[:]
    analysis = adapter.analyze(b.view(bn))
    assert analysis.detection.version_ambiguous
    seen = _check_one_warning_per_demoted_count(analysis)
    assert {"version_ambiguous", "commit_ambiguous"} <= seen
    assert [w for w in demotion_warnings(analysis) if VERSION_WARN in w][0].startswith("2 ")


COMMIT_175 = "82e1608df" + "a" * 31


def _toolchain_view(*, version_writable: bool, commit_writable: bool, relro: bool = False):
    """A version string and a /rustc/ path of its commit, each either in .rodata or among the data's initial values."""
    b = Builder()
    b.raw_rodata(b"\x00" * 8)
    version = VERSIONS[0].encode("ascii") + b"\x00"
    path = f"/rustc/{COMMIT_175}/library/core/src/option.rs".encode("ascii") + b"\x00"
    b.location(MAIN, 1, 1)
    b.filler()
    for blob, writable in ((version, version_writable), (path, commit_writable)):
        if writable:
            b.align()
            b.data += blob
            b.filler()
        else:
            b.raw_rodata(blob)
    return b.view(bn, relro=relro)


@pytest.mark.parametrize("version_writable,commit_writable,expected", [
    (False, False, 0), (True, False, 2), (False, True, 1), (True, True, 2)])
def test_the_finding_a_toolchain_value_from_writable_data_is_warned_once_with_its_count(
        version_writable, commit_writable, expected):
    """A determined rustc version or commit read only from writable data is demoted and counted in ONE warning
    (a commit chosen by the short commit of a writable version string is no static fact either)."""
    del bn.LOG[:]
    analysis = adapter.analyze(_toolchain_view(version_writable=version_writable, commit_writable=commit_writable))
    det = analysis.detection
    assert det.rustc_version == "1.75.0" and det.rustc_commit == COMMIT_175
    assert det.version_static == (not version_writable)
    assert writable_toolchain_values(det) == expected
    seen = _check_one_warning_per_demoted_count(analysis)
    assert ("writable_toolchain" in seen) == bool(expected)
    warned = [text for text in demotion_warnings(analysis) if TOOLCHAIN_WRITABLE_WARN in text]
    assert warned == ([f"{expected} {TOOLCHAIN_WRITABLE_WARN}"] if expected else [])
    data = to_json(analysis)
    assert warned == [text for text in data["warnings"] if TOOLCHAIN_WRITABLE_WARN in text]
    # proven read-only after relocation (RELRO), the same bytes are static facts and nothing is warned
    del bn.LOG[:]
    proven = adapter.analyze(_toolchain_view(version_writable=version_writable, commit_writable=commit_writable,
                                             relro=True))
    assert proven.detection.version_static and proven.detection.commit_static
    assert not [text for text in proven.warnings if TOOLCHAIN_WRITABLE_WARN in text]


# 2. evidence cut by the reference caps


def _capped_view():
    b = Builder()
    b.raw_rodata(b"\x00" * 8)
    serde = b.location(SERDE, 1, 1)
    main = b.location(MAIN, 2, 2)
    b.filler()
    first, second, caller = CODE, CODE + 0x100, CODE + 0x200
    # ``first`` refers to the serde location three times, ``second`` once; with a cap of 2 per address only the
    # first two references are read, so ``second`` loses its serde evidence and ``first`` some of it
    refs = [(first + 0x10, serde), (first + 0x18, serde), (first + 0x20, serde), (second + 0x10, serde),
            (second + 0x20, main)]
    view = b.view(bn, functions=[first, second, caller], code_refs=refs,
                  call_edges=[(first, caller)])
    return view, first, second, caller


def test_the_finding_a_function_resting_on_a_capped_target_carries_the_cut_note(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_REFS_PER_ADDRESS", 2)
    view, first, second, caller = _capped_view()
    del bn.LOG[:]
    analysis = adapter.analyze(view)
    origins = analysis.origins
    assert analysis.refs_capped == 1
    assert origins[first].refs_cut and CUT_PREFIX + REFS_CUT_NOTE in origins[first].tag_text
    # ``second`` got only the uncapped main location: its evidence of that target is complete
    assert not origins[second].refs_cut and CUT_PREFIX not in origins[second].tag_text
    if caller in origins:  # a vote over a cut caller inherits the note
        assert origins[caller].refs_cut
    seen = _check_one_warning_per_demoted_count(analysis)
    assert "ambiguous_refs_cut" in seen
    data = to_json(analysis)
    items = {item["address"]: item for item in data["functions"]["items"]}
    assert items[first]["refs_cut"] is True and items[second]["refs_cut"] is False
    assert data["ambiguous"]["refs_cut"] >= 1 and data["ambiguous_at_least"]["refs_cut"] is True


def test_property_the_cut_note_does_not_depend_on_reference_order(monkeypatch):
    """Whatever order the references come in, every function that got evidence from a capped target is marked,
    and no function whose every target was read in full is."""
    monkeypatch.setattr(adapter, "MAX_REFS_PER_ADDRESS", 2)
    rng = random.Random(5)
    exercised = 0
    for _ in range(30):
        view = _random_view(rng)
        counts = {}
        for _source, target in view.code_refs:
            counts[target] = counts.get(target, 0) + 1
        analysis = adapter.analyze(view)
        capped = {target for target, refs in analysis.location_refs.items() if counts.get(target, 0) > 2}
        cut = {f for target in capped for f, _ in analysis.location_refs[target] if f is not None}
        exercised += bool(cut)
        for start, origin in analysis.origins.items():
            if origin.source == "evidence":
                assert origin.refs_cut == (start in cut), hex(start)
                assert (CUT_PREFIX in origin.tag_text) == origin.refs_cut
    assert exercised  # some random images do cut a target's references


def test_assign_and_vote_carry_the_cut_mark():
    evidence = evidence_from_paths({1: [MAIN], 2: [SERDE]})
    origins = assign(evidence, refs_cut=[1])
    assert origins[1].refs_cut and not origins[2].refs_cut
    assert origins[1].tag_text.endswith(f"{CUT_PREFIX}{REFS_CUT_NOTE})")
    voted = vote(origins, {3: [1]}, max_depth=1)
    assert voted.origins[3].refs_cut and CUT_PREFIX in voted.origins[3].tag_text
    assert FunctionOrigin(4, "std").tag_text == "std"
