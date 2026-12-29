"""Property and fault-injection tests of the two classes of defect fixed together.

1. A cap that leaves functions out of the caller vote must make the function counts lower bounds
   (``lower_bounds(...).functions``): seeded random call graphs compare a capped run with an uncapped one.
2. Every core pass over a large result polls cancellation through :class:`Poller`: a cancel request that
   arrives in the middle of the pass is honored within ``POLL_EVERY`` items.
"""

from __future__ import annotations

import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import strslice
from rust_recover.core.detect import detect
from rust_recover.core.errors import POLL_EVERY, Cancelled, ParseError, Poller
from rust_recover.core.image import KIND_DATA, KIND_RODATA, Image, Region
from rust_recover.core.location import LocationResult
from rust_recover.core.origin import FunctionOrigin, vote
from rust_recover.core.report import Analysis, crate_inventory, lower_bounds, origin_count_texts, summary_line, \
    to_json
from rust_recover.core.strslice import RustStr, ScanResult, scan
from rustimage import CODE, sample

SEED = 20261229


# Poller


def test_poller_rejects_a_bad_interval():
    for every in (0, -1, True, 1.5, "2"):
        with pytest.raises(ParseError):
            Poller(None, every)  # type: ignore[arg-type]


def test_poller_property_honors_a_cancel_within_one_interval():
    rng = random.Random(SEED)
    for _ in range(300):
        every = rng.randint(1, 40)
        turns_true = rng.randint(1, 200)
        asked = []

        def cancelled():
            asked.append(1)
            return len(asked) >= turns_true

        poll = Poller(cancelled, every, "stop")
        with pytest.raises(Cancelled, match="stop"):
            for _ in range(turns_true * every + every):
                poll()
        # the callback is asked on the first call and then every ``every`` calls, never more often
        assert poll.calls == (turns_true - 1) * every + 1
        assert len(asked) == turns_true


def test_poller_without_a_callback_or_a_false_one_never_raises():
    for cancelled in (None, lambda: False):
        poll = Poller(cancelled, 3)
        assert list(poll.each(range(100))) == list(range(100))
        assert poll.calls == 100


# cancellation of every pass


def _late_cancel(after: int):
    """A cancel callback that answers True from its ``after``-th call on (the pass must be inside its loop)."""
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) >= after

    return cancelled, calls


def _many_strings(count: int):
    items = tuple(RustStr(0x100000 + 16 * i, 0x10, 11, f"src/m{i}.rs") for i in range(count))
    return ScanResult(items, by_address={s.address: s for s in items})


def _big_analysis(count: int) -> Analysis:
    strings = _many_strings(count)
    origins = {i: FunctionOrigin(i, "first-party", files=(f"src/m{i}.rs",), evidence=1) for i in range(count)}
    return Analysis(detect(Image([Region(0, b"x", "ro", KIND_RODATA)], pointer_size=8)), strings, LocationResult(), vote(origins, {}), functions_total=count)


PASSES = {
    "vote": lambda c: vote({0: FunctionOrigin(0, "std")}, {i: [0] for i in range(1, 3 * POLL_EVERY)},
                           max_depth=1, cancelled=c),
    "crate_inventory": lambda c: crate_inventory(_many_strings(3 * POLL_EVERY), LocationResult(), cancelled=c),
    "to_json": lambda c: to_json(_big_analysis(3 * POLL_EVERY), cancelled=c),
    "resolve": lambda c: strslice._resolve(list(_many_strings(3 * POLL_EVERY).strings), 8, False, 0, False,
                                           cancelled=c),
}


@pytest.mark.parametrize("name", sorted(PASSES))
def test_every_pass_honors_a_cancel_in_the_middle(name):
    run = PASSES[name]
    full = run(lambda: False)
    assert full == run(None)  # polling does not change the result
    for after in (1, 2, 3):
        cancelled, calls = _late_cancel(after)
        with pytest.raises(Cancelled):
            run(cancelled)
        assert len(calls) == after  # raised at the first True answer, inside the loop for after > 1


# pointer read as a length


def _base0_image(genuine_text: str = "src/main.rs"):
    """Read-only data at 0: 64 junk bytes, then packed strings; data holds a pointer word, then a genuine pair."""
    junk = b"called `Option::unwrap()` on a `None` value, abcdefghijklmnopqrs"
    assert len(junk) == 64
    tail = b"...more text with no NUL" + b"x" * 80
    rodata = junk + b"unrelated text that follows" + genuine_text.encode() + tail
    target = rodata.index(genuine_text.encode())
    data = (0x40).to_bytes(8, "little") + target.to_bytes(8, "little") + len(genuine_text).to_bytes(8, "little")
    image = Image([Region(0, rodata, ".rodata", KIND_RODATA), Region(0x10000, data, ".data", KIND_DATA)],
                  pointer_size=8)
    return image, target


def test_a_pointer_slot_is_not_taken_as_the_length_of_a_false_pair():
    image, target = _base0_image()
    assert 0x40 <= target  # the false pair (0x40, target) would span the genuine string
    result = scan(image)
    assert [(s.address, s.target, s.text) for s in result.strings] == [(0x10008, target, "src/main.rs")]
    assert result.alternate_pairs == 1


def test_a_chain_of_adjacent_candidates_keeps_the_last_valid_reading():
    # four words w0..w3 where (w0, w1), (w1, w2) and (w2, w3) all decode: the length of (w1, w2) points into
    # its own text, so it gives way to (w2, w3); (w0, w1) then does not give way to a pair that is dropped
    rodata = b"A" * 0x30
    words = [0x20, 0x08, 0x10, 0x04]
    data = b"".join(w.to_bytes(4, "little") for w in words)
    image = Image([Region(0, rodata, "ro", KIND_RODATA), Region(0x1000, data, "d", KIND_DATA)], pointer_size=4)
    result = scan(image)
    assert [(s.address, s.target, s.length) for s in result.strings] == [(0x1000, 0x20, 8), (0x1008, 0x10, 4)]
    assert result.alternate_pairs == 1


def test_a_genuine_pair_whose_length_points_elsewhere_still_wins():
    low = Region(0, b"z" * 0x20, "low", KIND_RODATA)
    rodata = Region(0x1000, b"w" * 0x40, "ro", KIND_RODATA)
    data = Region(0x2000, (0x1000).to_bytes(4, "little") + (0xC).to_bytes(4, "little") + (4).to_bytes(4, "little"),
                  "d", KIND_DATA)
    result = scan(Image([low, rodata, data], pointer_size=4))
    assert [(s.address, s.text) for s in result.strings] == [(0x2000, "w" * 12)]


# vote candidate cap -> lower bounds


def _shared_callee_view(shared: int, only_main: int):
    """The sample view plus ``shared`` callees of main and serde_fn (never voted) and ``only_main`` of main."""
    _, info = sample(bn)
    view = info["view"]
    extra = CODE + 0x800
    for i in range(shared):
        view.add_fake_function(extra)
        view.call_edges += [(info["main"], extra), (info["serde_fn"], extra)]
        extra += 0x10
    for i in range(only_main):
        view.add_fake_function(extra)
        view.call_edges.append((info["main"], extra))
        extra += 0x10
    return view


def test_the_vote_candidate_cap_makes_function_counts_lower_bounds():
    view = _shared_callee_view(8, 3)
    capped = adapter.analyze(view, adapter.AnalyzeOptions(vote_max_functions=2))
    assert any("candidate functions at most" in w for w in capped.warnings)
    assert not capped.votes.capped  # the vote itself never reached its cap ...
    assert capped.functions_partial and lower_bounds(capped).functions  # ... but its candidates were cut
    texts = origin_count_texts(capped)
    assert texts["unknown"].startswith("at most") and texts["first-party"].startswith("at least")
    assert "at least" in summary_line(capped)
    assert to_json(capped)["functions"]["at_least"] is True  # type: ignore[index]
    full = adapter.analyze(view, adapter.AnalyzeOptions(vote_max_functions=100))
    assert full.votes.voted > capped.votes.voted


def _random_view(rng: random.Random):
    _, info = sample(bn)
    view = info["view"]
    labelled = [info["main"], info["serde_fn"], info["std_fn"], info["git_fn"]]
    added = []
    extra = CODE + 0x800
    for _ in range(rng.randint(0, 40)):
        view.add_fake_function(extra)
        added.append(extra)
        extra += 0x10
    pool = labelled + added
    for callee in added:
        for caller in rng.sample(pool, rng.randint(1, 3)):
            if caller != callee:
                view.call_edges.append((caller, callee))
    return view


def test_property_a_capped_vote_never_presents_lost_labels_as_exact():
    rng = random.Random(SEED)
    lost_runs = 0
    for _ in range(60):
        view = _random_view(rng)
        depth = rng.randint(1, 3)
        full = adapter.analyze(view, adapter.AnalyzeOptions(vote_depth=depth, vote_max_functions=10_000,
                                                            vote_max_callers=rng.choice([1, 2, 32])))
        cap = rng.randint(1, 6)
        capped = adapter.analyze(view, adapter.AnalyzeOptions(vote_depth=depth, vote_max_functions=cap,
                                                              vote_max_callers=rng.choice([1, 2, 32])))
        exact = adapter.analyze(view, adapter.AnalyzeOptions(vote_depth=depth, vote_max_functions=10_000,
                                                             vote_max_callers=10_000))
        for run in (full, capped):
            if set(run.origins) != set(exact.origins):  # some function the vote would label was left out
                lost_runs += 1
                assert lower_bounds(run).functions, run.warnings
            if not lower_bounds(run).functions:
                assert set(run.origins) == set(exact.origins)
    assert lost_runs > 0  # the property was exercised
