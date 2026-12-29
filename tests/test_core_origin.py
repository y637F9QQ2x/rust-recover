from __future__ import annotations

import pytest

from rust_recover.core import origin as origin_module
from rust_recover.core.errors import ParseError
from rust_recover.core.origin import (SOURCE_EVIDENCE, SOURCE_VOTE, FunctionOrigin, assign, display,
                                      evidence_from_paths, rank, vote)
from rustimage import GIT, HASHBROWN, MAIN, SERDE, STD_OPTION


def test_rank_and_display():
    assert rank("first-party") > rank("registry:x@1.0.0") == rank("git:y@r") > rank("std") > rank("other")
    assert display("registry:serde@1.0.188") == "serde@1.0.188"
    assert display("git:tokio@abc") == "tokio@abc"
    assert display("std") == "std" and display("first-party") == "first-party" and display("registry:") == "registry:"


def test_highest_layer_wins():
    evidence = evidence_from_paths({
        1: [MAIN, STD_OPTION, STD_OPTION],
        2: [SERDE, STD_OPTION, HASHBROWN, HASHBROWN],
        3: [STD_OPTION],
        4: ["not a path"],
        5: [GIT],
    })
    assert 4 not in evidence
    origins = assign(evidence)
    assert origins[1].label == "first-party" and origins[1].files == (MAIN,) and origins[1].evidence == 3
    assert origins[2].label == "registry:hashbrown@0.14.0"  # the most references within the crate layer
    assert origins[3].label == "std" and origins[3].tag_text == "std"
    assert origins[5].label == "git:tokio@a1b2c3d" and origins[5].source == SOURCE_EVIDENCE
    assert 4 not in origins


def test_ties_and_file_cap():
    paths = [f"src/f{i:02}.rs" for i in range(20)]
    origins = assign({7: [("registry:b@1.0.0", "x.rs"), ("registry:a@1.0.0", "y.rs")],
                      8: [("first-party", p) for p in paths], 9: [("bogus", "z.rs")]})
    assert origins[7].label == "registry:a@1.0.0"
    assert len(origins[8].files) == origin_module.MAX_FILES and origins[8].files_capped
    assert 9 not in origins
    with pytest.raises(ParseError):
        assign({"x": [("std", "a.rs")]})  # type: ignore[dict-item]


def _labelled(**labels):
    return {int(k[1:]): FunctionOrigin(int(k[1:]), v) for k, v in labels.items()}


def test_vote_rounds_cycles_and_disagreement():
    origins = _labelled(f1="first-party", f2="registry:serde@1.0.0")
    callers = {
        10: [1],  # only first-party callers -> first-party (depth 1)
        11: [1, 2],  # callers disagree -> stays unknown
        12: [10, 12],  # self-recursive, caller labelled in round 1 -> depth 2
        13: [12, 14],  # 14 is never labelled
        14: [13],  # cycle 13 <-> 14 without a labelled entry: never labelled
        15: [],  # no callers
        16: None,  # too many callers
        1: [99],  # already labelled: untouched
    }
    result = vote(origins, callers, max_depth=3)
    assert result.origins[10].label == "first-party" and result.origins[10].source == SOURCE_VOTE
    assert result.origins[10].depth == 1 and result.origins[10].tag_text == "first-party (caller vote)"
    assert result.origins[12].depth == 2
    assert {11, 13, 14, 15, 16}.isdisjoint(result.origins)
    assert result.voted == 2 and not result.capped and result.too_many_callers == 1
    assert result.origins[1] is origins[1]


def test_vote_depth_and_count_caps():
    origins = _labelled(f1="std")
    chain = {10: [1], 11: [10], 12: [11]}
    assert set(vote(origins, chain, max_depth=1).origins) == {1, 10}
    assert set(vote(origins, chain, max_depth=0).origins) == {1}
    capped = vote(origins, {10: [1], 11: [1], 12: [1]}, max_count=2)
    assert capped.voted == 2 and capped.capped
    with pytest.raises(ParseError):
        vote(origins, chain, max_depth=-1)
    with pytest.raises(ParseError):
        vote(origins, chain, max_depth=origin_module.MAX_DEPTH + 1)
    with pytest.raises(ParseError):
        vote(origins, chain, max_count=-1)


def test_toolchain_build_crates_are_marked():
    from rustimage import HASHBROWN
    from rust_recover.core.origin import TOOLCHAIN_NOTE
    origins = assign(evidence_from_paths({1: [STD_OPTION, HASHBROWN], 2: [SERDE], 3: [MAIN, HASHBROWN]}))
    assert origins[1].label == "registry:hashbrown@0.14.0" and origins[1].toolchain_build
    assert origins[1].tag_text == "hashbrown@0.14.0" + TOOLCHAIN_NOTE
    assert not origins[2].toolchain_build and origins[2].tag_text == "serde@1.0.188"
    assert not origins[3].toolchain_build  # first-party is never a toolchain build
    result = vote(origins, {10: [1], 11: [2], 12: [1, 1]})
    assert result.origins[10].toolchain_build
    assert result.origins[10].tag_text == "hashbrown@0.14.0" + TOOLCHAIN_NOTE + " (caller vote)"
    assert not result.origins[11].toolchain_build


def test_toolchain_dependency_without_src_is_not_first_party():
    """Newer official builds store std's dependencies under /cargo/registry/<hash>/ (no src/)."""
    from rust_recover.core.origin import TOOLCHAIN_NOTE
    hashbrown = "/cargo/registry/25cdd57fae9f0462\\hashbrown-0.17.1\\src\\raw.rs"
    std_map = f"/rustc/{'0' * 40}/library/std/src/collections/hash/map.rs"
    origins = assign(evidence_from_paths({1: [std_map, hashbrown], 2: [hashbrown]}))
    assert origins[1].label == "registry:hashbrown@0.17.1" and origins[1].toolchain_build
    assert origins[1].tag_text == "hashbrown@0.17.1" + TOOLCHAIN_NOTE
    assert origins[2].label != "first-party"


def test_distribution_built_std_and_vendored_paths_are_not_first_party():
    origins = assign(evidence_from_paths({
        1: ["/usr/src/rustc-1.75.0/library/core/src/option.rs"] * 3,
        2: ["/builddir/build/BUILD/rustc-1.75.0-src/library/std/src/io/mod.rs"],
        3: ["/build/rustc-1.75.0-src/library/alloc/src/raw_vec.rs"],
        4: ["/build/proj/vendor/serde/src/de.rs"],
        5: ["src/main.rs", "/usr/src/rustc-1.75.0/library/core/src/option.rs"]}))
    assert [origins[i].label for i in (1, 2, 3)] == ["std", "std", "std"]
    assert origins[4].label == "registry:serde"
    assert origins[5].label == "first-party"
