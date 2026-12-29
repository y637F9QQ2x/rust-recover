from __future__ import annotations

from rust_recover.core.location import match_locations
from rust_recover.core.origin import FunctionOrigin
from rust_recover.core.plan import (MAX_PANICS_PER_COMMENT, PREFIX, VAR_BYTES, VAR_LOCATION, VAR_STR, PlanOptions,
                                    build_plan, merge_comment, panic_comment, preview, strip_own_lines)
from rust_recover.core.strslice import scan
from rustimage import sample


def _inputs():
    builder, info = sample()
    img = builder.image()
    strings = scan(img)
    locations = match_locations(img, strings)
    refs = {info["loc_main"]: ((0x30000, 0x30010), (0x30000, 0x30010)), info["loc_main2"]: ((0x30000, 0x30010),),
            info["loc_option"]: ((None, 0x40000),)}
    origins = {0x30000: FunctionOrigin(0x30000, "first-party"),
               0x30100: FunctionOrigin(0x30100, "registry:serde@1.0.188", "vote")}
    return info, strings, locations, refs, origins


def test_default_plan():
    info, strings, locations, refs, origins = _inputs()
    plan = build_plan(strings, locations, origins, refs)
    counts = plan.counts()
    assert counts == {"string_bytes": 9, "string_slices": 3, "panic_locations": 7, "comments": 2, "tags": 2}
    kinds = {op.address: op.kind for op in plan.data_vars if op.kind != VAR_BYTES}
    assert kinds[info["loc_main"]] == VAR_LOCATION and kinds[info["hello"][0]] == VAR_STR
    hello_bytes = next(op for op in plan.data_vars if op.address == info["hello"][1])
    assert hello_bytes.kind == VAR_BYTES and hello_bytes.length == 14
    assert [op.address for op in plan.data_vars] == sorted(op.address for op in plan.data_vars)
    site = next(op for op in plan.comments if op.address == 0x30010)
    assert site.function == 0x30000 and site.text == "panic at src/main.rs:10:5; src/main.rs:22:13"
    data_site = next(op for op in plan.comments if op.address == 0x40000)
    assert data_site.function is None and data_site.text.startswith("panic at /rustc/")
    assert [(t.function, t.text) for t in plan.tags] == [(0x30000, "first-party"),
                                                          (0x30100, "serde@1.0.188 (caller vote)")]


def test_options_switch_parts_off_and_on():
    info, strings, locations, refs, origins = _inputs()
    nothing = build_plan(strings, locations, origins, refs, PlanOptions(False, False, False, False, False))
    assert nothing.counts() == {"string_bytes": 0, "string_slices": 0, "panic_locations": 0, "comments": 0, "tags": 0}
    strings_only = build_plan(strings, locations, origins, refs, PlanOptions(True, False, False, True, False))
    assert strings_only.counts()["string_slices"] == 10  # locations are typed as plain slices then
    commented = {op.address: op.text for op in strings_only.comments}
    assert commented[info["hello"][0]] == "&str 14 bytes: \"Hello, world!\\n\""
    assert info["loc_main"] not in commented


def test_comment_helpers():
    assert preview("a\"b\\c\td\re") == "\"a\\\"b\\\\c\\td\\re\""
    assert preview("x" * 100, 10) == "\"" + "x" * 10 + "...\""
    many = [f"src/a.rs:{i}:1" for i in range(MAX_PANICS_PER_COMMENT + 3)]
    assert panic_comment(many).endswith("(and 3 more)")
    assert merge_comment("", "panic at x") == PREFIX + "panic at x"
    assert merge_comment("mine", "panic at x") == "mine\n" + PREFIX + "panic at x"
    assert merge_comment("mine\n" + PREFIX + "panic at x", "panic at x") is None
    assert merge_comment("mine\n" + PREFIX + "old", "new") == "mine\n" + PREFIX + "new"
    assert strip_own_lines("") is None and strip_own_lines("mine") is None
    assert strip_own_lines("mine\n" + PREFIX + "x") == "mine"
    assert strip_own_lines(PREFIX + "x") == ""
    assert strip_own_lines("a [rust-recover] b") is None  # not at the start of a line


def test_merge_comment_keeps_the_users_text_exactly():
    import random
    rng = random.Random(1234)
    pieces = ["", "\n", "user", "two words", " ", "\t", "a [rust-recover] b", "\r"]
    for _ in range(3000):
        user = "".join(rng.choice(pieces) for _ in range(rng.randrange(0, 6)))
        text = rng.choice(["panic at x", "panic at y", "&str 3 bytes"])
        merged = merge_comment(user, text)
        assert merged is not None and merged.endswith(PREFIX + text)
        assert merge_comment(merged, text) is None  # a second run changes nothing
        other = merge_comment(merged, "replaced")
        assert other is not None and PREFIX + text not in other.split("\n")
        assert strip_own_lines(other) == user
        assert strip_own_lines(merged) == user  # removing gives back the user's comment byte for byte
    assert merge_comment("\nuser", "x") == "\nuser\n" + PREFIX + "x"
    assert merge_comment("\nuser\n" + PREFIX + "x", "x") is None
    assert merge_comment("user\n\n", "x") == "user\n\n\n" + PREFIX + "x"
