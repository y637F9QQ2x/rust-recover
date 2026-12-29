"""Invariants of the last fixes, each asserted for the whole defect class rather than one call site.

1. Bounded work: the ``.rs`` source path test runs once per distinct text for every pass over the string slices
   (panic location match, code reference targets, crate inventory), never once per slice, and itself does no
   Python loop per character.
2. Records: an annotation is recorded only after its write succeeded, so a failed write never leaves a record
   entry that Remove Annotations could later take for this plugin's (and delete from an identical user one).
3. Fact provenance: one rustc version string in the data sections is still cross-checked against the file behind
   the view (ELF ``.comment``); a disagreeing one there makes the version ambiguous, a failed search leaves it
   "not determined".
"""

from __future__ import annotations

import random
import sys

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import paths as paths_module
from rust_recover.core.image import KIND_RODATA, Image, Region
from rust_recover.core.location import match_locations
from rust_recover.core.paths import MAX_PATH, SourcePathMemo, is_rust_source_path
from rust_recover.core.plan import PlanOptions
from rust_recover.core.report import crate_inventory
from rust_recover.core.strslice import RustStr, ScanResult
from rustimage import VERSION_TEXT, sample

F = bn.SegmentFlag


# 1. bounded work


def _reference(text) -> bool:
    """The specification of :func:`is_rust_source_path` (the former per-character definition)."""
    if not isinstance(text, str) or not 4 <= len(text) <= MAX_PATH or not text.endswith(".rs"):
        return False
    if any(ord(ch) < 0x20 or ch == "\x7f" for ch in text):
        return False
    name = text.replace("\\", "/").rsplit("/", 1)[-1]
    return len(name) > 3 and not name.startswith(" ")


def test_the_source_path_test_matches_its_specification_on_random_text():
    rng = random.Random(20261229)
    alphabet = ["a", "/", "\\", " ", ".", "r", "s", "\x00", "\x1f", "\x7f", "\t", "\n", "\u00e9", "\u2028", "x"]
    for _ in range(5000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 12)))
        for candidate in (text, text + ".rs", "src/" + text + ".rs"):
            assert is_rust_source_path(candidate) is _reference(candidate), repr(candidate)
    for edge in (None, 3, "", ".rs", "a.rs", "/a.rs", " ab.rs", "abc.rs", "x" * (MAX_PATH - 3) + ".rs",
                 "x" * (MAX_PATH - 2) + ".rs", "dir\\ x.rs", "dir/ x.rs", "d\\abc.rs"):
        assert is_rust_source_path(edge) is _reference(edge), repr(edge)


def test_the_source_path_test_has_no_python_loop_per_character():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(is_rust_source_path).lstrip())
    assert not any(isinstance(node, (ast.For, ast.While, ast.comprehension)) for node in ast.walk(tree))


def test_the_memo_tests_each_distinct_text_once(monkeypatch):
    calls = []
    original = paths_module.is_rust_source_path
    monkeypatch.setattr(paths_module, "is_rust_source_path", lambda text: (calls.append(text), original(text))[1])
    memo = SourcePathMemo()
    texts = ["src/main.rs", "hello", "src/main.rs", "x" * 4000 + ".rs", "hello", None]
    assert [memo(t) for t in texts * 50] == [_reference(t) for t in texts] * 50
    assert sorted(calls) == sorted({"src/main.rs", "hello", "x" * 4000 + ".rs"}) and memo.checks == 3


def _shared_slices(count: int, distinct: int) -> ScanResult:
    """``count`` slices whose texts are ``distinct`` long ``.rs`` paths (slices of one text share one ``str``)."""
    texts = [f"crates/c{i}/src/" + "d/" * 1500 + "lib.rs" for i in range(distinct)]
    items = tuple(RustStr(0x10_0000 + 16 * i, 0x1000 + 0x2000 * (i % distinct), len(texts[i % distinct]),
                          texts[i % distinct]) for i in range(count))
    return ScanResult(items, by_address={s.address: s for s in items})


def _memo_calls(monkeypatch):
    """The texts :class:`SourcePathMemo` tests (``classify`` runs its own test once per distinct path)."""
    calls = []
    original = paths_module.is_rust_source_path

    def counting(text):
        if sys._getframe(1).f_code.co_name == "__call__":
            calls.append(text)
        return original(text)
    monkeypatch.setattr(paths_module, "is_rust_source_path", counting)
    return calls


def test_every_core_pass_tests_each_distinct_text_once(monkeypatch):
    calls = _memo_calls(monkeypatch)
    strings = _shared_slices(20_000, 3)
    image = Image([Region(0x10_0000, bytes(16 * 20_000 + 16), KIND_RODATA)])
    locations = match_locations(image, strings)
    crate_inventory(strings, locations)
    match_locations(image, strings)
    # three distinct texts: three checks in all, however many slices and passes
    assert len(calls) == 3 and strings.source_paths.checks == 3


def test_the_analysis_tests_each_distinct_text_once(monkeypatch):
    """The adapter's pass over the slices (code reference targets) shares the memo of the core passes."""
    calls = _memo_calls(monkeypatch)
    analysis = adapter.analyze(sample(bn)[1]["view"])
    assert calls and len(calls) == len(set(calls)) == analysis.strings.source_paths.checks
    assert set(calls) == {item.text for item in analysis.strings.strings}


# 2. records after the write


def _raise(*args, **kwargs):
    raise RuntimeError("injected write failure")


def _tags(view):
    return [(start, str(tag.data)) for start, function in view._functions.items()
            for tag in function.get_function_tags(False, adapter.TAG_TYPE)]


def test_the_finding_a_failed_tag_write_is_never_recorded(monkeypatch):
    view = sample(bn)[1]["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    assert plan.tags
    monkeypatch.setattr(bn.Function, "add_tag", _raise)
    summary = adapter.apply_plan(view, plan)
    monkeypatch.undo()
    assert summary.errors >= len(plan.tags) and summary.tags == 0
    assert adapter.load_state(view)["tagged"] == []
    # the user then adds the very tag the failed run would have written: it is the user's and stays
    op = plan.tags[0]
    view.get_function_at(op.function).add_tag(adapter.TAG_TYPE, op.text)
    adapter.remove_annotations(view)
    assert (op.function, op.text) in _tags(view)


@pytest.mark.parametrize("target", ["view", "function"])
def test_a_failed_comment_write_is_never_recorded(monkeypatch, target):
    view = sample(bn)[1]["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True))
    monkeypatch.setattr(bn.BinaryView if target == "view" else bn.Function, "set_comment_at", _raise)
    adapter.apply_plan(view, plan)
    monkeypatch.undo()
    section = "data_comments" if target == "view" else "function_comments"
    assert adapter.load_state(view)[section] == []


def test_every_recorded_annotation_was_written():
    """With no failure, every record entry names an annotation that is in place (the record follows the write)."""
    view = sample(bn)[1]["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True)))
    record = adapter.load_state(view)
    assert sorted(map(tuple, record["tagged"])) == sorted(_tags(view))
    for start, address in record["function_comments"]:
        assert view.get_function_at(start).get_comment_at(address)
    for address in record["data_comments"]:
        assert view.get_comment_at(address)


# 3. the version cross-check


OTHER_VERSION = "rustc version 1.80.1 (3f5fd8dd4 2024-08-06)"


def _with_file(file_bytes):
    view = sample(bn)[1]["view"]
    if file_bytes is not None:
        view.parent_view = bn.BinaryView(file_bytes, view_type="Raw")
    return view


def test_the_finding_a_disagreeing_comment_version_makes_the_one_image_version_ambiguous():
    view = _with_file(b"\x00" * 64 + OTHER_VERSION.encode() + b"\x00" * 64)
    detection = adapter.analyze(view).detection
    assert detection.version_ambiguous and detection.rustc_version is None
    text = detection.version_text()
    assert "not determined" in text and "1.75.0" in text and "1.80.1" in text


def test_an_agreeing_comment_version_keeps_the_one_version():
    view = _with_file(b"\x00" * 64 + VERSION_TEXT.encode() + b"\x00" * 64)
    detection = adapter.analyze(view).detection
    assert not detection.version_ambiguous and detection.rustc_version == "1.75.0"


def test_without_a_file_behind_the_view_the_one_version_stays():
    detection = adapter.analyze(_with_file(None)).detection
    assert detection.rustc_version == "1.75.0" and not detection.version_ambiguous


def test_a_failed_search_of_the_file_never_shows_the_one_image_version_as_a_fact():
    view = sample(bn)[1]["view"]
    parent = bn.BinaryView(b"x" * 64, view_type="Raw")
    parent.read = _raise
    view.parent_view = parent
    detection = adapter.analyze(view).detection
    assert detection.rustc_version is None and detection.input_partial
    assert "not determined" in detection.version_text() and "1.75.0" in detection.version_text()
