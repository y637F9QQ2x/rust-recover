"""Invariants that hold for the whole package, each asserted globally rather than per call site.

1. Fact provenance: every rendered value (comment, tag, report row, export item) either comes from bytes that
   cannot change at run time or carries the uncertainty note; nothing protected is ever overwritten.
2. Bounded and cancellable: every cap that cuts a result says "at least N" at warn level; the expensive passes
   are memoized and poll cancellation.
3. Heavy records are slotted dataclasses.
"""

from __future__ import annotations

import functools
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import detect as detect_module
from rust_recover.core import origin as origin_module
from rust_recover.core import strslice
from rust_recover.core.detect import Detection, Evidence, detect, detect_more
from rust_recover.core.errors import POLL_EVERY, Cancelled, Poller, at_least, cap_text
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, STATIC_KINDS, Image, Region
from rust_recover.core.location import PanicLocation, match_locations, record_size
from rust_recover.core.origin import FunctionOrigin, assign, evidence_from_paths, vote
from rust_recover.core.plan import CommentOp, DataVarOp, PlanOptions, TagOp, build_plan
from rust_recover.core.provenance import STATIC, UNCERTAIN_NOTE, WRITABLE, label, qualify
from rust_recover.core.report import (Analysis, CrateInfo, crate_inventory, files_capped, first_party_by_file,
                                      first_party_markdown, markdown, origin_counts, to_json, writable_counts)
from rust_recover.core.strslice import RustStr, scan
from rustimage import sample

COMMIT = "0" * 40
PATHS = ("src/main.rs", "src/lib.rs", f"/rustc/{COMMIT}/library/core/src/option.rs",
         ".cargo/registry/src/index.crates.io-6f17d22bba15001f/serde-1.0.188/src/de.rs")


# 1. provenance


def _mixed_image(seed: int):
    """Read-only text, plus ``&str`` pairs and panic locations spread over relocation read-only and writable data."""
    rng = random.Random(seed)
    rodata = bytearray(b"\x00" * 16)
    targets = []
    for text in PATHS + ("hello there", "another text"):
        targets.append((0x1000 + len(rodata), text))
        rodata += text.encode() + b"\x00"
    regions = {KIND_RELRO: bytearray(), KIND_DATA: bytearray()}
    bases = {KIND_RELRO: 0x10000, KIND_DATA: 0x20000}
    for _ in range(rng.randint(4, 12)):
        address, text = rng.choice(targets)
        kind = rng.choice((KIND_RELRO, KIND_DATA))
        blob = regions[kind]
        blob += address.to_bytes(8, "little") + len(text).to_bytes(8, "little")
        if text.endswith(".rs"):
            blob += rng.randint(1, 900).to_bytes(4, "little") + rng.randint(1, 80).to_bytes(4, "little")
        blob += b"\x00" * 8  # a gap, so records never chain into each other
    image = Image([Region(0x1000, bytes(rodata), ".rodata", KIND_RODATA)] +
                  [Region(bases[kind], bytes(blob), kind, kind) for kind, blob in regions.items() if blob],
                  pointer_size=8)
    return image


def _analysis(image):
    strings = scan(image)
    locations = match_locations(image, strings)
    refs = {}
    paths = {}
    for index, item in enumerate(strings.strings):
        function = 0x40000 + 0x100 * (index % 5)
        refs.setdefault(item.address, ((function, function + 0x10 + index),))
        loc = locations.at(item.address)
        if loc is not None or item.text.endswith(".rs"):
            paths.setdefault(function, []).append((item.text, loc.static if loc is not None else item.static))
    origins = assign(evidence_from_paths(paths))
    votes = vote(origins, {})
    location_refs = {loc.address: refs[loc.address] for loc in locations.locations}
    det = detect(image)
    return Analysis(det, strings, locations, votes, crate_inventory(strings, locations), location_refs,
                    functions_total=len(origins)), paths


@pytest.mark.parametrize("seed", range(40))
def test_every_rendered_fact_is_static_or_marked_uncertain(seed):
    image = _mixed_image(seed)
    analysis, paths = _analysis(image)
    strings, locations = analysis.strings, analysis.locations
    # provenance is decided from the region kind of the bytes the value was read from, and from nothing else
    for item in strings.strings:
        assert item.static == image.is_static(item.address, 16)
        assert item.static == (image.region_at(item.address).kind in STATIC_KINDS)
    for loc in locations.locations:
        assert loc.static == image.is_static(loc.address, record_size(8))
        assert loc.rendered() == (loc.text() if loc.static else f"{loc.text()} {UNCERTAIN_NOTE}")
    plan = build_plan(strings, locations, analysis.origins, analysis.location_refs,
                      PlanOptions(comment_strings=True))
    for op in plan.comments:
        if op.function is None:  # a string comment at the pair
            item = strings.at(op.address)
            assert op.text.endswith(UNCERTAIN_NOTE) != item.static, op
            continue
        cited = [loc for loc in locations.locations
                 if any(address == op.address for _, address in analysis.location_refs[loc.address])]
        assert cited
        for loc in cited:
            assert loc.rendered() in op.text
            if loc.static:
                assert f"{loc.text()} {UNCERTAIN_NOTE}" not in op.text
    for op in plan.tags:
        origin = analysis.origins[op.function]
        evidence = [static for path, static in paths[op.function]
                    if origin_module.classify(path).label == origin.label]
        assert origin.uncertain == (not any(evidence))
        assert (UNCERTAIN_NOTE in op.text) == origin.uncertain
    data = to_json(analysis)
    for item in data["strings"]["items"]:
        assert item["provenance"] == label(strings.at(item["address"]).static)
    for item in data["panic_locations"]["items"]:
        assert item["provenance"] == label(locations.at(item["address"]).static)
    for item in data["functions"]["items"]:
        assert item["provenance"] == label(not analysis.origins[item["address"]].uncertain)
    assert data["writable"] == writable_counts(analysis)
    text = markdown(analysis)
    counts = writable_counts(analysis)
    assert f"marked uncertain) | {counts['strings']} |" in text
    first = first_party_markdown(analysis)
    for function, origin in analysis.origins.items():
        if origin.label == "first-party" and origin.uncertain:
            assert f"`{function:#x}` sub_{function:x} {UNCERTAIN_NOTE}" in first


def test_qualify_and_labels():
    assert qualify("x", True) == "x" and qualify("x", False) == f"x {UNCERTAIN_NOTE}"
    assert label(True) == STATIC and label(False) == WRITABLE


def test_a_vote_from_an_uncertain_caller_is_uncertain():
    origins = {1: FunctionOrigin(1, "std", uncertain=True), 2: FunctionOrigin(2, "std")}
    result = vote(origins, {3: [1, 2], 4: [2]}, max_depth=1)
    assert result.origins[3].uncertain and UNCERTAIN_NOTE in result.origins[3].tag_text
    assert not result.origins[4].uncertain and UNCERTAIN_NOTE not in result.origins[4].tag_text


def test_adapter_marks_records_in_writable_sections(monkeypatch):
    """The same view with its data section read as writable: every panic comment and tag carries the note."""
    _, info = sample(bn)
    view = info["view"]
    static = adapter.analyze(view)
    assert all(loc.static for loc in static.locations.locations)
    monkeypatch.setattr(adapter, "_is_relro", lambda *args: False)
    analysis = adapter.analyze(view)
    assert analysis.locations.locations and not any(loc.static for loc in analysis.locations.locations)
    plan = adapter.plan_for(analysis, PlanOptions())
    adapter.apply_plan(view, plan)
    main = view.get_function_at(info["main"])
    assert main.comments[info["main"] + 0x10].endswith(UNCERTAIN_NOTE)
    assert all(UNCERTAIN_NOTE in op.text for op in plan.tags)


# 1b. never overwrite what is protected


@pytest.mark.parametrize("how", ["symbol", "symbol-read-fails", "user", "no-auto-flag"])
def test_a_protected_variable_is_never_retyped(monkeypatch, how):
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][0]
    original_type = bn.Type.array(bn.Type.char(), 16)
    if how == "user":
        view.define_user_data_var(address, original_type)
    else:
        var = view.define_auto_data_var(address, original_type)
        if how == "symbol":
            view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, address, "PDB_NAME"))
        elif how == "symbol-read-fails":
            monkeypatch.setattr(view, "get_symbol_at", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
        else:
            del var.auto_discovered
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert str(view.get_data_var_at(address).type) == str(original_type)
    assert summary.kept_user_data >= 1
    if how == "symbol-read-fails":
        assert any("left as it is" in text for level, text, _ in bn.LOG if level == "warn")


def test_an_unnamed_auto_variable_is_still_typed():
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][0]
    view.define_auto_data_var(address, bn.Type.array(bn.Type.char(), 16))
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert str(view.get_data_var_at(address).type) == "struct RustStr"


def test_a_named_variable_inside_new_string_bytes_is_kept():
    _, info = sample(bn)
    view = info["view"]
    target = info["hello"][1]
    view.define_auto_data_var(target + 2, bn.Type.char())
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, target + 2, "exported_byte"))
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert view.get_data_var_at(target + 2) is not None and view.get_data_var_at(target) is None
    assert summary.kept_user_data >= 1


@pytest.mark.parametrize("flow", ["apply", "remove"])
def test_an_unreadable_record_is_never_overwritten_or_dropped(monkeypatch, flow):
    _, info = sample(bn)
    view = info["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    adapter.apply_plan(view, plan)
    before = view.get_metadata(adapter.METADATA_KEY)
    assert before is not None
    monkeypatch.setattr(view, "query_metadata", lambda key: (_ for _ in ()).throw(RuntimeError("unreadable")))
    if flow == "apply":
        adapter.apply_plan(view, plan)
    else:
        summary = adapter.remove_annotations(view)
        assert summary.errors >= 1
    assert view.get_metadata(adapter.METADATA_KEY) == before
    adapter._restore_raw_state(view, adapter._UNREADABLE)  # never writes what it could not read
    assert view.get_metadata(adapter.METADATA_KEY) == before


# 2. caps say "at least N"


def _view():
    return sample(bn)[1]["view"]


CAPS = {
    "strings": lambda mp: adapter.AnalyzeOptions(strslice.ScanOptions(max_results=2)),
    "text-memory": lambda mp: (mp.setattr(strslice, "MAX_TEXT_MEMORY", 120), adapter.AnalyzeOptions())[1],
    "decode-work": lambda mp: (mp.setattr(adapter, "scan", functools.partial(scan, max_decode_work=40)),
                               adapter.AnalyzeOptions())[1],
    "locations": lambda mp: adapter.AnalyzeOptions(max_locations=1),
    "evidence": lambda mp: (mp.setattr(adapter, "detect", functools.partial(detect, max_evidence=1)),
                            adapter.AnalyzeOptions())[1],
    "vote-candidates": lambda mp: adapter.AnalyzeOptions(vote_max_functions=0 + 1, vote_depth=3),
    "callees": lambda mp: (mp.setattr(adapter, "MAX_CALLEES", 1), adapter.AnalyzeOptions())[1],
    "refs": lambda mp: (mp.setattr(adapter, "MAX_REFS_PER_ADDRESS", 0), adapter.AnalyzeOptions())[1],
    "image": lambda mp: (mp.setattr(adapter, "image_from_view", functools.partial(adapter.image_from_view,
                                                                                  max_bytes=0x80)),
                         adapter.AnalyzeOptions())[1],
}


@pytest.mark.parametrize("name", sorted(CAPS))
def test_every_cap_that_cuts_a_result_says_at_least_n(monkeypatch, name):
    options = CAPS[name](monkeypatch)
    analysis = adapter.analyze(_view(), options)
    cap_warnings = [w for w in analysis.warnings if "cap" in w or "more than" in w or "not scanned" in w]
    assert cap_warnings, f"the {name} cap cut nothing: the test does not reach it"
    for text in cap_warnings:
        assert "at least" in text or "lower bound" in text, text
    logged = [text for level, text, _ in bn.LOG if level == "warn"]
    assert all(text in logged for text in cap_warnings)
    flags = (analysis.strings.capped, analysis.locations.capped, analysis.detection.evidence_capped,
             analysis.votes.capped, analysis.refs_capped > 0, analysis.input_partial, analysis.functions_partial)
    assert any(flags)


def test_cap_text_always_states_the_lower_bound():
    for count in (0, 1, 12345):
        assert f"at least {count}" in cap_text("x", 5, count, "items")
        assert cap_text("x", 5, count, "items", "why").endswith("; why")
    assert at_least(3, True) == "at least 3" and at_least(3, False) == "3"


def test_the_adapter_words_every_cap_through_cap_text():
    """Static: inside ``analyze`` no warning that names a cap is built by hand (``notes.cap`` words them)."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(adapter.analyze))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "warn":
            source = ast.unparse(node)
            assert "stopped at its cap" not in source, source


def test_raw_file_data_past_the_cap_is_flagged(monkeypatch):
    monkeypatch.setattr(detect_module, "MAX_RAW_BYTES", 8)
    image = Image([Region(0, b"abc", "ro")])
    assert detect(image, b"x" * 9).raw_truncated and not detect(image, b"x" * 8).raw_truncated
    assert detect_more(detect(image), b"x" * 9).raw_truncated
    assert not detect_more(detect(image), b"x" * 8).raw_truncated
    assert to_json(Analysis(detect(image, b"x" * 9), scan(image), match_locations(image, scan(image)),
                            vote({}, {})))["detection"]["raw_truncated"]


def test_a_truncated_raw_search_is_warned(monkeypatch):
    def truncated(*args, **kwargs):
        found = detect(*args, **kwargs)
        return Detection(found.confidence, found.rustc_version, found.rustc_short_commit, found.rustc_date,
                         found.commits, found.markers, found.evidence, found.evidence_capped, True)
    monkeypatch.setattr(adapter, "detect", truncated)
    analysis = adapter.analyze(_view())
    assert any("rustc version" in w and "cap" in w for w in analysis.warnings)


# 2b. memoized, indexed and polled


def test_each_distinct_path_is_classified_once(monkeypatch):
    calls = []
    original = origin_module.classify
    monkeypatch.setattr(origin_module, "classify", lambda path: (calls.append(path), original(path))[1])
    refs = {f: [PATHS[f % len(PATHS)], (PATHS[(f + 1) % len(PATHS)], f % 2 == 0)] for f in range(2000)}
    origins = assign(evidence_from_paths(refs))
    assert len(origins) == 2000
    assert sorted(calls) == sorted(set(PATHS))  # once per distinct path, never per function


def _late(after):
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) >= after
    return cancelled


def _big_analysis(count):
    items = tuple(RustStr(0x100000 + 16 * i, 0x10, 11, f"src/m{i}.rs") for i in range(count))
    strings = strslice.ScanResult(items, by_address={s.address: s for s in items})
    origins = {i: FunctionOrigin(i, "first-party", files=(f"src/m{i}.rs",), evidence=1) for i in range(count)}
    return Analysis(detect(Image([Region(0, b"x", "ro")])), strings, match_locations(Image([]), strings),
                    vote(origins, {}), functions_total=count)


def _location_image(count):
    rodata = b"src/main.rs"
    data = b"".join((0x1000).to_bytes(8, "little") + len(rodata).to_bytes(8, "little") +
                    (1).to_bytes(4, "little") + (1).to_bytes(4, "little") + b"\x00" * 8 for _ in range(count))
    image = Image([Region(0x1000, rodata), Region(0x100000, data, "d", KIND_RELRO)])
    return image, scan(image, strslice.ScanOptions(max_results=1_000_000))


PASSES = {
    "match_locations": lambda c: match_locations(*_location_image(2 * POLL_EVERY), cancelled=c),
    "detect": lambda c: detect(Image([Region(0, b"x" * (3 << 20))]), cancelled=c),
    "evidence_from_paths": lambda c: evidence_from_paths({i: ["src/a.rs"] for i in range(3 * POLL_EVERY)},
                                                         cancelled=c),
    "assign": lambda c: assign({i: [("std", "a.rs")] for i in range(3 * POLL_EVERY)}, cancelled=c),
    "first_party_by_file": lambda c: first_party_by_file(_big_analysis(3 * POLL_EVERY), cancelled=c),
    "origin_counts": lambda c: origin_counts(_big_analysis(3 * POLL_EVERY), cancelled=c),
    "files_capped": lambda c: files_capped(_big_analysis(3 * POLL_EVERY), cancelled=c),
    "writable_counts": lambda c: writable_counts(_big_analysis(3 * POLL_EVERY), cancelled=c),
}


@pytest.mark.parametrize("name", sorted(PASSES))
def test_every_pass_polls_cancellation_inside_its_loop(name):
    run = PASSES[name]
    assert run(lambda: False) == run(None)
    for after in (1, 2):
        with pytest.raises(Cancelled):
            run(_late(after))


def test_segment_lookup_is_by_bisection():
    segments = [bn.Segment(0x1000 * i, 0x800, bn.SegmentFlag.SegmentReadable) for i in range(1, 2000)]
    index = adapter._SegmentIndex(list(reversed(segments)))
    assert index.at(0x1000 * 7 + 4).start == 0x7000 and index.at(0x7900) is None and index.at(0) is None
    assert adapter._segment_at(segments, 0x3004).start == 0x3000
    twins = adapter._SegmentIndex([bn.Segment(0x1000, 0x10, 0), bn.Segment(0x1000, 0x100, 0)])
    assert twins.at(0x1050) is not None and twins.at(0x1200) is None


# 3. slotted records


@pytest.mark.parametrize("cls", [RustStr, PanicLocation, FunctionOrigin, CrateInfo, Evidence, DataVarOp, CommentOp,
                                 TagOp, Poller], ids=lambda c: c.__name__)
def test_heavy_records_are_slotted(cls):
    assert "__slots__" in vars(cls)
    instance = {RustStr: lambda: RustStr(1, 2, 3, "t"), PanicLocation: lambda: PanicLocation(1, "a.rs", 1, 1, 2),
                FunctionOrigin: lambda: FunctionOrigin(1, "std"), CrateInfo: lambda: CrateInfo("std", "core"),
                Evidence: lambda: Evidence("marker", "0x0", "x"), DataVarOp: lambda: DataVarOp(1, "str"),
                CommentOp: lambda: CommentOp(1, "x"), TagOp: lambda: TagOp(1, "x"),
                Poller: lambda: Poller(None)}[cls]()
    assert not hasattr(instance, "__dict__")


# the printable check is linear C work


def _reference_decode(data):
    if not data or b"\x00" in data:
        return None
    try:
        text = data.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None
    return text if all(ch.isprintable() or ch in "\t\n\r" for ch in text) else None


@pytest.mark.parametrize("seed", range(30))
def test_decode_text_matches_its_definition_on_multibyte_text(seed):
    rng = random.Random(seed)
    alphabet = "ab \t\n\r\x01\x7f\u00e9\u0085\u200b\u2028\u30a2\U0001f600"
    for _ in range(200):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 16)))
        data = text.encode("utf-8")
        if rng.random() < 0.2:
            cut = rng.randrange(len(data))
            data = data[:cut] + b"\n" + data[cut:]  # may split a multi-byte sequence: must stay invalid
        assert strslice.decode_text(data) == _reference_decode(data)


def test_printable_bytes_never_translates_the_decoded_text(monkeypatch):
    """Functional bound: the slow ``str.translate`` path (a Python-level table look-up per character) is gone."""
    text = ("\u00e9" * 4095 + "\x01") * 64
    assert strslice.decode_text(text.encode()) is None
    assert strslice.decode_text(("\u00e9" * 4095 + "\n").encode() * 64) is not None
    source = __import__("inspect").getsource(strslice)
    assert ".translate(str.maketrans" not in source
