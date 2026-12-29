"""Invariants of the full-sweep fixes, each asserted for the whole class rather than one call site.

1. Fact provenance: a rustc version or commit is rendered as one fact only when the evidence names exactly
   one and it was read from static bytes; relocated data is static only where a ``PT_GNU_RELRO`` range or
   the ``__DATA_CONST`` segment proves it; a tag the plugin did not write is never replaced or removed.
2. Bounded and cancellable: every public core pass that loops takes ``cancelled`` (or is bounded by a named
   cap), polls it, and the region cap of the image says "at least N" instead of failing the analysis.
3. Graceful degradation: a record no decoder can read (deeply nested JSON) never stops apply or remove.
4. Model inputs: every public core entry point raises only ``ParseError`` on malformed input.
"""

from __future__ import annotations

import ast
import json
import os
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import report as report_module
from rust_recover.core.detect import detect, detect_more
from rust_recover.core.errors import POLL_EVERY, Cancelled, ParseError
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, MAX_REGIONS, Image, Region
from rust_recover.core.location import match_locations
from rust_recover.core.origin import FunctionOrigin, assign, evidence_from_paths, vote
from rust_recover.core.plan import PlanOptions, build_plan
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import (Analysis, crate_inventory, encode, first_party_markdown, markdown,
                                      summary_line, to_json, writable_toolchain_values)
from rust_recover.core.strslice import RustStr, ScanResult, scan
from rustimage import elf_headers, macho_parent, sample

CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rust_recover", "core")
V175 = b"rustc version 1.75.0 (82e1608df 2023-12-21)"
V180 = b"rustc version 1.80.0 (051478957 2024-07-21)"


def _analysis(det, strings=None):
    image = Image([])
    strings = strings if strings is not None else scan(image)
    return Analysis(det, strings, match_locations(image, strings), vote({}, {}))


# 1. provenance of the toolchain


def test_the_finding_two_versions_and_two_commits_are_never_one_fact():
    blob = (V175 + b"\0" + V180 + b"\0/rustc/" + b"f" * 40 + b"/library/core/src/x.rs\0/rustc/" + b"1" * 40 +
            b"/library/x.rs\0")
    det = detect(Image([Region(0x1000, blob)]))
    assert det.confidence == "high" and det.version_ambiguous
    assert det.rustc_version is None and det.rustc_short_commit is None and det.rustc_commit is None
    assert det.versions == ("1.75.0 (82e1608df 2023-12-21)", "1.80.0 (051478957 2024-07-21)")
    text = markdown(_analysis(det))
    assert "| rustc version | not determined (ambiguous: 2 rustc version strings disagree: 1.75.0" in text
    assert "1.80.0 (051478957 2024-07-21)" in text  # the second version is no longer dropped
    assert "| rustc commit | not determined (ambiguous: 2 /rustc/ commits" in text
    assert "ambiguous rustc version" in summary_line(_analysis(det))
    data = to_json(_analysis(det))["rustc"]
    assert data["version"] is None and data["commit"] is None and data["version_ambiguous"] and \
        data["commit_ambiguous"] and len(data["versions"]) == 2


def test_a_version_string_in_writable_data_is_marked_uncertain():
    det = detect(Image([Region(0x1000, V175 + b"\0", ".data", KIND_DATA)]))
    assert det.rustc_version == "1.75.0" and not det.version_static
    assert det.version_text() == f"1.75.0 {UNCERTAIN_NOTE}" and UNCERTAIN_NOTE in det.date_text()
    assert UNCERTAIN_NOTE in summary_line(_analysis(det)) and UNCERTAIN_NOTE in markdown(_analysis(det))
    assert to_json(_analysis(det))["rustc"]["version_provenance"] == "writable-initial-value"
    assert to_json(_analysis(det))["detection"]["evidence"][0]["provenance"] == "writable-initial-value"
    # the same text in read-only data (or the file) is a static fact
    for image, raw in ((Image([Region(0x1000, V175, ".rodata", KIND_RODATA)]), None), (Image([]), V175)):
        det = detect(image, raw)
        assert det.version_text() == "1.75.0" and det.version_static


@pytest.mark.parametrize("seed", range(60))
def test_property_every_rendered_toolchain_value_is_a_unique_static_fact_or_carries_a_note(seed):
    rng = random.Random(seed)
    versions = [V175, V180, b"rustc version 1.75.0 (82e1608df 2023-12-21)"]
    commits = ["82e1608dfa6e0b5569232559e3d385fea5a93112", "0517" + "a" * 36, "f" * 40]
    regions = []
    address = 0x1000
    for _ in range(rng.randint(1, 4)):
        parts = [rng.choice(versions) for _ in range(rng.randint(0, 2))]
        parts += [b"/rustc/" + rng.choice(commits).encode() + b"/library/" for _ in range(rng.randint(0, 2))]
        blob = b"\0".join(parts) + b"\0"
        regions.append(Region(address, blob, "r", rng.choice((KIND_RODATA, KIND_RELRO, KIND_DATA))))
        address += 0x1000
    det = detect(Image(regions))
    if len(det.versions) > 1:
        assert det.rustc_version is None and AMBIGUOUS_PREFIX in det.version_text()
    if det.rustc_version is not None:
        assert len(det.versions) == 1
        static = any(e.static for e in det.evidence if e.kind == "version")
        assert det.version_text() == (det.rustc_version if static else f"{det.rustc_version} {UNCERTAIN_NOTE}")
    commit = det.rustc_commit
    if commit is not None:
        candidates = [c for c in det.commits if not det.rustc_short_commit or c.startswith(det.rustc_short_commit)]
        assert candidates == [commit]
        assert det.commit_text() == commit or det.commit_text() == f"{commit} {UNCERTAIN_NOTE}"
    elif len(det.commits) > 1 or (det.commits and det.rustc_short_commit):
        assert AMBIGUOUS_PREFIX in det.commit_text()


def _section_view(name, proof, view_type="ELF"):
    sem, flags = bn.SectionSemantics, bn.SegmentFlag
    if view_type == "Mach-O":  # the proof of a Mach-O view is a __DATA_CONST segment command marked SG_READ_ONLY
        parent = bn.BinaryView(macho_parent("__DATA_CONST" if proof else "__DATA", 0x1000, 0x2000, read_only=proof),
                               view_type="Raw")
    else:
        parent = bn.BinaryView(elf_headers(8, True, [(0x1000, 0x2000)], [(0x1000, 0x1000)] if proof else []),
                               view_type="Raw")
    return bn.BinaryView(b"x" * 0x2000, start=0x1000, parent_view=parent, view_type=view_type,
                         segments=[bn.Segment(0x1000, 0x2000, flags.SegmentReadable | flags.SegmentWritable)],
                         sections=[bn.Section(name, 0x1000, 0x1000, sem.ReadWriteDataSectionSemantics)])


NAMES = (".data", ".data.rel.ro", ".data.rel.ro.local", ".got", ".got.plt", ".init_array", ".fini_array",
         ".preinit_array", ".tdata", "__const", "__got", "__DATA.__const", "__DATA.__got", "__DATA.__mod_init_func",
         "__DATA_CONST.__const", "__DATA_CONST.__got", "__DATA_CONST.__mod_init_func", "x.__const")


@pytest.mark.parametrize("view_type", ["ELF", "Mach-O", "PE"])
@pytest.mark.parametrize("proof", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_property_relocated_data_is_static_only_when_proven(name, proof, view_type):
    kinds = [r.kind for r in adapter.image_from_view(_section_view(name, proof, view_type)).regions]
    # Mach-O: the load command AND the section's own segment name must agree (no name alone proves anything)
    proven = proof and (view_type != "Mach-O" or name.startswith("__DATA_CONST."))
    assert kinds == [KIND_RELRO if proven else KIND_DATA]


# 1b. user tags


def test_the_finding_a_corrected_tag_survives_recover_all_and_remove():
    view = sample(bn)[1]["view"]
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    adapter.apply_plan(view, plan)
    functions = [f for f in view.functions if f.user_tags]
    for function in functions:
        function.remove_user_function_tags_of_type(adapter.TAG_TYPE)
        function.add_tag(adapter.TAG_TYPE, "my-corrected-label")
    adapter.apply_plan(view, plan)
    assert all([t.data for t in f.user_tags] == ["my-corrected-label"] for f in functions)
    adapter.remove_annotations(view)
    assert all([t.data for t in f.user_tags] == ["my-corrected-label"] for f in functions)


# 2. bounded and cancellable


def test_the_finding_more_sections_than_the_region_cap_is_a_warning_not_a_failure():
    sem = bn.SectionSemantics
    count = MAX_REGIONS + 1
    view = bn.BinaryView(b"ab" * count, start=0x1000, segments=[],
                         sections=[bn.Section(f".rodata.{i}", 0x1000 + 2 * i, 2, sem.ReadOnlyDataSectionSemantics)
                                   for i in range(count)])
    analysis = adapter.analyze(view)
    capped = [w for w in analysis.warnings if f"{MAX_REGIONS} regions" in w]
    assert capped and f"at least {MAX_REGIONS} regions" in capped[0] and "1 more" in capped[0]
    assert analysis.input_partial
    assert any(text in capped for level, text, _ in bn.LOG if level == "warn")


def _late(after):
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) >= after
    return cancelled


def _big(count):
    items = tuple(RustStr(0x100000 + 16 * i, 0x10, 11, f"src/m{i}.rs") for i in range(count))
    strings = ScanResult(items, by_address={s.address: s for s in items})
    origins = {i: FunctionOrigin(i, "first-party", files=(f"src/m{i}.rs",), evidence=1) for i in range(count)}
    return Analysis(detect(Image([Region(0, b"x", "ro")])), strings, match_locations(Image([]), strings),
                    vote(origins, {}), functions_total=count)


PASSES = {
    "build_plan": lambda c: build_plan(_big(3 * POLL_EVERY).strings, _big(1).locations, _big(3 * POLL_EVERY).origins,
                                       {}, PlanOptions(comment_strings=True), cancelled=c),
    "markdown": lambda c: markdown(_big(3 * POLL_EVERY), cancelled=c),
    "first_party_markdown": lambda c: first_party_markdown(_big(3 * POLL_EVERY), cancelled=c),
    "to_json": lambda c: to_json(_big(3 * POLL_EVERY), cancelled=c),
    "encode": lambda c: encode({"items": list(range(3 * report_module.ENCODE_POLL_EVERY))}, cancelled=c),
    "crate_inventory": lambda c: crate_inventory(_big(3 * POLL_EVERY).strings, _big(1).locations, cancelled=c),
    "image_from_view": lambda c: [(r.start, r.kind) for r in
                                  adapter.image_from_view(sample(bn)[1]["view"], cancelled=c).regions],
}


@pytest.mark.parametrize("name", sorted(PASSES))
def test_every_report_and_plan_pass_polls_cancellation(name):
    run = PASSES[name]
    assert run(lambda: False) == run(None)
    for after in (1, 2):
        with pytest.raises(Cancelled):
            run(_late(after))


def test_crate_listing_polls_between_expensive_classifications(monkeypatch):
    classified = []
    original = report_module.classify
    monkeypatch.setattr(report_module, "classify", lambda path: (classified.append(path), original(path))[1])
    with pytest.raises(Cancelled):
        crate_inventory(_big(1000).strings, _big(1).locations, cancelled=_late(3))
    # polled on the first slice and location pass, then within CLASSIFY_POLL_EVERY classifications
    assert len(classified) <= report_module.CLASSIFY_POLL_EVERY


def test_the_export_stops_at_its_size_cap_without_building_the_whole_text(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_OUTPUT", 1000)
    seen = []

    class Counting(list):
        def __iter__(self):
            for item in super().__iter__():
                seen.append(item)
                yield item
    with pytest.raises(ParseError):
        encode({"items": Counting(range(100_000))})
    assert len(seen) < 1000


#: Public core functions with a loop that take no ``cancelled``: each is bounded by a named cap.
BOUNDED_WITHOUT_CANCEL = {
    ("detect.py", "windows"): "yields one window at a time; every caller polls per window",
    ("detect.py", "summarize"): "loops over the evidence, at most max_evidence items",
    ("elf.py", "program_headers"): "loops over at most 65535 program headers",
    ("paths.py", "is_rust_source_path"): "loops over the characters of one path",
    ("paths.py", "split_crate_dir"): "loops over the parts of one directory name",
    ("report.py", "plain_text"): "loops over the lines of one report (MAX_ROWS rows per table)",
}


def _public_functions():
    for name in sorted(os.listdir(CORE)):
        if name.endswith(".py"):
            with open(os.path.join(CORE, name), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                    yield name, node


def test_every_public_core_loop_is_cancellable_or_bounded():
    problems = []
    for module, node in _public_functions():
        loops = any(isinstance(n, (ast.For, ast.comprehension, ast.While)) for n in ast.walk(node))
        params = {a.arg for a in node.args.args + node.args.kwonlyargs}
        if loops and "cancelled" not in params and (module, node.name) not in BOUNDED_WITHOUT_CANCEL:
            problems.append(f"{module}:{node.name}")
    assert problems == []


def test_every_cancelled_parameter_is_polled():
    """A function that takes ``cancelled`` hands it to a Poller (or to another pass); it never ignores it."""
    for module, node in _public_functions():
        params = {a.arg for a in node.args.args + node.args.kwonlyargs}
        if "cancelled" in params:
            uses = [n for n in ast.walk(node) if isinstance(n, ast.Name) and n.id == "cancelled"]
            assert uses, f"{module}:{node.name} ignores cancelled"


# 3. graceful degradation


@pytest.mark.parametrize("record", ["[" * 100_000 + "]" * 100_000, '{"a":' * 50_000 + "1" + "}" * 50_000,
                                    "x" * (adapter.MAX_RECORD_CHARS + 1)])
def test_the_finding_a_record_no_decoder_can_read_never_stops_apply_or_remove(record):
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, record)
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    summary = adapter.apply_plan(view, plan)
    assert summary.string_slices > 0 and not summary.reverted
    assert view.get_metadata(adapter.METADATA_KEY) == record  # kept as it is, never overwritten
    removed = adapter.remove_annotations(view)
    assert removed.errors >= 1 and removed.comments > 0 and not removed.reverted
    assert view.get_metadata(adapter.METADATA_KEY) == record
    assert adapter.load_state(view) == adapter._empty_state()


def test_record_entries_of_an_unexpected_shape_are_dropped():
    view = sample(bn)[1]["view"]
    view.store_metadata(adapter.METADATA_KEY, json.dumps({
        "format": adapter.STATE_FORMAT, "version": adapter.STATE_VERSION,
        "data_vars": [[1, "x"], [[[1]]], [True, "x"]], "tagged": [5, [1, 2], [3, "t"]],
        "function_comments": [[1, 2], [1, "2"]], "data_comments": [4, "5", None]}))
    assert adapter.load_state(view) == {"data_vars": [[1, "x"]], "tagged": [[3, "t"]], "function_comments": [[1, 2]],
                                        "data_comments": [4]}


# 4. model inputs


MISUSE = [
    lambda: Image([Region(0x1000, b"ab")]).read(1.5, 1),
    lambda: detect(Image([]), max_evidence="1"),
    lambda: detect_more(detect(Image([])), b"", max_evidence=None),
    lambda: vote({1: FunctionOrigin(1, "std")}, {"a": [1], 2: [1]}),
    lambda: vote({}, {1: 5}),
    lambda: evidence_from_paths({1: [5]}),
    lambda: evidence_from_paths({1: [()]}),
    lambda: assign({1: [("std",)]}),
    lambda: assign({1: 5}),
    lambda: assign({1: [(5, "x")]}),
    lambda: crate_inventory("strings", None),
    lambda: build_plan(None, None, {}, {}),
    lambda: markdown(None),
    lambda: to_json(None),
    lambda: encode({"x": object()}),
    lambda: scan("image"),
    lambda: match_locations(None, None),
    lambda: writable_toolchain_values(None),
]


@pytest.mark.parametrize("index", range(len(MISUSE)))
def test_the_finding_api_misuse_raises_only_parse_error(index):
    with pytest.raises(ParseError):
        MISUSE[index]()


#: Public core functions that are not entry points for model input (scalars only, or decorators).
NOT_ENTRY_POINTS = {"windows", "is_elf", "checked", "at_least", "cap_text", "record_size", "pointer_like", "rank",
                    "display", "normalize", "is_rust_source_path", "split_crate_dir", "is_toolchain_build_path",
                    "preview", "panic_comment", "strip_own_lines", "merge_comment", "qualify", "label",
                    "lower_bounds", "origin_count_texts", "files_capped_text", "plain_text", "decode_text"}


def test_every_core_entry_point_is_checked():
    """Every public core function that takes a model input goes through ``errors.checked``."""
    missing = [f"{module}:{node.name}" for module, node in _public_functions()
               if node.name not in NOT_ENTRY_POINTS and
               not any(isinstance(d, ast.Name) and d.id == "checked" for d in node.decorator_list)]
    assert missing == []


def test_checked_keeps_cancellation_and_parse_errors():
    with pytest.raises(Cancelled):
        build_plan(_big(1).strings, _big(1).locations, {}, {}, cancelled=lambda: True)
    with pytest.raises(ParseError, match="detect needs an Image"):
        detect("x")
