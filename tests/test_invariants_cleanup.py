"""Invariants of the full-sweep clean-up fixes, each asserted for the whole class rather than one call site.

1. Fact provenance: a cut listing of the bytes outside every section is never silent (the input is partial and a
   version found only in the file is not a fact); a section name never hides writable file-backed bytes; a
   ``PT_GNU_RELRO`` range proves something only when a dynamic loader applies it; a static copy of a value
   always wins over a writable copy, whatever their order; a source file known only from writable data is marked
   wherever it is rendered.
2. Bounded and cancellable: every listing cap of the adapter goes through one check that warns "at least N";
   every ``if ...: break`` on a cap records the cut; every sort of potentially large input goes through
   :func:`~rust_recover.core.errors.sorted_polled`, which polls between short C-level runs; ``get_callers`` is
   asked only after the code references were counted with a cap.
"""

from __future__ import annotations

import ast
import os
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import elf, errors
from rust_recover.core import plan as plan_module
from rust_recover.core.detect import KIND_VERSION, detect, detect_more
from rust_recover.core.errors import Cancelled, ParseError, Poller, sorted_polled
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, Image, Region
from rust_recover.core.location import match_locations
from rust_recover.core.origin import assign, evidence_from_paths, vote
from rust_recover.core.plan import PlanOptions, build_plan
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import Analysis, first_party_by_file, first_party_markdown, to_json
from rust_recover.core.strslice import RustStr, ScanResult, scan
from rustimage import MAIN, VERSION_TEXT, Builder, elf_headers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "rust_recover")
SEM = bn.SectionSemantics
R = bn.SegmentFlag.SegmentReadable
RW = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
VERSION = VERSION_TEXT.encode()


def _not_a_fact(det) -> bool:
    """The rustc version is not rendered as a static fact (marked uncertain, ambiguous or not chosen)."""
    text = det.version_text()
    return det.rustc_version is None or not det.version_static or UNCERTAIN_NOTE in text or AMBIGUOUS_PREFIX in text


# 1a. the gap listing cap is never silent


def _gap_view():
    """Segments R 0x1000, RW 0x2000, RW 0x3000, RW 0x4000; one .rodata section; the version string in the last
    writable segment, outside every section, and in the file behind the view."""
    data = bytearray(0x4000)
    data[0x3100:0x3100 + len(VERSION)] = VERSION
    parent = bn.BinaryView(b"\0" * 16 + VERSION, view_type="Raw")
    segments = [bn.Segment(0x1000, 0x1000, R)] + [bn.Segment(base, 0x1000, RW) for base in (0x2000, 0x3000, 0x4000)]
    return bn.BinaryView(bytes(data), start=0x1000, segments=segments, parent_view=parent,
                         sections=[bn.Section(".rodata", 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics)])


@pytest.mark.parametrize("cap", [None, 1, 2])
def test_the_finding_a_cut_gap_listing_makes_the_input_partial(monkeypatch, cap):
    if cap is not None:
        monkeypatch.setattr(adapter, "MAX_SPAN_PIECES", cap)
    analysis = adapter.analyze(_gap_view())
    assert analysis.input_partial
    assert _not_a_fact(analysis.detection)
    if cap is not None:
        cut = [w for w in analysis.warnings if "outside every section" in w and "stopped at its cap" in w]
        assert len(cut) == 1 and "at least" in cut[0]
        assert any(level == "warn" and "outside every section" in text for level, text, _ in bn.LOG)


def test_past_cap_words_a_lower_bound():
    warned = []
    assert not adapter._past_cap(3, 3, warned.append, "listing", "pieces", "partial")
    assert warned == []
    assert adapter._past_cap(4, 3, warned.append, "listing", "pieces", "partial")
    assert warned == ["listing stopped at its cap of 3 pieces: at least 4 pieces were listed; partial"]


_CAP_WORDS = ("MAX_", "max_", "cap", "limit", "budget")
_RECORDS = ("capped", "cut", "full", "omitted", "unrecorded", "holding", "warn", "cap", "_past_cap", "cap_text",
            "at_least", "error")
#: ``(file, function)`` of a ``break`` on a cap that records nothing itself, with where the cut is recorded.
_BREAK_RECORDED_ELSEWHERE = {
    ("report.py", "first_party_markdown"): "the inner break on MAX_ROWS; the outer loop then appends the "
                                           "'Showing N rows of at least M' line",
    ("detect.py", "_scan_blob"): "``limit`` is the accept limit of one window (a match past it belongs to the "
                                 "next window), not a cap",
}


def _compares_with_a_cap(test) -> bool:
    if isinstance(test, ast.Call) and any(n == "_past_cap" for n in _names(test.func)):
        return True
    return any(isinstance(n, ast.Compare) and any(word in m for m in _names(n) for word in _CAP_WORDS)
               for n in ast.walk(test))


def _names(node):
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            yield child.id
        elif isinstance(child, ast.Attribute):
            yield child.attr


def _cap_breaks():
    """``(file, function, line, recorded)`` of every ``if <compares with a cap>: ... break`` in the package."""
    for directory, _, files in os.walk(PACKAGE):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())
            for function in ast.walk(tree):
                if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for node in ast.walk(function):
                    if not isinstance(node, ast.If) or not any(isinstance(b, ast.Break) for b in node.body):
                        continue
                    if not _compares_with_a_cap(node.test):
                        continue
                    recorded = any(word in n for b in node.body for n in _names(b) for word in _RECORDS) or \
                        any(n == "_past_cap" for n in _names(node.test))
                    yield name, function.name, node.lineno, recorded


def test_every_break_on_a_cap_records_the_cut():
    found = list(_cap_breaks())
    assert len(found) >= 8, "the scan must see the capped loops of the package"
    silent = [f"{name}:{function}:{line}" for name, function, line, recorded in found
              if not recorded and (name, function) not in _BREAK_RECORDED_ELSEWHERE]
    assert silent == []


def test_the_cap_break_rule_rejects_a_silent_break():
    source = "def f(spans):\n    for x in y:\n        spans.append(x)\n        if len(spans) > MAX_SPAN_PIECES:\n" \
             "            break\n"
    tree = ast.parse(source)
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.If))
    assert not any(word in n for b in node.body for n in _names(b) for word in _RECORDS)
    assert _compares_with_a_cap(node.test)


# 1b. a section name never hides data


def _bss_view(name, backed=True, payload=VERSION):
    data = bytearray(0x2000)
    data[0x1000:0x1000 + len(payload)] = payload
    parent = bn.BinaryView(b"\0" * 8 + VERSION, view_type="Raw")

    class Unknown(bn.Segment):
        @property
        def data_length(self):
            return None
    kind = bn.Segment if backed else Unknown
    return bn.BinaryView(bytes(data), start=0x1000, parent_view=parent,
                         segments=[kind(0x1000, 0x1000, R), kind(0x2000, 0x1000, RW)],
                         sections=[bn.Section(".rodata", 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics),
                                   bn.Section(name, 0x2000, 0x100, SEM.ReadWriteDataSectionSemantics)])


@pytest.mark.parametrize("name", sorted(adapter._ZERO_FILL_SECTIONS) + [".data"])
def test_the_finding_file_backed_data_named_bss_is_scanned_as_writable(name):
    view = _bss_view(name)
    assert (0x2000, KIND_DATA) in [(r.start, r.kind) for r in adapter.image_from_view(view).regions]
    det = adapter.analyze(view).detection
    assert det.versions and det.version_text() == f"1.75.0 {UNCERTAIN_NOTE}"


@pytest.mark.parametrize("name", sorted(adapter._ZERO_FILL_SECTIONS))
def test_a_zero_fill_name_with_unknown_file_bytes_is_checked_never_left_out(name):
    analysis = adapter.analyze(_bss_view(name, backed=False))
    assert analysis.input_partial and _not_a_fact(analysis.detection)
    assert any("outside every section hold data" in w for w in analysis.warnings)
    # all zero: a real zero-fill section holds nothing, and nothing is said about it
    quiet = adapter.analyze(_bss_view(name, backed=False, payload=b""))
    assert not any("outside every section" in w for w in quiet.warnings)
    # without the outside list (image_from_view alone) the cut is still warned
    image = adapter.image_from_view(_bss_view(name, backed=False))
    assert any("zero-fill" in w and "partial" in w for w in image.warnings)


def test_a_real_zero_fill_section_is_not_read():
    view = bn.BinaryView(b"x" * 0x200, start=0x1000, segments=[bn.Segment(0x1000, 0x200, RW, data_length=0x100)],
                         sections=[bn.Section(".data", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics),
                                   bn.Section(".bss", 0x1100, 0x100, SEM.ReadWriteDataSectionSemantics)])
    image = adapter.image_from_view(view)
    assert [(r.name, r.start, len(r)) for r in image.regions] == [(".data", 0x1000, 0x100)]
    assert image.warnings == ()


# 1c. RELRO only where a loader applies it


def _dynamic(entries, ps=8, little=True):
    order = "little" if little else "big"
    return b"".join(tag.to_bytes(ps, order) + value.to_bytes(ps, order) for tag, value in entries)


def _relro_file(*, interp, e_type=0, dynamic=None, table=b""):
    loads = [(0x1000, 0x2000)]
    offset = 0x400
    head = elf_headers(8, True, loads, [(0x1000, 0x1000)], interp=interp, e_type=e_type,
                       dynamic=(offset, len(table)) if table else dynamic)
    return head + bytes(offset - len(head)) + table


def _relro_kinds(raw):
    parent = bn.BinaryView(raw, view_type="Raw")
    view = bn.BinaryView(b"x" * 0x2000, start=0x1000, parent_view=parent, segments=[bn.Segment(0x1000, 0x2000, RW)],
                         sections=[bn.Section(".data.rel.ro", 0x1000, 0x1000, SEM.ReadWriteDataSectionSemantics),
                                   bn.Section(".data", 0x2000, 0x1000, SEM.ReadWriteDataSectionSemantics)])
    image = adapter.image_from_view(view)
    return [r.kind for r in image.regions], image


PIE = elf.DF_1_PIE
CASES = [
    # (description, file, proven)
    ("dynamically linked: PT_INTERP", dict(interp=True), True),
    ("static, no dynamic table (musl or glibc static)", dict(interp=False), False),
    ("static-pie (DF_1_PIE)", dict(interp=False, e_type=elf.ET_DYN,
                                   table=_dynamic([(elf.DT_FLAGS_1, PIE | 1), (elf.DT_NULL, 0)])), False),
    ("shared library", dict(interp=False, e_type=elf.ET_DYN, table=_dynamic([(1, 5), (elf.DT_NULL, 0)])), True),
    ("shared library with flags", dict(interp=False, e_type=elf.ET_DYN,
                                       table=_dynamic([(elf.DT_FLAGS_1, 1), (elf.DT_NULL, 0)])), True),
    ("dynamic table without its end", dict(interp=False, e_type=elf.ET_DYN, table=_dynamic([(1, 5)])), False),
    ("ET_EXEC with a dynamic table and no PT_INTERP", dict(interp=False, e_type=2,
                                                           table=_dynamic([(elf.DT_NULL, 0)])), False),
    ("dynamic table past the end of the file", dict(interp=False, e_type=elf.ET_DYN, dynamic=(0x10000, 0x100)),
     False),
]


@pytest.mark.parametrize("index", range(len(CASES)), ids=[c[0] for c in CASES])
def test_the_finding_relro_proves_read_only_only_when_a_loader_applies_it(index):
    _, spec, proven = CASES[index]
    kinds, _ = _relro_kinds(_relro_file(**spec))
    assert kinds == [KIND_RELRO if proven else KIND_DATA, KIND_DATA]


def test_a_static_program_is_said_to_be_writable_at_info_level_only():
    kinds, image = _relro_kinds(_relro_file(interp=False))
    assert kinds == [KIND_DATA, KIND_DATA] and image.warnings == ()  # not a failed read: not partial
    assert any(level == "info" and "PT_INTERP" in text for level, text, _ in bn.LOG)


def test_a_failed_dynamic_table_read_proves_nothing_with_a_warning(monkeypatch):
    raw = _relro_file(interp=False, e_type=elf.ET_DYN, table=_dynamic([(elf.DT_NULL, 0)]))
    parent = bn.BinaryView(raw, view_type="Raw")
    original = parent.read

    def failing(address, length):
        if address >= 0x400:
            raise RuntimeError("injected")
        return original(address, length)
    monkeypatch.setattr(parent, "read", failing)
    view = bn.BinaryView(b"x" * 0x2000, start=0x1000, parent_view=parent, segments=[bn.Segment(0x1000, 0x2000, RW)],
                         sections=[bn.Section(".data.rel.ro", 0x1000, 0x1000, SEM.ReadWriteDataSectionSemantics)])
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    assert any("dynamic table" in w and "injected" in w for w in image.warnings)


def test_a_str_pair_in_relro_of_a_static_program_is_uncertain():
    builder = Builder()
    builder.str_pair("Hello, world!\n")
    builder.location(MAIN, 3, 4)
    loads = [(0x10000, 0x10000), (0x20000, 0x10000), (0x30000, 0x1000)]
    for raw, static in ((elf_headers(8, True, loads, [(0x20000, 0x10000)]), True),
                        (elf_headers(8, True, loads, [(0x20000, 0x10000)], interp=False), False)):
        analysis = adapter.analyze(builder.view(bn, raw=raw))
        assert analysis.strings.strings and all(s.static is static for s in analysis.strings.strings)
        assert all(loc.static is static for loc in analysis.locations.locations)
        plan = adapter.plan_for(analysis, PlanOptions(comment_strings=True))
        assert all((UNCERTAIN_NOTE in op.text) is not static for op in plan.comments)


def test_core_dynamic_flags_and_relro_applied():
    head = elf_headers(8, True, [(0x1000, 0x1000)])
    assert elf.dynamic_flags_1(head, _dynamic([(elf.DT_FLAGS_1, PIE), (elf.DT_NULL, 0)])) == PIE
    assert elf.dynamic_flags_1(head, _dynamic([(1, 2), (elf.DT_NULL, 0)])) == 0
    assert elf.dynamic_flags_1(head, _dynamic([(1, 2)])) is None
    assert elf.dynamic_flags_1(head, b"") is None
    small = elf_headers(4, False, [(0x1000, 0x1000)])
    assert elf.dynamic_flags_1(small, _dynamic([(elf.DT_FLAGS_1, 7), (elf.DT_NULL, 0)], 4, False)) == 7
    # a table longer than the cap without its end proves nothing
    long_table = _dynamic([(1, 2)] * (elf.MAX_DYNAMIC_BYTES // 16 + 4) + [(elf.DT_NULL, 0)])
    assert elf.dynamic_flags_1(head, long_table) is None
    with pytest.raises(Cancelled):
        elf.dynamic_flags_1(head, _dynamic([(1, 2), (elf.DT_NULL, 0)]), cancelled=lambda: True)
    with pytest.raises(ParseError):
        elf.dynamic_flags_1(b"MZ", b"")
    with pytest.raises(ParseError):
        elf.relro_applied("headers")
    headers = elf.ProgramHeaders(((0, 1),), ((0, 1),))
    assert not elf.relro_applied(headers) and not elf.relro_applied(headers, 0)
    assert elf.relro_applied(elf.ProgramHeaders((), (), interp=True))
    shared = elf.ProgramHeaders((), (), shared_object=True, dynamic=(0, 16))
    assert elf.relro_applied(shared, 0) and not elf.relro_applied(shared, PIE) and not elf.relro_applied(shared)
    parsed = elf.program_headers(elf_headers(4, True, [(0x1000, 0x10)], [(0x1000, 0x1000)], e_type=elf.ET_DYN,
                                             dynamic=(0x80, 0x10)))
    assert parsed.interp and parsed.shared_object and parsed.dynamic == (0x80, 0x10)


# 1d. provenance never depends on order


@pytest.mark.parametrize("seed", range(40))
def test_property_a_static_copy_wins_whatever_the_order(seed):
    rng = random.Random(seed)
    regions = []
    statics = {}
    texts = [b"rustc version 1.75.0 (82e1608df 2023-12-21)", b"/rustc/" + b"a" * 40 + b"/x", b"RUST_BACKTRACE"]
    base = 0x1000
    for _ in range(rng.randint(1, 5)):
        kind = rng.choice((KIND_RODATA, KIND_RELRO, KIND_DATA))
        chosen = [t for t in texts if rng.random() < 0.6]
        for text in chosen:
            statics[text] = statics.get(text, False) or kind != KIND_DATA
        regions.append(Region(base, b"\0".join(chosen) + b"\0", "r", kind))
        base += 0x10000
    det = detect(Image(regions))
    for item in det.evidence:
        key = (item.text.encode() if item.kind != "commit" else b"/rustc/" + item.text.encode() + b"/x")
        assert item.static == statics[key], item
    if det.rustc_version is not None:
        assert det.version_static == statics[texts[0]]
    # the same evidence in reverse address order gives the same provenance
    reverse = [Region(0x100000 - r.start, r.data, r.name, r.kind) for r in regions]
    again = detect(Image(reverse))
    assert {(e.kind, e.text, e.static) for e in again.evidence} == {(e.kind, e.text, e.static) for e in det.evidence}


def test_the_finding_a_version_in_writable_data_first_and_static_later_is_static():
    det = detect(Image([Region(0x1000, VERSION, ".data", KIND_DATA), Region(0x2000, VERSION, ".rodata", KIND_RODATA)]))
    assert det.version_static and det.version_text() == "1.75.0"
    # but NOT across detect_more: the file also holds the initial bytes of the writable section the image
    # scanned, so its copy proves nothing (full-sweep blocker: a writable value rendered as a static fact)
    first = detect(Image([Region(0x1000, VERSION, ".data", KIND_DATA)]))
    assert not first.version_static
    assert not detect_more(first, VERSION).version_static
    assert not detect_more(first, VERSION, static=False).version_static
    assert [e.kind for e in detect_more(first, VERSION).evidence] == [KIND_VERSION]


# 1e. a writable-only file is marked


def test_the_finding_a_file_known_only_from_writable_data_is_marked_everywhere():
    other = "src/lib.rs"
    origins = assign(evidence_from_paths({0x100: [(MAIN, True), (MAIN, True), (other, False)],
                                          0x200: [(other, True)]}))
    assert origins[0x100].files == (other, MAIN) and origins[0x100].writable_files == (other,)
    assert not origins[0x100].uncertain
    assert origins[0x100].rendered_files() == (f"{other} {UNCERTAIN_NOTE}", MAIN)
    assert origins[0x200].writable_files == () and origins[0x200].rendered_files() == (other,)
    image = Image([])
    strings = scan(image)
    analysis = Analysis(detect(image), strings, match_locations(image, strings), vote(origins, {}))
    groups = first_party_by_file(analysis)
    assert groups == {MAIN: [0x100], other: [0x200], f"{other} {UNCERTAIN_NOTE}": [0x100]}
    assert f"## {other} {UNCERTAIN_NOTE}" in first_party_markdown(analysis)
    item = next(i for i in to_json(analysis)["functions"]["items"] if i["address"] == 0x100)
    assert item["files"] == [other, MAIN] and item["writable_files"] == [other]
    assert item["files_rendered"] == [f"{other} {UNCERTAIN_NOTE}", MAIN]


@pytest.mark.parametrize("seed", range(30))
def test_property_every_rendered_file_carries_its_provenance(seed):
    rng = random.Random(seed)
    paths = [MAIN, "src/a.rs", "src/b.rs", "src/c/d.rs"]
    refs = {f: [(rng.choice(paths), rng.random() < 0.5) for _ in range(rng.randint(1, 6))] for f in range(1, 12)}
    origins = assign(evidence_from_paths(refs))
    for function, origin in origins.items():
        static_paths = {p for p, s in refs[function] if s}
        for path, shown in zip(origin.files, origin.rendered_files()):
            assert (shown == path) == (path in static_paths)
            assert (UNCERTAIN_NOTE in shown) == (path not in static_paths)


# 2. sorting is polled and bounded


def test_sorted_polled_equals_sorted_and_polls_between_runs():
    rng = random.Random(7)
    items = [(rng.randrange(50), rng.randrange(9), i) for i in range(1000)]
    calls = []
    poll = Poller(lambda: calls.append(1) or False, 4096)
    key = lambda t: (t[0], -t[1])  # noqa: E731
    assert sorted_polled(items, key, poll=poll, run=7) == sorted(items, key=key)  # stable like sorted
    assert len(calls) >= 1000 // 7
    assert sorted_polled({3: "a", 1: "b"}) == [1, 3]
    assert sorted_polled([]) == [] and sorted_polled(iter([2, 1]), run=1) == [1, 2]
    with pytest.raises(Cancelled):
        sorted_polled(items, key, cancelled=lambda: True, run=7)
    with pytest.raises(ParseError):
        sorted_polled(items, run=0)
    with pytest.raises(ParseError):
        sorted_polled([1, "a"])


def _many_strings(count):
    items = tuple(RustStr(0x100000 + 16 * i, 0x10, 4, "abcd", False, True) for i in range(count))
    return ScanResult(items, by_address={s.address: s for s in items})


def test_the_finding_build_plan_polls_while_it_sorts(monkeypatch):
    monkeypatch.setattr(errors, "SORT_RUN", 64)
    biggest = []
    original = sorted

    def watched(items, *args, **kwargs):
        result = original(items, *args, **kwargs)
        biggest.append(len(result))
        return result
    # every C-level sort the plan makes goes through sorted_polled, in runs of SORT_RUN at most
    monkeypatch.setattr(errors, "sorted", watched, raising=False)
    monkeypatch.setattr(plan_module, "sorted", watched, raising=False)
    strings = _many_strings(5000)
    image = Image([])
    locations = match_locations(image, scan(image))
    origins = assign(evidence_from_paths({f: [MAIN] for f in range(3000)}))
    plan = build_plan(strings, locations, origins, {}, PlanOptions())
    assert len(plan.data_vars) == 5000 and len(plan.tags) == 3000
    assert [op.address for op in plan.data_vars] == sorted(op.address for op in plan.data_vars)
    assert biggest and max(biggest) <= 64
    # a cancel request is honoured within a bounded number of items throughout the plan
    for fire in (1, 2, 5, 50, 100):
        seen = []
        with pytest.raises(Cancelled):
            build_plan(strings, locations, origins, {}, PlanOptions(), cancelled=lambda s=seen, f=fire:
                       (s.append(1), len(s) >= f)[1])


#: ``(file, function)`` of every direct ``sorted``/``list.sort`` call, with the bound of its input.  Every other
#: sort goes through ``errors.sorted_polled`` (polled, runs of SORT_RUN).
BOUNDED_SORTS = {
    ("bn_adapter.py", "__init__"): "the RELRO ranges or segments of the file (at most 65535 program headers)",
    ("bn_adapter.py", "_relro_ranges"): "the PT_LOAD entries (at most 65535 program headers)",
    ("bn_adapter.py", "_merged"): "the section bounds of the view (at most 65535 sections)",
    ("bn_adapter.py", "_backed_ranges"): "the segments of the view (at most 65535)",
    ("bn_adapter.py", "callers_of"): "the distinct callers of one function, at most voteMaxCallers",
    ("bn_adapter.py", "finish"): "the kinds of failed reads (a fixed set)",
    ("bn_adapter.py", "_apply_ops"): "the kinds of data variables (three)",
    ("detect.py", "summarize"): "the evidence of one kind, at most max_evidence",
    ("elf.py", "program_headers"): "the RELRO ranges (at most 65535 program headers)",
    ("errors.py", "sorted_polled"): "one run of at most SORT_RUN items",
    ("image.py", "__init__"): "the regions, at most MAX_REGIONS",
    ("image.py", "flatten_spans"): "the listed pieces, at most MAX_SPAN_PIECES (plus one per segment)",
    ("plan.py", "panic_comment"): "the panic locations of one code site",
    ("report.py", "warnings"): "the export sections (six)",
    ("report.py", "to_json"): "the export sections (six)",
}


def _sort_calls():
    for directory, _, files in os.walk(PACKAGE):
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(directory, name), encoding="utf-8") as handle:
                tree = ast.parse(handle.read())

            def visit(node, function, name=name):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    function = node.name
                if isinstance(node, ast.Call):
                    func = node.func
                    if (isinstance(func, ast.Name) and func.id == "sorted") or \
                            (isinstance(func, ast.Attribute) and func.attr == "sort"):
                        yield name, function, node.lineno
                for child in ast.iter_child_nodes(node):
                    yield from visit(child, function)
            yield from visit(tree, None)


def test_every_direct_sort_is_of_bounded_input():
    calls = list(_sort_calls())
    assert len(calls) >= 10
    unbounded = [f"{name}:{function}:{line}" for name, function, line in calls if (name, function) not in BOUNDED_SORTS]
    assert unbounded == []
    # the expensive sorts of the plan, the report, the origins and the removal go through sorted_polled
    for module, function in (("plan.py", "build_plan"), ("report.py", "crate_inventory"),
                             ("report.py", "first_party_by_file"), ("origin.py", "assign"), ("origin.py", "vote"),
                             ("bn_adapter.py", "_remove_all"), ("bn_adapter.py", "_vote_candidates"),
                             ("bn_adapter.py", "analyze")):  # the vote candidates: up to 4 x voteMaxFunctions
        assert (module, function) not in {(n, f) for n, f, _ in calls}


# 2b. get_callers is asked only when bounded


def test_the_finding_callers_are_read_only_after_the_code_references_were_counted(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    view = builder.view(bn, functions=[0x30000, 0x30100])
    asked = []
    monkeypatch.setattr(view, "get_code_refs", lambda addr, length=None, max_items=None:
                        (asked.append(max_items), iter([object()] * (max_items or 0)))[1])
    monkeypatch.setattr(view, "get_callers", lambda addr: pytest.fail("get_callers asked for an unbounded list"))
    assert adapter.callers_of(view, 0x30100, 4) is None
    assert asked == [4 * adapter.CALLER_REFS_PER_CALLER + 1]
    assert adapter.callers_of(view, 0x30100, 4, max_refs=10) is None and asked[-1] == 11
    with pytest.raises(Cancelled):
        adapter.callers_of(view, 0x30100, 4, poll=Poller(lambda: True, 1))
