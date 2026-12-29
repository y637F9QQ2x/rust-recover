"""Invariants of the full-sweep re-inspection fixes, each asserted for the whole class rather than one call site.

1. Fact provenance: a section name proves a read-only segment only in a Mach-O view; every byte gets the kind
   of the segment that holds it and, where sections overlap, the least static kind of the sections covering it
   (:func:`~rust_recover.core.image.flatten_spans`, the one decision); a RELRO range ends on the largest page
   of the file's architecture; no rustc version or commit is chosen from cut input; a commit picked by a
   writable version string is uncertain; a crate named only from writable data is marked.
2. Bounded and cancellable: every pass of the slice resolver polls (no long C-level call without a poll);
   every warning about a cut says "at least N" (asserted statically over the whole package and dynamically
   over every cap); a code reference list cut at its fetch limit is reported as cut.
3. Hygiene: tool caches of the developer machine are ignored.
"""

from __future__ import annotations

import ast
import os
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import elf
from rust_recover.core import report as report_module
from rust_recover.core import strslice
from rust_recover.core.detect import Evidence, detect, summarize
from rust_recover.core.errors import POLL_EVERY, Cancelled, ParseError
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, KINDS, Image, Region, flatten_spans, weakest_kind
from rust_recover.core.location import LocationResult, PanicLocation
from rust_recover.core.origin import vote
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import (Analysis, crate_inventory, first_party_markdown, markdown, summary_line,
                                      to_json)
from rust_recover.core.strslice import RustStr, ScanOptions, ScanResult, scan
from rustimage import VERSION_TEXT, Builder, elf_headers, macho_parent, sample

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "rust_recover")
SEM = bn.SectionSemantics
R = bn.SegmentFlag.SegmentReadable
RW = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
RWX = RW | bn.SegmentFlag.SegmentExecutable
V175 = "rustc version 1.75.0 (82e1608df 2023-12-21)"
COMMIT = "82e1608dfa" + "0" * 30
OTHER = "a" * 40


def _regions(view):
    return [(r.start, r.end, r.kind) for r in adapter.image_from_view(view).regions]


# 1a. a section name proves nothing outside Mach-O


@pytest.mark.parametrize("view_type", ["ELF", "PE", "Raw", ""])
@pytest.mark.parametrize("name", ["__DATA_CONST", "__DATA_CONST.evil", "__DATA_CONST.__const"])
def test_the_finding_a_data_const_name_in_another_view_type_is_writable(view_type, name):
    view = bn.BinaryView(b"x" * 0x100, start=0x1000, view_type=view_type, segments=[bn.Segment(0x1000, 0x100, RW)],
                         sections=[bn.Section(name, 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)])
    assert [kind for _, _, kind in _regions(view)] == [KIND_DATA]
    image = adapter.image_from_view(view)
    assert not image.is_static(0x1000) and not image.is_static(0x10F0)


def test_a_data_const_section_of_a_mach_o_view_is_static():
    """Static when the file's load commands mark its __DATA_CONST segment SG_READ_ONLY (see test_invariants_close)."""
    parent = bn.BinaryView(macho_parent("__DATA_CONST", 0x1000, 0x100), view_type="Raw")
    view = bn.BinaryView(b"x" * 0x100, start=0x1000, view_type="Mach-O", segments=[bn.Segment(0x1000, 0x100, RW)],
                         parent_view=parent,
                         sections=[bn.Section("__DATA_CONST.__const", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)])
    assert [kind for _, _, kind in _regions(view)] == [KIND_RELRO]


def test_an_unreadable_view_type_trusts_no_section_name(monkeypatch):
    view = bn.BinaryView(b"x" * 0x100, start=0x1000, view_type="Mach-O", segments=[bn.Segment(0x1000, 0x100, RW)],
                         sections=[bn.Section("__DATA_CONST.__const", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)])
    monkeypatch.setattr(type(view), "view_type", property(lambda self: (_ for _ in ()).throw(RuntimeError("x"))),
                        raising=False)
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    assert any("view's type" in w for w in image.warnings)


# 1b. the segment holding each byte decides


def test_the_finding_a_section_running_into_a_writable_segment_is_split():
    view = bn.BinaryView(b"x" * 0x200, start=0x1000,
                         segments=[bn.Segment(0x1000, 0x100, R), bn.Segment(0x1100, 0x100, RW)],
                         sections=[bn.Section(".rodata", 0x1000, 0x200, SEM.ReadOnlyDataSectionSemantics)])
    assert _regions(view) == [(0x1000, 0x1100, KIND_RODATA), (0x1100, 0x1200, KIND_DATA)]
    image = adapter.image_from_view(view)
    assert image.is_static(0x1080) and not image.is_static(0x1180)


def test_the_finding_overlapping_sections_give_writable_bytes_their_writable_kind():
    view = bn.BinaryView(b"x" * 0x200, start=0x1000, segments=[bn.Segment(0x1000, 0x200, R)],
                         sections=[bn.Section(".rodata", 0x1000, 0x180, SEM.ReadOnlyDataSectionSemantics),
                                   bn.Section(".data", 0x1100, 0x100, SEM.ReadWriteDataSectionSemantics)])
    image = adapter.image_from_view(view)
    assert image.is_static(0x10F0) and not image.is_static(0x1140) and not image.is_static(0x11F0)
    assert [(r.start, r.end, r.name, r.kind) for r in image.regions] == [
        (0x1000, 0x1100, ".rodata", KIND_RODATA), (0x1100, 0x1200, ".data", KIND_DATA)]


def test_a_section_over_a_gap_between_segments_is_split_at_the_gap():
    view = bn.BinaryView(b"x" * 0x300, start=0x1000,
                         segments=[bn.Segment(0x1000, 0x100, R), bn.Segment(0x1200, 0x100, RW)],
                         sections=[bn.Section(".rodata", 0x1000, 0x300, SEM.ReadOnlyDataSectionSemantics)])
    kinds = {start: kind for start, _, kind in _regions(view)}
    # the gap keeps read-only semantics only because every segment could be read; the writable part is writable
    assert kinds == {0x1000: KIND_RODATA, 0x1100: KIND_RODATA, 0x1200: KIND_DATA} or \
        kinds == {0x1000: KIND_RODATA, 0x1200: KIND_DATA}


@pytest.mark.parametrize("seed", range(80))
def test_property_every_byte_has_the_kind_of_its_own_segment_and_section(seed):
    """Random segments and possibly overlapping sections: no byte is static unless every section covering it
    allows it and the segment holding it is known and not writable."""
    rng = random.Random(seed)
    segments, flags_at = [], {}
    position = 0x1000
    for _ in range(rng.randint(1, 4)):
        length = rng.choice((0x40, 0x80, 0x100))
        if rng.random() < 0.8:
            flag = rng.choice((R, RW))
            segments.append(bn.Segment(position, length, flag))
            for offset in range(length):
                flags_at[position + offset] = flag
        position += length
    sections, cover = [], {}
    for index in range(rng.randint(1, 5)):
        start = 0x1000 + rng.randrange(0, position - 0x1000, 0x10)
        length = rng.choice((0x10, 0x40, 0x80, 0x100))
        semantics = rng.choice((SEM.ReadOnlyDataSectionSemantics, SEM.ReadWriteDataSectionSemantics,
                                SEM.DefaultSectionSemantics))
        sections.append(bn.Section(f".s{index}", start, length, semantics))
        for address in range(start, start + length):
            cover.setdefault(address, []).append(semantics)
    view = bn.BinaryView(b"x" * (position - 0x1000 + 0x200), start=0x1000, segments=segments, sections=sections)
    image = adapter.image_from_view(view)
    for address in range(0x1000, position + 0x100):
        if not image.is_static(address):
            continue
        assert all(s != SEM.ReadWriteDataSectionSemantics for s in cover.get(address, ())), hex(address)
        flag = flags_at.get(address)
        if flag is not None:
            assert flag == R, hex(address)
        else:  # no segment: only read-only semantics on a complete segment index
            assert all(s == SEM.ReadOnlyDataSectionSemantics for s in cover[address]), hex(address)


def test_a_default_section_in_a_writable_executable_segment_is_named():
    warnings = []
    index = adapter._SegmentIndex([bn.Segment(0x30000, 0x100, RWX)])
    spans = adapter._section_span(".rwx", bn.Section(".rwx", 0x30000, 0x100, SEM.DefaultSectionSemantics), index,
                                  executable_writable=warnings)
    assert spans == [] and warnings == [".rwx"]
    index = adapter._SegmentIndex([bn.Segment(0x30000, 0x100, bn.SegmentFlag.SegmentReadable |
                                              bn.SegmentFlag.SegmentExecutable)])
    names = []
    assert adapter._section_span(".text2", bn.Section(".text2", 0x30000, 0x100, SEM.DefaultSectionSemantics), index,
                                 executable_writable=names) == [] and names == []


def test_the_rwx_warning_reaches_the_image_and_the_raw_evidence_is_uncertain():
    sem = SEM
    raw = b"x" * 8 + VERSION_TEXT.encode()
    parent = bn.BinaryView(raw, view_type="Raw")
    view = bn.BinaryView(b"\x00" * 0x200, start=0x1000, parent_view=parent,
                         segments=[bn.Segment(0x1000, 0x100, R), bn.Segment(0x1100, 0x100, RWX)],
                         sections=[bn.Section(".rodata", 0x1000, 0x100, sem.ReadOnlyDataSectionSemantics),
                                   bn.Section(".rwx", 0x1100, 0x100, sem.DefaultSectionSemantics)])
    image = adapter.image_from_view(view)
    assert any("both executable and writable" in w and ".rwx" in w for w in image.warnings)
    analysis = adapter.analyze(view)
    assert analysis.detection.versions and not analysis.detection.version_static
    assert UNCERTAIN_NOTE in analysis.detection.version_text()


def test_the_span_piece_cap_says_at_least_n(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_SPAN_PIECES", 1)
    view = bn.BinaryView(b"x" * 0x300, start=0x1000, segments=[bn.Segment(0x1000, 0x300, R)],
                         sections=[bn.Section(f".s{i}", 0x1000 + 0x100 * i, 0x100, SEM.ReadOnlyDataSectionSemantics)
                                   for i in range(3)])
    image = adapter.image_from_view(view)
    assert any("stopped at its cap of 1 pieces: at least 2" in w for w in image.warnings)
    assert len(image.regions) <= 2


# 1c. flatten_spans, the one decision


@pytest.mark.parametrize("seed", range(120))
def test_property_flatten_spans_gives_each_byte_the_weakest_kind(seed):
    rng = random.Random(seed)
    spans = []
    for index in range(rng.randint(0, 8)):
        start = rng.randrange(0, 200)
        spans.append((start, start + rng.randrange(0, 60), f"n{index}", rng.choice(KINDS)))
    flat = flatten_spans(spans)
    for (s1, e1, _, _), (s2, _, _, _) in zip(flat, flat[1:]):
        assert e1 <= s2
    for start, end, name, kind in flat:
        assert end > start
    by_byte = {}
    for start, end, name, kind in flat:
        for address in range(start, end):
            by_byte[address] = (name, kind)
    for address in range(0, 260):
        covering = [(s, i, n, k) for i, (s, e, n, k) in enumerate(spans) if s <= address < e]
        if not covering:
            assert address not in by_byte
            continue
        kind = weakest_kind(k for _, _, _, k in covering)
        assert by_byte[address][1] == kind
        assert by_byte[address][0] in {n for _, _, n, k in covering if k == kind}
    # adjacent pieces of the same name and kind are merged
    for (s1, e1, n1, k1), (s2, _, n2, k2) in zip(flat, flat[1:]):
        assert not (e1 == s2 and (n1, k1) == (n2, k2))


def test_flatten_spans_polls_and_rejects_bad_input():
    calls = []
    spans = [(i * 2, i * 2 + 3, f"s{i}", KIND_RODATA) for i in range(5000)]
    flatten_spans(spans, cancelled=lambda: calls.append(1) or False)
    assert len(calls) >= 10000 // 1024
    with pytest.raises(Cancelled):
        flatten_spans(spans, cancelled=lambda: True)
    with pytest.raises(ParseError):
        flatten_spans([(0, 1, "x", "bogus")])
    with pytest.raises(ParseError):
        flatten_spans([(0, 1)])
    with pytest.raises(ParseError):
        weakest_kind(["bogus"])
    assert weakest_kind([KIND_RODATA, KIND_RELRO]) == KIND_RELRO and weakest_kind(KINDS) == KIND_DATA
    assert flatten_spans([]) == [] and flatten_spans([(5, 5, "empty", KIND_DATA)]) == []


# 1d. RELRO ends on the largest page


def test_the_finding_a_relro_tail_is_rounded_to_the_architectures_largest_page():
    loads, relro = [(0x10000, 0x30000)], [(0x20000, 0xF000)]  # PT_GNU_RELRO ends at 0x2f000
    x86 = elf.program_headers(elf_headers(8, True, loads, relro, machine=62))
    assert x86.relro == ((0x20000, 0x2F000),)
    for machine in (183, 21, 8, 258, 50):  # aarch64, ppc64, MIPS, LoongArch, IA-64: 64 KiB pages
        assert elf.program_headers(elf_headers(8, True, loads, relro, machine=machine)).relro == ()
    long_range = [(0x20000, 0x1F000)]  # ends at 0x3f000: protected up to 0x30000 on 64 KiB pages
    assert elf.program_headers(elf_headers(8, True, loads, long_range, machine=183)).relro == ((0x20000, 0x30000),)
    assert elf.program_headers(elf_headers(8, True, loads, long_range, machine=0)).relro == ()  # unknown: 256 KiB
    assert elf.relro_page(62) == 0x1000 and elf.relro_page(43) == 0x2000 and elf.relro_page(0) == elf.MAX_PAGE
    with pytest.raises(ParseError):
        elf.relro_page([])


def test_an_aarch64_relro_tail_is_writable_in_the_image():
    sem = SEM
    parent = bn.BinaryView(elf_headers(8, True, [(0x10000, 0x30000)], [(0x20000, 0xF000)], machine=183),
                           view_type="Raw")
    view = bn.BinaryView(b"x" * 0x30000, start=0x10000, parent_view=parent,
                         segments=[bn.Segment(0x10000, 0x30000, RW)],
                         sections=[bn.Section(".data.rel.ro", 0x20000, 0xE000, sem.ReadWriteDataSectionSemantics)])
    assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_DATA]


# 1e. no value chosen from cut input


@pytest.mark.parametrize("cut", ["raw_truncated", "input_partial"])
def test_the_finding_one_candidate_in_cut_input_is_not_the_version_or_commit(cut):
    flags = {"raw_truncated": True} if cut == "raw_truncated" else {"input_partial": True}
    commit_only = summarize([Evidence("commit", "file+0x10", "ab" * 20, True)], (), **flags)
    assert commit_only.rustc_commit is None
    assert commit_only.commit_text().startswith("not determined " + AMBIGUOUS_PREFIX)
    assert "at least 1 /rustc/ commits" in commit_only.commit_text()
    assert commit_only.rustc_label() == "ambiguous rustc commit"
    version_only = summarize([Evidence("version", "file+0x10", V175, True)], (), **flags)
    assert version_only.rustc_version is None and version_only.version_ambiguous
    assert version_only.version_text().startswith("not determined " + AMBIGUOUS_PREFIX)
    assert "only part of the input was searched" in version_only.version_text()
    assert version_only.rustc_label() == "ambiguous rustc version"
    data = to_json(Analysis(version_only, ScanResult(), LocationResult(), vote({}, {})))
    assert data["rustc"]["version"] is None and data["rustc"]["versions"] == ["1.75.0 (82e1608df 2023-12-21)"]
    assert data["detection"]["input_partial"] == (cut == "input_partial")
    # the same evidence from a complete search is one fact
    whole = summarize([Evidence("version", "file+0x10", V175, True)], ())
    assert whole.version_text() == "1.75.0" and not whole.version_ambiguous


@pytest.mark.parametrize("seed", range(60))
def test_property_no_value_is_chosen_from_cut_input(seed):
    rng = random.Random(seed)
    found = []
    for _ in range(rng.randint(0, 4)):
        kind = rng.choice(("version", "commit"))
        text = V175 if kind == "version" else rng.choice((COMMIT, OTHER))
        found.append(Evidence(kind, "x", text, rng.random() < 0.7))
    raw_truncated, input_partial = rng.random() < 0.5, rng.random() < 0.5
    det = summarize(found, (), raw_truncated, input_partial)
    if raw_truncated or input_partial:
        assert det.rustc_version is None and det.rustc_commit is None and det.rustc_short_commit is None
        for text in (det.version_text(), det.commit_text()):
            assert text == "not found" or text.startswith("not determined " + AMBIGUOUS_PREFIX), text
        data = to_json(Analysis(det, ScanResult(), LocationResult(), vote({}, {})))["rustc"]
        assert data["version"] is None and data["commit"] is None


def test_an_analysis_with_a_cut_raw_search_chooses_no_version(monkeypatch):
    builder = Builder()
    builder.location("src/main.rs", 1, 1)
    view = builder.view(bn, functions=[0x30000], code_refs=[], raw=VERSION_TEXT.encode() + b"x" * 64)
    whole = adapter.analyze(view)
    assert whole.detection.rustc_version == "1.75.0"
    monkeypatch.setattr(adapter, "MAX_IMAGE_BYTES", len(VERSION_TEXT) + 8)
    cut = adapter.analyze(view)
    assert cut.detection.versions and cut.detection.rustc_version is None and cut.detection.input_partial
    cap = [w for w in cut.warnings if "the search of the file for the rustc version" in w]
    assert cap and all("at least" in w for w in cap)
    assert "ambiguous rustc version" in summary_line(cut)


def test_a_failed_raw_read_also_marks_the_detection_partial(monkeypatch):
    builder = Builder()
    builder.location("src/main.rs", 1, 1)
    view = builder.view(bn, functions=[0x30000], code_refs=[], raw=VERSION_TEXT.encode())
    monkeypatch.setattr(view.parent_view, "read", lambda *a: (_ for _ in ()).throw(RuntimeError("injected")))
    analysis = adapter.analyze(view)
    assert analysis.detection.input_partial and analysis.detection.rustc_version is None


def test_the_finding_a_commit_picked_by_a_writable_version_string_is_uncertain():
    found = [Evidence("version", "0x2000", V175, False), Evidence("commit", "0x1000", COMMIT, True)]
    det = summarize(found)
    assert det.rustc_commit == COMMIT and not det.commit_static
    assert det.commit_text() == f"{COMMIT} {UNCERTAIN_NOTE}"
    data = to_json(Analysis(det, ScanResult(), LocationResult(), vote({}, {})))
    assert data["rustc"]["commit_provenance"] == "writable-initial-value"
    static = summarize([Evidence("version", "0x2000", V175, True), Evidence("commit", "0x1000", COMMIT, True)])
    assert static.commit_static and static.commit_text() == COMMIT


def test_disagreeing_candidates_carry_their_own_provenance():
    det = summarize([Evidence("version", "a", V175, False),
                     Evidence("version", "b", "rustc version 1.80.0 (deadbeef0 2024-07-21)", True)])
    text = det.version_text()
    assert f"1.75.0 (82e1608df 2023-12-21) {UNCERTAIN_NOTE}" in text
    assert f"1.80.0 (deadbeef0 2024-07-21) {UNCERTAIN_NOTE}" not in text
    assert det.rustc_label() == f"ambiguous rustc version {UNCERTAIN_NOTE}"


# 1f. crate provenance


def _crate_strings(static):
    path = "/root/.cargo/registry/src/index.crates.io-6f17d22bba15001f/serde-1.0.188/src/de.rs"
    item = RustStr(0x5000, 0x1000, len(path), path, True, static)
    strings = ScanResult((item,), by_address={item.address: item})
    loc = PanicLocation(0x5000, path, 3, 4, 0x1000, static)
    return strings, LocationResult((loc,), False, {loc.address: loc})


@pytest.mark.parametrize("static", [True, False])
def test_the_finding_a_crate_named_only_from_writable_data_is_marked(static):
    strings, locations = _crate_strings(static)
    crates = crate_inventory(strings, locations)
    assert [c.name for c in crates] == ["serde"] and crates[0].static is static
    analysis = Analysis(summarize([]), strings, locations, vote({}, {}), crates)
    text = markdown(analysis)
    assert (f"serde {UNCERTAIN_NOTE}" in text) is (not static)
    data = to_json(analysis)
    assert data["crates"][0]["provenance"] == ("static" if static else "writable-initial-value")
    assert data["writable"]["crates"] == (0 if static else 1)


def test_every_rendered_crate_carries_its_provenance():
    """Global: every crate row of the report and the export renders through CrateInfo.rendered / provenance."""
    for seed in range(20):
        rng = random.Random(seed)
        strings, locations = _crate_strings(rng.random() < 0.5)
        crates = crate_inventory(strings, locations)
        analysis = Analysis(summarize([]), strings, locations, vote({}, {}), crates)
        text = markdown(analysis)
        for crate in crates:
            assert f"| {crate.kind} | {crate.rendered()}" in text
        assert all(item["provenance"] in ("static", "writable-initial-value") for item in to_json(analysis)["crates"])


# 2a. every pass of the resolver polls


def _adjacent_pairs(count):
    """An image holding ``count`` adjacent ``&str`` pairs that all point to one text."""
    text = b"hello world"
    rodata = Region(0x1000, text + b"\x00" * 5, ".rodata", KIND_RODATA)
    pair = (0x1000).to_bytes(8, "little") + len(text).to_bytes(8, "little")
    data = Region(0x100000, pair * count, ".data.rel.ro", KIND_RELRO)
    return Image([rodata, data])


def test_the_finding_the_resolver_polls_in_every_pass(monkeypatch):
    """Cancel at every poll point in turn: each raises Cancelled, so no pass runs without polling; the number
    of poll points grows with the candidates in every pass (sorting included)."""
    monkeypatch.setattr(strslice, "SORT_RUN", 512)
    count = 6 * POLL_EVERY
    image = _adjacent_pairs(count)
    calls = []
    result = scan(image, ScanOptions(1, 64, 5_000_000), cancelled=lambda: calls.append(1) or False)
    assert len(result.strings) > POLL_EVERY
    total = len(calls)
    # scan loop + _resolve's passes (pair starts, rejection, gives-way, after, best, walk, sort runs, merge,
    # flags, rebuild, index): every one polls about once per POLL_EVERY items
    assert total >= 8 * (len(result.strings) // POLL_EVERY)
    for fire in sorted({1, total // 4, total // 2, 3 * total // 4, total - 1, total}):
        seen = []

        def cancel(fire=fire, seen=seen):
            seen.append(1)
            return len(seen) >= fire
        with pytest.raises(Cancelled):
            scan(image, ScanOptions(1, 64, 5_000_000), cancelled=cancel)


def test_sorted_polled_equals_sorted_and_polls_between_runs(monkeypatch):
    monkeypatch.setattr(strslice, "SORT_RUN", 7)
    rng = random.Random(3)
    items = [RustStr(i * 16, rng.randrange(0, 50), rng.randrange(1, 9), "x") for i in range(500)]
    key = lambda s: (s.target, -s.length, s.address)  # noqa: E731
    calls = []
    poll = strslice.Poller(lambda: calls.append(1) or False, 4096)
    assert strslice._sorted_polled(items, key, poll) == sorted(items, key=key)
    assert len(calls) >= 500 // 7
    assert strslice._sorted_polled([], key, poll) == []
    assert strslice._sorted_polled(items[:3], key, poll) == sorted(items[:3], key=key)


# 2b. "at least N" everywhere


_CUT_PHRASES = ("only the first", "left out", "past them", "showing ", "stopped at", "cut at", "were cut")
#: ``_past_cap`` (the adapter's one listing-cap check) words its warning by ``cap_text``: see
#: ``test_invariants_cleanup.test_past_cap_words_a_lower_bound``.
_BOUND_CALLS = {"cap_text", "at_least", "_at_least", "cap", "_past_cap"}


def _is_bound_call(node) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
    return name in _BOUND_CALLS


def _package_files():
    for directory, _, names in os.walk(PACKAGE):
        for name in sorted(names):
            if name.endswith(".py"):
                yield os.path.join(directory, name)


def _docstrings(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _cut_wording_violations(source: str):
    """String literals (not docstrings) that word a cut without "at least" and outside cap_text/at_least."""
    tree = ast.parse(source)
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    docstrings = _docstrings(tree)
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings or isinstance(parents.get(node), ast.JoinedStr):
                continue
            text = node.value
            whole = node
        elif isinstance(node, ast.JoinedStr):
            text = "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
            whole = node
        else:
            continue
        lowered = text.lower()
        if not any(phrase in lowered for phrase in _CUT_PHRASES) or "at least" in lowered:
            continue
        statement = whole
        while statement is not None and not isinstance(statement, ast.stmt):
            statement = parents.get(statement)
        # bounded: the statement that holds the literal also states the lower bound (a cap_text, at_least or
        # notes.cap call, or an "at least" literal), so the rendered text always carries it
        bounded = any(_is_bound_call(n) or (isinstance(n, ast.Constant) and isinstance(n.value, str) and
                                            "at least" in n.value.lower())
                      for n in ast.walk(statement if statement is not None else whole))
        if not bounded:
            bad.append(f"line {whole.lineno}: {text[:80]!r}")
    return bad


@pytest.mark.parametrize("path", list(_package_files()), ids=os.path.basename)
def test_every_cut_is_worded_with_a_lower_bound(path):
    with open(path, encoding="utf-8") as handle:
        assert _cut_wording_violations(handle.read()) == []


def test_the_cut_wording_rule_rejects_hand_written_caps():
    for source in ('warn(f"only the first {n} of {m} bytes were searched")\n',
                   'lines.append(f"Showing {a} of {b} crates")\n',
                   'warn("a version string past them was not found")\n',
                   'texts.append(f"{n} slices were left out of the export")\n'):
        assert _cut_wording_violations(source), source
    for source in ('warn(cap_text("x", 1, 2, "y", f"only the first {n} are used"))\n',
                   'lines.append(f"Showing {a} of {_at_least(b, c)} crates")\n',
                   'warn(f"only the first {n} (at least {m} in all)")\n',
                   'notes.cap("x", 1, 2, "y", "the lists were cut")\n',
                   'def f():\n    """only the first docstring is free"""\n'):
        assert not _cut_wording_violations(source), source


def test_the_finding_the_raw_file_cap_says_at_least_n():
    view = sample(bn)[1]["view"]
    view.parent_view = bn.BinaryView(b"y" * 64, view_type="Raw")
    warned = []
    assert adapter.raw_file_bytes(view, max_bytes=16, warn=warned.append) == b"y" * 16
    assert len(warned) == 1 and "at least 16" in warned[0] and "stopped at its cap" in warned[0]


def test_the_raw_truncation_of_the_detection_says_at_least_n(monkeypatch):
    def truncated(*args, **kwargs):
        found = detect(*args, **kwargs)
        return summarize(found.evidence, found.capped_kinds, True)
    monkeypatch.setattr(adapter, "detect", truncated)
    analysis = adapter.analyze(sample(bn)[1]["view"])
    cut = [w for w in analysis.warnings if "the search of the file for the rustc version" in w]
    assert cut and all("at least" in w for w in cut)


def test_the_export_text_cap_says_at_least_n(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_EXPORT_TEXT", 1)
    analysis = adapter.analyze(sample(bn)[1]["view"])
    warnings = to_json(analysis)["export_warnings"]
    assert warnings and all("at least" in w for w in warnings)


def test_capped_crate_and_row_counts_say_at_least_n(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_ROWS", 1)
    view = sample(bn)[1]["view"]
    analysis = adapter.analyze(view, adapter.AnalyzeOptions(max_locations=2))
    assert report_module.lower_bounds(analysis).crates
    text = markdown(analysis)
    assert f"Showing 1 of at least {len(analysis.crates)} crates" in text
    first = first_party_markdown(Analysis(analysis.detection, analysis.strings, analysis.locations, analysis.votes,
                                          analysis.crates, functions_partial=True))
    assert "Showing" not in first or "rows of at least" in first


def test_the_finding_a_location_match_cut_makes_the_ambiguous_count_a_lower_bound():
    strings = ScanResult()
    analysis = Analysis(summarize([]), strings, LocationResult((), True, {}, 4), vote({}, {}))
    assert "| Path slices followed by a pointer (not taken as panic locations) | at least 4 |" in markdown(analysis)


def test_the_finding_a_duplicate_among_the_fetched_references_still_reports_the_cut():
    _, info = sample(bn)
    view = info["view"]
    target = info["loc_main"]
    function = 0x30000
    view.code_refs = [(function + 0x10, target), (function + 0x10, target), (function + 0x20, target),
                      (function + 0x30, target)]
    refs, capped = adapter.code_refs(view, target, cap=2)
    assert len(refs) == 2 and capped  # 3 fetched (cap + 1), one a duplicate: more were never fetched
    view.code_refs = [(function + 0x10, target), (function + 0x10, target)]
    refs, capped = adapter.code_refs(view, target, cap=2)
    assert len(refs) == 1 and not capped


# 3. hygiene and README


def test_tool_caches_are_ignored():
    with open(os.path.join(ROOT, ".gitignore"), encoding="utf-8") as handle:
        entries = set(handle.read().split())
    assert {".venv/", "uv.lock"} <= entries


def test_the_readme_states_the_fixed_rules():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        text = " ".join(handle.read().split())
    assert "`/cargo/registry/` or `/cargo/git/`" in text
    assert "64 KiB on aarch64" in text and "4 KiB page," not in text
    assert "only in a view of type `Mach-O`" in text
    assert "split at their boundaries" in text
    assert "the whole input was searched" in text
