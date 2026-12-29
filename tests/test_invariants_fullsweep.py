"""Invariants of the second full-sweep fixes, each asserted for the whole class rather than one call site.

1. Fact provenance: a rustc version or commit chosen from an evidence list that was cut at its cap is never
   rendered as one fact; evidence found only in the raw file is static only when the whole image was read; a
   section's bytes are static only when its segment is known and not writable (a failed or missing read is
   writable); Remove Annotations never undefines a variable a symbol names.
2. Bounded and cancellable: the RELRO match is linear, polls cancellation and warns once; the image's cuts
   are aggregated warnings; caller references and overlap checks poll inside one item; the export never
   fails on its size (its lists are cut with an "at least N" warning instead).
3. The crate hedge does not depend on path order.
"""

from __future__ import annotations

import json
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover import plugin
from rust_recover.core import report as report_module
from rust_recover.core.detect import KINDS, detect, detect_more
from rust_recover.core.errors import Cancelled, Poller
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, STATIC_KINDS, Image, Region
from rust_recover.core.location import match_locations
from rust_recover.core.origin import FunctionOrigin, vote
from rust_recover.core.plan import PlanOptions
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import Analysis, crate_inventory, encode, markdown, summary_line, to_json
from rust_recover.core.strslice import RustStr, ScanResult, scan
from rustimage import VERSION_TEXT, Builder, elf_headers, macho_parent, sample

V175 = b"rustc version 1.75.0 (82e1608df 2023-12-21)"
V180 = b"rustc version 1.80.0 (deadbeef0 2024-07-21)"
IDX = "index.crates.io-6f17d22bba15001f"


def _analysis(det, strings=None):
    image = Image([])
    strings = strings if strings is not None else scan(image)
    return Analysis(det, strings, match_locations(image, strings), vote({}, {}))


def _rendered(det):
    """Every place the toolchain is rendered: the report rows, the summary line and the JSON export."""
    analysis = _analysis(det)
    data = to_json(analysis)["rustc"]
    return [det.version_text(), det.commit_text(), det.date_text(), det.rustc_label(), summary_line(analysis),
            markdown(analysis)], data


# 1. the evidence cap


def test_the_finding_a_version_past_the_commit_cap_is_still_seen():
    commits = b"".join(b"/rustc/" + f"{i:040x}".encode() + b"/x\0" for i in range(300))
    blob = V175 + b"\0" + commits + bytes(2 << 20) + V180
    det = detect(Image([Region(0x1000, blob, ".rodata", KIND_RODATA)]))
    assert det.versions == ("1.75.0 (82e1608df 2023-12-21)", "1.80.0 (deadbeef0 2024-07-21)")
    assert det.version_ambiguous and det.rustc_version is None
    assert det.commits_capped and det.rustc_commit is None and "commit" in det.capped_kinds
    texts, data = _rendered(det)
    assert det.version_text() != "1.75.0" and AMBIGUOUS_PREFIX in det.version_text()
    assert det.rustc_label() == "ambiguous rustc version"
    assert data["version"] is None and data["version_ambiguous"] is True and data["commit"] is None
    assert to_json(_analysis(det))["detection"]["capped_kinds"] == ["commit"]


def test_a_version_list_cut_at_its_cap_is_not_one_version():
    det = detect(Image([Region(0x1000, V175 + b"\0" + V180, ".rodata", KIND_RODATA)]), max_evidence=1)
    assert det.versions_capped and det.versions == ("1.75.0 (82e1608df 2023-12-21)",)
    assert det.rustc_version is None and det.version_ambiguous
    assert "at least 1 rustc version strings" in det.version_text() and "cut at its cap" in det.version_text()
    assert det.rustc_label() == "ambiguous rustc version"
    assert to_json(_analysis(det))["rustc"]["version"] is None
    # one version string and no cut: a fact
    det = detect(Image([Region(0x1000, V175, ".rodata", KIND_RODATA)]), max_evidence=1)
    assert det.rustc_version == "1.75.0" and det.version_text() == "1.75.0"


def test_markers_and_commits_never_crowd_out_a_version_string():
    markers = b"\0".join([b"RUST_BACKTRACE", b"rust_panic", b"capacity overflow", b"panicked at "])
    commits = b"".join(b"/rustc/" + f"{i:040x}".encode() + b"/x\0" for i in range(8))
    det = detect(Image([Region(0x1000, markers + commits + V175, ".rodata", KIND_RODATA)]), max_evidence=2)
    assert det.rustc_version == "1.75.0" and not det.versions_capped
    assert set(det.capped_kinds) == {"marker", "commit"}


def test_a_commit_list_cut_at_its_cap_never_matches_the_short_commit():
    blob = V175 + b"\0/rustc/82e1608dfa6e0b5569232559e3d385fea5a93112/x\0/rustc/" + b"1" * 40 + b"/x\0"
    whole = detect(Image([Region(0x1000, blob, ".rodata", KIND_RODATA)]))
    assert whole.rustc_commit == "82e1608dfa6e0b5569232559e3d385fea5a93112"
    cut = detect(Image([Region(0x1000, blob, ".rodata", KIND_RODATA)]), max_evidence=1)
    assert cut.commits_capped and cut.rustc_commit is None
    assert AMBIGUOUS_PREFIX in cut.commit_text() and "at least 1 /rustc/ commits" in cut.commit_text()


@pytest.mark.parametrize("seed", range(80))
def test_property_no_value_is_chosen_from_a_cut_list(seed):
    rng = random.Random(seed)
    versions = [V175, V180, b"rustc version 1.70.0 (90c541806 2023-05-31)"]
    commits = ["82e1608dfa6e0b5569232559e3d385fea5a93112", "deadbeef0" + "a" * 31, "f" * 40, "1" * 40]
    parts = [rng.choice(versions) for _ in range(rng.randint(0, 3))]
    parts += [b"/rustc/" + rng.choice(commits).encode() + b"/x" for _ in range(rng.randint(0, 4))]
    parts += [rng.choice([b"RUST_BACKTRACE", b"rust_panic", b"capacity overflow"]) for _ in range(rng.randint(0, 3))]
    rng.shuffle(parts)
    kind = rng.choice((KIND_RODATA, KIND_RELRO, KIND_DATA))
    det = detect(Image([Region(0x1000, b"\0".join(parts) + b"\0", "r", kind)]), max_evidence=rng.randint(1, 3))
    texts, data = _rendered(det)
    for item in KINDS:
        found = sum(1 for e in det.evidence if e.kind == item)
        assert found <= 3 and (item not in det.capped_kinds or found >= 1)
    if det.rustc_version is not None:
        assert not det.versions_capped and len(det.versions) == 1
        assert det.version_text() == (det.rustc_version if det.version_static else
                                      f"{det.rustc_version} {UNCERTAIN_NOTE}")
        assert data["version"] == det.rustc_version
    else:
        assert data["version"] is None
        if det.versions:
            assert AMBIGUOUS_PREFIX in det.version_text()
    if det.rustc_commit is not None:
        assert not det.commits_capped and data["commit"] == det.rustc_commit
    elif det.commits:
        assert data["commit"] is None and AMBIGUOUS_PREFIX in det.commit_text()
    # every rendered fact rests on static evidence or carries the note
    if kind == KIND_DATA and det.rustc_version is not None:
        assert all(UNCERTAIN_NOTE in text for text in texts[:4] if "1." in text)


# 1b. raw file provenance


def test_raw_evidence_is_uncertain_when_the_image_is_partial():
    det = detect_more(detect(Image([])), V175, static=False)
    assert det.rustc_version == "1.75.0" and not det.version_static
    assert det.version_text() == f"1.75.0 {UNCERTAIN_NOTE}"
    assert to_json(_analysis(det))["rustc"]["version_provenance"] == "writable-initial-value"
    assert detect_more(detect(Image([])), V175).version_text() == "1.75.0"
    assert detect(Image([]), V175, raw_static=False).version_text() == f"1.75.0 {UNCERTAIN_NOTE}"


def _raw_view():
    builder = Builder()
    builder.location("src/main.rs", 1, 1)
    return builder.view(bn, functions=[0x30000], code_refs=[], raw=b"x" * 8 + VERSION_TEXT.encode())


def test_the_finding_a_version_found_only_in_the_file_after_a_failed_read_is_uncertain(monkeypatch):
    view = _raw_view()
    whole = adapter.analyze(view)
    assert whole.detection.rustc_version is not None and whole.detection.version_static
    original = view.read

    def failing(address, length):
        if address >= 0x20000:  # the data section cannot be read
            raise RuntimeError("injected")
        return original(address, length)
    monkeypatch.setattr(view, "read", failing)
    partial = adapter.analyze(view)
    assert partial.input_partial and not partial.detection.version_static
    assert UNCERTAIN_NOTE in partial.detection.version_text() and UNCERTAIN_NOTE in summary_line(partial)


# 1c. section kinds


class _BadSegment:
    @property
    def start(self):
        raise RuntimeError("injected")

    end = start


SEM = bn.SectionSemantics
RW = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
RO = bn.SegmentFlag.SegmentReadable


def _kinds(segments, sections, view_type="ELF", parent=None):
    view = bn.BinaryView(b"x" * 0x200, start=0x1000, segments=segments, sections=sections, view_type=view_type,
                         parent_view=parent)
    return [r.kind for r in adapter.image_from_view(view).regions], view


def test_the_finding_one_unreadable_segment_never_makes_writable_data_static():
    section = [bn.Section(".mydata", 0x1000, 0x100, SEM.DefaultSectionSemantics)]
    assert _kinds([bn.Segment(0x1000, 0x100, RW)], section)[0] == [KIND_DATA]
    kinds, _ = _kinds([bn.Segment(0x1000, 0x100, RW), _BadSegment()], section)
    assert kinds == [KIND_DATA]  # the good segment is still used
    # default semantics and no segment at all: unknown, so writable
    assert _kinds([], section)[0] == [KIND_DATA]
    # a section of default semantics in a read-only segment is static
    assert _kinds([bn.Segment(0x1000, 0x100, RO)], section)[0] == [KIND_RODATA]


def test_an_unreadable_segment_is_named_once_and_skipped(monkeypatch):
    sections = [bn.Section(".rodata", 0x1100, 0x100, SEM.ReadOnlyDataSectionSemantics)]
    kinds, _ = _kinds([bn.Segment(0x1000, 0x100, RO), _BadSegment(), _BadSegment()], sections)
    # the bad segments may have held the section: read-only semantics are not trusted on an incomplete index
    assert kinds == [KIND_DATA]
    warned = [w for w in (t for level, t, _ in bn.LOG if level == "warn") if "bounds of 2 segments" in w]
    assert len(warned) == 1


@pytest.mark.parametrize("name", [".rodata", "__DATA.__const", "__const", "__DATA_CONST.__const"])
def test_the_finding_read_only_semantics_in_a_writable_segment_are_writable(name):
    sections = [bn.Section(name, 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics)]
    # the file's load commands mark the __DATA_CONST segment SG_READ_ONLY; only a section of that segment is static
    parent = bn.BinaryView(macho_parent("__DATA_CONST", 0x1000, 0x100), view_type="Raw")
    kinds, _ = _kinds([bn.Segment(0x1000, 0x100, RW)], sections, "Mach-O", parent)
    assert kinds == [KIND_RELRO if name.startswith("__DATA_CONST.") else KIND_DATA]
    assert _kinds([bn.Segment(0x1000, 0x100, RW)], sections)[0] == [KIND_DATA]  # the name proves nothing in ELF
    assert _kinds([bn.Segment(0x1000, 0x100, RO)], sections)[0] == [KIND_RODATA]
    assert _kinds([], sections)[0] == [KIND_RODATA]  # no segments at all: the semantics are all there is


def test_a_segment_listing_that_fails_makes_every_section_writable(monkeypatch):
    sections = [bn.Section(".rodata", 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics)]
    view = bn.BinaryView(b"x" * 0x200, start=0x1000, segments=[bn.Segment(0x1000, 0x100, RO)], sections=sections)
    monkeypatch.setattr(type(view), "segments", property(lambda self: (_ for _ in ()).throw(RuntimeError("x"))))
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA]
    assert any("segments" in w for w in image.warnings)


class _Flags:
    """A segment whose flags are missing (an unknown answer)."""

    def __init__(self, start, length):
        self.start, self.end = start, start + length


@pytest.mark.parametrize("seed", range(60))
def test_property_a_section_is_static_only_when_proven(seed):
    rng = random.Random(seed)
    segments = []
    sections = []
    proven_static = {}
    complete = True
    for index in range(rng.randint(1, 5)):
        start = 0x1000 + index * 0x100
        flavour = rng.choice(("ro", "rw", "none", "bad", "noflags"))
        semantics = rng.choice((SEM.DefaultSectionSemantics, SEM.ReadOnlyDataSectionSemantics,
                                SEM.ReadWriteDataSectionSemantics))
        if flavour == "ro":
            segments.append(bn.Segment(start, 0x100, RO))
        elif flavour == "rw":
            segments.append(bn.Segment(start, 0x100, RW))
        elif flavour == "bad":
            segments.append(_BadSegment())
            complete = False
        elif flavour == "noflags":
            segments.append(_Flags(start, 0x100))
        name = f".s{index}"
        sections.append(bn.Section(name, start, 0x80, semantics))
        proven_static[start] = (semantics != SEM.ReadWriteDataSectionSemantics and
                                (flavour == "ro" or (flavour == "none" and
                                                     semantics == SEM.ReadOnlyDataSectionSemantics)))
    kinds_by_start = {}
    view = bn.BinaryView(b"x" * 0x800, start=0x1000, segments=segments, sections=sections)
    for region in adapter.image_from_view(view).regions:
        kinds_by_start[region.start] = region.kind
    for start, kind in kinds_by_start.items():
        if kind in STATIC_KINDS:
            assert proven_static[start] and (complete or any(isinstance(s, bn.Segment) and s.start == start
                                                             for s in segments))


# 2. bounded and cancellable


def _relro_flood(count, matched):
    loads = [(0x10000 * (i + 1), 0x8000) for i in range(count)]
    relro = [(0x10000 * (i + 1) + 0x1000, 0x1000) for i in range(count)]
    parent = bn.BinaryView(elf_headers(8, True, loads, relro), view_type="Raw")
    segments = [bn.Segment(v, s, RW) for v, s in loads[:matched]]
    return bn.BinaryView(b"x" * 0x100, start=0x10000, parent_view=parent, segments=segments,
                         sections=[bn.Section(".data", 0x10000, 0x100, SEM.ReadWriteDataSectionSemantics)])


def test_the_finding_many_relro_ranges_are_matched_in_one_pass_with_one_warning():
    view = _relro_flood(9300, 0)
    warnings = []
    calls = []
    proof = adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append,
                                  lambda: calls.append(1) or False)
    assert proof.ranges == [] and len(warnings) == 1 and warnings[0].startswith("9300 RELRO ranges")
    assert len(calls) >= 9300 // adapter.SECTIONS_POLL_EVERY  # polled while matching
    with pytest.raises(Cancelled):
        adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append, lambda: True)
    image = adapter.image_from_view(view)
    assert sum("RELRO" in w for w in image.warnings) == 1


def test_relro_ranges_found_by_bisection_are_matched_and_only_the_last_entry_is_proven():
    # every range is matched by bisection (one pass), but a loader (glibc, musl) applies only the LAST
    # PT_GNU_RELRO entry: the 499 earlier ranges stay writable and are named in one warning
    view = _relro_flood(500, 500)
    warnings = []
    proof = adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), warnings.append)
    last = 0x10000 * 500 + 0x1000
    assert proof.ranges == [(last, last + 0x1000)] and not proof.covers(0x20000 + 0x1000, 0x20000 + 0x2000)
    assert len(warnings) == 1 and "499 RELRO ranges of earlier ones are not proven" in warnings[0]
    # a range held by an earlier, wider load is found as well (overlapping loads)
    parent = bn.BinaryView(elf_headers(8, True, [(0x1000, 0x4000), (0x2000, 0x100)], [(0x3000, 0x1000)]),
                           view_type="Raw")
    view = bn.BinaryView(b"x" * 0x100, start=0x1000, parent_view=parent, segments=[bn.Segment(0x1000, 0x4000, RW)],
                         sections=[bn.Section(".data", 0x1000, 0x100, SEM.ReadWriteDataSectionSemantics)])
    assert adapter._relro_ranges(view, adapter._SegmentIndex(view.segments), lambda text: None).ranges == \
        [(0x3000, 0x4000)]


def test_cuts_of_the_image_are_one_warning_each():
    sections = [bn.Section(f".rodata.{i}", 0x1000 + 0x10 * i, 0x10, SEM.ReadOnlyDataSectionSemantics)
                for i in range(200)]
    view = bn.BinaryView(b"x" * 0x1000, start=0x1000, segments=[], sections=sections)
    image = adapter.image_from_view(view, max_bytes=0x100)
    capped = [w for w in image.warnings if "stopped at its cap" in w]
    assert len(image.warnings) == 1 and len(capped) == 1
    assert "at least 256 bytes" in capped[0] and "184 more pieces" in capped[0]


def test_callers_and_overlap_checks_poll_inside_one_item():
    view = sample(bn)[1]["view"]
    target = 0x30000
    view.call_edges.extend((0x40000 + i, target) for i in range(600))
    with pytest.raises(Cancelled):
        adapter.callers_of(view, target, 10_000, max_refs=10_000, poll=Poller(lambda: True, 1))
    seen = []
    adapter.callers_of(view, target, 10_000, max_refs=10_000,
                       poll=Poller(lambda: seen.append(1) or False, adapter.INNER_POLL_EVERY))
    assert len(seen) >= 2
    for address in range(0x50001, 0x50001 + 600):
        view.data_vars[address] = bn.DataVariable(address, bn.Type.char(), True)
    with pytest.raises(Cancelled):
        adapter._protected_overlap(view, 0x50000, 0x1000, Poller(lambda: True, 1))
    assert adapter._protected_overlap(view, 0x50000, 0x1000, Poller(None, 1)) is False


def _strings(count):
    items = tuple(RustStr(0x100000 + 16 * i, 0x10, 11, f"text number {i:06d}") for i in range(count))
    return ScanResult(items, by_address={s.address: s for s in items})


@pytest.mark.parametrize("cap", [60_000, 200_000, 1_000_000])
def test_the_finding_the_export_never_fails_on_its_size(monkeypatch, cap):
    monkeypatch.setattr(report_module, "MAX_OUTPUT", cap)
    monkeypatch.setattr(report_module, "EXPORT_RESERVE", 2_000)
    strings = _strings(20_000)
    origins = {i: FunctionOrigin(i, "first-party", files=(f"src/m{i}.rs",), evidence=1) for i in range(3000)}
    analysis = Analysis(detect(Image([])), strings, match_locations(Image([]), strings), vote(origins, {}),
                        functions_total=3000)
    data = to_json(analysis)
    text = encode(data)
    assert len(text) <= cap
    listed = len(data["strings"]["items"])
    assert data["strings"]["count"] == 20_000 and listed + data["strings"]["omitted_from_export"] == 20_000
    assert data["export_omitted"]["string slices"] == 20_000 - listed
    warning = [w for w in data["warnings"] if "JSON export of the string slices" in w]
    assert len(warning) == 1 and f"at least {listed} string slices were listed" in warning[0]
    assert data["export_warnings"] == [w for w in data["warnings"] if "JSON export" in w]


def test_an_export_within_its_cap_lists_everything():
    strings = _strings(100)
    data = to_json(Analysis(detect(Image([])), strings, match_locations(Image([]), strings), vote({}, {})))
    assert len(data["strings"]["items"]) == 100 and data["export_omitted"] == {} and data["export_warnings"] == []


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    yield


def test_the_export_command_warns_when_its_cap_cuts_the_lists(registered, tmp_path, monkeypatch):
    view = sample(bn)[1]["view"]
    full = len(encode(to_json(adapter.analyze(view))))
    monkeypatch.setattr(report_module, "MAX_OUTPUT", full - 1)
    monkeypatch.setattr(report_module, "EXPORT_RESERVE", 2000)
    target = tmp_path / "out.json"
    bn.queue_response("get_save_filename_input", str(target).encode())
    assert plugin.export_command(view).outcome == "done"
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["export_warnings"] and all("at least" in w for w in data["export_warnings"])
    logged = [text for level, text, _ in bn.LOG if level == "warn"]
    assert all(w in logged for w in data["export_warnings"])


# 1d. remove and names


def test_remove_keeps_a_variable_a_symbol_names_since():
    view = sample(bn)[1]["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    recorded = adapter.load_state(view)["data_vars"]
    assert recorded
    address = recorded[0][0]
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, address, "my_name"))
    summary = adapter.remove_annotations(view)
    assert summary.data_kept >= 1 and view.get_data_var_at(address) is not None
    assert all(view.get_data_var_at(a) is None for a, _ in recorded[1:] if view.get_symbol_at(a) is None)


# 3. crates


@pytest.mark.parametrize("order", [0, 1])
def test_the_crate_hedge_does_not_depend_on_path_order(order):
    paths = [f"/cargo/registry/src/{IDX}/hashbrown-0.14.0/src/raw/mod.rs",
             f"/opt/u/.cargo/registry/src/{IDX}/hashbrown-0.14.0/src/map.rs"]
    if order:
        paths.reverse()
    items = tuple(RustStr(0x1000 + 16 * i, 0x10, len(p), p) for i, p in enumerate(paths))
    strings = ScanResult(items, by_address={s.address: s for s in items})
    crates = [c for c in crate_inventory(strings, match_locations(Image([]), strings)) if c.name == "hashbrown"]
    assert len(crates) == 1 and crates[0].toolchain_build is False and crates[0].files == 2
    only = ScanResult(items[:1] if not order else items[1:], by_address={})
    hedged = crate_inventory(only, match_locations(Image([]), only))
    assert hedged[0].toolchain_build is True


# 1d. a view without sections


_R, _W, _X = bn.SegmentFlag.SegmentReadable, bn.SegmentFlag.SegmentWritable, bn.SegmentFlag.SegmentExecutable


def _segments_view(flags, with_sections):
    """A view whose second segment holds code with ``flags`` and a version string found only in the file."""
    data = bytearray(0x200)
    data[0x110:0x110 + len(V175)] = V175
    sections = [bn.Section(".rodata", 0x1000, 0x100, bn.SectionSemantics.ReadOnlyDataSectionSemantics),
                bn.Section(".text", 0x1100, 0x100)] if with_sections else []
    return bn.BinaryView(bytes(data), start=0x1000, sections=sections,
                         segments=[bn.Segment(0x1000, 0x100, _R), bn.Segment(0x1100, 0x100, flags)],
                         parent_view=bn.BinaryView(bytes(data)))


@pytest.mark.parametrize("with_sections", [False, True])
@pytest.mark.parametrize("flags", [_R | _W | _X, _R | _X])
def test_the_finding_an_unscanned_writable_code_segment_makes_a_file_value_uncertain(flags, with_sections):
    """Fact provenance holds with or without sections: code bytes that are also writable (RWX) are not scanned,
    so they are warned, the input is partial and a version found only in the file is never a static fact; the
    same layout without the writable flag keeps the version a fact."""
    analysis = adapter.analyze(_segments_view(flags, with_sections))
    det = analysis.detection
    assert det.versions
    if flags & _W:
        assert analysis.input_partial and not det.version_static
        assert any("executable and writable" in w for w in analysis.warnings)
        assert UNCERTAIN_NOTE in det.version_text() or AMBIGUOUS_PREFIX in det.version_text()
    else:
        assert not analysis.input_partial and det.version_static and det.version_text() == "1.75.0"


@pytest.mark.parametrize("executable", [True, None])
@pytest.mark.parametrize("writable", [True, None, False])
def test_every_unscanned_code_segment_is_named_when_it_may_be_writable(executable, writable):
    class _Flags:
        start, end, readable, data_length = 0x1000, 0x1100, True, 0x100

    segment = _Flags()
    segment.executable, segment.writable = executable, writable
    names: list = []
    assert adapter._segment_span(segment, "segment 0", names) is None
    assert adapter._gap_spans(segment, (0x1000, 0x1100), [(0x1000, 0x1100)], adapter._RelroProof(), names) == []
    assert names == ([] if writable is False else ["segment 0", "segment 0x1000-0x1100"])
