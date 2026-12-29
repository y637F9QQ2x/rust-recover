"""Invariants of the final full-sweep fixes, each asserted for the whole defect class rather than one call site.

1. Fact provenance: evidence the raw file holds never upgrades evidence the image found in writable data (the
   file also holds the initial bytes of those writable sections); a section of code or external semantics in a
   writable, file-backed segment is never left unscanned silently; a failed read of the function list leaves the
   total unknown, never a false 0; a record of another format or version is kept, not overwritten; Remove
   Annotations never keeps record entries of variables it already removed.
2. Bounded: every count of the findings goes through :func:`~rust_recover.core.report.finding_counts`, the one
   decision of "at least N" (the Markdown table and the JSON export carry its flag for every count);
   ``split_crate_dir`` is linear (a bounded number of full semver matches, no per-prefix crate-name match).
"""

from __future__ import annotations

import json
import random
import re

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import paths as paths_module
from rust_recover.core import report as report_module
from rust_recover.core.detect import KIND_COMMIT, KIND_VERSION, detect, detect_more
from rust_recover.core.image import KIND_DATA, KIND_RODATA, Image, Region
from rust_recover.core.location import LocationResult
from rust_recover.core.origin import VoteResult
from rust_recover.core.plan import PlanOptions
from rust_recover.core.provenance import UNCERTAIN_NOTE
from rust_recover.core.report import (NOT_KNOWN, finding_counts, lower_bounds, markdown, origin_count_texts,
                                      origin_counts, to_json)
from rust_recover.core.strslice import ScanOptions, ScanResult
from rustimage import sample

SEM = bn.SectionSemantics
F = bn.SegmentFlag
R = F.SegmentReadable
RW = F.SegmentReadable | F.SegmentWritable
RX = F.SegmentReadable | F.SegmentExecutable
RWX = RW | F.SegmentExecutable
V175 = "rustc version 1.75.0 (82e1608df 2023-12-21)"
COMMIT_B = "b" * 40
COMMIT_PATH = f"/rustc/{COMMIT_B}/library/core/src/option.rs"


def _view_with_parent(blob: bytes, segments, sections, start: int = 0x1000):
    parent = bn.BinaryView(bytes(blob), view_type="Raw")
    return bn.BinaryView(bytes(blob), start=start, segments=segments, sections=sections, parent_view=parent)


# 1a. raw evidence never upgrades writable


def test_the_finding_a_commit_only_in_writable_data_stays_uncertain_through_the_file():
    """probe5/p5: .rodata without a version, writable .data holding a /rustc/ path, the file holds the same bytes."""
    rodata = b"hello world".ljust(0x100, b"\x00")
    data = COMMIT_PATH.encode().ljust(0x100, b"\x00")
    view = _view_with_parent(rodata + data, [bn.Segment(0x1000, 0x100, R), bn.Segment(0x1100, 0x100, RW)],
                             [bn.Section(".rodata", 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics),
                              bn.Section(".data", 0x1100, 0x100, SEM.ReadWriteDataSectionSemantics)])
    analysis = adapter.analyze(view)
    det = analysis.detection
    assert det.commits == (COMMIT_B,)
    assert not det.commit_static and UNCERTAIN_NOTE in det.commit_text()
    data_json = to_json(analysis)
    assert data_json["rustc"]["commit_provenance"] != "static"
    assert all(not e["provenance"] == "static" for e in data_json["detection"]["evidence"] if e["kind"] == "commit")


def test_the_finding_a_version_only_in_writable_data_stays_uncertain_through_the_file():
    rodata = b"x".ljust(0x100, b"\x00")
    data = V175.encode().ljust(0x100, b"\x00")
    view = _view_with_parent(rodata + data, [bn.Segment(0x1000, 0x100, R), bn.Segment(0x1100, 0x100, RW)],
                             [bn.Section(".rodata", 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics),
                              bn.Section(".data", 0x1100, 0x100, SEM.ReadWriteDataSectionSemantics)])
    det = adapter.analyze(view).detection
    assert det.rustc_version == "1.75.0" and not det.version_static
    assert UNCERTAIN_NOTE in det.version_text()


@pytest.mark.parametrize("static", [True, False])
def test_detect_more_never_upgrades_writable_image_evidence(static):
    blob = (V175 + " " + COMMIT_PATH).encode()
    first = detect(Image([Region(0x1000, blob, ".data", KIND_DATA)]))
    assert all(not e.static for e in first.evidence)
    more = detect_more(first, b"pad" + blob + b"pad", static=static)
    assert all(not e.static for e in more.evidence if e.kind in (KIND_VERSION, KIND_COMMIT))
    assert not more.version_static and not more.commit_static


def test_detect_more_still_adds_new_texts_from_the_file():
    first = detect(Image([Region(0x1000, b"nothing here", ".rodata", KIND_RODATA)]))
    more = detect_more(first, V175.encode(), static=True)
    assert more.rustc_version == "1.75.0" and more.version_static
    assert not detect_more(first, V175.encode(), static=False).version_static


_TEXTS = (V175, "rustc version 1.76.0 (07dca489a 2024-02-04)", f"/rustc/{'c' * 40}/x", f"/rustc/{'d' * 40}/y",
          "RUST_BACKTRACE", "rust_panic")


@pytest.mark.parametrize("seed", range(120))
def test_property_every_static_evidence_item_is_proven_by_static_image_bytes_or_is_file_only(seed):
    """The provenance invariant over random images: an item is static only when a static image region holds its
    text, or when no image region holds it and the file search was allowed to count as static."""
    rng = random.Random(seed)
    regions, position = [], 0x1000
    for index in range(rng.randint(0, 5)):
        texts = rng.sample(_TEXTS, rng.randint(0, 3))
        blob = (" ".join(texts) + " ").encode()
        regions.append(Region(position, blob, f".s{index}", rng.choice((KIND_DATA, KIND_RODATA))))
        position += 0x1000
    det = detect(Image(regions))
    raw_texts = rng.sample(_TEXTS, rng.randint(0, 4))
    raw = b" ".join(r.data for r in regions) + b" " + " ".join(raw_texts).encode()
    raw_static = rng.random() < 0.5
    more = detect_more(det, raw, static=raw_static)

    def held(text, static_only):
        needle = text.encode()
        return any(needle in r.data for r in regions if not static_only or r.kind == KIND_RODATA)
    for item in more.evidence:
        full = item.text if item.kind != KIND_COMMIT else f"/rustc/{item.text}/"
        if item.static:
            assert held(full, True) or (not held(full, False) and raw_static), (item, raw_static)
        if held(full, True):
            assert item.static, item


# 1b. code sections in writable segments


@pytest.mark.parametrize("semantics", [SEM.ReadOnlyCodeSectionSemantics, SEM.ExternalSectionSemantics])
@pytest.mark.parametrize("flags", [RW, RWX])
def test_the_finding_a_code_section_in_a_writable_segment_is_named_and_partial(semantics, flags):
    """probe5/p4: a code-semantics section in an R|W segment holding the version, the file holds the same bytes."""
    rodata = b"x".ljust(0x100, b"\x00")
    wtext = V175.encode().ljust(0x100, b"\x00")
    view = _view_with_parent(rodata + wtext, [bn.Segment(0x1000, 0x100, R), bn.Segment(0x1100, 0x100, flags)],
                             [bn.Section(".rodata", 0x1000, 0x100, SEM.ReadOnlyDataSectionSemantics),
                              bn.Section(".wtext", 0x1100, 0x100, semantics)])
    analysis = adapter.analyze(view)
    assert analysis.input_partial
    assert any(".wtext" in w and "writable" in w for w in analysis.warnings)
    det = analysis.detection
    assert not (det.rustc_version is not None and det.version_static)
    assert UNCERTAIN_NOTE in det.version_text() or "not determined" in det.version_text()


@pytest.mark.parametrize("semantics", [SEM.ReadOnlyCodeSectionSemantics, SEM.ExternalSectionSemantics])
def test_a_code_section_in_a_read_only_or_unbacked_segment_is_not_named(semantics):
    names = []
    for segment in (bn.Segment(0x1000, 0x100, RX), bn.Segment(0x1000, 0x100, R), bn.Segment(0x1000, 0x100, RW, 0)):
        index = adapter._SegmentIndex([segment])
        assert adapter._section_span(".c", bn.Section(".c", 0x1000, 0x100, semantics), index,
                                     executable_writable=names) == []
    assert names == []
    # no segment holds it: named only when the segment list is incomplete
    complete = adapter._SegmentIndex([])
    assert adapter._section_span(".c", bn.Section(".c", 0x1000, 0x100, semantics), complete,
                                 executable_writable=names) == [] and names == []
    incomplete = adapter._SegmentIndex(None)
    adapter._section_span(".c", bn.Section(".c", 0x1000, 0x100, semantics), incomplete, executable_writable=names)
    assert names == [".c"]


def test_a_default_section_split_over_several_executable_writable_segments_is_counted_once():
    """The count of the "were not scanned as data" warning is a count of sections, not of segment pieces."""
    index = adapter._SegmentIndex([bn.Segment(0x1000, 0x40, RWX), bn.Segment(0x1040, 0x40, RWX),
                                   bn.Segment(0x1080, 0x80, RWX)])
    names = []
    spans = adapter._section_span(".wtext", bn.Section(".wtext", 0x1000, 0x100, SEM.DefaultSectionSemantics), index,
                                  executable_writable=names)
    assert spans == [] and names == [".wtext"]
    # a second section in the same segments is a second name
    adapter._section_span(".wtext2", bn.Section(".wtext2", 0x1020, 0x80, SEM.DefaultSectionSemantics), index,
                          executable_writable=names)
    assert names == [".wtext", ".wtext2"]


@pytest.mark.parametrize("seed", range(60))
def test_property_no_writable_backed_section_byte_is_left_unscanned_silently(seed):
    """Random segments and sections of every semantics: every section byte in a writable, file-backed segment is
    either scanned (in a region of the image) or its section is named in a warning."""
    rng = random.Random(seed)
    segments, position = [], 0x1000
    for _ in range(rng.randint(1, 4)):
        length = rng.choice((0x40, 0x80, 0x100))
        segments.append(bn.Segment(position, length, rng.choice((R, RW, RX, RWX))))
        position += length
    sections = []
    for index in range(rng.randint(1, 5)):
        start = 0x1000 + rng.randrange(0, position - 0x1000, 0x10)
        sections.append(bn.Section(f".s{index}", start, rng.choice((0x10, 0x40, 0x80)),
                                   rng.choice(list(SEM))))
    view = bn.BinaryView(b"x" * (position - 0x1000), start=0x1000, segments=segments, sections=sections)
    image = adapter.image_from_view(view)
    text = " ".join(image.warnings)
    for section in sections:
        for address in range(section.start, section.end):
            segment = next((s for s in segments if s.start <= address < s.end), None)
            if segment is None or not segment.writable:
                continue
            assert image.region_at(address) is not None or section.name in text, (section.name, hex(address))


# 1c. an unknown total is never rendered as a number


def _broken_functions(monkeypatch, view):
    monkeypatch.setattr(type(view), "functions", property(lambda self: (_ for _ in ()).throw(RuntimeError("x"))))


def test_the_finding_a_failed_function_list_leaves_the_total_unknown(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    _broken_functions(monkeypatch, view)
    analysis = adapter.analyze(view)
    assert analysis.functions_total is None
    assert origin_counts(analysis)[report_module.UNKNOWN] is None
    texts = origin_count_texts(analysis)
    assert texts[report_module.UNKNOWN].startswith(NOT_KNOWN)
    text = markdown(analysis)
    assert "at most 0" not in text and f"| Functions: unknown | {NOT_KNOWN}" in text
    data = json.loads(report_module.encode(to_json(analysis)))
    assert data["functions"]["total"] is None and data["functions"]["total_known"] is False
    assert data["functions"]["counts"]["unknown"] is None


def test_without_the_fault_the_total_is_known(monkeypatch):
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    assert analysis.functions_total == 8 and to_json(analysis)["functions"]["total_known"] is True
    assert origin_count_texts(analysis)[report_module.UNKNOWN] == "2"


# 2a. every finding count goes through finding_counts


def _findings_rows(text: str):
    section = text.split("## Findings", 1)[1].split("\n## ", 1)[0]
    return [line for line in section.splitlines()
            if line.startswith("| ") and not line.startswith("| Item") and not line.startswith("| ---")]


def test_the_finding_a_capped_scan_makes_every_dependent_count_a_lower_bound():
    """probe5/p2: the sample analyzed with ScanOptions(2, 4096, 3) caps the scan."""
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"], adapter.AnalyzeOptions(scan=ScanOptions(2, 4096, 3)))
    assert lower_bounds(analysis).strings
    text = markdown(analysis)
    assert "| Slices sharing bytes with another slice | at least " in text
    data = to_json(analysis)
    assert data["strings"]["shared_at_least"] is True and data["counts"]["shared"]["at_least"] is True
    for key in ("shared", "overlapping", "rejected_pair_overlap", "alternate_pairs", "writable_strings"):
        assert data["counts"][key]["at_least"] is True, key


def _cuts():
    _, info = sample(bn)
    base = adapter.analyze(info["view"])
    strings = base.strings
    return base, {
        "none": {},
        "strings": dict(strings=ScanResult(strings.strings, capped=True, by_address=strings.by_address)),
        "input": dict(input_partial=True),
        "locations": dict(locations=LocationResult(base.locations.locations, True, base.locations.by_address)),
        "functions": dict(functions_partial=True),
        "refs": dict(refs_capped=1),
        "vote": dict(votes=VoteResult(base.votes.origins, base.votes.voted, True)),
    }


@pytest.mark.parametrize("cut", ["none", "strings", "input", "locations", "functions", "refs", "vote"])
def test_property_every_findings_row_and_export_count_carries_its_bound(cut):
    import dataclasses
    base, overrides = _cuts()
    analysis = dataclasses.replace(base, **overrides[cut])
    bounds = lower_bounds(analysis)
    counts = finding_counts(analysis)
    keys = [c.key for c in counts]
    assert len(keys) == len(set(keys))
    by_key = {c.key: c for c in counts}
    # the counts made among the kept slices follow the strings bound, the location counts the locations bound
    for key in ("strings", "shared", "overlapping", "rejected_pair_overlap", "alternate_pairs", "writable_strings"):
        assert by_key[key].at_least == bounds.strings, key
    for key in ("panic_locations", "ambiguous", "writable_panic_locations"):
        assert by_key[key].at_least == bounds.locations, key
    for key in ("voted", "too_many_callers", "files_capped", "writable_functions"):
        assert by_key[key].at_least == bounds.functions, key
    assert by_key["writable_crates"].at_least == bounds.crates
    assert by_key["refs_capped"].at_least == (bounds.locations or analysis.functions_partial)
    # the Markdown Findings table holds exactly these rows plus the origin rows: no hand-written count row
    rows = _findings_rows(markdown(analysis))
    expected = {f"| {c.label} | {c.text()} |" for c in counts}
    origin_rows = {f"| Functions: {kind} | {text} |" for kind, text in origin_count_texts(analysis).items()}
    assert set(rows) == expected | origin_rows and len(rows) == len(expected) + len(origin_rows)
    # the export carries every count and its flag beside it
    data = to_json(analysis)
    for count in counts:
        target = data
        for part in count.path:
            target = target[part]
        assert target == count.value, count.key
        flag = data
        for part in count.flag:
            flag = flag[part]
        assert flag is count.at_least, count.key
        assert data["counts"][count.key] == {"count": count.value, "at_least": count.at_least}


def test_no_count_row_of_the_findings_table_is_written_by_hand():
    """Static check: the Findings rows of ``markdown`` come only from finding_counts and origin_count_texts."""
    import inspect
    source = inspect.getsource(report_module.markdown)
    findings = source.split('"## Findings"', 1)[1].split('"## Crates"', 1)[0]
    rows = re.findall(r'f"\| [^"]*"', findings)
    assert rows and all("{_md(count.label)} | {count.text()}" in row or "Functions: {kind} | {text}" in row
                        for row in rows), rows
    assert "strings.shared" not in findings and "refs_capped" not in findings and "too_many_callers" not in findings


# 2b. split_crate_dir is linear


def _reference_split(name):
    """The old (quadratic) definition, for equivalence on ordinary names."""
    for index, ch in enumerate(name):
        if ch != "-" or index == 0 or index + 1 >= len(name) or not name[index + 1].isdigit():
            continue
        crate, version = name[:index], name[index + 1:]
        if paths_module._CRATE_NAME_RE.match(crate) and paths_module.SEMVER_RE.match(version):
            return crate, version
    return None


@pytest.mark.parametrize("seed", range(300))
def test_property_split_crate_dir_matches_the_reference_on_ordinary_names(seed):
    rng = random.Random(seed)
    alphabet = "ab_-0123456789.+xZ"
    name = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
    if rng.random() < 0.5:
        name = rng.choice(("serde", "tokio-util", "a-2", "x_1")) + "-" + rng.choice(
            ("1.0.188", "0.1.0-alpha.1", "2.0.0+build.5", "1.2", "01.2.3", "1.2.3-")) + name[:3]
    expected = _reference_split(name)
    got = paths_module.split_crate_dir(name)
    # equal unless the reference needed more than MAX_SEMVER_TRIES full matches (never on these names)
    assert got == expected, name


class _CountingRe:
    def __init__(self, pattern):
        self.pattern = pattern
        self.calls = 0

    def match(self, *args, **kwargs):
        self.calls += 1
        return self.pattern.match(*args, **kwargs)


@pytest.mark.parametrize("name", [
    "a" + "-1" * 2000,
    "a" + "-1.1.1" * 600 + "!",
    "a" + "-1.1.1-" * 500 + "?",
    "a-" + "1.2.3-x." * 400 + "%",
])
def test_the_finding_split_crate_dir_does_bounded_regex_work(monkeypatch, name):
    """probe5/p6: crafted names with thousands of -<digit> positions run at most MAX_SEMVER_TRIES full semver
    matches and no crate-name match per prefix (functional bound, no clock)."""
    semver = _CountingRe(paths_module.SEMVER_RE)
    crate = _CountingRe(paths_module._CRATE_NAME_RE)
    monkeypatch.setattr(paths_module, "SEMVER_RE", semver)
    monkeypatch.setattr(paths_module, "_CRATE_NAME_RE", crate)
    paths_module.split_crate_dir(name)
    assert semver.calls <= paths_module.MAX_SEMVER_TRIES
    assert crate.calls == 0


def test_a_crafted_registry_path_classifies_with_bounded_work(monkeypatch):
    semver = _CountingRe(paths_module.SEMVER_RE)
    monkeypatch.setattr(paths_module, "SEMVER_RE", semver)
    path = "registry/src/i/a" + "-1.1.1" * 600 + "x/x.rs"
    paths_module.classify(path)
    # every split_crate_dir call of one classify is bounded; classify calls it a fixed number of times
    assert semver.calls <= 4 * paths_module.MAX_SEMVER_TRIES


# 1d. the record of another version is kept


@pytest.mark.parametrize("stored", [
    {"format": "rust-recover-state", "version": 2, "data_vars": [[0x20000, "struct RustStr"]]},
    {"format": "other", "version": 1},
    {"format": "rust-recover-state", "version": 1, "data_vars": "x"},
])
def test_the_finding_a_record_of_another_version_is_kept_not_overwritten(stored):
    _, info = sample(bn)
    view = info["view"]
    text = json.dumps(stored)
    view.store_metadata(adapter.METADATA_KEY, text)
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()))
    assert view.query_metadata(adapter.METADATA_KEY) == text
    summary = adapter.remove_annotations(view)
    assert summary.errors >= 1 and view.query_metadata(adapter.METADATA_KEY) == text


# 1e. a removal keeps no stale record entry


def test_the_finding_a_failed_comment_removal_does_not_keep_removed_variables_recorded(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True)))
    removed = [entry for entry in adapter.load_state(view)["data_vars"]]
    assert removed
    address = removed[0][0]
    same_type = view.get_data_var_at(address).type
    real = adapter._clean_comment
    calls = []

    def flaky(target, address, summary):
        calls.append(address)
        if len(calls) == 1:
            raise RuntimeError("one comment refuses")
        return real(target, address, summary)
    monkeypatch.setattr(adapter, "_clean_comment", flaky)
    summary = adapter.remove_annotations(view)
    assert summary.errors == 1 and summary.data_vars > 0
    # every variable was removed, so no entry of them is kept: the user may define one there later
    assert adapter.load_state(view)["data_vars"] == []
    # the user defines a variable of the very same type there later: a stale record entry would undefine it
    view.define_user_data_var(address, same_type)
    monkeypatch.setattr(adapter, "_clean_comment", real)
    adapter.remove_annotations(view)
    assert address in view.data_vars


def test_an_unreadable_record_is_still_kept_after_a_removal_with_errors():
    _, info = sample(bn)
    view = info["view"]
    view.store_metadata(adapter.METADATA_KEY, "not json")
    summary = adapter.remove_annotations(view)
    assert summary.errors >= 1 and view.query_metadata(adapter.METADATA_KEY) == "not json"
