from __future__ import annotations

import json

import pytest

from rust_recover.core import report as report_module
from rust_recover.core.detect import detect
from rust_recover.core.errors import ParseError
from rust_recover.core.image import Image, Region
from rust_recover.core.location import LocationResult, match_locations
from rust_recover.core.origin import FunctionOrigin, VoteResult, vote
from rust_recover.core.report import (Analysis, crate_inventory, encode, first_party_by_file, first_party_markdown,
                                      markdown, origin_counts, plain_text, summary_line, to_json)
from rust_recover.core.strslice import ScanResult, scan
from rustimage import MAIN, SERDE, sample


def _analysis(**overrides):
    builder, info = sample()
    img = builder.image()
    strings = scan(img)
    locations = match_locations(img, strings)
    origins = {0x30000: FunctionOrigin(0x30000, "first-party", files=(MAIN,), evidence=2),
               0x30100: FunctionOrigin(0x30100, "registry:serde@1.0.188", files=(SERDE,), evidence=1),
               0x30200: FunctionOrigin(0x30200, "std", evidence=1),
               0x30800: FunctionOrigin(0x30800, "first-party")}
    votes = vote(origins, {0x30300: [0x30000]})
    values = dict(detection=detect(img), strings=strings, locations=locations, votes=votes,
                  crates=crate_inventory(strings, locations),
                  location_refs={info["loc_main"]: ((0x30000, 0x30010),)}, function_names={0x30000: "main"},
                  functions_total=10, warnings=("a warning",))
    values.update(overrides)
    return info, Analysis(**values)


def test_crate_inventory():
    _, analysis = _analysis()
    crates = {(c.kind, c.name, c.version): c for c in analysis.crates}
    assert [c.kind for c in analysis.crates] == ["first-party", "registry", "registry", "git", "std", "std"]
    workspace = crates[("first-party", "(workspace)", None)]
    assert workspace.files == 2 and workspace.locations == 2 and workspace.label == "(workspace)"
    serde = crates[("registry", "serde", "1.0.188")]
    assert serde.label == "serde@1.0.188" and serde.registry.startswith("index.crates.io")
    assert not serde.toolchain_build and crates[("registry", "hashbrown", "0.14.0")].toolchain_build
    assert crates[("std", "core", None)].locations == 1
    assert crate_inventory(ScanResult(), LocationResult()) == ()


def test_counts_and_first_party_groups():
    _, analysis = _analysis()
    assert origin_counts(analysis) == {"first-party": 3, "registry": 1, "git": 0, "std": 1, "unknown": 5}
    groups = first_party_by_file(analysis)
    assert groups == {"(caller vote)": [0x30300], "(no file)": [0x30800], MAIN: [0x30000]}


def test_markdown_reports():
    _, analysis = _analysis()
    text = markdown(analysis, [("Comments written", "3")])
    assert "| rustc version | 1.75.0 |" in text and "| Comments written | 3 |" in text
    assert "| registry | serde | 1.0.188 | 1 | 1 |" in text
    assert "may be a standard library dependency" in text
    assert "- a warning" in text and "not detected as Rust" not in text
    assert "| --- |" not in plain_text(text) and "| rustc version |" in plain_text(text)
    fp = first_party_markdown(analysis)
    assert "## src/main.rs" in fp and "`0x30000` main" in fp and "sub_30800" in fp
    assert "3 functions are labelled first-party" in fp
    line = summary_line(analysis)
    assert line.startswith("Rust detection high (1.75.0)") and "7 panic locations" in line


def test_reports_mark_caps_and_non_rust(monkeypatch):
    det = detect(Image([Region(0, b"plain")]))
    _, analysis = _analysis(detection=det, strings=ScanResult(capped=True), crates=(),
                            votes=VoteResult({}, 0, True), locations=LocationResult((), True))
    text = markdown(analysis)
    assert "**This binary was not detected as Rust**" in text and "No crate paths were found." in text
    assert "| String slices (&str) | at least 0 |" in text and "| Panic locations | at least 0 |" in text
    assert "labelled by caller vote | at least 0 |" in text
    assert summary_line(analysis).startswith("Rust detection none (unknown rustc)")
    capped_det = detect(Image([Region(0, b" ".join(f"/rustc/{i:040x}/".encode() for i in range(3)))]),
                        max_evidence=1)
    _, analysis = _analysis(detection=capped_det)
    assert "cut at its cap" in markdown(analysis)
    # a commit list cut at its cap never yields "the one commit" (another may lie past the cap)
    assert summary_line(analysis).startswith("Rust detection high (ambiguous rustc commit)")
    assert "at least 1 /rustc/ commits (the list was cut at its cap)" in markdown(analysis)


def test_row_caps(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_ROWS", 1)
    _, analysis = _analysis()
    assert "Showing 1 of 6 crates" in markdown(analysis)
    assert "Showing 1 rows" in first_party_markdown(analysis)


def test_json_export():
    info, analysis = _analysis()
    data = json.loads(encode(to_json(analysis, [("Tags", "2")])))
    assert data["format"] == "rust-recover" and data["version"] == 1
    assert data["rustc"]["version"] == "1.75.0" and data["detection"]["is_rust"]
    assert data["strings"]["count"] == 10 and data["strings"]["items"][0]["text"]
    locs = {item["address"]: item for item in data["panic_locations"]["items"]}
    assert locs[info["loc_main"]]["references"] == [{"function": 0x30000, "address": 0x30010}]
    funcs = {item["address"]: item for item in data["functions"]["items"]}
    assert funcs[0x30100]["origin"] == "serde@1.0.188" and funcs[0x30000]["name"] == "main"
    assert funcs[0x30300]["source"] == "vote"
    assert data["first_party_by_file"][MAIN] == [0x30000]
    assert data["changes"] == [{"change": "Tags", "count": "2"}]
    assert data["warnings"] == ["a warning"]
    assert {c["name"] for c in data["crates"]} >= {"serde", "hashbrown", "tokio", "core", "alloc"}


def test_json_export_caps(monkeypatch):
    monkeypatch.setattr(report_module, "MAX_EXPORT_TEXT", 20)
    _, analysis = _analysis()
    data = to_json(analysis)
    assert data["strings"]["omitted_from_export"] > 0
    assert len(data["strings"]["items"]) + data["strings"]["omitted_from_export"] == 10
    assert "left out of the export" in data["warnings"][-1]
    monkeypatch.setattr(report_module, "MAX_OUTPUT", 10)
    with pytest.raises(ParseError):
        encode({"big": "x" * 100})


def test_markdown_escapes_cells():
    _, analysis = _analysis(function_names={0x30000: "a|b`c"})
    assert "a\\|b'c" in first_party_markdown(analysis)


def test_caps_are_named_in_the_reports():
    capped = FunctionOrigin(0x30000, "first-party", files=(MAIN,), evidence=2, files_capped=True)
    votes = VoteResult({0x30000: capped}, too_many_callers=3)
    _, analysis = _analysis(votes=votes)
    text = markdown(analysis)
    assert "| Functions not voted (more callers than the cap) | 3 |" in text
    assert f"| Functions whose source file list was capped at {report_module.MAX_FILES} | 1 |" in text
    first = first_party_markdown(analysis)
    assert "**Note:** 1 functions refer to more than" in first and "at least" in first
    data = to_json(analysis)
    assert data["functions"]["files_capped"] == 1 and data["functions"]["too_many_callers"] == 3
    assert data["functions"]["items"][0]["toolchain_build"] is False
    assert "**Note:**" not in first_party_markdown(_analysis()[1])


def test_toolchain_dependency_paths_are_not_workspace_crates():
    from rust_recover.core.location import PanicLocation
    paths = ["/cargo/registry/25cdd57fae9f0462\\hashbrown-0.17.1\\src\\raw.rs",
             "/cargo/registry/25cdd57fae9f0462\\rustc-demangle-0.1.28\\src\\v0.rs"]
    locations = LocationResult(tuple(PanicLocation(0x1000 + 0x20 * i, p, 1, 1, 0x100) for i, p in enumerate(paths)))
    crates = crate_inventory(ScanResult(), locations)
    assert [(c.kind, c.name, c.version, c.toolchain_build) for c in crates] == [
        ("registry", "hashbrown", "0.17.1", True), ("registry", "rustc-demangle", "0.1.28", True)]


def test_rejected_candidates_are_in_the_report_and_export():
    from rust_recover.core.strslice import RustStr
    rejected = (RustStr(0x2000, 0x1008, 12, "zzzzzzzzAAAA"),)
    strings = ScanResult(rejected_pair_overlap=1, rejected=rejected, alternate_pairs=2, text_capped=True,
                         capped=True)
    _, analysis = _analysis(strings=strings)
    text = markdown(analysis)
    # the scan was capped, so the counts made among the kept slices are lower bounds (finding_counts)
    assert "| Candidates rejected (their bytes overlap a pair; listed in the export) | at least 1 |" in text
    assert "| Candidates overlapping an accepted pair (not typed) | at least 2 |" in text
    _, uncut = _analysis(strings=ScanResult(rejected_pair_overlap=1, rejected=rejected, alternate_pairs=2))
    uncut_text = markdown(uncut)
    assert "| Candidates rejected (their bytes overlap a pair; listed in the export) | 1 |" in uncut_text
    assert "| Candidates overlapping an accepted pair (not typed) | 2 |" in uncut_text
    data = json.loads(encode(to_json(analysis)))
    assert data["strings"]["rejected_pair_overlap"] == {
        "count": 1, "items": [{"address": 0x2000, "target": 0x1008, "length": 12}]}
    assert data["strings"]["alternate_pairs"] == 2 and data["strings"]["text_capped"] is True


# lower bounds follow every cut


@pytest.mark.parametrize("cut", ["strings", "text", "input", "locations", "functions", "refs", "vote"])
def test_every_cut_marks_the_counts_that_depend_on_it(cut):
    _, base = _analysis()
    strings = base.strings
    overrides = {
        "strings": dict(strings=ScanResult(strings.strings, capped=True, by_address=strings.by_address)),
        "text": dict(strings=ScanResult(strings.strings, capped=True, by_address=strings.by_address,
                                        text_capped=True)),
        "input": dict(input_partial=True),
        "locations": dict(locations=LocationResult(base.locations.locations, True, base.locations.by_address)),
        "functions": dict(functions_partial=True),
        "refs": dict(refs_capped=1),
        "vote": dict(votes=VoteResult(base.votes.origins, base.votes.voted, True)),
    }[cut]
    _, analysis = _analysis(**overrides)
    bounds = report_module.lower_bounds(analysis)
    data_cut = cut in ("strings", "text", "input")
    assert bounds.strings == data_cut
    assert bounds.locations == bounds.crates == (data_cut or cut == "locations")
    assert bounds.functions  # every cut above leaves function labels a lower bound
    text, line, data = markdown(analysis), summary_line(analysis), to_json(analysis)
    n_strings, n_locs = len(analysis.strings.strings), len(analysis.locations.locations)
    assert (f"| String slices (&str) | at least {n_strings} |" in text) == bounds.strings
    assert (f"| Panic locations | at least {n_locs} |" in text) == bounds.locations
    assert (f"at least {n_locs} panic locations" in line) == bounds.locations
    assert (f"at least {len(analysis.crates)} crates" in line) == bounds.crates
    assert f"at least {len(analysis.origins)} functions labelled" in line
    assert "| Functions: first-party | at least 3 |" in text and "| Functions: unknown | at most 5 |" in text
    assert ("their file and panic location counts are lower bounds" in text) == bounds.crates
    assert "at least 3 functions are labelled first-party" in first_party_markdown(analysis)
    assert data["lower_bounds"] == {"strings": bounds.strings, "panic_locations": bounds.locations,
                                    "crates": bounds.crates, "functions": True}
    assert data["strings"]["at_least"] == bounds.strings
    assert data["panic_locations"]["at_least"] == bounds.locations and data["functions"]["at_least"]


def test_no_cut_prints_exact_counts():
    _, analysis = _analysis()
    assert report_module.lower_bounds(analysis) == report_module.LowerBounds()
    text, line, data = markdown(analysis), summary_line(analysis), to_json(analysis)
    assert "at least" not in text and "at most" not in text and "at least" not in line
    assert "| Functions: unknown | 5 |" in text
    assert not any(data["lower_bounds"].values())


def test_ambiguous_records_and_decode_cap_are_reported():
    _, base = _analysis()
    strings = base.strings
    _, analysis = _analysis(
        strings=ScanResult(strings.strings, capped=True, by_address=strings.by_address, decode_capped=True),
        locations=LocationResult(base.locations.locations, False, base.locations.by_address, ambiguous=3))
    text, data = markdown(analysis), to_json(analysis)
    # the string slice scan was cut, so the ambiguous records (found only among the kept slices) are a lower bound
    assert "| Path slices followed by a pointer (not taken as panic locations) | at least 3 |" in text
    assert data["panic_locations"]["ambiguous"] == 3 and data["panic_locations"]["ambiguous_at_least"] is True
    _, exact = _analysis(locations=LocationResult(base.locations.locations, False, base.locations.by_address,
                                                  ambiguous=3))
    assert "| Path slices followed by a pointer (not taken as panic locations) | 3 |" in markdown(exact)
    assert to_json(exact)["panic_locations"]["ambiguous_at_least"] is False
    assert data["strings"]["decode_capped"] is True and data["strings"]["at_least"] is True
    assert f"| String slices (&str) | at least {len(strings.strings)} |" in text
    _, plain = _analysis()
    assert to_json(plain)["panic_locations"]["ambiguous"] == 0 and not to_json(plain)["strings"]["decode_capped"]


def test_distribution_std_and_vendored_paths_are_not_workspace_crates():
    from rust_recover.core.location import PanicLocation
    paths = ["/usr/src/rustc-1.75.0/library/core/src/option.rs",
             "/builddir/build/BUILD/rustc-1.75.0-src/library/std/src/io/mod.rs",
             "/build/proj/vendor/serde/src/de.rs", "/usr/share/cargo/registry/serde-1.0.188/src/de.rs"]
    locations = LocationResult(tuple(PanicLocation(0x1000 + 0x20 * i, p, 1, 1, 0x100) for i, p in enumerate(paths)))
    crates = crate_inventory(ScanResult(), locations)
    assert [(c.kind, c.name, c.version, c.registry) for c in crates] == [
        ("registry", "serde", None, "vendor"), ("registry", "serde", "1.0.188", None),
        ("std", "core", None, None), ("std", "std", None, None)]
    assert all(c.kind != "first-party" for c in crates)
