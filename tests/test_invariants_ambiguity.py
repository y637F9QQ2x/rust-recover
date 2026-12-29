"""Invariants of the ambiguity fixes, each asserted for the whole defect class rather than one call site.

1. Fact provenance: a function origin picked among labels of the same layer with exactly as much evidence is
   never rendered as a fact.  The tag, the reports and the export carry an ``(ambiguous: ...)`` note that names
   the competing labels (:func:`.provenance.qualify`), and a caller vote over such a function inherits it.
2. Fact provenance: a crate's registry is exported as one value only when every path of the crate names it;
   paths that disagree are all listed and the field is marked ambiguous (never the first path's by address).
3. Fact provenance: a view without a file behind it is said so in the warnings (not a cut, pinned here), a Raw
   view is its own file, and a file that reads as empty is a cut like a failed read.
4. Cancellable: every pass of the first-party report over the findings polls cancellation.
"""

from __future__ import annotations

import ast
import inspect
import random

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core import origin as origin_module
from rust_recover.core import report as report_module
from rust_recover.core.errors import Cancelled
from rust_recover.core.location import LocationResult, PanicLocation
from rust_recover.core.origin import (MAX_AMBIGUOUS_NAMES, MAX_VOTE_AMBIGUOUS, SOURCE_VOTE, FunctionOrigin, assign,
                                      display, evidence_from_paths, rank, vote, winner)
from rust_recover.core.plan import PlanOptions, build_plan
from rust_recover.core.provenance import AMBIGUOUS_PREFIX, UNCERTAIN_NOTE
from rust_recover.core.report import (Analysis, crate_inventory, finding_counts, first_party_markdown, markdown,
                                      to_json)
from rust_recover.core.strslice import ScanResult
from rustimage import VERSION_TEXT, sample

SEM, FLAGS = bn.SectionSemantics, bn.SegmentFlag
RO = FLAGS.SegmentReadable
AAA = "/h/.cargo/registry/src/index.crates.io-1234/aaa-1.0.0/src/lib.rs"
ZZZ = "/h/.cargo/registry/src/index.crates.io-1234/zzz-2.0.0/src/lib.rs"


def _reg(crate: str, version: str, index: str = "index.crates.io-1234", name: str = "lib") -> str:
    return f"/h/.cargo/registry/src/{index}/{crate}-{version}/src/{name}.rs"


# 1. tied origin labels


def test_the_finding_a_tie_between_two_crates_is_marked_ambiguous_in_the_tag_and_the_plan():
    origins = assign(evidence_from_paths({0x1000: [AAA, ZZZ]}))
    origin = origins[0x1000]
    assert origin.label == "registry:aaa@1.0.0"  # deterministic pick, but not a fact
    assert origin.ambiguous and origin.ambiguous_with == ("registry:zzz@2.0.0",)
    assert AMBIGUOUS_PREFIX in origin.tag_text and "zzz@2.0.0" in origin.tag_text
    assert not origin.uncertain  # all evidence is static: ambiguous, not writable
    plan = build_plan(ScanResult(), LocationResult(), origins, {}, PlanOptions())
    assert [tag.text for tag in plan.tags] == [origin.tag_text]


def test_the_finding_two_versions_of_one_crate_tie_the_same_way():
    origin = assign(evidence_from_paths({1: [_reg("serde", "1.0.0"), _reg("serde", "1.0.1")]}))[1]
    assert origin.label == "registry:serde@1.0.0" and origin.ambiguous_with == ("registry:serde@1.0.1",)
    assert origin.tag_text == f"serde@1.0.0 {AMBIGUOUS_PREFIX}as much evidence for serde@1.0.1)"


def test_a_clear_winner_or_a_higher_layer_is_not_ambiguous():
    origin = assign(evidence_from_paths({1: [AAA, AAA.replace("lib.rs", "x.rs"), ZZZ]}))[1]
    assert origin.label == "registry:aaa@1.0.0" and not origin.ambiguous and origin.tag_text == "aaa@1.0.0"
    # first-party outranks the tied crates: the crates do not compete with it
    origin = assign({1: [("first-party", "src/main.rs"), ("registry:a@1", "a.rs"), ("registry:b@1", "b.rs")]})[1]
    assert origin.label == "first-party" and not origin.ambiguous


def test_many_tied_labels_name_a_few_and_count_the_rest():
    labels = [f"registry:c{i:03}@1.0.0" for i in range(MAX_AMBIGUOUS_NAMES + 7)]
    origin = assign({1: [(label, f"/{label}.rs") for label in labels]})[1]
    assert origin.label == labels[0] and origin.ambiguous_with == tuple(labels[1:])
    assert f"{len(labels) - 1 - MAX_AMBIGUOUS_NAMES} more)" in origin.tag_text
    assert display(labels[-1]) not in origin.tag_text


def test_an_uncertain_and_ambiguous_label_carries_both_notes():
    origin = assign({1: [("registry:a@1", "a.rs", False), ("registry:b@1", "b.rs", False)]})[1]
    assert origin.uncertain and origin.ambiguous
    assert UNCERTAIN_NOTE in origin.tag_text and AMBIGUOUS_PREFIX in origin.tag_text


LABELS = ("first-party", "std", "registry:aaa@1.0.0", "registry:aaa@2.0.0", "registry:bbb@1.0.0", "git:ccc",
          "unknown-kind")


@pytest.mark.parametrize("seed", range(60))
def test_property_a_tie_of_the_top_two_same_rank_labels_is_always_marked(seed):
    rng = random.Random(seed)
    evidence = {}
    for function in range(25):
        evidence[function] = tuple((rng.choice(LABELS), f"/x/{rng.randint(0, 5)}.rs", rng.random() < 0.7)
                                   for _ in range(rng.randint(1, 6)))
    for function, origin in assign(evidence).items():
        counts = {}
        for label, _, _ in evidence[function]:
            if rank(label) > 0:
                counts[label] = counts.get(label, 0) + 1
        best = winner(label for label, _, _ in evidence[function] if rank(label) > 0)
        assert origin.label == best
        tied = sorted(label for label, count in counts.items()
                      if label != best and rank(label) == rank(best) and count == counts[best])
        assert list(origin.ambiguous_with) == tied
        assert (AMBIGUOUS_PREFIX in origin.tag_text) == bool(tied)


def test_a_vote_over_an_ambiguous_caller_inherits_the_note():
    origins = assign(evidence_from_paths({1: [AAA, ZZZ], 2: [AAA]}))
    result = vote(origins, {10: [1], 11: [2], 12: [1, 2]})
    assert result.origins[10].source == SOURCE_VOTE and result.origins[10].ambiguous_with == ("registry:zzz@2.0.0",)
    assert AMBIGUOUS_PREFIX in result.origins[10].tag_text
    assert not result.origins[11].ambiguous  # its only caller is a clear winner
    assert result.origins[12].ambiguous  # any ambiguous caller is enough


def test_the_inherited_ambiguity_is_bounded_and_says_at_least():
    callers = {}
    origins = {}
    for i in range(3):
        others = tuple(f"registry:x{i}_{j:03}@1" for j in range(MAX_VOTE_AMBIGUOUS))
        origins[i] = FunctionOrigin(i, "registry:a@1", ambiguous_with=others)
    callers[100] = [0, 1, 2]
    voted = vote(origins, callers).origins[100]
    assert len(voted.ambiguous_with) == MAX_VOTE_AMBIGUOUS
    assert "at least " in voted.tag_text and AMBIGUOUS_PREFIX in voted.tag_text


def _analysis(origins, crates=()):
    builder, _ = sample()
    from rust_recover.core.detect import detect
    img = builder.image()
    return Analysis(detect(img), ScanResult(), LocationResult(), vote(origins, {}), tuple(crates), functions_total=10)


def test_the_export_and_the_counts_carry_the_ambiguity():
    origins = assign(evidence_from_paths({0x1000: [AAA, ZZZ], 0x2000: [AAA]}))
    analysis = _analysis(origins)
    data = to_json(analysis)
    items = {item["address"]: item for item in data["functions"]["items"]}
    assert items[0x1000]["ambiguous"] and items[0x1000]["ambiguous_with"] == ["registry:zzz@2.0.0"]
    assert AMBIGUOUS_PREFIX in items[0x1000]["origin_rendered"]
    assert not items[0x2000]["ambiguous"] and items[0x2000]["origin_rendered"] == "aaa@1.0.0"
    assert data["ambiguous"]["functions"] == 1 and data["counts"]["ambiguous_functions"]["count"] == 1
    counts = {count.key: count.value for count in finding_counts(analysis)}
    assert counts["ambiguous_functions"] == 1
    assert "| Functions whose origin ties with another label (marked ambiguous) | 1 |" in markdown(analysis)


# 2. registries of a crate


def _locations(paths):
    return LocationResult(tuple(PanicLocation(0x100 + 0x20 * i, path, 1, 1, 0x1000 + i)
                                for i, path in enumerate(paths)))


def test_the_finding_a_crate_under_two_registries_lists_both():
    paths = [_reg("serde", "1.0.0", "index.crates.io-aaaa"), _reg("serde", "1.0.0", "my-private-reg-bbbb", "de")]
    crates = crate_inventory(ScanResult(), _locations(paths))
    assert len(crates) == 1
    serde = crates[0]
    assert serde.registry is None and serde.registry_ambiguous and serde.files == 2
    assert serde.registries == ("index.crates.io-aaaa", "my-private-reg-bbbb")
    # the same result whatever the address order of the paths
    assert crate_inventory(ScanResult(), _locations(paths[::-1])) == crates
    data = to_json(_analysis({}, crates))
    assert data["crates"][0]["registry"] is None and data["crates"][0]["registry_ambiguous"]
    assert data["crates"][0]["registries"] == ["index.crates.io-aaaa", "my-private-reg-bbbb"]
    assert data["ambiguous"]["crate_registries"] == 1


def test_a_crate_whose_paths_agree_keeps_its_one_registry():
    crates = crate_inventory(ScanResult(), _locations([_reg("serde", "1.0.0"), _reg("serde", "1.0.0", name="de")]))
    assert crates[0].registry == "index.crates.io-1234" and not crates[0].registry_ambiguous
    assert crates[0].registries == ("index.crates.io-1234",)


@pytest.mark.parametrize("seed", range(30))
def test_property_a_registry_is_one_value_only_when_every_path_agrees(seed):
    rng = random.Random(seed)
    layouts = [lambda c, v, n: _reg(c, v, "idx-a", n), lambda c, v, n: _reg(c, v, "idx-b", n),
               lambda c, v, n: f"/usr/share/cargo/registry/{c}-{v}/src/{n}.rs",
               lambda c, v, n: f"vendor/{c}-{v}/src/{n}.rs"]
    paths = [rng.choice(layouts)(rng.choice(["serde", "rand"]), "1.0.0", f"f{rng.randint(0, 9)}")
             for _ in range(rng.randint(1, 8))]
    from rust_recover.core.paths import classify
    for crate in crate_inventory(ScanResult(), _locations(paths)):
        named = {classify(p).registry for p in paths if classify(p).crate == crate.name}
        if len(named) == 1:
            assert crate.registry == next(iter(named)) and not crate.registry_ambiguous
        else:
            assert crate.registry is None and crate.registry_ambiguous
            assert crate.registries == tuple(sorted(r for r in named if r is not None))


# 3. the file behind the view


V175 = VERSION_TEXT.encode("ascii")


def _version_view(view_type="ELF", parent=None):
    blob = bytearray(0x400)
    blob[0x10:0x10 + len(V175)] = V175
    return bn.BinaryView(bytes(blob), start=0x1000, view_type=view_type, parent_view=parent,
                         segments=[bn.Segment(0x1000, 0x400, RO)],
                         sections=[bn.Section(".rodata", 0x1000, 0x400, SEM.ReadOnlyDataSectionSemantics)])


def test_a_view_without_a_file_says_so_and_is_not_a_cut():
    """Pinned: no file behind a (non-Raw) view is not a cut (the image was searched whole), but it is named."""
    notes, warns = [], []
    assert adapter.raw_file_bytes(_version_view(), warn=warns.append, note=notes.append) is None
    assert notes == [adapter.NO_FILE_NOTE] and warns == []
    analysis = adapter.analyze(_version_view())
    assert adapter.NO_FILE_NOTE in analysis.warnings and not analysis.input_partial
    assert analysis.detection.rustc_version == "1.75.0"


def test_a_raw_view_without_a_parent_is_its_own_file():
    notes, warns = [], []
    data = adapter.raw_file_bytes(_version_view("Raw"), warn=warns.append, note=notes.append)
    assert data is not None and V175 in data and notes == [] and warns == []


def test_a_file_that_reads_as_empty_is_a_cut():
    warns = []
    view = _version_view(parent=bn.BinaryView(b"", view_type="Raw"))
    assert adapter.raw_file_bytes(view, warn=warns.append) is None
    assert warns and "reads as empty" in warns[0] and "no single rustc version" in warns[0]
    detection = adapter.analyze(_version_view(parent=bn.BinaryView(b"", view_type="Raw"))).detection
    assert detection.rustc_version is None and "not determined" in detection.version_text()


# 4. cancellation of the report


def test_every_pass_of_the_first_party_report_polls():
    """Static check: each comprehension of ``first_party_markdown`` iterates over ``poll.each(...)``."""
    tree = ast.parse(inspect.getsource(report_module.first_party_markdown).lstrip())
    generators = [gen for node in ast.walk(tree)
                  if isinstance(node, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp))
                  for gen in node.generators]
    assert generators
    for gen in generators:
        call = gen.iter
        assert isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "each", \
            ast.dump(gen.iter)


def test_the_first_party_report_honours_a_cancel_after_the_grouping():
    origins = {i: FunctionOrigin(i, "first-party", files=("src/main.rs",)) for i in range(5000)}
    analysis = _analysis(origins)
    calls = []

    def cancelled():
        calls.append(1)
        return False
    first_party_markdown(analysis, cancelled=cancelled)
    baseline = len(calls)
    assert baseline > 2  # the grouping and the passes after it all poll
    for fire in range(1, baseline + 1):
        seen = []
        with pytest.raises(Cancelled):
            first_party_markdown(analysis, cancelled=lambda s=seen, f=fire: (s.append(1), len(s) >= f)[1])


def test_origin_module_documents_the_tie_rule():
    assert "exact tie" in origin_module.__doc__ and "ambiguous" in origin_module.__doc__
