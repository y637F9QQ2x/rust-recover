"""The Binary Ninja glue against the fake API: view to core inputs, applying, removing and the view state."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.errors import Cancelled
from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA
from rust_recover.core.plan import PREFIX, Plan, PlanOptions, TagOp
from rust_recover.core.strslice import ScanOptions
from rustimage import CODE, DATA, MAIN, RODATA, VERSION_TEXT, Builder, elf_headers, macho_parent, sample


def _warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


# view -> core inputs


def test_image_from_view_uses_section_semantics():
    _, info = sample(bn)
    img = adapter.image_from_view(info["view"])
    # .data.rel.ro is writable only for the loader's relocations: relocation read-only (static facts)
    assert [(r.name, r.start, r.kind) for r in img.regions] == [(".rodata", RODATA, KIND_RODATA),
                                                                 (".data.rel.ro", DATA, KIND_RELRO)]
    assert img.pointer_size == 8 and img.little_endian and img.warnings == ()


ELF_RELRO_NAMES = (".data.rel.ro", ".data.rel.ro.local", ".init_array", ".fini_array", ".preinit_array", ".got")


@pytest.mark.parametrize("name, kind", [(".data", KIND_DATA), ("__DATA_CONST.__const", KIND_RELRO),
                                        ("__DATA.__data", KIND_DATA), (".tdata", KIND_DATA),
                                        ("__DATA.__const", KIND_DATA), ("__const", KIND_DATA), ("__got", KIND_DATA),
                                        ("__DATA.__got", KIND_DATA), ("__DATA.__mod_init_func", KIND_DATA),
                                        ("__mod_init_func", KIND_DATA), ("__mod_term_func", KIND_DATA)] +
                         [(name, KIND_DATA) for name in ELF_RELRO_NAMES])
def test_writable_sections_are_data_unless_only_relocated(name, kind):
    """No section name proves anything: without a PT_GNU_RELRO range (``-z norelro``) ELF relocated data
    stays writable, and Mach-O ``__const``/``__got`` in ``__DATA`` are writable; only ``__DATA_CONST`` is not, when
    the file's load commands mark that segment SG_READ_ONLY (a consistent file: each section's segment is the
    segment command holding it)."""
    sem, flags = bn.SectionSemantics, bn.SegmentFlag
    segment = name.partition(".")[0] if name.startswith("__DATA") else "__DATA"
    parent = bn.BinaryView(macho_parent(segment, 0x1000, 0x100, read_only=segment == "__DATA_CONST"),
                           view_type="Raw")
    view = bn.BinaryView(b"x" * 0x100, start=0x1000, parent_view=parent,
                         segments=[bn.Segment(0x1000, 0x100, flags.SegmentReadable | flags.SegmentWritable)],
                         sections=[bn.Section(name, 0x1000, 0x100, sem.ReadWriteDataSectionSemantics)],
                         view_type="Mach-O")
    assert [r.kind for r in adapter.image_from_view(view).regions] == [kind]
    # outside a Mach-O view no section name proves anything (a crafted ELF or PE may use any name)
    for view_type in ("ELF", "PE", "Raw"):
        view = bn.BinaryView(b"x" * 0x100, start=0x1000,
                             segments=[bn.Segment(0x1000, 0x100, flags.SegmentReadable | flags.SegmentWritable)],
                             sections=[bn.Section(name, 0x1000, 0x100, sem.ReadWriteDataSectionSemantics)],
                             view_type=view_type)
        assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_DATA]


def _relro_view(name, relro, loads=((0x1000, 0x2000),), start=0x1000, raw=None):
    sem, flags = bn.SectionSemantics, bn.SegmentFlag
    parent = bn.BinaryView(raw if raw is not None else elf_headers(8, True, loads, relro), view_type="Raw")
    return bn.BinaryView(b"x" * 0x2000, start=start,
                         segments=[bn.Segment(start, 0x2000, flags.SegmentReadable | flags.SegmentWritable)],
                         sections=[bn.Section(name, start, 0x1000, sem.ReadWriteDataSectionSemantics),
                                   bn.Section(".data", start + 0x1000, 0x1000, sem.ReadWriteDataSectionSemantics)],
                         parent_view=parent)


@pytest.mark.parametrize("name", ELF_RELRO_NAMES)
def test_relocated_elf_sections_are_static_only_inside_pt_gnu_relro(name):
    view = _relro_view(name, [(0x1000, 0x1000)])
    assert [(r.name, r.kind) for r in adapter.image_from_view(view).regions] == [(name, KIND_RELRO),
                                                                                (".data", KIND_DATA)]
    # the end of a RELRO range is rounded down to a page: a range that stops inside the section proves nothing
    view = _relro_view(name, [(0x1000, 0xFFF)])
    assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_DATA, KIND_DATA]
    # norelro (no PT_GNU_RELRO entry): writable at run time
    view = _relro_view(name, [])
    assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_DATA, KIND_DATA]


def test_a_relro_range_is_moved_with_the_view_and_kept_only_when_a_segment_matches():
    # the file is linked at 0, the view starts at 0x1000: the range moves by 0x1000
    view = _relro_view(".data.rel.ro", [(0, 0x1000)], loads=[(0, 0x2000)])
    assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_RELRO, KIND_DATA]
    # the PT_LOAD holding the range does not start a segment of the view: nothing is proven, with a warning
    view = _relro_view(".data.rel.ro", [(0x1800, 0x800)], loads=[(0x1000, 0x400), (0x1400, 0x1000)])
    image = adapter.image_from_view(view)
    assert [r.kind for r in image.regions] == [KIND_DATA, KIND_DATA]
    assert any("could not be matched" in w for w in image.warnings)
    # a RELRO range outside every PT_LOAD proves nothing
    view = _relro_view(".data.rel.ro", [(0x8000, 0x1000)])
    assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_DATA, KIND_DATA]


@pytest.mark.parametrize("raw", [b"", b"MZ" + bytes(100), b"\x7fELF", b"\x7fELF\x03\x01" + bytes(58),
                                 b"\x7fELF\x02\x09" + bytes(58), elf_headers(8, True, [(0x1000, 0x2000)],
                                                                             [(0x1000, 0x1000)])[:80],
                                 elf_headers(8, True, [(0x1000, 0x2000)], [(0x1000, 0x1000)], phentsize=8)])
def test_a_missing_or_malformed_elf_header_proves_nothing(raw):
    view = _relro_view(".data.rel.ro", [], raw=raw)
    assert [r.kind for r in adapter.image_from_view(view).regions] == [KIND_DATA, KIND_DATA]


def test_image_from_view_without_sections_and_with_odd_sections():
    sem, flags = bn.SectionSemantics, bn.SegmentFlag
    data = bytes(0x400)
    view = bn.BinaryView(data, start=0x1000, arch=bn.Architecture("x86", 4, bn.Endianness.BigEndian), segments=[
        bn.Segment(0x1000, 0x100, flags.SegmentReadable),
        bn.Segment(0x1100, 0x100, flags.SegmentReadable | flags.SegmentWritable),
        bn.Segment(0x1200, 0x100, flags.SegmentReadable | flags.SegmentExecutable),
        bn.Segment(0x1300, 0x100, 0)])
    img = adapter.image_from_view(view)
    assert [(r.start, r.kind) for r in img.regions] == [(0x1000, KIND_RODATA), (0x1100, KIND_DATA)]
    assert img.pointer_size == 4 and not img.little_endian
    view = bn.BinaryView(data, start=0x1000, segments=[
        bn.Segment(0x1000, 0x200, flags.SegmentReadable, data_length=0x80),
        bn.Segment(0x1200, 0x200, flags.SegmentReadable | flags.SegmentExecutable)], sections=[
        bn.Section(".rdata", 0x1000, 0x100), bn.Section(".overlap", 0x1080, 0x40),
        bn.Section(".bss", 0x1100, 0x10, sem.ReadWriteDataSectionSemantics),
        bn.Section("extern", 0x1110, 0x10, sem.ExternalSectionSemantics),
        bn.Section(".text", 0x1200, 0x10),  # default semantics in an executable segment
        bn.Section(".orphan", 0x1300, 0x10)])  # in no segment, past the file-backed bytes
    img = adapter.image_from_view(view)
    assert [(r.name, r.start, len(r)) for r in img.regions] == [(".rdata", 0x1000, 0x80)]


def test_image_from_view_caps_and_short_reads(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    img = adapter.image_from_view(view, max_bytes=0x100)
    assert len(img.regions) == 1 and img.warnings and "not scanned" in img.warnings[0]
    monkeypatch.setattr(view, "read", lambda addr, length: b"\x00" * (length // 2))
    img = adapter.image_from_view(view)
    # one aggregated warning names both short reads (not one line per piece)
    assert all("could be read" in w for w in img.warnings) and len(img.warnings) == 1
    assert "only part of 2 pieces" in img.warnings[0] and ".rodata" in img.warnings[0] and \
        ".data.rel.ro" in img.warnings[0]
    assert _warnings()
    view2 = bn.BinaryView(b"x" * 16, segments=[])
    view2._segments = []
    monkeypatch.setattr(view2, "read", lambda addr, length: b"")
    assert adapter.image_from_view(view2).regions == ()


def test_view_arch_defaults():
    class Bare:
        address_size = 3
        arch = None
    assert adapter.view_arch(Bare()) == (8, True)


def test_raw_file_bytes():
    builder, info = sample(bn)
    assert adapter.raw_file_bytes(builder.view(bn, relro=False)) is None  # no file behind the view
    view = builder.view(bn, raw=b"0123456789")
    assert adapter.raw_file_bytes(view) == b"0123456789"
    assert adapter.raw_file_bytes(view, max_bytes=4) == b"0123"
    assert any("first 0x4" in w for w in _warnings())
    assert adapter.raw_file_bytes(builder.view(bn, raw=b"")) is None

    class Broken:
        parent_view = object()
    assert adapter.raw_file_bytes(Broken()) is None


def test_code_refs_callers_and_callees():
    _, info = sample(bn)
    view = info["view"]
    view.code_refs.append((0x99999, info["loc_main"]))  # a reference outside every function
    view.code_refs.append(view.code_refs[0])  # a duplicate
    refs, capped = adapter.code_refs(view, info["loc_main"])
    assert refs == ((info["main"], info["main"] + 0x10), (info["lonely"], 0x99999)) and not capped
    refs, capped = adapter.code_refs(view, info["loc_main"], cap=1)
    assert len(refs) == 1 and capped
    assert adapter.callers_of(view, info["shared"], 4) == [info["main"], info["serde_fn"]]
    assert adapter.callers_of(view, info["shared"], 1) is None
    assert adapter.callees_capped(view.get_function_at(info["main"])) == ([info["helper"], info["shared"]], False)
    assert not hasattr(adapter, "callees_of")  # the one callee reader is callees_capped, guarded by _Notes.call

    class Bad:
        @property
        def callees(self):
            raise RuntimeError("no")
    with pytest.raises(RuntimeError):  # never swallowed here: _Notes.call counts, logs and reports it
        adapter.callees_capped(Bad())


# analysis


def test_analyze_sample():
    _, info = sample(bn)
    analysis = adapter.analyze(info["view"])
    assert analysis.detection.rustc_version == "1.75.0"
    origins = analysis.origins
    assert origins[info["main"]].label == "first-party"
    assert origins[info["serde_fn"]].label == "registry:serde@1.0.188"
    assert origins[info["std_fn"]].label == "registry:hashbrown@0.14.0"
    assert origins[info["git_fn"]].label == "git:tokio@a1b2c3d"
    assert origins[info["helper"]].source == "vote" and origins[info["deep"]].depth == 2
    assert info["shared"] not in origins and info["lonely"] not in origins
    assert analysis.location_refs[info["loc_main"]] == ((info["main"], info["main"] + 0x10),)
    assert analysis.functions_total == 8 and analysis.function_names[info["main"]] == f"sub_{info['main']:x}"
    assert analysis.warnings == ()


def test_analyze_reads_the_version_from_the_file_and_reports_caps(monkeypatch):
    builder = Builder()
    builder.location(MAIN, 1, 1)
    for i in range(5):
        builder.str_pair(f"text {i}")
    main = CODE
    view = builder.view(bn, functions=[main, main + 0x100, main + 0x200],
                        code_refs=[(main + 4, DATA), (main + 8, DATA)], raw=b"xx" + VERSION_TEXT.encode(),
                        call_edges=[(main, main + 0x100), (main, main + 0x200)])
    monkeypatch.setattr(adapter, "MAX_REFS_PER_ADDRESS", 1)
    options = adapter.AnalyzeOptions(ScanOptions(max_results=2), max_locations=0, vote_depth=1,
                                      vote_max_functions=1)
    progress = []
    analysis = adapter.analyze(view, options, progress=progress.append)
    assert analysis.detection.rustc_version == "1.75.0"
    assert analysis.strings.capped and analysis.locations.capped
    assert analysis.location_refs == {}  # no location survives the cap of 0 ...
    assert analysis.origins[main].evidence == 1  # ... but the path string still counts as evidence
    assert any("at least 2" in w for w in analysis.warnings)
    assert progress and progress[0] == "reading data sections"
    options = adapter.AnalyzeOptions(max_locations=10, vote_depth=1, vote_max_functions=1)
    analysis = adapter.analyze(view, options)
    assert analysis.refs_capped == 1 and analysis.votes.capped
    assert any("caller vote stopped" in w for w in analysis.warnings)
    assert any("more than 1 code" in w for w in analysis.warnings)


def test_vote_candidate_cap_and_missing_functions():
    _, info = sample(bn)
    view = info["view"]
    view.call_edges.append((info["main"], 0x7777))  # a callee that is no function
    candidates, capped = adapter._vote_candidates(view, {info["main"], 0x5555}, 3, 1, None)
    assert len(candidates) == 1 and capped
    for i in range(8):
        view.add_fake_function(0x31000 + 0x10 * i)
        view.call_edges.append((info["main"], 0x31000 + 0x10 * i))
    analysis = adapter.analyze(view, adapter.AnalyzeOptions(vote_max_functions=1))
    assert any("candidate functions at most" in w for w in analysis.warnings)


def test_analyze_cancel():
    _, info = sample(bn)
    with pytest.raises(Cancelled):
        adapter.analyze(info["view"], cancelled=lambda: True)


# applying


def _apply(view, options=PlanOptions(), **kwargs):
    analysis = adapter.analyze(view)
    return analysis, adapter.apply_plan(view, adapter.plan_for(analysis, options), **kwargs)


def test_apply_writes_types_vars_comments_and_tags():
    _, info = sample(bn)
    view = info["view"]
    analysis, summary = _apply(view)
    assert view.undo_groups == 1
    assert summary.types_defined == 2 and summary.string_bytes == 9 and summary.string_slices == 3
    assert summary.panic_locations == 7 and summary.comments == 8 and summary.tags == 6 and summary.errors == 0
    assert str(view.data_vars[info["loc_main"]].type) == "struct RustLocation"
    assert str(view.data_vars[info["hello"][0]].type) == "struct RustStr"
    assert str(view.data_vars[info["hello"][1]].type) == "char[0xe]"
    assert view.user_types["RustStr"].members == [(0, "ptr", "char*"), (8, "len", "uint64_t")]
    main = view.get_function_at(info["main"])
    assert main.comments[info["main"] + 0x10] == PREFIX + "panic at src/main.rs:10:5"
    assert [t.data for t in main.user_tags] == ["first-party"]
    assert [t.data for t in view.get_function_at(info["helper"]).user_tags] == ["first-party (caller vote)"]
    assert view.get_tag_type(adapter.TAG_TYPE).icon == "Rs"
    state = adapter.load_state(view)
    assert len(state["data_vars"]) == 19 and len(state["function_comments"]) == 8 and len(state["tagged"]) == 6
    rows = dict(summary.rows())
    assert rows["Comments written"] == "8"


def test_apply_again_changes_nothing():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    view.mutations.clear()
    _, summary = _apply(view)
    assert summary.unchanged == 33 and summary.tags == 0 and summary.comments == 0
    assert view.mutations == []
    assert len(adapter.load_state(view)["data_vars"]) == 19  # merged, not repeated


def test_apply_keeps_user_data_comments_and_types():
    _, info = sample(bn)
    view = info["view"]
    view.define_user_data_var(info["hello"][0], bn.Type.int(8))  # the user typed this pair
    view.define_auto_data_var(info["hello"][1], bn.Type.array(bn.Type.char(), 64))  # analysis guessed a string
    main = view.get_function_at(info["main"])
    main.set_comment_at(info["main"] + 0x10, "my note")
    view.define_user_type("RustStr", view.parse_types_from_string(
        "struct RustStr { char* ptr; uint64_t len; uint64_t extra; };").types["RustStr"])
    _, summary = _apply(view)
    assert summary.kept_user_data == 1 and summary.types_defined == 1
    assert str(view.data_vars[info["hello"][0]].type) == "int64_t"
    assert str(view.data_vars[info["hello"][1]].type) == "char[0xe]"
    assert main.comments[info["main"] + 0x10] == "my note\n" + PREFIX + "panic at src/main.rs:10:5"
    assert view.user_types["RustStr"].width == 24  # the user's definition stays


def test_apply_replaces_an_outdated_tag_and_writes_data_comments():
    _, info = sample(bn)
    view = info["view"]
    main = view.get_function_at(info["main"])
    adapter.apply_plan(view, Plan(tags=(TagOp(info["main"], "std"),)))  # an earlier run of this plugin
    assert [t.data for t in main.user_tags] == ["std"]
    view.code_refs.append((0x99, info["loc_git"]))  # outside every function: a data comment
    view._functions.pop(info["lonely"])
    _, summary = _apply(view, PlanOptions(comment_strings=True))
    assert [t.data for t in main.user_tags] == ["first-party"]
    assert view.comments[info["hello"][0]].startswith(PREFIX + "&str 14 bytes")
    assert summary.comments == 12
    assert [start for start, _ in adapter.load_state(view)["tagged"]].count(info["main"]) == 1
    assert [info["main"], "std"] not in adapter.load_state(view)["tagged"]


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_tag_the_user_wrote_or_corrected_is_never_replaced_or_removed(when):
    """Only tags in the record of this plugin are replaced or removed; the user's own label always stays."""
    _, info = sample(bn)
    view = info["view"]
    main = view.get_function_at(info["main"])
    plan = adapter.plan_for(adapter.analyze(view), PlanOptions())
    if when == "before":
        view.create_tag_type(adapter.TAG_TYPE, "Rs")
        main.add_tag(adapter.TAG_TYPE, "my-corrected-label")
    else:
        adapter.apply_plan(view, plan)
        main.remove_user_function_tags_of_type(adapter.TAG_TYPE)
        main.add_tag(adapter.TAG_TYPE, "my-corrected-label")
    summary = adapter.apply_plan(view, plan)
    assert [t.data for t in main.user_tags] == ["my-corrected-label"]
    assert summary.kept_user_tags == 1
    assert dict(summary.rows())['Functions whose own "Rust Origin" tag was kept (not replaced)'] == "1"
    removed = adapter.remove_annotations(view)
    assert [t.data for t in main.user_tags] == ["my-corrected-label"]
    assert removed.tags == 5 and all(not f.user_tags for f in view.functions if f is not main)


def test_a_rerun_removes_its_own_outdated_comments_and_tags():
    """Comment lines and tags of an earlier run that the new results no longer contain are removed."""
    _, info = sample(bn)
    view = info["view"]
    main = view.get_function_at(info["main"])
    main.set_comment_at(info["main"] + 0x10, "my note")
    view.create_tag_type(adapter.TAG_TYPE, "Rs")
    view.get_function_at(info["lonely"]).add_tag(adapter.TAG_TYPE, "user label")
    adapter.apply_plan(view, Plan(tags=(TagOp(info["shared"], "std"),)))  # an earlier run labelled `shared`
    _, summary = _apply(view, PlanOptions(comment_strings=True))
    assert not view.get_function_at(info["shared"]).user_tags and summary.stale_removed == 1
    assert view.comments and any(PREFIX in c for c in main.comments.values())
    recorded = adapter.load_state(view)
    expected = sum(len(recorded[key]) for key in ("function_comments", "data_comments", "tagged"))
    assert expected == 8 + 3 + 6
    _, summary = _apply(view, PlanOptions(comment_panics=False, comment_strings=False, tag_functions=False))
    assert all(PREFIX not in c for c in view.comments.values())
    assert main.comments[info["main"] + 0x10] == "my note"
    assert all(PREFIX not in c for f in view.functions for c in f.comments.values())
    assert all(not f.user_tags for f in view.functions if f.start != info["lonely"])
    assert [t.data for t in view.get_function_at(info["lonely"]).user_tags] == ["user label"]
    assert summary.stale_removed == expected
    state = adapter.load_state(view)
    assert state["tagged"] == [] and state["function_comments"] == [] and state["data_comments"] == []


def test_apply_errors_are_counted(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    original = view.define_user_data_var

    def flaky(addr, var_type, name=None):
        if addr == info["hello"][1]:
            raise RuntimeError("refused")
        return original(addr, var_type, name)
    monkeypatch.setattr(view, "define_user_data_var", flaky)
    monkeypatch.setattr(adapter, "MAX_LOGGED_ERRORS", 0)
    _, summary = _apply(view)
    assert summary.errors == 1 and summary.string_bytes == 8
    assert any("only the first 0" in w for w in _warnings())


def test_apply_type_parse_failure_and_missing_tag_type(monkeypatch):
    _, info = sample(bn)
    view = info["view"]

    def broken(*args, **kwargs):
        raise SyntaxError("nope")
    monkeypatch.setattr(view, "parse_types_from_string", broken)
    monkeypatch.setattr(view, "create_tag_type", lambda name, icon: None)
    _, summary = _apply(view)
    assert summary.errors == 1 and summary.string_slices == 0 and summary.panic_locations == 0
    assert summary.string_bytes == 9 and summary.tags == 0


def test_named_type_fallback(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "parse_type_string", lambda text: (_ for _ in ()).throw(SyntaxError("x")))
    _, summary = _apply(view)
    assert summary.string_slices == 3


def test_cancel_while_applying_reverts(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    analysis = adapter.analyze(view)
    calls = []

    def later():
        calls.append(1)
        return len(calls) > 5
    summary = adapter.apply_plan(view, adapter.plan_for(analysis, PlanOptions()), cancelled=later)
    assert summary.cancelled and summary.reverted
    assert view.data_vars == {} and view.reverted == 1
    assert adapter.load_state(view)["data_vars"] == []


def test_begin_commit_undo_path(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    view.undoable_transaction = None
    _apply(view)
    assert view.undo_groups == 1 and view.data_vars
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    other = sample(bn)[1]["view"]
    other.undoable_transaction = None
    progress = []
    summary = adapter.apply_plan(other, adapter.plan_for(adapter.analyze(other), PlanOptions()),
                                 cancelled=lambda: len(progress) > 2, progress=progress.append)
    assert summary.cancelled and summary.reverted and other.data_vars == {}


def test_no_undo_api_keeps_partial_changes(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    view.undoable_transaction = None
    view.revert_undo_actions = None
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    calls = []
    summary = adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), PlanOptions()),
                                 cancelled=lambda: calls.append(1) or len(calls) > 3)
    assert summary.cancelled and not summary.reverted
    assert view.data_vars and adapter.load_state(view)["data_vars"]
    assert any("changes made so far were kept" in w for w in _warnings())


# state


@pytest.mark.parametrize("stored", [
    "not json", json.dumps([1]), json.dumps({"format": "other", "version": 1}),
    json.dumps({"format": "rust-recover-state", "version": 2}),
    json.dumps({"format": "rust-recover-state", "version": 1, "data_vars": "x"}),
])
def test_corrupt_state_is_ignored(stored):
    _, info = sample(bn)
    view = info["view"]
    view.store_metadata(adapter.METADATA_KEY, stored)
    assert adapter.load_state(view) == {"data_vars": [], "function_comments": [], "data_comments": [], "tagged": []}


def test_state_store_failure_is_logged(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "store_metadata", lambda *a, **k: (_ for _ in ()).throw(ValueError("full")))
    _apply(view)
    assert any("could not record" in w for w in _warnings())


# removing


def test_remove_annotations():
    _, info = sample(bn)
    view = info["view"]
    main = view.get_function_at(info["main"])
    main.set_comment_at(info["main"] + 0x10, "my note")
    _apply(view, PlanOptions(comment_strings=True))
    view.define_user_data_var(info["hello"][1], bn.Type.int(4))  # retyped by the user since
    progress = []
    summary = adapter.remove_annotations(view, progress=progress.append)
    assert summary.data_vars == 18 and summary.data_kept == 1 and summary.tags == 6 and summary.comments == 11
    assert list(view.data_vars) == [info["hello"][1]]
    assert main.comments[info["main"] + 0x10] == "my note"
    assert all(not f.user_tags for f in view.functions)
    assert all(PREFIX not in c for c in view.comments.values())
    assert adapter.METADATA_KEY not in view._metadata and progress
    assert dict(summary.rows())["Data variables removed"] == "18"
    again = adapter.remove_annotations(view)
    assert (again.data_vars, again.comments, again.tags) == (0, 0, 0)


def test_remove_skips_bad_records_and_missing_vars():
    _, info = sample(bn)
    view = info["view"]
    view.store_metadata(adapter.METADATA_KEY, json.dumps({"format": "rust-recover-state", "version": 1,
                                                          "data_vars": [["x", 1], [5], [0x10, "char"]]}))
    summary = adapter.remove_annotations(view)
    assert summary.data_vars == 0 and summary.data_kept == 0


def test_remove_cancel_reverts(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    count = len(view.data_vars)
    summary = adapter.remove_annotations(view, cancelled=lambda: True)
    assert summary.cancelled and summary.reverted and len(view.data_vars) == count


def test_remove_metadata_failure_is_tolerated(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "remove_metadata", lambda key: (_ for _ in ()).throw(KeyError(key)))
    adapter.remove_annotations(view)


# UI helpers


def test_messages_reports_logging_and_files(tmp_path):
    adapter.show_message("T", "info")
    adapter.show_message("T", "warn", warning=True)
    adapter.show_message("T", "err", error=True)
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.InformationIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.ErrorIcon]
    adapter.show_report(None, "T", "# md", "md")
    view = sample(bn)[1]["view"]
    adapter.show_report(view, "T", "# md", "md")
    assert [r[0] for r in bn.REPORTS] == [None, view]
    adapter.log("debug", "x")
    assert bn.LOG[-1] == ("debug", "x", adapter.LOGGER_NAME)
    target = tmp_path / "out.json"
    adapter.write_text(str(target), "{}\n")
    assert target.read_bytes() == b"{}\n"
    assert "uint32_t len" in adapter.type_source(4)


@pytest.mark.parametrize("dropped", [("RustStr",), ("RustLocation",), ("RustStr", "RustLocation")])
def test_types_missing_from_the_parse_result_are_counted(monkeypatch, dropped):
    """Fault injection: the parse result lacks a type; every slice or location left untyped is counted."""
    _, info = sample(bn)
    view = info["view"]
    original = view.parse_types_from_string

    def partial(text):
        result = original(text)
        result.types = {name: t for name, t in dict(result.types).items() if str(name) not in dropped}
        return result
    monkeypatch.setattr(view, "parse_types_from_string", partial)
    _, summary = _apply(view)
    expected_untyped = (3 if "RustStr" in dropped else 0) + (7 if "RustLocation" in dropped else 0)
    assert summary.errors == len(dropped)
    assert summary.untyped == expected_untyped
    assert summary.string_slices == (0 if "RustStr" in dropped else 3)
    assert summary.panic_locations == (0 if "RustLocation" in dropped else 7)
    rows = dict(summary.rows())
    assert rows["Slices and locations left untyped (RustStr or RustLocation could not be defined)"] == \
        str(expected_untyped)
    assert any(w.startswith("left untyped because their type could not be defined") for w in _warnings())


def test_untyped_count_when_the_types_cannot_be_parsed(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    monkeypatch.setattr(view, "parse_types_from_string", lambda text: (_ for _ in ()).throw(SyntaxError("no")))
    _, summary = _apply(view)
    assert summary.untyped == 10 and summary.errors == 1
    assert any("3 RustStr" in w and "7 RustLocation" in w for w in _warnings())
