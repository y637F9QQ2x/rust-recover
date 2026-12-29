"""Defects found by running the plugin in a real Binary Ninja 6.0 (build 10905) on ELF and PE targets.

1. After Recover All, Undo and Redo, the "Rust Origin" tags came back as USER tags that the untyped query
   ``Function.get_function_tags(False)`` lists, with the same tag type (name and id), but that the typed
   queries ``get_function_tags(False, "Rust Origin")`` and ``get_function_tags(True, "Rust Origin")`` no longer
   list.  Remove Annotations removed none of them, and a later Recover All added a second copy of every tag
   (ELF 230 to 460, PE 117 to 234).  The fake's typed query matches the tag type HANDLE as Binary Ninja's core
   does, so :func:`_redo_as_other_handle` puts the view in that state.
2. Binary Ninja 6.0 does not undo ``store_metadata``/``remove_metadata``: after Remove Annotations is undone,
   the data variables and tags are back but their record is not.  The fake's undo restores the metadata with
   everything else, so :func:`_undo_keeping_metadata` undoes a step as the real one does.
3. Remove Annotations kept three ``char[len]`` variables only because a loader symbol
   (``anon.<hash>.<n>.llvm.<n>``) named each address before the run, and so did not put back the analysis
   variables a removed one had replaced.

What remains real-Binary-Ninja-only (the fakes cannot show it): that the untyped queries list the tags redo
brought back, that ``remove_user_function_tag`` removes them, and what kind of symbol the loader gives.
"""

from __future__ import annotations

import json

import binaryninja as bn

from rust_recover import bn_adapter as adapter
from rust_recover.core.plan import PlanOptions
from rustimage import sample


def _apply(view, options=PlanOptions()):
    return adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), options))


def _warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


def _all_own_tags(view):
    """``(function, text)`` of every "Rust Origin" tag, read through the untyped queries (what the user sees)."""
    return sorted((f.start, t.data) for f in view.functions for t in f.get_function_tags()
                  if t.type.name == adapter.TAG_TYPE)


def _typed(view):
    return [t for f in view.functions for auto in (False, True) for t in f.get_function_tags(auto, adapter.TAG_TYPE)]


def _redo_as_other_handle(view):
    """The state Binary Ninja 6.0.10905's redo leaves: the plugin's tags are user tags whose tag type is another
    handle of the same type (same name and id), which only the untyped queries list."""
    current = view.get_tag_type(adapter.TAG_TYPE)
    other = bn.TagType(current.name, current.icon, current.id)
    for function in view.functions:
        own = [tag for tag in function.user_tags + function.auto_tags if tag.type is current]
        function.user_tags = [tag for tag in function.user_tags if tag not in own] + \
            [bn.Tag(other, tag.data) for tag in own]
        function.auto_tags = [tag for tag in function.auto_tags if tag not in own]


def _undo_keeping_metadata(view, snapshot):
    """Undo back to ``snapshot`` as Binary Ninja 6.0 does: every annotation comes back, the metadata does not."""
    metadata = dict(view._metadata)
    view._restore(snapshot)
    view._metadata = metadata


# 1. tags listed only by the untyped query


def test_the_redo_state_is_modelled():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    tagged = _all_own_tags(view)
    _redo_as_other_handle(view)
    assert _typed(view) == [] and _all_own_tags(view) == tagged and len(tagged) == 6


def test_remove_finds_the_tags_only_the_untyped_query_lists():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    _redo_as_other_handle(view)
    summary = adapter.remove_annotations(view)
    assert summary.tags == 6 and summary.errors == 0
    assert _all_own_tags(view) == []


def test_recover_all_after_such_a_redo_adds_no_second_copy():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    tagged = _all_own_tags(view)
    _redo_as_other_handle(view)
    summary = _apply(view)
    assert summary.tags == 0 and summary.kept_user_tags == 0
    assert _all_own_tags(view) == tagged  # still one tag per function
    assert adapter.remove_annotations(view).tags == 6 and _all_own_tags(view) == []


def test_remove_then_recover_all_after_such_a_redo_does_not_double_the_tags():
    """The real sequence: Recover All, Undo, Redo, Remove (removed 0), Recover All (doubled every tag)."""
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    tagged = _all_own_tags(view)
    _redo_as_other_handle(view)
    adapter.remove_annotations(view)
    _apply(view)
    assert _all_own_tags(view) == tagged


def test_a_tag_of_the_type_is_told_by_its_type_id_too():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    current = view.get_tag_type(adapter.TAG_TYPE)
    renamed = bn.TagType("renamed handle", current.icon, current.id)
    main = view.get_function_at(info["main"])
    main.user_tags = [bn.Tag(renamed, tag.data) for tag in main.user_tags]
    assert adapter.remove_annotations(view).tags == 6


def test_a_tag_of_another_type_or_with_an_unreadable_type_is_never_removed():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    view.create_tag_type("Other", "O")
    main = view.get_function_at(info["main"])
    main.add_tag("Other", "first-party")

    class Unreadable:
        data = "first-party"

        @property
        def type(self):
            raise RuntimeError("unreadable")
    main.user_tags.append(Unreadable())
    summary = adapter.remove_annotations(view)
    assert summary.tags == 6
    assert [t.data for t in main.user_tags] == ["first-party", "first-party"]
    assert any("type of a function tag" in w for w in _warnings())


# 2. the record is outside undo


def test_remove_after_its_undo_takes_the_annotations_back_without_their_record():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    applied_vars, tagged = dict(view.data_vars), _all_own_tags(view)
    snapshot = view._snapshot()
    first = adapter.remove_annotations(view)
    assert first.data_vars == len(applied_vars) and first.tags == 6
    _undo_keeping_metadata(view, snapshot)
    assert adapter.METADATA_KEY not in view._metadata  # the record did not come back
    assert view.data_vars == applied_vars and _all_own_tags(view) == tagged
    again = adapter.remove_annotations(view)
    assert again.data_vars == len(applied_vars) and again.tags == 6 and again.errors == 0
    assert view.data_vars == {} and _all_own_tags(view) == []
    assert all(adapter.PREFIX not in c for c in view.comments.values())


def test_recover_all_after_an_undone_removal_records_its_annotations_again():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    record = adapter.load_state(view)
    snapshot = view._snapshot()
    adapter.remove_annotations(view)
    _undo_keeping_metadata(view, snapshot)
    summary = _apply(view)
    assert summary.tags == 0 and summary.kept_user_tags == 0 and summary.string_bytes == 0
    again = adapter.load_state(view)
    assert sorted(again["data_vars"]) == sorted(record["data_vars"])
    assert sorted(again["tagged"]) == sorted(record["tagged"])
    removed = adapter.remove_annotations(view)
    assert removed.data_vars == len(record["data_vars"]) and removed.tags == 6
    assert view.data_vars == {} and _all_own_tags(view) == []


def test_an_undone_removal_puts_back_the_analysis_variable_too():
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][1]
    view.define_auto_data_var(address, bn.Type.array(bn.Type.char(), 64))
    _apply(view)
    snapshot = view._snapshot()
    adapter.remove_annotations(view)
    _undo_keeping_metadata(view, snapshot)
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 1
    assert str(view.data_vars[address].type) == "char[0x40]" and view.data_vars[address].auto_discovered


def test_a_variable_the_user_defines_after_a_removal_is_never_taken_for_the_plugins():
    """No tag of this plugin came back: the history is not used, the user's variable stays."""
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    address = info["hello"][1]
    same_type = view.data_vars[address].type
    adapter.remove_annotations(view)
    view.define_user_data_var(address, same_type)
    assert adapter.remove_annotations(view).data_vars == 0 and address in view.data_vars
    _apply(view)
    assert [address, str(same_type)] not in adapter.load_state(view)["data_vars"]


def test_an_undone_removal_keeps_what_the_user_changed_since():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    snapshot = view._snapshot()
    adapter.remove_annotations(view)
    _undo_keeping_metadata(view, snapshot)
    named, retyped = info["hello"][1], info["greeting"][1]
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, named, "my_string"))
    view.define_user_data_var(retyped, bn.Type.int(4))
    summary = adapter.remove_annotations(view)
    assert {named, retyped} <= set(view.data_vars)
    assert summary.data_kept == 0  # entries of the history are not counted as the user's
    _apply(view)
    recorded = {entry[0] for entry in adapter.load_state(view)["data_vars"]}
    assert named not in recorded


def test_the_history_only_grows_and_survives_the_removal():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    history = json.loads(view._metadata[adapter.HISTORY_METADATA_KEY])
    assert sorted(history["tagged"]) == sorted(adapter.load_state(view)["tagged"])
    adapter.remove_annotations(view)
    assert json.loads(view._metadata[adapter.HISTORY_METADATA_KEY]) == history
    _apply(view)  # nothing new: the history is not stored again
    assert json.loads(view._metadata[adapter.HISTORY_METADATA_KEY]) == history


def test_a_history_that_cannot_be_read_is_never_overwritten_or_used():
    _, info = sample(bn)
    view = info["view"]
    view.store_metadata(adapter.HISTORY_METADATA_KEY, "not json")
    _apply(view)
    assert view._metadata[adapter.HISTORY_METADATA_KEY] == "not json"
    snapshot = view._snapshot()
    adapter.remove_annotations(view)
    _undo_keeping_metadata(view, snapshot)
    assert adapter.remove_annotations(view).data_vars == 0  # without a history nothing names them


def test_a_history_store_that_fails_or_would_be_too_long_is_logged(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    original = view.store_metadata

    def refuse_history(key, value, *args, **kwargs):
        if key == adapter.HISTORY_METADATA_KEY:
            raise RuntimeError("full")
        return original(key, value, *args, **kwargs)
    monkeypatch.setattr(view, "store_metadata", refuse_history)
    summary = _apply(view)
    assert summary.errors == 0 and any("could not add this run to the history" in w for w in _warnings())
    monkeypatch.setattr(view, "store_metadata", original)
    assert adapter.HISTORY_METADATA_KEY not in view._metadata
    monkeypatch.setattr(adapter, "MAX_RECORD_CHARS", 100)
    run = {**adapter._empty_state(), "tagged": [[info["main"], "x" * 200]]}
    adapter._save_history(view, adapter._empty_state(), run)
    assert adapter.HISTORY_METADATA_KEY not in view._metadata
    assert any("history of this plugin's annotations would pass" in w for w in _warnings())


# 3. kept only for a user's change


def test_a_loader_symbol_that_named_the_address_before_the_run_does_not_keep_the_variable():
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][1]
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, address, "anon.0123abcd.7.llvm.42"))
    _apply(view)
    assert str(view.data_vars[address].type) == "char[0xe]"
    summary = adapter.remove_annotations(view)
    assert summary.data_kept == 0 and summary.errors == 0
    assert address not in view.data_vars
    assert view.get_symbol_at(address).name == "anon.0123abcd.7.llvm.42"  # the loader's name stays


def test_a_loader_symbol_does_not_stop_the_replaced_analysis_variable_coming_back():
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][1]
    view.define_auto_data_var(address, bn.Type.array(bn.Type.char(), 64))
    _apply(view)
    assert [address, "char[0xe]", "char[0x40]"] in adapter.load_state(view)["data_vars"]
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, address, "anon.0123abcd.8.llvm.42"))
    summary = adapter.remove_annotations(view)
    assert summary.data_kept == 0 and summary.data_restored == 1
    assert str(view.data_vars[address].type) == "char[0x40]"


def test_a_user_name_still_keeps_the_variable_and_an_analysis_retype_under_a_loader_name_is_the_analysiss():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    named, reanalyzed = info["hello"][1], info["greeting"][1]
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, named, "my_string"))
    view.define_auto_symbol(bn.auto_symbol(bn.SymbolType.DataSymbol, reanalyzed, "anon.0123abcd.9.llvm.42"))
    view.undefine_user_data_var(reanalyzed)
    view.define_auto_data_var(reanalyzed, bn.Type.int(4))
    summary = adapter.remove_annotations(view)
    assert summary.data_kept == 1 and summary.data_reanalyzed == 1
    assert {named, reanalyzed} <= set(view.data_vars)


def test_a_symbol_whose_kind_cannot_be_read_counts_as_the_users():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    address = info["hello"][1]

    class Odd:
        name = "odd"

        @property
        def auto(self):
            return None
    original = view.get_symbol_at
    view.get_symbol_at = lambda addr, *a, **k: Odd() if addr == address else original(addr, *a, **k)
    summary = adapter.remove_annotations(view)
    assert summary.data_kept == 1 and address in view.data_vars
