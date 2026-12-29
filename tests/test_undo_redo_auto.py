"""Recover All, Undo, Redo: Binary Ninja's redo restores this plugin's annotations as AUTO ones.

Found in a real Binary Ninja 6.0 run (ELF and PE targets): after Recover All, Undo and Redo, every
"Rust Origin" function tag came back as an auto tag, so Remove Annotations (which read only user tags)
removed none of them and a later Recover All added a second, user copy beside each one.  On the same path
Remove kept untouched data variables as "retyped or named since" and did not bring back the analysis string
variables that Recover All had retyped.  The fake view cannot run Binary Ninja's redo, so
:func:`_redo_as_auto` puts the view in the state that redo left behind.
"""

from __future__ import annotations

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.plan import Plan, PlanOptions, TagOp
from rustimage import sample


def _warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


def _apply(view, options=PlanOptions()):
    return adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), options))


def _redo_as_auto(view):
    """The state Binary Ninja 6.0's redo leaves: the plugin's user tags and user data variables are auto ones
    (an auto variable replaces the analysis variable that was at its address)."""
    for function in view.functions:
        own = [tag for tag in function.user_tags if tag.type.name == adapter.TAG_TYPE]
        function.user_tags = [tag for tag in function.user_tags if tag not in own]
        function.auto_tags.extend(own)
    for entry in adapter.load_state(view)["data_vars"]:
        var = view.data_vars.get(entry[0])
        if var is not None:
            var.auto_discovered = True


def _own_tags(view, auto):
    return [(f.start, t.data) for f in view.functions for t in f.get_function_tags(auto, adapter.TAG_TYPE)]


def test_remove_clears_the_tags_redo_restored_as_auto_tags():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    tagged = sorted(_own_tags(view, False))
    assert len(tagged) == 6
    _redo_as_auto(view)
    assert _own_tags(view, False) == [] and sorted(_own_tags(view, True)) == tagged
    summary = adapter.remove_annotations(view)
    assert summary.tags == 6 and summary.errors == 0
    assert _own_tags(view, None) == []
    assert dict(summary.rows())["Function tags removed"] == "6"


def test_remove_after_redo_undefines_every_untouched_data_variable():
    """Redo makes the plugin's variables auto variables: none of them counts as retyped or named."""
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    recorded = len(adapter.load_state(view)["data_vars"])
    _redo_as_auto(view)
    summary = adapter.remove_annotations(view)
    assert summary.data_vars == recorded and summary.data_kept == 0 and summary.data_reanalyzed == 0
    assert view.data_vars == {}
    assert view.data_var_blacklist == set()  # the analysis may define the addresses again


def test_recover_all_after_redo_adds_no_second_copy_of_a_tag():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    _redo_as_auto(view)
    auto = sorted(_own_tags(view, True))
    summary = _apply(view)
    assert summary.tags == 0 and summary.kept_user_tags == 0
    assert _own_tags(view, False) == [] and sorted(_own_tags(view, True)) == auto
    assert adapter.remove_annotations(view).tags == 6
    assert _own_tags(view, None) == []


def test_a_rerun_replaces_an_outdated_tag_that_redo_made_an_auto_tag():
    _, info = sample(bn)
    view = info["view"]
    main = view.get_function_at(info["main"])
    adapter.apply_plan(view, Plan(tags=(TagOp(info["main"], "std"),)))
    _redo_as_auto(view)
    # a partial analysis never replaces it (it may lack the evidence the earlier run had)
    partial = adapter.apply_plan(view, Plan(tags=(TagOp(info["main"], "first-party"),), partial=True))
    assert partial.stale_kept == 1 and [t.data for t in main.auto_tags] == ["std"] and main.user_tags == []
    summary = adapter.apply_plan(view, Plan(tags=(TagOp(info["main"], "first-party"),)))
    assert summary.tags == 1 and main.auto_tags == [] and [t.data for t in main.user_tags] == ["first-party"]
    assert adapter.load_state(view)["tagged"] == [[info["main"], "first-party"]]


def test_an_auto_tag_the_record_does_not_name_is_removed_and_a_user_tag_stays():
    """Every "Rust Origin" auto tag is this plugin's (the user writes user tags only); a lost record does not
    leave them behind."""
    _, info = sample(bn)
    view = info["view"]
    view.create_tag_type(adapter.TAG_TYPE, "Rs")
    view.get_function_at(info["main"]).add_tag(adapter.TAG_TYPE, "first-party", auto=True)
    view.get_function_at(info["lonely"]).add_tag(adapter.TAG_TYPE, "user label")
    summary = adapter.remove_annotations(view)
    assert summary.tags == 1 and summary.errors == 0
    assert _own_tags(view, None) == [(info["lonely"], "user label")]


@pytest.mark.parametrize("redo", [False, True])
def test_remove_puts_back_the_analysis_variable_a_removed_one_had_replaced(redo):
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][1]
    view.define_auto_data_var(address, bn.Type.array(bn.Type.char(), 64))  # the analysis guessed a string
    _apply(view)
    assert str(view.data_vars[address].type) == "char[0xe]"
    assert [address, "char[0xe]", "char[0x40]"] in adapter.load_state(view)["data_vars"]
    if redo:
        _redo_as_auto(view)
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 1 and summary.data_kept == 0 and summary.errors == 0
    restored = view.data_vars[address]
    assert str(restored.type) == "char[0x40]" and restored.auto_discovered
    assert list(view.data_vars) == [address]
    assert dict(summary.rows())["Analysis data variables put back (a removed variable had replaced them)"] == "1"


def test_a_variable_the_analysis_redefined_since_is_left_and_not_counted_as_the_users():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    _redo_as_auto(view)
    address = info["hello"][1]
    view.define_auto_data_var(address, bn.Type.int(4))  # the analysis redefined it after the redo
    summary = adapter.remove_annotations(view)
    assert summary.data_reanalyzed == 1 and summary.data_kept == 0
    assert list(view.data_vars) == [address] and str(view.data_vars[address].type) == "int32_t"
    assert dict(summary.rows())["Data variables left to the analysis (it redefined them since)"] == "1"


def test_a_named_or_user_retyped_variable_is_still_kept():
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    _redo_as_auto(view)
    named, retyped = info["hello"][1], info["greeting"][1]
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, named, "my_string"))
    view.define_user_data_var(retyped, bn.Type.int(4))
    summary = adapter.remove_annotations(view)
    assert summary.data_kept == 2 and summary.data_reanalyzed == 0
    assert set(view.data_vars) == {named, retyped}


def test_a_failed_put_back_is_logged_and_the_removal_stands(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    address = info["hello"][1]
    view.define_auto_data_var(address, bn.Type.array(bn.Type.char(), 64))
    _apply(view)

    def refused(*args, **kwargs):
        raise RuntimeError("refused")
    monkeypatch.setattr(view, "define_data_var", refused)
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 0 and summary.errors == 0 and address not in view.data_vars
    assert any("could not put back the analysis data variable" in w for w in _warnings())


def test_record_entries_with_a_replaced_type_are_read_and_older_ones_still_are():
    _, info = sample(bn)
    view = info["view"]
    view.store_metadata(adapter.METADATA_KEY, '{"format": "rust-recover-state", "version": 1, "data_vars": '
                                              '[[16, "char[0x4]"], [32, "char[0x4]", "char[0x8]"], [48, "a", 1], '
                                              '[64, "a", "b", "c"]]}')
    assert adapter.load_state(view)["data_vars"] == [[16, "char[0x4]"], [32, "char[0x4]", "char[0x8]"]]


@pytest.mark.parametrize("text, expected", [
    ("char[0x18]", "char[0x18]"), ("char [0x18]", "char[0x18]"), ("char[24]", "char[0x18]"),
    ("int32_t", "int32_t"),
])
def test_rebuild_type(text, expected):
    _, info = sample(bn)
    assert str(adapter._rebuild_type(info["view"], text)) == expected


def test_type_spellings_compare_equal():
    assert adapter._type_text("struct RustStr") == adapter._type_text("RustStr")
    assert adapter._type_text("char [0x4]") == adapter._type_text("char[0x4]")
    assert adapter._type_text("struct  RustLocation ") == "RustLocation"
    assert adapter._type_text("char[0x4]") != adapter._type_text("char[0x5]")
