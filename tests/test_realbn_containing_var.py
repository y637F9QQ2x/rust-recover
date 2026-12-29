"""Defects found by running the plugin in a real Binary Ninja 6.0 (build 10905) on an ELF target, second pass.

1. ``BinaryView.get_data_var_at(addr)`` returns the data variable that CONTAINS ``addr``, which may start before
   it: on the ELF target ``get_data_var_at(0x44b612)`` was the ``char const[0x73]`` that starts at 0x44b5f0.
   Recover All recorded that type under its own address (``[0x44b612, "char[0x2a]", "char const[0x73]"]``),
   and defining its variable made Binary Ninja undefine the one at 0x44b5f0.  Remove Annotations then defined
   ``char const[0x73]`` at 0x44b612 (wrong start and extent, over the following data) and counted it as put
   back, while 0x44b5f0 stayed empty.  The fix records the replaced variable's own start and puts it back
   there.  The fake's ``get_data_var_at`` finds a variable by its start only, so :func:`_containing` gives the
   view Binary Ninja's semantics: the containing lookup, and a user definition that undefines every variable
   it overlaps.
2. A reverted Recover All (cancelled or failed) put its record back but not the history
   (``rust_recover.history``), which Binary Ninja does not undo either: a run that was undone stayed in it.

What remains real-Binary-Ninja-only: the exact rules by which Binary Ninja undefines overlapped variables
(modelled here for user and auto definitions alike), and whether its analysis defines the variable again by
itself after the removal (then nothing is put back and nothing is counted).
"""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover.core.plan import PlanOptions
from rustimage import sample

#: A cancel at this poll comes after the run recorded its annotations (the sample's run polls 34 times).
LATE = 30
BEFORE = 8  # the analysis variable starts this many bytes before the plugin's string


def _apply(view, options=PlanOptions(), **kwargs):
    return adapter.apply_plan(view, adapter.plan_for(adapter.analyze(view), options), **kwargs)


def _warnings():
    return [text for level, text, _ in bn.LOG if level == "warn"]


def _containing(view):
    """Give ``view`` Binary Ninja's data variable semantics (see the module docstring)."""
    exact = view.get_data_var_at

    def get_data_var_at(addr):
        found = exact(addr)
        if found is not None:
            return found
        for start, var in view.data_vars.items():
            if start < addr < start + int(var.type.width):
                return var
        return None

    def undefining(define):
        def wrapped(addr, var_type, *args, **kwargs):
            if isinstance(var_type, str):
                var_type, _ = view.parse_type_string(var_type)
            end = addr + int(var_type.width)
            for start, var in list(view.data_vars.items()):
                if start != addr and start < end and addr < start + int(var.type.width):
                    del view.data_vars[start]
            return define(addr, var_type, *args, **kwargs)
        return wrapped
    view.get_data_var_at = get_data_var_at
    view.define_user_data_var = undefining(view.define_user_data_var)
    view.define_auto_data_var = undefining(view.define_auto_data_var)


def _elf_case():
    """The analysis guessed ``char[0x40]`` starting before the plugin's ``"Hello, world!\\n"`` string."""
    _, info = sample(bn)
    view = info["view"]
    _containing(view)
    address = info["hello"][1]
    start = address - BEFORE
    view.define_auto_data_var(start, bn.Type.array(bn.Type.char(), 0x40))
    assert view.get_data_var_at(address).address == start  # the containing variable, as Binary Ninja returns
    return view, info, address, start


def test_the_replaced_variable_is_recorded_with_its_own_start():
    view, _, address, start = _elf_case()
    _apply(view)
    assert start not in view.data_vars  # Binary Ninja undefined it when the plugin's variable was defined
    assert [address, "char[0xe]", "char[0x40]", start] in adapter.load_state(view)["data_vars"]


def test_remove_puts_the_replaced_variable_back_at_its_own_start():
    view, _, address, start = _elf_case()
    _apply(view)
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 1 and summary.errors == 0
    restored = view.data_vars[start]
    assert str(restored.type) == "char[0x40]" and restored.auto_discovered
    assert address not in view.data_vars  # never defined at the plugin's address with the wrong extent
    assert list(view.data_vars) == [start]


def test_an_undone_removal_puts_it_back_at_its_own_start_too():
    view, _, address, start = _elf_case()
    _apply(view)
    snapshot = view._snapshot()
    adapter.remove_annotations(view)
    metadata = dict(view._metadata)
    view._restore(snapshot)
    view._metadata = metadata  # Binary Ninja 6.0 does not undo the metadata
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 1
    assert str(view.data_vars[start].type) == "char[0x40]" and address not in view.data_vars


def test_a_variable_the_user_defined_in_its_range_stops_the_put_back():
    view, _, address, start = _elf_case()
    _apply(view)
    mine = start + 0x30
    assert view.get_data_var_at(mine) is None or view.get_data_var_at(mine).address != mine
    view.define_user_data_var(mine, bn.Type.int(4))
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 0 and summary.errors == 0
    assert start not in view.data_vars and str(view.data_vars[mine].type) == "int32_t"
    assert any("was not put back" in w for w in _warnings())


def test_a_put_back_is_done_once_for_several_removed_variables():
    view, _, address, start = _elf_case()
    _apply(view)
    record = adapter.load_state(view)
    second = address + 0x20
    record["data_vars"].append([second, "char[0x4]", "char[0x40]", start])
    view.define_user_data_var(second, bn.Type.array(bn.Type.char(), 4))
    view.store_metadata(adapter.METADATA_KEY, json.dumps(
        {"format": adapter.STATE_FORMAT, "version": adapter.STATE_VERSION, **record}))
    summary = adapter.remove_annotations(view)
    assert summary.data_restored == 1 and summary.errors == 0
    assert str(view.data_vars[start].type) == "char[0x40]" and second not in view.data_vars


def test_a_variable_that_only_contains_the_recorded_address_is_never_removed():
    view, _, address, start = _elf_case()
    _apply(view)
    view.undefine_user_data_var(address)
    view.define_auto_data_var(start, bn.Type.array(bn.Type.char(), 0xe))  # covers the address, same type
    summary = adapter.RemoveSummary()
    adapter._remove_var(view, [address, "char[0xe]"], summary)
    assert start in view.data_vars and summary.data_vars == 0 and summary.data_kept == 0


def test_a_containing_variable_of_the_same_type_is_not_taken_for_one_in_place():
    _, info = sample(bn)
    view = info["view"]
    _containing(view)
    address = info["hello"][1]
    start = address - 2
    view.define_auto_data_var(start, bn.Type.array(bn.Type.char(), 0xe))
    summary = _apply(view)
    assert str(view.data_vars[address].type) == "char[0xe]" and not view.data_vars[address].auto_discovered
    assert [address, "char[0xe]", "char[0xe]", start] in adapter.load_state(view)["data_vars"]
    assert summary.errors == 0


@pytest.mark.parametrize("entry, kept", [
    ([0x10, "char[0x2]", "char[0x8]", 0x8], True),
    ([0x10, "char[0x2]", "char[0x8]", "0x8"], False),
    ([0x10, "char[0x2]", "char[0x8]", True], False),
    ([0x10, "char[0x2]", "char[0x8]", 0x8, 0], False),
])
def test_record_entries_with_a_start_are_read_and_malformed_ones_dropped(entry, kept):
    assert adapter._RECORD_SHAPES["data_vars"](entry) is kept


def test_a_reverted_recover_all_puts_the_history_back_as_well(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    restore = view._restore

    def keep_metadata(snapshot):
        metadata = dict(view._metadata)
        restore(snapshot)
        view._metadata = metadata  # Binary Ninja 6.0 does not undo the metadata
    monkeypatch.setattr(view, "_restore", keep_metadata)
    stored = []
    store = view.store_metadata

    def spy(key, value, *args, **kwargs):
        stored.append(key)
        return store(key, value, *args, **kwargs)
    monkeypatch.setattr(view, "store_metadata", spy)
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    calls = []

    def later():
        calls.append(1)
        return len(calls) >= LATE
    summary = _apply(view, cancelled=later)
    assert summary.cancelled and summary.reverted
    assert adapter.HISTORY_METADATA_KEY in stored  # the run had added itself to the history before the revert
    assert adapter.HISTORY_METADATA_KEY not in view._metadata
    assert adapter.METADATA_KEY not in view._metadata


def test_a_reverted_run_keeps_an_earlier_history_and_leaves_an_unreadable_one(monkeypatch):
    _, info = sample(bn)
    view = info["view"]
    _apply(view)
    history = view._metadata[adapter.HISTORY_METADATA_KEY]
    adapter.remove_annotations(view)
    view.store_metadata(adapter.HISTORY_METADATA_KEY, json.dumps({**json.loads(history), "tagged": []}))
    shrunk = view._metadata[adapter.HISTORY_METADATA_KEY]
    restore = view._restore

    def keep_metadata(snapshot):
        metadata = dict(view._metadata)
        restore(snapshot)
        view._metadata = metadata
    monkeypatch.setattr(view, "_restore", keep_metadata)
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    calls = []

    def later():
        calls.append(1)
        return len(calls) >= LATE
    assert _apply(view, cancelled=later).reverted
    assert view._metadata[adapter.HISTORY_METADATA_KEY] == shrunk
    adapter._restore_history(view, adapter._UNREADABLE)  # never overwritten: no write, no warning
    assert view._metadata[adapter.HISTORY_METADATA_KEY] == shrunk
    assert not any("not restored" in w for w in _warnings())
