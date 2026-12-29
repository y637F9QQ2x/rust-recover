"""Commands, settings and background tasks against the fake API."""

from __future__ import annotations

import json

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover import plugin
from rust_recover.core.errors import ParseError
from rustimage import Builder, sample


@pytest.fixture
def registered(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    yield
    plugin._RUNNING.clear()


def _view():
    return sample(bn)[1]["view"]


def test_register_is_idempotent(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register() is True and plugin.register() is False
    assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
    assert set(bn.Settings().keys()) == {f"rust_recover.{k}" for k, _ in plugin.SETTINGS}


def test_unregistrable_setting_is_logged(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, props: False)
    plugin.register()
    assert any("could not be registered" in text for level, text, _ in bn.LOG if level == "warn")


def test_options_from_settings(registered):
    assert plugin.Options.from_settings() == plugin.Options()
    settings = bn.Settings()
    settings.set_integer("rust_recover.minStringLength", 50)
    settings.set_integer("rust_recover.maxStringLength", 10)  # below the minimum: raised to it
    settings.set_integer("rust_recover.voteDepth", 99)  # above the maximum: clamped
    settings.set_bool("rust_recover.commentStrings", True)
    options = plugin.Options.from_settings()
    assert (options.min_string_length, options.max_string_length, options.vote_depth) == (50, 50, 16)
    assert options.comment_strings and options.plan_options().comment_strings
    analyze = options.analyze_options()
    assert analyze.scan.min_length == 50 and analyze.vote_depth == 16


def test_options_without_registered_settings():
    assert plugin.Options.from_settings() == plugin.Options()


def test_recover_all_applies_and_reports(registered):
    view = _view()
    task = plugin.recover_all(view)
    assert task.outcome == "done" and task.summary.tags == 6
    assert view.undo_groups == 1
    [(where, title, text, plain)] = bn.REPORTS
    assert where is view and title == plugin.MENU and "| Functions tagged \"Rust Origin\" | 6 |" in text
    assert "| --- |" not in plain
    assert task.progress_history[-1].startswith(plugin.MENU)
    assert id(view) not in plugin._RUNNING


def test_recover_all_skips_non_rust_views(registered):
    view = Builder().view(bn)
    task = plugin.recover_all(view)
    assert task.outcome == "skipped" and view.undo_groups == 0
    assert any("not detected as Rust" in text for level, text, _ in bn.LOG if level == "warn")
    assert "not detected as Rust" in bn.REPORTS[0][2]
    bn.Settings().set_bool("rust_recover.requireDetection", False)
    assert plugin.recover_all(view).outcome == "done" and view.undo_groups == 1


def test_report_and_first_party_change_nothing(registered):
    view = _view()
    assert plugin.show_report_command(view).outcome == "done"
    assert plugin.first_party_command(view).outcome == "done"
    assert view.mutations == []
    assert bn.REPORTS[1][1].endswith("first-party functions") and "## src/main.rs" in bn.REPORTS[1][2]


def test_export_json(registered, tmp_path):
    view = _view()
    target = tmp_path / "out.json"
    bn.queue_response("get_save_filename_input", str(target).encode())
    task = plugin.export_command(view)
    assert task.outcome == "done" and view.mutations == []
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["format"] == "rust-recover" and data["rustc"]["version"] == "1.75.0"
    bn.queue_response("get_save_filename_input", "  ")
    assert plugin.export_command(view) is None
    assert plugin.export_command(view) is None  # no answer: cancelled


def test_remove_command(registered):
    view = _view()
    plugin.recover_all(view)
    task = plugin.remove_command(view)
    assert task.outcome == "done" and task.summary.tags == 6 and not view.data_vars


def test_cancelled_tasks(registered, monkeypatch):
    view = _view()
    monkeypatch.setattr(plugin.RustTask, "_cancelled", lambda self: True)
    assert plugin.recover_all(view).outcome == "cancelled"
    monkeypatch.setattr(adapter, "analyze", lambda *a, **k: _real_analysis(view))
    monkeypatch.setattr(adapter, "CHECK_EVERY", 1)
    assert plugin.recover_all(view).outcome == "cancelled" and view.data_vars == {}
    assert plugin.remove_command(view).outcome == "cancelled"


_ORIGINAL_ANALYZE = adapter.analyze


def _real_analysis(view):
    return _ORIGINAL_ANALYZE(view)


def test_failures_are_reported(registered, monkeypatch):
    view = _view()

    def parse_error(*args, **kwargs):
        raise ParseError("broken image")
    monkeypatch.setattr(adapter, "analyze", parse_error)
    task = plugin.show_report_command(view)
    assert task.outcome == "failed" and task.error == "broken image"
    assert "The command failed: broken image" in bn.MESSAGES[-1][1]

    def crash(*args, **kwargs):
        raise KeyError("x")
    monkeypatch.setattr(adapter, "analyze", crash)
    task = plugin.show_report_command(view)
    assert task.outcome == "failed" and task.error.startswith("KeyError")
    assert id(view) not in plugin._RUNNING


def test_one_command_per_view(registered, monkeypatch):
    view = _view()
    plugin._RUNNING.add(id(view))
    assert plugin.recover_all(view) is None
    assert any("already running" in text for _, text, _ in bn.LOG)
    plugin._RUNNING.clear()

    def boom(self):
        raise RuntimeError("thread")
    monkeypatch.setattr(plugin.RustTask, "start", boom)
    with pytest.raises(RuntimeError):
        plugin.recover_all(view)
    assert id(view) not in plugin._RUNNING


def test_validity_check():
    class Broken:
        @property
        def start(self):
            raise RuntimeError("closed")
    assert plugin._is_valid(_view()) and not plugin._is_valid(None) and not plugin._is_valid(Broken())


def test_export_logs_omitted_strings(registered, tmp_path, monkeypatch):
    from rust_recover.core import report as report_module
    monkeypatch.setattr(report_module, "MAX_EXPORT_TEXT", 1)
    view = _view()
    target = tmp_path / "out.json"
    bn.queue_response("get_save_filename_input", str(target).encode())
    assert plugin.export_command(view).outcome == "done"
    data = json.loads(target.read_text(encoding="utf-8"))
    omitted = data["strings"]["omitted_from_export"]
    assert omitted > 0
    assert any(level == "warn" and f"{omitted} string slices were left out" in text for level, text, _ in bn.LOG)


@pytest.mark.parametrize("target", ["show_report", "markdown"])
@pytest.mark.parametrize("message_box_fails", [False, True])
def test_report_failure_after_apply_is_a_warning_not_a_failure(registered, monkeypatch, target, message_box_fails):
    """Fault injection: every step after apply_plan committed raises; the outcome stays done."""
    view = _view()

    def boom(*args, **kwargs):
        raise RuntimeError("inj")
    monkeypatch.setattr(adapter if target == "show_report" else plugin, target, boom)
    if message_box_fails:
        monkeypatch.setattr(bn, "show_message_box", boom)
    task = plugin.recover_all(view)
    assert task.outcome == "done" and task.error is None
    assert task.summary.tags == 6 and view.undo_groups == 1 and view.data_vars
    assert task.warning.startswith("Every change was applied (one undo step)") and "RuntimeError: inj" in task.warning
    warnings = [text for level, text, _ in bn.LOG if level == "warn"]
    assert any(w.startswith("Every change was applied") for w in warnings)
    assert any(text.startswith("applied: ") for level, text, _ in bn.LOG if level == "info")
    assert not any("The command failed" in m[1] for m in bn.MESSAGES)
    if message_box_fails:
        assert any(w.startswith("could not show the warning") for w in warnings)
    else:
        assert bn.MESSAGES[-1][1] == task.warning and bn.MESSAGES[-1][3] == bn.MessageBoxIcon.WarningIcon
    assert id(view) not in plugin._RUNNING


def test_report_failure_without_changes_is_still_a_failure(registered, monkeypatch):
    view = _view()
    monkeypatch.setattr(adapter, "show_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("inj")))
    task = plugin.show_report_command(view)
    assert task.outcome == "failed" and task.error == "RuntimeError: inj" and task.warning is None


def test_cancel_during_the_report_after_apply_propagates(registered, monkeypatch):
    from rust_recover.core.errors import Cancelled
    view = _view()
    monkeypatch.setattr(adapter, "show_report", lambda *a, **k: (_ for _ in ()).throw(Cancelled("c")))
    assert plugin.recover_all(view).outcome == "cancelled"
