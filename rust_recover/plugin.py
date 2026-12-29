"""Plugin registration (commands, settings) and the background tasks behind the commands."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Set, Tuple

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import Cancelled, RustRecoverError
from .core.plan import PlanOptions
from .core.report import encode, first_party_markdown, markdown, plain_text, summary_line, to_json
from .core.strslice import MAX_LENGTH_LIMIT, ScanOptions

__all__ = ["COMMANDS", "MENU", "SETTINGS", "SETTINGS_GROUP", "Options", "RustTask", "register"]

MENU = "Rust Metadata Recover"
SETTINGS_GROUP = "rust_recover"

_REGISTERED = False
_RUNNING: Set[int] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("defineStrings", {
        "title": "Define string slices",
        "type": "boolean",
        "default": True,
        "description": "Type every recovered &str pair as RustStr and its bytes as a char array.",
    }),
    ("definePanicLocations", {
        "title": "Define panic locations",
        "type": "boolean",
        "default": True,
        "description": "Type every recovered core::panic::Location record as RustLocation.",
    }),
    ("commentPanicSites", {
        "title": "Comment panic sites",
        "type": "boolean",
        "default": True,
        "description": "Add a 'panic at file:line:col' comment at every instruction that refers to a panic location.",
    }),
    ("commentStrings", {
        "title": "Comment string slices",
        "type": "boolean",
        "default": False,
        "description": "Add a comment with the length and the start of the text at every &str pair.",
    }),
    ("tagFunctions", {
        "title": "Tag function origins",
        "type": "boolean",
        "default": True,
        "description": ("Tag functions with their origin (std, crate@version or first-party) as found from the panic "
                        "locations they refer to, using the 'Rust Origin' tag type."),
    }),
    ("requireDetection", {
        "title": "Only change Rust binaries",
        "type": "boolean",
        "default": True,
        "description": ("Change a view only when it is detected as Rust with medium or high confidence. The reports "
                        "are shown either way."),
    }),
    ("minStringLength", {
        "title": "Minimum string length",
        "type": "number",
        "default": 2,
        "minValue": 1,
        "maxValue": 4096,
        "description": "Shortest &str (in bytes) that is recovered.",
    }),
    ("maxStringLength", {
        "title": "Maximum string length",
        "type": "number",
        "default": 4096,
        "minValue": 1,
        "maxValue": MAX_LENGTH_LIMIT,
        "description": "Longest &str (in bytes) that is recovered.",
    }),
    ("maxStrings", {
        "title": "Maximum string slices",
        "type": "number",
        "default": 200000,
        "minValue": 0,
        "maxValue": 5000000,
        "description": ("Stop the &str scan after this many slices; a cut is logged and reported. 0 turns the scan "
                        "off, and with it panic locations, crates, comments and function origins."),
    }),
    ("voteDepth", {
        "title": "Caller vote depth",
        "type": "number",
        "default": 2,
        "minValue": 0,
        "maxValue": 16,
        "description": ("How many call levels below labelled functions the caller vote reaches (0 disables it). A "
                        "function without evidence gets a label when all of its callers carry the same label."),
    }),
    ("voteMaxFunctions", {
        "title": "Caller vote maximum functions",
        "type": "number",
        "default": 10000,
        "minValue": 0,
        "maxValue": 1000000,
        "description": "Most functions the caller vote labels (it reads the callers of at most 4 times as many "
                       "candidates); a cut is logged and reported.",
    }),
    ("voteMaxCallers", {
        "title": "Caller vote maximum callers",
        "type": "number",
        "default": 32,
        "minValue": 1,
        "maxValue": 1024,
        "description": ("Functions with more callers than this (or more than 64 times as many caller references) are "
                        "not labelled by the vote."),
    }),
)


def _warn(text: str) -> None:
    """Log one cap of a report table at warn level (every cap that drops rows says "at least N")."""
    adapter.log("warn", text)


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_one(settings, name: str, props: dict) -> None:
    if not settings.register_setting(_key(name), json.dumps(props)) and not settings.contains(_key(name)):
        adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


def _register_settings() -> None:
    """Register the group and every setting, each through :func:`adapter.guarded` (one failure skips one)."""
    settings = adapter.guarded("the settings", bn.Settings)
    if settings is None:
        return
    adapter.guarded(f"the settings group {SETTINGS_GROUP}", lambda: settings.register_group(SETTINGS_GROUP, MENU))
    for name, props in SETTINGS:
        adapter.guarded(f"the setting {_key(name)} (its default is used)", _register_one, settings, name, props)


@dataclass(frozen=True)
class Options:
    define_strings: bool = True
    define_panic_locations: bool = True
    comment_panic_sites: bool = True
    comment_strings: bool = False
    tag_functions: bool = True
    require_detection: bool = True
    min_string_length: int = 2
    max_string_length: int = 4096
    max_strings: int = 200000
    vote_depth: int = 2
    vote_max_functions: int = 10000
    vote_max_callers: int = 32

    @classmethod
    def from_settings(cls, bv: Any = None) -> "Options":
        """The settings of ``bv``; a setting that cannot be read (or the settings store) takes its default."""
        settings = adapter.guarded("the settings (every default is used)", bn.Settings)
        values = {}
        for name, props in SETTINGS:
            value = props["default"] if settings is None else adapter.guarded(
                f"the setting {_key(name)} (its default is used)",
                lambda n=name, kind=props["type"]: (settings.get_bool if kind == "boolean" else settings.get_integer)(
                    _key(n), bv), default=props["default"])
            if props["type"] == "number":
                value = min(max(int(value), int(props["minValue"])), int(props["maxValue"]))
            values[name] = value
        minimum = values["minStringLength"]
        return cls(bool(values["defineStrings"]), bool(values["definePanicLocations"]),
                   bool(values["commentPanicSites"]), bool(values["commentStrings"]), bool(values["tagFunctions"]),
                   bool(values["requireDetection"]), minimum, max(minimum, values["maxStringLength"]),
                   values["maxStrings"], values["voteDepth"], values["voteMaxFunctions"], values["voteMaxCallers"])

    def analyze_options(self) -> adapter.AnalyzeOptions:
        return adapter.AnalyzeOptions(ScanOptions(self.min_string_length, self.max_string_length, self.max_strings),
                                      vote_depth=self.vote_depth, vote_max_functions=self.vote_max_functions,
                                      vote_max_callers=self.vote_max_callers)

    def plan_options(self) -> PlanOptions:
        return PlanOptions(self.define_strings, self.define_panic_locations, self.comment_panic_sites,
                           self.comment_strings, self.tag_functions)


MODE_APPLY = "apply"
MODE_REPORT = "report"
MODE_FIRST_PARTY = "first-party"
MODE_EXPORT = "export"
MODE_REMOVE = "remove"


class RustTask(bn.BackgroundTaskThread):
    """One command off the UI thread with progress; cancellable from Binary Ninja's task list.

    ``outcome`` is ``"done"``, ``"cancelled"``, ``"skipped"`` (not Rust) or ``"failed"``.
    """

    def __init__(self, bv: Any, mode: str, options: Optional[Options] = None, path: Optional[str] = None) -> None:
        bn.BackgroundTaskThread.__init__(self, f"{MENU}: starting...", True)
        self.bv = bv
        self.mode = mode
        self.options = options or Options()
        self.path = path
        self.analysis = None
        self.summary = None
        self.outcome: Optional[str] = None
        self.error: Optional[str] = None
        #: A step after the changes were committed failed (the changes stand; see :meth:`_after_commit`).
        self.warning: Optional[str] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
            if self.outcome is None:
                self.outcome = "done"
        except Cancelled:
            self.outcome = "cancelled"
            adapter.log("info", "cancelled")
        except (RustRecoverError, OSError) as exc:
            self._fail(str(exc))
        except Exception as exc:  # noqa: BLE001 - never let the worker thread die silently
            self._fail(f"{type(exc).__name__}: {exc}")
        finally:
            with _RUNNING_LOCK:
                _RUNNING.discard(id(self.bv))

    def _fail(self, text: str) -> None:
        self.outcome = "failed"
        self.error = text
        adapter.log("error", f"{self.mode} failed: {text}")
        # a failing message box must not escape the worker thread (the failure is already logged above)
        adapter.guarded("show the error", lambda: adapter.show_message(MENU, f"The command failed: {text}", error=True),
                        on_failure=lambda _w, shown: adapter.log(
                            "warn", f"could not show the error: {type(shown).__name__}: {shown}"))

    def _run(self) -> None:
        if self.mode == MODE_REMOVE:
            summary = adapter.remove_annotations(self.bv, progress=self._progress, cancelled=self._cancelled)
            self.summary = summary
            if summary.cancelled:
                raise Cancelled("cancelled while removing")
            adapter.log("info", "removed: " + ", ".join(f"{label}: {value}" for label, value in summary.rows()))
            return
        analysis = adapter.analyze(self.bv, self.options.analyze_options(), progress=self._progress,
                                   cancelled=self._cancelled)
        self.analysis = analysis
        adapter.log("info", summary_line(analysis))
        applied = ()
        if self.mode == MODE_APPLY:
            if self.options.require_detection and not analysis.detection.is_rust:
                self.outcome = "skipped"
                adapter.log("warn", f"the view is not detected as Rust (confidence {analysis.detection.confidence}); "
                                    "nothing was changed (see the requireDetection setting)")
            else:
                self._progress("applying")
                plan = adapter.plan_for(analysis, self.options.plan_options(), cancelled=self._cancelled)
                summary = adapter.apply_plan(self.bv, plan, progress=self._progress, cancelled=self._cancelled)
                self.summary = summary
                if summary.cancelled:
                    raise Cancelled("cancelled while applying")
                applied = tuple(summary.rows())
        if self.mode == MODE_EXPORT:
            data = to_json(analysis, cancelled=self._cancelled)
            # every cut of the export (string text and list sizes) is one warning worded by cap_text ("at least N")
            for text in data["export_warnings"]:  # type: ignore[attr-defined]
                adapter.log("warn", str(text))
            adapter.write_text(str(self.path), encode(data, cancelled=self._cancelled))
            adapter.log("info", f"exported to {self.path}")
            return
        if self.mode == MODE_FIRST_PARTY:
            text = first_party_markdown(analysis, cancelled=self._cancelled, warn=_warn)
            adapter.show_report(self.bv, f"{MENU}: first-party functions", text, plain_text(text))
            return
        if self.mode == MODE_APPLY and applied:
            adapter.log("info", "applied: " + ", ".join(f"{label}: {value}" for label, value in applied))
            self._after_commit("show the report", self._show_report, analysis, applied)
            return
        self._show_report(analysis, applied)

    def _show_report(self, analysis: Any, applied: Sequence[Tuple[str, str]]) -> None:
        text = markdown(analysis, applied, cancelled=self._cancelled, warn=_warn)
        adapter.show_report(self.bv, MENU, text, plain_text(text))

    def _after_commit(self, what: str, fn: Callable[..., None], *args: Any) -> None:
        """Run a step that follows a committed change: its failure must not report the command as failed.

        The changes are already in the view (one undo step), so a failure here is a warning that says so;
        the command's outcome stays ``done``.  Cancellation still propagates.
        """
        def failed(_what: str, exc: Exception) -> None:
            text = (f"Every change was applied (one undo step), but the command could not {what}: "
                    f"{type(exc).__name__}: {exc}")
            self.warning = text
            adapter.log("warn", text)
            adapter.guarded("show the warning", lambda: adapter.show_message(MENU, text, warning=True),
                            on_failure=lambda _w, shown: adapter.log(
                                "warn", f"could not show the warning: {type(shown).__name__}: {shown}"))
        adapter.guarded(what, fn, *args, on_failure=failed)


def _launch(bv: Any, mode: str, path: Optional[str] = None) -> Optional[RustTask]:
    with _RUNNING_LOCK:
        if id(bv) in _RUNNING:
            adapter.log("warn", "a command is already running on this view; wait for it to finish")
            return None
        _RUNNING.add(id(bv))
    try:
        task = RustTask(bv, mode, Options.from_settings(bv), path)
        task.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(id(bv))
        raise
    return task


def recover_all(bv: Any) -> Optional[RustTask]:
    return _launch(bv, MODE_APPLY)


def show_report_command(bv: Any) -> Optional[RustTask]:
    return _launch(bv, MODE_REPORT)


def first_party_command(bv: Any) -> Optional[RustTask]:
    return _launch(bv, MODE_FIRST_PARTY)


def _path(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    text = str(value).strip()
    return text or None


def export_command(bv: Any) -> Optional[RustTask]:
    path = _path(bn.get_save_filename_input("Export Rust metadata", "*.json", "rust-recover.json"))
    if path is None:
        return None
    return _launch(bv, MODE_EXPORT, path)


def remove_command(bv: Any) -> Optional[RustTask]:
    return _launch(bv, MODE_REMOVE)


def _is_valid(bv: Any) -> bool:
    """Whether the commands apply to ``bv``; a view whose start cannot be read is not usable (logged at debug
    level only: Binary Ninja asks this for every menu refresh)."""
    return bool(adapter.guarded("the view's start", lambda: bv is not None and getattr(bv, "start", None) is not None,
                                default=False, on_failure=lambda what, exc: adapter.log(
                                    "debug", f"reading {what} failed: {type(exc).__name__}: {exc}")))


COMMANDS: Tuple[Tuple[str, str, Callable[[Any], Any]], ...] = (
    ("Recover All", "Define string slices and panic locations, comment panic sites and tag function origins.",
     recover_all),
    ("Show Report", "Show the toolchain, crates and findings without changing the view.", show_report_command),
    ("Show First-Party Functions", "List the functions labelled first-party, grouped by source file.",
     first_party_command),
    ("Export JSON...", "Write the toolchain, crates, strings, panic locations and function origins as JSON.",
     export_command),
    ("Remove Annotations", "Remove the data variables, comments and tags this plugin added (one undo step).",
     remove_command),
)


def register() -> bool:
    """Register settings and commands once; later calls return False and do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _register_settings()
    for name, description, action in COMMANDS:
        adapter.guarded(f"the command {name} (it is not registered)",
                        lambda n=name, d=description, a=action: bn.PluginCommand.register(f"{MENU}\\{n}", d, a,
                                                                                         _is_valid))
    _REGISTERED = True
    return True
