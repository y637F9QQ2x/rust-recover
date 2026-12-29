"""Graceful per-element degradation, asserted globally.

Every Binary Ninja object the plugin touches is wrapped in a proxy that counts each access (attribute read,
method call, iteration step, ``str``/``int``/``len``, context manager enter and exit).  A first run counts the
accesses of a flow; then the flow is run once per access with exactly that access raising.  Every run must
finish (no exception escapes, nothing is cancelled or reverted) and must report the failure at warn level.
So no access can be added later without going through ``bn_adapter.guarded``: an unguarded one fails here.
"""

from __future__ import annotations

import collections.abc
import enum
import inspect

import binaryninja as bn
import pytest

from rust_recover import bn_adapter as adapter
from rust_recover import plugin
from rust_recover.core.plan import PREFIX, PlanOptions
from rustimage import sample

_PLAIN = (int, float, str, bytes, bytearray, bool, type(None), enum.Enum)


class Faults:
    """Counts accesses; the ``fail_at``-th one raises (``None``: none does)."""

    def __init__(self, fail_at=None) -> None:
        self.count = 0
        self.fail_at = fail_at
        self.fired = None

    def tick(self, what: str) -> None:
        self.count += 1
        if self.count == self.fail_at:
            self.fired = what
            raise RuntimeError(f"injected at access {self.count} ({what})")


class Proxy:
    __slots__ = ("_target", "_faults", "_path")

    def __init__(self, target, faults, path) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_faults", faults)
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name):
        self._faults.tick(f"{self._path}.{name}")
        return wrap(getattr(self._target, name), self._faults, f"{self._path}.{name}")

    def __setattr__(self, name, value):
        self._faults.tick(f"{self._path}.{name}=")
        setattr(self._target, name, unwrap(value))

    def __call__(self, *args, **kwargs):
        self._faults.tick(f"{self._path}()")
        return wrap(self._target(*unwrap(args), **unwrap(kwargs)), self._faults, f"{self._path}()")

    def __iter__(self):
        self._faults.tick(f"iter({self._path})")
        return _iterate(iter(self._target), self._faults, self._path)

    def __len__(self):
        self._faults.tick(f"len({self._path})")
        return len(self._target)

    def __str__(self):
        self._faults.tick(f"str({self._path})")
        return str(self._target)

    def __int__(self):
        self._faults.tick(f"int({self._path})")
        return int(self._target)

    __index__ = __int__

    def __enter__(self):
        self._faults.tick(f"{self._path}.__enter__")
        return wrap(self._target.__enter__(), self._faults, f"{self._path}.__enter__")

    def __exit__(self, *exc):
        self._faults.tick(f"{self._path}.__exit__")
        return self._target.__exit__(*exc)

    def __eq__(self, other):
        return self._target == unwrap(other)

    def __hash__(self):
        return hash(self._target)

    def __bool__(self):
        return bool(self._target)

    def __repr__(self):
        return f"Proxy({self._target!r})"


def unwrap(value):
    if isinstance(value, Proxy):
        return object.__getattribute__(value, "_target")
    if isinstance(value, list):
        return [unwrap(v) for v in value]
    if isinstance(value, tuple):
        return tuple(unwrap(v) for v in value)
    if isinstance(value, dict):
        return {unwrap(k): unwrap(v) for k, v in value.items()}
    return value


def _iterate(iterator, faults, path):
    for item in iterator:
        faults.tick(f"next({path})")
        yield wrap(item, faults, f"{path}[]")


def wrap(value, faults, path):
    if isinstance(value, (_PLAIN, Proxy)):
        return value
    if isinstance(value, list):
        return [wrap(v, faults, f"{path}[]") for v in value]
    if isinstance(value, tuple):
        return tuple(wrap(v, faults, f"{path}[]") for v in value)
    if isinstance(value, dict):
        return {k: wrap(v, faults, f"{path}[{k!r}]") for k, v in value.items()}
    if isinstance(value, collections.abc.Iterator) and not hasattr(value, "__enter__"):
        return _iterate(value, faults, path)
    if inspect.ismethod(value) or inspect.isfunction(value):
        def call(*args, **kwargs):
            faults.tick(f"{path}()")
            return wrap(value(*unwrap(args), **unwrap(kwargs)), faults, f"{path}()")
        return call
    return Proxy(value, faults, path)


def _warned_injection() -> bool:
    return any(level == "warn" and "injected" in text for level, text, _ in bn.LOG)


def _run_every_fault(flow, check):
    """Run ``flow(faults)`` once per access with that access raising; ``check(result)`` after each run."""
    counting = Faults()
    check(flow(counting), counting)
    total = counting.count
    assert total > 20, "the proxy saw too few accesses: it is not wrapping the view"
    for index in range(1, total + 1):
        bn.LOG.clear()
        faults = Faults(index)
        result = flow(faults)  # must never raise
        if faults.fired is None:
            continue  # the access order changed after an earlier answer: nothing to check
        assert _warned_injection(), f"access {index} ({faults.fired}) failed without a warn-level report"
        check(result, faults)
    return total


def test_every_access_of_the_analysis_may_fail():
    def flow(faults):
        view = sample(bn)[1]["view"]
        return adapter.analyze(Proxy(view, faults, "bv"))

    def check(analysis, faults):
        if faults.fired is not None:
            # the failure is named in the analysis warnings, or (a failed label read) logged
            assert analysis.warnings or _warned_injection()
    assert _run_every_fault(flow, check) > 100


def _plan():
    view = sample(bn)[1]["view"]
    return adapter.plan_for(adapter.analyze(view), PlanOptions(comment_strings=True))


def _remaining(view):
    comments = [t for t in view.comments.values() if PREFIX in t]
    for function in view.functions:
        comments += [t for t in function.comments.values() if PREFIX in t]
    tags = [f for f in view.functions if f.get_function_tags(False, adapter.TAG_TYPE)]
    return view.data_vars, comments, tags


def test_every_access_of_apply_may_fail():
    plan = _plan()

    def flow(faults):
        view = sample(bn)[1]["view"]
        return adapter.apply_plan(Proxy(view, faults, "bv"), plan)

    def check(summary, faults):
        assert not summary.cancelled and not summary.reverted
        if faults.fired is None:
            assert summary.errors == 0
    assert _run_every_fault(flow, check) > 100


def test_every_access_of_remove_may_fail_and_a_second_run_finishes_the_job():
    plan = _plan()
    views = []

    def flow(faults):
        view = sample(bn)[1]["view"]
        adapter.apply_plan(view, plan)
        views.append(view)
        return adapter.remove_annotations(Proxy(view, faults, "bv"))

    def check(summary, faults):
        assert not summary.cancelled and not summary.reverted
        view = views[-1]
        adapter.remove_annotations(view)  # the fault is gone: nothing of this plugin may be left
        assert _remaining(view) == ({}, [], [])
        assert adapter.METADATA_KEY not in view._metadata
    assert _run_every_fault(flow, check) > 50


def test_every_registration_call_may_fail(monkeypatch):
    state = {"calls": 0, "fail_at": None}

    def counted(original):
        def faulty(*args, **kwargs):
            state["calls"] += 1
            if state["calls"] == state["fail_at"]:
                raise RuntimeError("injected")
            return original(*args, **kwargs)
        return faulty
    monkeypatch.setattr(bn.PluginCommand, "register", counted(bn.PluginCommand.register))
    monkeypatch.setattr(bn.Settings, "register_setting", counted(bn.Settings.register_setting))
    monkeypatch.setattr(bn.Settings, "register_group", counted(bn.Settings.register_group))
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    assert plugin.register()
    total = state["calls"]
    assert total == 1 + len(plugin.SETTINGS) + len(plugin.COMMANDS)
    for index in range(1, total + 1):
        bn._reset_all()
        state.update(calls=0, fail_at=index)
        monkeypatch.setattr(plugin, "_REGISTERED", False)
        assert plugin.register()  # never raises; every other setting and command is still registered
        assert _warned_injection()
        assert state["calls"] == total
        assert len(bn.PluginCommand.registered) >= len(plugin.COMMANDS) - 1


# module-level Binary Ninja calls


class ModuleProxy(Proxy):
    """The ``binaryninja`` module as the adapter sees it: every module-level access (``bn.Type.array``,
    ``bn.Type.char``, ``bn.Endianness``, ...) is counted and may fail like a view access.  Logging is the
    channel that reports a failure, so ``bn.log_*`` stays the real function."""

    __slots__ = ()

    def __getattr__(self, name):
        if name.startswith("log_"):
            return getattr(object.__getattribute__(self, "_target"), name)
        return Proxy.__getattr__(self, name)


def _module_flow(monkeypatch, run):
    """``flow(faults)`` that proxies the view AND the adapter's ``bn`` module with the same fault counter."""
    def flow(faults):
        monkeypatch.setattr(adapter, "bn", ModuleProxy(bn, faults, "bn"))
        try:
            return run(faults)
        finally:
            monkeypatch.setattr(adapter, "bn", bn)
    return flow


def _module_accesses(flow):
    faults = Faults()
    flow(faults)
    return faults


def test_the_module_proxy_sees_the_module_level_calls(monkeypatch):
    plan = _plan()
    seen = []

    class Recording(Faults):
        def tick(self, what):
            seen.append(what)
            super().tick(what)
    flow = _module_flow(monkeypatch, lambda faults: adapter.apply_plan(
        Proxy(sample(bn)[1]["view"], faults, "bv"), plan))
    flow(Recording())
    assert any(what.startswith("bn.Type") for what in seen), "the harness does not reach bn.Type"


def test_every_access_of_the_analysis_and_every_module_call_may_fail(monkeypatch):
    def run(faults):
        return adapter.analyze(Proxy(sample(bn)[1]["view"], faults, "bv"))

    def check(analysis, faults):
        if faults.fired is not None:
            assert analysis.warnings or _warned_injection()
    assert _run_every_fault(_module_flow(monkeypatch, run), check) > 100


def test_every_access_of_apply_and_every_module_call_may_fail(monkeypatch):
    plan = _plan()

    def run(faults):
        return adapter.apply_plan(Proxy(sample(bn)[1]["view"], faults, "bv"), plan)

    def check(summary, faults):
        assert not summary.cancelled and not summary.reverted
        if faults.fired is None:
            assert summary.errors == 0
    assert _run_every_fault(_module_flow(monkeypatch, run), check) > 100


def test_every_module_call_of_apply_may_fail_alone(monkeypatch):
    """Only the module is proxied (the view is real): each module-level call fails once and the run goes on."""
    plan = _plan()
    applied = []

    def run(faults):
        view = sample(bn)[1]["view"]
        summary = adapter.apply_plan(view, plan)
        applied.append(summary)
        return summary

    def check(summary, faults):
        assert not summary.cancelled and not summary.reverted
        if faults.fired is not None:
            # a failed write counts as an error; a failed read (the byte order) is a warn-level line
            assert summary.errors >= 1 or _warned_injection()
            assert summary.string_bytes + summary.panic_locations > 0  # every other element is still applied
    counting = Faults()
    flow = _module_flow(monkeypatch, run)
    check(flow(counting), counting)
    assert counting.count >= 2  # bn.Type.array and bn.Type.char at least
    for index in range(1, counting.count + 1):
        bn.LOG.clear()
        faults = Faults(index)
        check(flow(faults), faults)
        assert faults.fired is None or _warned_injection()
