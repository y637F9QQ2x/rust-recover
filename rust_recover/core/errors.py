"""The only exceptions the core raises, and the helpers every bounded loop and public entry point go through.

:class:`Poller` is the one way a loop polls cancellation; :func:`sorted_polled` is the one way potentially large
input is sorted (no single C-level sort that cannot be cancelled); :func:`cap_text` is the one way a cap that cut a
result is worded, so every such warning says "at least N"; :func:`checked` is the one way a public core
function turns a malformed model input into :class:`ParseError`.
"""

from __future__ import annotations

import functools
import heapq


class RustRecoverError(Exception):
    """Base class of every error the core raises on purpose."""


class ParseError(RustRecoverError):
    """Input bytes or an input model are malformed or out of bounds."""


class Cancelled(RustRecoverError):
    """The caller asked to stop (its ``cancelled`` callback returned True)."""


#: Iterations between two cancellation checks of a :class:`Poller` (the default).
POLL_EVERY = 4096

#: What a malformed model input (a wrong type, a short tuple, a bad number) raises inside the core; each is
#: turned into :class:`ParseError` by :func:`checked`.
MODEL_ERRORS = (TypeError, ValueError, IndexError, KeyError, AttributeError, OverflowError, RecursionError)


def checked(fn):
    """Decorate a public core function so a malformed input raises :class:`ParseError` and nothing else.

    :class:`RustRecoverError` (including :class:`Cancelled`) passes through unchanged.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except RustRecoverError:
            raise
        except MODEL_ERRORS as exc:
            raise ParseError(f"{fn.__name__}: malformed input ({type(exc).__name__}: {exc})") from exc
    wrapper.checked = True  # type: ignore[attr-defined]
    return wrapper


class Poller:
    """Polls a ``cancelled`` callback on the first call and then every ``every`` calls.

    The one helper the core loops use so that a cancel request is honored within a bounded number of
    iterations; :class:`Cancelled` is raised with ``message``.
    """

    __slots__ = ("cancelled", "every", "message", "calls")

    def __init__(self, cancelled, every: int = POLL_EVERY, message: str = "cancelled") -> None:
        if not isinstance(every, int) or isinstance(every, bool) or every < 1:
            raise ParseError("every must be a positive integer")
        self.cancelled = cancelled
        self.every = every
        self.message = message
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        if self.cancelled is not None and (self.calls - 1) % self.every == 0 and self.cancelled():
            raise Cancelled(self.message)

    def check(self) -> None:
        """Poll now, whatever the count (at a phase boundary)."""
        if self.cancelled is not None and self.cancelled():
            raise Cancelled(self.message)

    def each(self, items):
        """Yield every item of ``items``, polling before each one."""
        for item in items:
            self()
            yield item


#: Items sorted by one C-level ``sorted`` call at most (see :func:`sorted_polled`).
SORT_RUN = 1 << 16


@checked
def sorted_polled(items, key=None, *, cancelled=None, poll: "Poller | None" = None, run=None) -> list:
    """``sorted(items, key=key)`` with cancellation polled throughout: the one sort of potentially large input.

    One ``sorted`` (or ``list.sort``) call over millions of items is a C-level call that never polls (seconds
    for two million items with a Python key), so the items are sorted in runs of ``run`` (default
    :data:`SORT_RUN`; each a short C-level call, polled between runs) and the runs are merged by
    :func:`heapq.merge`, polled per item: ``O(n log n)`` overall and stable, so the result equals ``sorted``.
    ``poll`` (a :class:`Poller`) is used when given, else one is made from ``cancelled``.
    """
    poll = poll if poll is not None else Poller(cancelled, message="cancelled while sorting")
    run = SORT_RUN if run is None else run
    if not isinstance(run, int) or isinstance(run, bool) or run < 1:
        raise ParseError("run must be a positive integer")
    items = items if isinstance(items, list) else list(poll.each(items))
    runs = []
    for start in range(0, len(items), run):
        poll.check()
        runs.append(sorted(items[start:start + run], key=key))
    if len(runs) <= 1:
        return runs[0] if runs else []
    return list(poll.each(heapq.merge(*runs, key=key)))


def at_least(count: int, capped: bool) -> str:
    """``count`` as report text: ``"at least N"`` when a cap or a failed read may have cut it."""
    return f"at least {count}" if capped else str(count)


def cap_text(what: str, cap, count: int, unit: str, consequence: str = "") -> str:
    """The warning of a cap that cut a result: ``"<what> stopped at its cap of <cap>: at least <count> <unit>"``.

    Every cap of the plugin that drops data is worded by this function (the adapter logs it at warn level
    and lists it in the report), so the lower bound is never left out.
    """
    text = f"{what} stopped at its cap of {cap}: at least {count} {unit}".rstrip()
    return f"{text}; {consequence}" if consequence else text
