"""Match ``core::panic::Location`` records: a ``&str`` file path followed by a ``u32`` line and a ``u32`` column.

The layout follows the public Rust core library sources (``library/core/src/
panic/location.rs``): ``file: &str, line: u32, col: u32``, pointer aligned,
``2 * pointer size + 8`` bytes.  The file must be a ``.rs`` path, and the line
and column at least 1 (both are 1-based) and within sane bounds.

A ``.rs`` ``&str`` followed by a pointer is not a location even when the
pointer's halves pass the bounds (on a 64-bit image based at ``0x1_0000_0000``
a pointer reads as column 1 and a line that is its offset; on a 32-bit image
the pointer itself is the line).  So the 8 line and column bytes are read once
more as data (:func:`pointer_like`): every pointer-sized word among them (one
word on 64-bit images, the line and the column on 32-bit images) that points
into a data region of the image (:meth:`Image.is_mapped`), an accepted ``&str``
pair that starts at any pointer-aligned slot among them, or the text bytes of
any accepted slice that overlap them make the record ambiguous.  Each of these
is another reading of the same bytes, so taking the record as well would let
two overlapping facts stand.  (A genuine location whose line or column, read as
an address, falls inside a data region is then counted as ambiguous too:
possible on 32-bit images based near 0, such as firmware with flash at 0.)  An
ambiguous record is not reported as a location; it is counted (``ambiguous``)
so the report can say so.

Provenance: ``PanicLocation.static`` is True only when the whole record lies in data that cannot change at
run time (:meth:`Image.is_static`).  A record in writable data holds initial values only; it is reported,
and every renderer marks it through :func:`.provenance.qualify`.  ``PanicLocation.ambiguous`` is True when its
file field is a ``&str`` pair kept only by a tie rule (``RustStr.ambiguous``): the record is reported, but
:meth:`PanicLocation.rendered` carries the ``(ambiguous: ...)`` note and it is never applied as a fact
(:meth:`PanicLocation.certain`).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from .errors import ParseError, Poller, checked, sorted_polled
from .image import Image
from .provenance import certain, pair_ambiguity, qualify
from .strslice import ScanResult

#: Largest accepted line and column numbers.
MAX_LINE = 10_000_000
MAX_COLUMN = 100_000

CancelCheck = Optional[Callable[[], bool]]


@dataclass(frozen=True, slots=True)
class PanicLocation:
    address: int
    file: str
    line: int
    column: int
    file_address: int
    #: The record lies in data that cannot change at run time (see the module notes).
    static: bool = True
    #: Its file field is a ``&str`` pair kept only by a tie rule (see the module notes).
    ambiguous: bool = False

    @property
    def certain(self) -> bool:
        """Static and not ambiguous (:func:`.provenance.certain`): only then is the record a fact."""
        return certain(self.static, self.ambiguous)

    def ambiguity(self) -> str:
        """The text of the ambiguity note (empty when the file field is not ambiguous)."""
        return pair_ambiguity(self.ambiguous)

    def text(self) -> str:
        """``file:line:column`` as a fact (use :meth:`rendered` wherever it is shown to the user)."""
        return f"{self.file}:{self.line}:{self.column}"

    def rendered(self) -> str:
        """:meth:`text` with its provenance (:func:`.provenance.qualify`)."""
        return qualify(self.text(), self.static, self.ambiguity())


@dataclass(frozen=True)
class LocationResult:
    locations: Tuple[PanicLocation, ...] = ()
    capped: bool = False
    by_address: dict = field(default_factory=dict, compare=False, repr=False)
    #: ``.rs`` slices whose line and column bytes also read as a pointer, an accepted pair or text: not reported.
    ambiguous: int = 0

    def at(self, address: int) -> Optional[PanicLocation]:
        return self.by_address.get(address)


def record_size(pointer_size: int) -> int:
    return 2 * pointer_size + 8


#: Bytes of the line and column fields that follow the ``file`` pair of a record.
LINE_COLUMN_BYTES = 8

#: ``(starts, ends)`` of the merged byte ranges of every accepted slice's text, sorted (see :func:`text_cover`).
TextCover = Tuple[List[int], List[int]]


@checked
def text_cover(strings: ScanResult, *, cancelled: CancelCheck = None, poll: Optional[Poller] = None) -> TextCover:
    """The merged byte ranges of the text of every slice in ``strings`` (polled: one sort, one linear pass).

    ``poll`` (a :class:`~.errors.Poller`) is used when given, else one is made from ``cancelled``.
    """
    poll = poll if poll is not None else Poller(cancelled, message="cancelled while matching panic locations")
    ranges = sorted_polled([(s.target, s.target + s.length) for s in poll.each(strings.strings) if s.length > 0],
                           poll=poll)
    starts: List[int] = []
    ends: List[int] = []
    for start, end in poll.each(ranges):
        if ends and start <= ends[-1]:
            ends[-1] = max(ends[-1], end)
        else:
            starts.append(start)
            ends.append(end)
    return starts, ends


def _covers(cover: TextCover, address: int, length: int) -> bool:
    """Some text byte of ``cover`` lies in ``[address, address + length)``."""
    starts, ends = cover
    index = bisect.bisect_left(starts, address + length) - 1
    return index >= 0 and ends[index] > address


def pointer_like(image: Image, strings: ScanResult, address: int, cover: Optional[TextCover] = None, *,
                 cancelled: CancelCheck = None) -> bool:
    """True when the line and column bytes at ``address`` may be read another way (see the module notes).

    Every pointer-aligned slot among the :data:`LINE_COLUMN_BYTES` bytes is tested: an accepted pair that
    starts there, or a pointer-sized word there that points into a data region; then any accepted slice whose
    text overlaps the bytes.  ``cover`` is :func:`text_cover` of ``strings`` (computed here, polling ``cancelled``,
    when not given; :func:`match_locations` computes it once for all records).
    """
    ps = image.pointer_size
    for offset in range(0, LINE_COLUMN_BYTES, ps):
        if strings.at(address + offset) is not None:
            return True
        span = image.span(address + offset, ps)
        if span is not None and image.is_mapped(image.reader(span[0]).uint(span[1], ps)):
            return True
    if cover is None:
        cover = text_cover(strings, cancelled=cancelled)
    return _covers(cover, address, LINE_COLUMN_BYTES)


@checked
def match_locations(image: Image, strings: ScanResult, *, max_results: int = 100_000,
                    cancelled: CancelCheck = None) -> LocationResult:
    """The panic locations among the ``&str`` slices of ``strings`` (each slice is the ``file`` field)."""
    if not isinstance(image, Image) or not isinstance(strings, ScanResult):
        raise ParseError("match_locations needs an Image and a ScanResult")
    if not isinstance(max_results, int) or max_results < 0:
        raise ParseError("max_results must be a non-negative integer")
    ps = image.pointer_size
    found: List[PanicLocation] = []
    capped = False
    ambiguous = 0
    poll = Poller(cancelled, message="cancelled while matching panic locations")
    cover = text_cover(strings, poll=poll)
    for item in poll.each(strings.strings):
        if not strings.is_source_path(item):
            continue
        # read across a region boundary too (regions split where the kind or the section name changes): the
        # record's static flag below is the weakest of every region holding it (Image.is_static)
        fields = image.read_across(item.address + 2 * ps, 8)
        if fields is None:
            continue
        order = "little" if image.little_endian else "big"
        line = int.from_bytes(fields[0][:4], order)
        column = int.from_bytes(fields[0][4:], order)
        if not 1 <= line <= MAX_LINE or not 1 <= column <= MAX_COLUMN:
            continue
        if pointer_like(image, strings, item.address + 2 * ps, cover):
            ambiguous += 1
            continue
        if len(found) >= max_results:
            capped = True
            break
        found.append(PanicLocation(item.address, item.text, line, column, item.target,
                                   item.static and image.is_static(item.address, record_size(ps)),
                                   item.ambiguous))
    return LocationResult(tuple(found), capped, {loc.address: loc for loc in found}, ambiguous)
