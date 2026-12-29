"""An abstract model of a loaded image: data regions with a kind, pointer size and byte order.

The Binary Ninja adapter builds it from the view's sections and segments; tests
build it directly.  Only data regions carry bytes: code is never read.
"""

from __future__ import annotations

import bisect
import heapq
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, List, Optional, Sequence, Tuple

from .byte_reader import ByteReader
from .errors import ParseError, Poller, checked

#: Read-only data: the only place a ``&str`` literal's bytes may live.
KIND_RODATA = "rodata"
#: Data written only by the loader's relocations and read-only afterwards (``.data.rel.ro``, ``__DATA_CONST``):
#: may hold ``&str`` pairs and panic locations, not their bytes.  Values read there are static facts.
KIND_RELRO = "relro"
#: Data writable at run time: may hold ``&str`` pairs and panic locations, not their bytes.  A value read there
#: is only the initial value, so it is rendered as uncertain (see :mod:`.provenance`).
KIND_DATA = "data"
KINDS = (KIND_RODATA, KIND_RELRO, KIND_DATA)
#: Kinds whose bytes cannot change at run time (after relocation): what is read there is a static fact.
STATIC_KINDS = frozenset({KIND_RODATA, KIND_RELRO})

#: Kinds from the least static to the most: where spans of different kinds cover the same byte, the least
#: static one holds (a byte that any span says is writable is writable).
_STRENGTH = MappingProxyType({KIND_DATA: 0, KIND_RELRO: 1, KIND_RODATA: 2})
#: Span boundaries between two cancellation checks of :func:`flatten_spans`.
FLATTEN_POLL_EVERY = 1024

#: Largest image the core accepts (the sum of all region sizes).
MAX_IMAGE_BYTES = 256 * 1024 * 1024
#: Most regions an image may have.
MAX_REGIONS = 65536


@dataclass(frozen=True)
class Region:
    """``data`` mapped at ``start``; ``kind`` is one of :data:`KINDS`."""

    start: int
    data: bytes
    name: str = ""
    kind: str = KIND_RODATA

    @property
    def end(self) -> int:
        return self.start + len(self.data)

    def __len__(self) -> int:
        return len(self.data)


class Image:
    """Sorted, non-overlapping regions plus the pointer size and byte order of the target."""

    __slots__ = ("regions", "pointer_size", "little_endian", "warnings", "_starts", "_readers")

    def __init__(self, regions: Iterable[Region], *, pointer_size: int = 8, little_endian: bool = True,
                 warnings: Sequence[str] = ()) -> None:
        if pointer_size not in (4, 8):
            raise ParseError(f"pointer size must be 4 or 8, not {pointer_size!r}")
        items = []
        total = 0
        for region in regions:
            if not isinstance(region, Region):
                raise ParseError("image regions must be Region objects")
            if not isinstance(region.start, int) or region.start < 0:
                raise ParseError(f"region {region.name!r} has an invalid start {region.start!r}")
            if not isinstance(region.data, (bytes, bytearray)):
                raise ParseError(f"region {region.name!r} has no byte data")
            if region.kind not in KINDS:
                raise ParseError(f"region {region.name!r} has an unknown kind {region.kind!r}")
            if region.end > (1 << (8 * pointer_size)):
                raise ParseError(f"region {region.name!r} ends beyond the address space")
            if not region.data:
                continue
            total += len(region.data)
            if total > MAX_IMAGE_BYTES:
                raise ParseError(f"the image is larger than {MAX_IMAGE_BYTES:#x} bytes")
            items.append(region)
            if len(items) > MAX_REGIONS:
                raise ParseError(f"more than {MAX_REGIONS} regions")
        items.sort(key=lambda r: r.start)
        for previous, current in zip(items, items[1:]):
            if current.start < previous.end:
                raise ParseError(f"regions {previous.name!r} and {current.name!r} overlap")
        self.regions: Tuple[Region, ...] = tuple(items)
        self.pointer_size = pointer_size
        self.little_endian = bool(little_endian)
        self.warnings: Tuple[str, ...] = tuple(str(w) for w in warnings)
        self._starts = tuple(r.start for r in self.regions)
        self._readers = tuple(ByteReader(r.data, little_endian=self.little_endian) for r in self.regions)

    @property
    def total_bytes(self) -> int:
        return sum(len(r.data) for r in self.regions)

    def index_at(self, address: int) -> int:
        """Index of the region containing ``address``, or -1."""
        if not isinstance(address, int):
            return -1
        index = bisect.bisect_right(self._starts, address) - 1
        if index >= 0 and address < self.regions[index].end:
            return index
        return -1

    def is_mapped(self, address: int) -> bool:
        """True when ``address`` lies in a data region (a pointer-sized word holding it may be a pointer)."""
        return self.index_at(address) >= 0

    def is_static(self, address: int, length: int = 1) -> bool:
        """True when contiguous regions hold every byte of ``[address, address + length)`` (see :meth:`read_across`)
        and none of them can change at run time: a value crossing a region boundary is as static as the weakest
        region holding it."""
        found = self.read_across(address, length)
        return found is not None and found[1] in STATIC_KINDS

    def read_across(self, address: int, length: int) -> Optional[Tuple[bytes, str]]:
        """``(bytes, kind)`` of ``[address, address + length)`` when one region, or several regions that touch, hold
        every byte; ``None`` otherwise.  ``kind`` is the least static kind of the regions holding the bytes
        (:func:`weakest_kind`), so a value read across a region boundary (regions are split where the kind or the
        section name changes) is never dropped and never more static than any byte of it."""
        if not isinstance(length, int) or length < 0:
            return None
        index = self.index_at(address)
        if index < 0:
            return None
        parts: List[bytes] = []
        kinds: List[str] = []
        position, end = address, address + length
        while True:
            region = self.regions[index]
            stop = min(end, region.end)
            parts.append(region.data[position - region.start:stop - region.start])
            kinds.append(region.kind)
            position = stop
            if position >= end:
                return b"".join(parts), weakest_kind(kinds)
            index += 1
            if index >= len(self.regions) or self.regions[index].start != position:
                return None

    def region_at(self, address: int) -> Optional[Region]:
        index = self.index_at(address)
        return self.regions[index] if index >= 0 else None

    def reader(self, index: int) -> ByteReader:
        if not 0 <= index < len(self._readers):
            raise ParseError(f"no region {index}")
        return self._readers[index]

    def span(self, address: int, length: int) -> Optional[Tuple[int, int]]:
        """``(region index, offset)`` when ``[address, address + length)`` lies inside one region."""
        if not isinstance(length, int) or length < 0:
            return None
        index = self.index_at(address)
        if index < 0 or address + length > self.regions[index].end:
            return None
        return index, address - self.regions[index].start

    @checked
    def read(self, address: int, length: int) -> bytes:
        found = self.span(address, length)
        if found is None:
            where = f"{address:#x}" if isinstance(address, int) else repr(address)
            raise ParseError(f"{length!r} bytes at {where} are not inside one region")
        index, offset = found
        return self._readers[index].bytes_at(offset, length)



@checked
def weakest_kind(kinds: Iterable[str]) -> str:
    """The least static of ``kinds`` (:data:`KIND_DATA` beats :data:`KIND_RELRO` beats :data:`KIND_RODATA`)."""
    return min(kinds, key=_STRENGTH.__getitem__)


Span = Tuple[int, int, str, str]


@checked
def flatten_spans(spans: Iterable[Span], *, cancelled=None) -> List[Span]:
    """``(start, end, name, kind)`` spans that may overlap, as sorted spans that do not.

    The one place that decides the kind of a byte covered by several spans: the least static kind of the
    spans covering it holds (:func:`weakest_kind`), so writable bytes are never made static by an earlier or
    longer read-only span over them.  A byte keeps the name of the span that starts first among those of
    its kind.  Adjacent pieces with the same name and kind are merged.  The sweep is ``O(n log n)`` (a heap
    per kind with lazy removal) and polls ``cancelled`` every :data:`FLATTEN_POLL_EVERY` boundaries.
    """
    poll = Poller(cancelled, FLATTEN_POLL_EVERY, "cancelled while listing the data sections")
    items = sorted((int(start), int(end), str(name), str(kind)) for start, end, name, kind in spans)
    for _, _, name, kind in items:
        if kind not in _STRENGTH:
            raise ParseError(f"span {name!r} has an unknown kind {kind!r}")
    events = sorted([(start, 1, index) for index, (start, end, _, _) in enumerate(items) if end > start] +
                    [(end, 0, index) for index, (start, end, _, _) in enumerate(items) if end > start])
    active = {kind: [] for kind in _STRENGTH}  # kind -> heap of span indexes (index order == start order)
    ended = set()
    result: List[Span] = []
    current: Optional[Tuple[str, str]] = None
    position = 0
    cursor = 0
    while cursor < len(events):
        poll()
        point = events[cursor][0]
        if current is not None and point > position:
            name, kind = current
            if result and result[-1][1] == position and result[-1][2:] == (name, kind):
                result[-1] = (result[-1][0], point, name, kind)
            else:
                result.append((position, point, name, kind))
        while cursor < len(events) and events[cursor][0] == point:
            _, opening, index = events[cursor]
            if opening:
                heapq.heappush(active[items[index][3]], index)
            else:
                ended.add(index)
            cursor += 1
        current = None
        for kind in sorted(_STRENGTH, key=_STRENGTH.__getitem__):
            heap = active[kind]
            while heap and heap[0] in ended:
                ended.discard(heapq.heappop(heap))
            if heap:
                current = (items[heap[0]][2], kind)
                break
        position = point
    return result
