"""Bounds-checked little/big-endian integer reads over a memoryview."""

from __future__ import annotations

import struct
from typing import Iterator, Union

from .errors import ParseError

Buffer = Union[bytes, bytearray, memoryview]


class ByteReader:
    """Reads unsigned integers and byte ranges at offsets; every read is bounds-checked.

    Out-of-range reads raise :class:`ParseError` (never ``IndexError`` or
    ``struct.error``).
    """

    __slots__ = ("_data", "_little")

    def __init__(self, data: Buffer, *, little_endian: bool = True) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ParseError(f"expected a bytes-like buffer, got {type(data).__name__}")
        view = data if isinstance(data, memoryview) else memoryview(data)
        if view.ndim != 1 or view.itemsize != 1:
            view = view.cast("B")
        self._data = view
        self._little = bool(little_endian)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def little_endian(self) -> bool:
        return self._little

    def _check(self, offset: int, length: int) -> None:
        if not isinstance(offset, int) or not isinstance(length, int):
            raise ParseError("offsets and lengths are integers")
        if offset < 0 or length < 0 or offset + length > len(self._data):
            raise ParseError(f"read of {length} bytes at offset {offset:#x} is outside {len(self._data):#x} bytes")

    def uint(self, offset: int, size: int) -> int:
        """The unsigned integer of ``size`` (1, 2, 4 or 8) bytes at ``offset``."""
        if size not in (1, 2, 4, 8):
            raise ParseError(f"unsupported integer size {size}")
        self._check(offset, size)
        return int.from_bytes(self._data[offset:offset + size], "little" if self._little else "big")

    def u8(self, offset: int) -> int:
        return self.uint(offset, 1)

    def u16(self, offset: int) -> int:
        return self.uint(offset, 2)

    def u32(self, offset: int) -> int:
        return self.uint(offset, 4)

    def u64(self, offset: int) -> int:
        return self.uint(offset, 8)

    def bytes_at(self, offset: int, length: int) -> bytes:
        self._check(offset, length)
        return bytes(self._data[offset:offset + length])

    def view(self, offset: int, length: int) -> memoryview:
        self._check(offset, length)
        return self._data[offset:offset + length]

    def iter_uints(self, offset: int, count: int, size: int) -> Iterator[int]:
        """``count`` consecutive unsigned integers of ``size`` (4 or 8) bytes from ``offset``."""
        if size not in (4, 8):
            raise ParseError(f"unsupported integer size {size}")
        if not isinstance(count, int) or count < 0:
            raise ParseError("count must be a non-negative integer")
        self._check(offset, count * size)
        fmt = ("<" if self._little else ">") + ("Q" if size == 8 else "I")
        for (value,) in struct.iter_unpack(fmt, self._data[offset:offset + count * size]):
            yield value
