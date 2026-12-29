from __future__ import annotations

import pytest

from rust_recover.core.byte_reader import ByteReader
from rust_recover.core.errors import ParseError


def test_reads_little_and_big_endian():
    data = bytes(range(1, 17))
    little = ByteReader(data)
    big = ByteReader(bytearray(data), little_endian=False)
    assert little.little_endian and not big.little_endian
    assert little.u8(0) == 1 and little.u16(0) == 0x0201 and little.u32(0) == 0x04030201
    assert little.u64(8) == int.from_bytes(data[8:], "little")
    assert big.u32(0) == 0x01020304 and big.u16(2) == 0x0304
    assert little.bytes_at(2, 3) == b"\x03\x04\x05"
    assert bytes(little.view(14, 2)) == b"\x0f\x10"
    assert len(little) == 16


def test_iter_uints():
    data = b"".join(i.to_bytes(8, "little") for i in range(5))
    assert list(ByteReader(data).iter_uints(0, 5, 8)) == [0, 1, 2, 3, 4]
    assert list(ByteReader(data).iter_uints(8, 2, 4)) == [1, 0]
    assert list(ByteReader(b"\x00\x00\x00\x07", little_endian=False).iter_uints(0, 1, 4)) == [7]
    assert list(ByteReader(data).iter_uints(0, 0, 8)) == []


@pytest.mark.parametrize("call", [
    lambda r: r.u32(14), lambda r: r.u8(16), lambda r: r.u8(-1), lambda r: r.bytes_at(10, 7),
    lambda r: r.bytes_at(0, -1), lambda r: r.uint(0, 3), lambda r: r.view(15, 2),
    lambda r: list(r.iter_uints(0, 3, 8)), lambda r: list(r.iter_uints(0, 1, 2)),
    lambda r: list(r.iter_uints(0, -1, 8)), lambda r: r.u8("0"),
])
def test_out_of_range_reads_raise_parse_error(call):
    with pytest.raises(ParseError):
        call(ByteReader(bytes(16)))


def test_memoryview_of_other_formats_and_bad_inputs():
    import array

    words = memoryview(array.array("I", [1, 2]))
    assert ByteReader(words).u32(4) == 2
    with pytest.raises(ParseError):
        ByteReader("text")  # type: ignore[arg-type]
