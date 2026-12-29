"""The ELF program header reader behind the RELRO proof: entries, page rounding, and malformed input."""

from __future__ import annotations

import random

import pytest

from rust_recover.core import elf
from rust_recover.core.errors import ParseError
from rustimage import elf_headers


@pytest.mark.parametrize("ps, little", [(8, True), (8, False), (4, True), (4, False)])
def test_loads_and_relro_ranges(ps, little):
    data = elf_headers(ps, little, [(0x1000, 0x2000), (0x4000, 0)], [(0x1000, 0x1800), (0x3000, 0x2000)])
    assert elf.is_elf(data)
    assert elf.header_bytes_needed(data[:elf.IDENT_BYTES]) == len(data)
    headers = elf.program_headers(data)
    assert headers.loads == ((0x1000, 0x2000),)  # an empty PT_LOAD maps nothing
    # each RELRO end is rounded down to a page: the loader leaves a partial last page writable
    assert headers.relro == ((0x1000, 0x2000), (0x3000, 0x5000))


def test_a_relro_range_shorter_than_a_page_proves_nothing():
    assert elf.program_headers(elf_headers(8, True, [(0x1000, 0x1000)], [(0x1100, 0x800)])).relro == ()


def test_no_program_headers():
    data = elf_headers(8, True)
    assert elf.header_bytes_needed(data) == elf.IDENT_BYTES
    assert elf.program_headers(data) == elf.ProgramHeaders((), ())


@pytest.mark.parametrize("data", [b"", b"MZ", b"\x7fELF", b"\x7fELF\x03\x01" + bytes(58), b"\x7fELF\x02\x00" + bytes(58),
                                  "text", None, 5])
def test_malformed_headers_raise_parse_error(data):
    with pytest.raises(ParseError):
        elf.program_headers(data)
    with pytest.raises(ParseError):
        elf.header_bytes_needed(data)


def test_bad_tables_raise_parse_error():
    small = elf_headers(8, True, [(0x1000, 0x1000)], phentsize=8)
    with pytest.raises(ParseError):
        elf.program_headers(small)
    huge = bytearray(elf_headers(8, True, [(0x1000, 0x1000)]))
    huge[0x20:0x28] = (elf.MAX_HEADER_BYTES).to_bytes(8, "little")
    with pytest.raises(ParseError):
        elf.header_bytes_needed(bytes(huge))
    extended = bytearray(elf_headers(8, True, [(0x1000, 0x1000)]))
    extended[0x38:0x3A] = b"\xff\xff"
    with pytest.raises(ParseError):
        elf.program_headers(bytes(extended))
    with pytest.raises(ParseError):  # the table runs past the bytes given
        elf.program_headers(elf_headers(4, True, [(0x1000, 0x1000)] * 3)[:80])


def test_fuzz_only_parse_error():
    """At least 2000 mutations (bit flips, truncation, inflated counts and offsets) raise only ParseError."""
    rng = random.Random(0xE1F)
    seeds = [elf_headers(ps, little, [(0x1000, 0x3000), (0x5000, 0x1000)], [(0x1000, 0x2000)])
             for ps in (4, 8) for little in (True, False)]
    rounds = 0
    for _ in range(2400):
        data = bytearray(rng.choice(seeds))
        how = rng.randrange(4)
        if how == 0:
            for _ in range(rng.randint(1, 8)):
                position = rng.randrange(len(data))
                data[position] ^= 1 << rng.randrange(8)
        elif how == 1:
            data = data[:rng.randrange(len(data) + 1)]
        elif how == 2 and len(data) > 0x3A:
            data[0x2C:0x2E] = rng.randrange(0x10000).to_bytes(2, "little")
            data[0x38:0x3A] = rng.randrange(0x10000).to_bytes(2, "little")
        elif len(data) > 0x28:
            data[0x20:0x28] = rng.randrange(1 << 64).to_bytes(8, "little")
            data[0x1C:0x20] = rng.randrange(1 << 32).to_bytes(4, "little")
        for parse in (elf.program_headers, elf.header_bytes_needed):
            try:
                result = parse(bytes(data))
            except ParseError:
                continue
            if parse is elf.header_bytes_needed:
                assert elf.IDENT_BYTES <= result <= elf.MAX_HEADER_BYTES
            else:
                assert all(lo < hi for lo, hi in result.relro)
        rounds += 1
    assert rounds >= 2000
