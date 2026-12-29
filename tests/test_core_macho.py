"""Tests of the Mach-O segment load command reader (the proof that ``__DATA_CONST`` is read-only at run time)."""

from __future__ import annotations

import pytest

from rust_recover.core import macho
from rust_recover.core.errors import Cancelled, ParseError
from rustimage import SG_READ_ONLY, macho_headers


def _segments(*items):
    return macho.segment_commands(macho_headers(list(items)))


@pytest.mark.parametrize("pointer_size", [8, 4])
@pytest.mark.parametrize("little", [True, False])
def test_segment_commands_round_trip(pointer_size, little):
    data = macho_headers([("__TEXT", 0x1000, 0x100, 0, 0x100, 5, 0),
                          ("__DATA_CONST", 0x2000, 0x80, 0x100, 0x80, 3, SG_READ_ONLY)], pointer_size, little,
                         extra_commands=[(0x2).to_bytes(4, "little" if little else "big") +
                                         (8).to_bytes(4, "little" if little else "big")])
    assert macho.is_macho(data)
    assert macho.header_bytes_needed(data) == len(data)
    found = macho.segment_commands(data)
    assert [s.name for s in found] == ["__TEXT", "__DATA_CONST"]
    assert found[1].vmaddr == 0x2000 and found[1].vmsize == 0x80 and found[1].read_only_after_fixups
    assert not found[0].read_only_after_fixups and found[0].initprot == 5


def test_not_macho():
    assert not macho.is_macho(b"\x7fELF") and not macho.is_macho(b"") and not macho.is_macho(None)
    assert not macho.is_macho(b"\xca\xfe\xba\xbe")  # a universal header proves nothing
    with pytest.raises(ParseError):
        macho.segment_commands(b"\x7fELF" + bytes(60))
    with pytest.raises(ParseError):
        macho.header_bytes_needed(b"MZ")


def test_malformed_load_commands_raise_parse_error():
    good = macho_headers([("__DATA_CONST", 0x2000, 0x80, 0, 0x80, 3, SG_READ_ONLY)])
    for bad in (good[:-1],  # the commands end past the bytes
                good[:16] + (1000).to_bytes(4, "little") + good[20:],  # more commands than fit
                good[:20] + (macho.MAX_COMMAND_BYTES + 1).to_bytes(4, "little") + good[24:],  # past the cap
                good[:36] + (4).to_bytes(4, "little") + good[40:],  # cmdsize below 8
                good[:36] + (16).to_bytes(4, "little") + good[40:]):  # a segment command too small
        with pytest.raises(ParseError):
            macho.segment_commands(bad)
    with pytest.raises(ParseError):
        macho.header_bytes_needed(good[:20] + (macho.MAX_COMMAND_BYTES + 1).to_bytes(4, "little") + good[24:])


def test_const_segments_proves_only_flagged_segments_nothing_overlaps():
    found = macho.const_segments(_segments(("__TEXT", 0x1000, 0x1000, 0, 0x1000, 5, 0),
                                           ("__DATA_CONST", 0x2000, 0x1000, 0x1000, 0x1000, 3, SG_READ_ONLY),
                                           ("__AUTH_CONST", 0x3000, 0x1000, 0x2000, 0x1000, 3, 0),
                                           ("__DATA", 0x4000, 0x1000, 0x3000, 0x1000, 3, 0),
                                           ("__PAGEZERO", 0, 0x1000, 0, 0, 0, 0)))
    assert found.proven == ((0x2000, 0x3000, "__DATA_CONST"),)
    assert found.unflagged == ("__AUTH_CONST",) and found.conflicting == ()
    assert found.anchor == 0x1000 and found.lowest == 0x1000


@pytest.mark.parametrize("order", [0, 1])
def test_an_overlapping_segment_command_makes_the_proof_a_conflict_whatever_the_order(order):
    items = [("__DATA_CONST", 0x2000, 0x1000, 0, 0x1000, 3, SG_READ_ONLY), ("__DATA", 0x2800, 0x1000, 0, 0x1000, 3, 0)]
    found = macho.const_segments(_segments(*(items if order == 0 else items[::-1])))
    assert found.proven == () and found.conflicting == ((0x2000, 0x3000, "__DATA_CONST"),)


def test_a_segment_nested_in_a_wider_one_is_found():
    found = macho.const_segments(_segments(("__DATA", 0x1000, 0x8000, 0, 0x100, 3, 0),
                                           ("__X", 0x1100, 0x100, 0, 0x100, 3, 0),
                                           ("__DATA_CONST", 0x5000, 0x100, 0, 0x100, 3, SG_READ_ONLY)))
    assert found.proven == () and found.conflicting == ((0x5000, 0x5100, "__DATA_CONST"),)


def test_const_segments_rejects_other_input_and_polls():
    with pytest.raises(ParseError):
        macho.const_segments([1])
    with pytest.raises(Cancelled):
        macho.const_segments(_segments(("__DATA_CONST", 0x2000, 0x100, 0, 0x100, 3, SG_READ_ONLY)),
                             cancelled=lambda: True)
    with pytest.raises(Cancelled):
        macho.segment_commands(macho_headers([("__DATA", 0, 1, 0, 1, 3, 0)]), cancelled=lambda: True)
