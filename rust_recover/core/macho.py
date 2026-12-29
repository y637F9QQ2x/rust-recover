"""The segment load commands of a Mach-O file: the proof that ``__DATA_CONST`` data is read-only at run time.

A Mach-O ``__DATA_CONST`` (or ``__AUTH_CONST``) segment is mapped writable (``initprot`` read and write) so that
dyld can apply the fixups, and dyld makes it read-only afterwards only when the segment's load command carries
``SG_READ_ONLY`` (0x10).  So neither a section's name (``__DATA_CONST.__const``) nor the segment's name proves
anything: a crafted file may give writable data either name, and without the flag the segment stays writable.
The adapter takes a value read in such a segment as a static fact only inside a range returned here as proven
(:attr:`ConstSegments.proven`), and only when the section's own segment name agrees with the load command that
holds it.

Two load commands that claim the same bytes disagree about which segment holds them: a proven range that any
other (not proven) segment command overlaps is never proven (:attr:`ConstSegments.conflicting`), so the decision
never rests on the order of the load commands.  Only thin files are read (a universal header proves nothing);
every read is bounds-checked and the load commands are read up to :data:`MAX_COMMAND_BYTES`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .byte_reader import ByteReader
from .errors import ParseError, Poller, checked, sorted_polled

MH_MAGIC = 0xFEEDFACE
MH_MAGIC_64 = 0xFEEDFACF
LC_SEGMENT = 0x1
LC_SEGMENT_64 = 0x19
#: Segment flag: dyld makes the segment read-only once it has applied the fixups.
SG_READ_ONLY = 0x10
#: Size of the 32-bit and of the 64-bit Mach-O header.
HEADER_BYTES = 28
HEADER_BYTES_64 = 32
#: Bytes of load commands read at most (``sizeofcmds`` past it proves nothing).
MAX_COMMAND_BYTES = 1 << 20
#: Smallest load command (``cmd`` and ``cmdsize``).
MIN_COMMAND_BYTES = 8


@dataclass(frozen=True, slots=True)
class SegmentCommand:
    """One ``LC_SEGMENT``/``LC_SEGMENT_64`` load command."""

    name: str
    vmaddr: int
    vmsize: int
    fileoff: int
    filesize: int
    initprot: int
    flags: int

    @property
    def read_only_after_fixups(self) -> bool:
        return bool(self.flags & SG_READ_ONLY)


@dataclass(frozen=True, slots=True)
class ConstSegments:
    """What the load commands prove (see the module notes).

    ``proven``: ``(start, end, segment name)`` of every segment marked ``SG_READ_ONLY`` that no other segment
    command overlaps; ``unflagged``: names of segments named ``__DATA_CONST``/``__AUTH_CONST`` without the flag;
    ``conflicting``: ``(start, end, segment name)`` of flagged segments that another segment command overlaps;
    ``anchor``: the ``vmaddr`` of the segment that maps the start of the file (``fileoff`` 0, the header), or
    ``None``; ``lowest``: the lowest ``vmaddr`` of a segment that is mapped (``initprot`` or ``filesize`` not 0).
    """

    proven: Tuple[Tuple[int, int, str], ...] = ()
    unflagged: Tuple[str, ...] = ()
    conflicting: Tuple[Tuple[int, int, str], ...] = ()
    anchor: Optional[int] = None
    lowest: Optional[int] = None


#: Segment names whose sections are relocated data a loader may make read-only (never proof by themselves).
CONST_SEGMENT_NAMES = frozenset({"__DATA_CONST", "__AUTH_CONST"})


def _endian(head) -> Tuple[bool, bool]:
    """``(little endian, 64-bit)`` of the thin Mach-O header ``head``; raises ParseError otherwise."""
    data = bytes(head[:4]) if isinstance(head, (bytes, bytearray, memoryview)) else b""
    if len(data) < 4:
        raise ParseError("not a Mach-O file")
    little = int.from_bytes(data, "little")
    big = int.from_bytes(data, "big")
    if little in (MH_MAGIC, MH_MAGIC_64):
        return True, little == MH_MAGIC_64
    if big in (MH_MAGIC, MH_MAGIC_64):
        return False, big == MH_MAGIC_64
    raise ParseError("not a thin Mach-O file")


@checked
def is_macho(head) -> bool:
    """True when ``head`` starts with the magic of a thin Mach-O file (either byte order, 32 or 64 bits)."""
    try:
        _endian(head)
    except ParseError:
        return False
    return True


@checked
def header_bytes_needed(head) -> int:
    """Bytes from the start of the file that hold the header and every load command (at most the cap)."""
    little, wide = _endian(head)
    reader = ByteReader(bytes(head[:HEADER_BYTES_64]), little_endian=little)
    size = reader.u32(20)
    header = HEADER_BYTES_64 if wide else HEADER_BYTES
    if size > MAX_COMMAND_BYTES:
        raise ParseError(f"the load commands end past {MAX_COMMAND_BYTES:#x} bytes")
    return header + size


def _name(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("latin-1")


@checked
def segment_commands(data, *, cancelled=None) -> Tuple[SegmentCommand, ...]:
    """Every segment load command of the thin Mach-O file that starts with ``data``."""
    little, wide = _endian(data)
    reader = ByteReader(data, little_endian=little)
    count = reader.u32(16)
    size = reader.u32(20)
    header = HEADER_BYTES_64 if wide else HEADER_BYTES
    if size > MAX_COMMAND_BYTES:
        raise ParseError(f"the load commands end past {MAX_COMMAND_BYTES:#x} bytes")
    if count * MIN_COMMAND_BYTES > size:
        raise ParseError(f"{count} load commands do not fit in {size:#x} bytes")
    end = header + size
    if end > len(reader):
        raise ParseError("the load commands end past the bytes given")
    poll = Poller(cancelled, message="cancelled while reading the Mach-O load commands")
    found = []
    offset = header
    for _ in poll.each(range(count)):
        cmd = reader.u32(offset)
        cmdsize = reader.u32(offset + 4)
        if cmdsize < MIN_COMMAND_BYTES or offset + cmdsize > end:
            raise ParseError(f"load command at {offset:#x} has a bad size {cmdsize:#x}")
        if cmd in (LC_SEGMENT, LC_SEGMENT_64):
            segment_wide = cmd == LC_SEGMENT_64
            if cmdsize < (72 if segment_wide else 56):
                raise ParseError(f"segment command at {offset:#x} is too small")
            name = _name(reader.bytes_at(offset + 8, 16))
            if segment_wide:
                vmaddr, vmsize = reader.u64(offset + 24), reader.u64(offset + 32)
                fileoff, filesize = reader.u64(offset + 40), reader.u64(offset + 48)
                initprot, flags = reader.u32(offset + 60), reader.u32(offset + 68)
            else:
                vmaddr, vmsize = reader.u32(offset + 24), reader.u32(offset + 28)
                fileoff, filesize = reader.u32(offset + 32), reader.u32(offset + 36)
                initprot, flags = reader.u32(offset + 44), reader.u32(offset + 52)
            found.append(SegmentCommand(name, vmaddr, vmsize, fileoff, filesize, initprot, flags))
        offset += cmdsize
    return tuple(found)


@checked
def const_segments(segments, *, cancelled=None) -> ConstSegments:
    """What ``segments`` (:func:`segment_commands`) prove read-only after the fixups (see the module notes).

    Linear after one sort: the segments are swept in address order with the furthest end reached so far, so a
    flagged segment that any other segment command overlaps is found without comparing every pair.
    """
    if not isinstance(segments, (list, tuple)) or not all(isinstance(s, SegmentCommand) for s in segments):
        raise ParseError("const_segments needs SegmentCommand items")
    poll = Poller(cancelled, message="cancelled while reading the Mach-O segments")
    live = sorted_polled([(s.vmaddr, s.vmaddr + s.vmsize, n) for n, s in enumerate(segments) if s.vmsize > 0],
                         poll=poll)
    overlapped = set()
    reach = None  # (end, index) of the segment reaching furthest among those seen so far
    for start, end, number in poll.each(live):
        if reach is not None and start < reach[0]:
            overlapped.update((number, reach[1]))
        if reach is None or end > reach[0]:
            reach = (end, number)
    # a sweep keeps only the furthest-reaching segment; a pair hidden behind it is found by a second sweep
    # from the right (the furthest start reached so far), so every overlapping pair marks both of its members
    back = None
    for start, end, number in poll.each(reversed(live)):
        if back is not None and end > back[0]:
            overlapped.update((number, back[1]))
        if back is None or start < back[0]:
            back = (start, number)
    proven = []
    conflicting = []
    unflagged = []
    for start, end, number in poll.each(live):
        segment = segments[number]
        if not segment.read_only_after_fixups:
            if segment.name in CONST_SEGMENT_NAMES:
                unflagged.append(segment.name)
            continue
        (conflicting if number in overlapped else proven).append((start, end, segment.name))
    anchors = [s.vmaddr for s in poll.each(segments) if s.fileoff == 0 and s.filesize > 0]
    mapped = [s.vmaddr for s in poll.each(segments) if s.vmsize > 0 and (s.initprot or s.filesize)]
    return ConstSegments(tuple(proven), tuple(unflagged), tuple(conflicting),
                         min(anchors) if anchors else None, min(mapped) if mapped else None)
