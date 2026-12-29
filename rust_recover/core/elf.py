"""The ``PT_GNU_RELRO`` ranges of an ELF file: the proof that relocated data is read-only at run time.

A writable ELF section (``.data.rel.ro``, ``.init_array``, ``.got``, ...) is made read-only after
relocation only when the file has a ``PT_GNU_RELRO`` program header covering it (``-z relro``).  Without
one (``-z norelro``, ``-C relro-level=off``) the section stays writable for the whole run, so the
adapter takes a value read there as a static fact only inside a range returned here.

The dynamic loader protects the range up to its end rounded *down* to the run-time page size, so the tail
of a range that does not end on a page boundary stays writable.  The page size is not in the file: GNU ld
aligns the end of the range only to the common page size (4 KiB on aarch64 and ppc64), while a kernel of
the same architecture may run with 16 KiB or 64 KiB pages.  So the end is rounded down to the LARGEST page
size the file's architecture (``e_machine``) can run with (:func:`relro_page`): 4 KiB only for
architectures whose kernels use 4 KiB pages alone (x86, x86-64, 32-bit Arm, RISC-V, s390), 8 KiB for
SPARC v9, 64 KiB for aarch64, ppc64, MIPS, LoongArch and IA-64, and :data:`MAX_PAGE` (256 KiB) for any
other or unknown machine.  A tail that may be writable is therefore never proven static.

A ``PT_GNU_RELRO`` header is only a request: the range is protected only when the code that relocates the
file applies it.  The dynamic loader (``ld.so``) does, so the range proves something only when a dynamic
loader is known to load the file (:func:`relro_applied`): the file names one (``PT_INTERP``), or it is a
shared object (``ET_DYN`` with a ``PT_DYNAMIC`` table whose ``DT_FLAGS_1`` lacks ``DF_1_PIE``), which only a
dynamic loader loads.  A statically linked executable (no ``PT_INTERP``; a static-pie is ``ET_DYN`` with
``DF_1_PIE``) relocates itself, and musl's static start-up code (the default output of Rust's ``*-linux-musl``
targets) never protects the range, so there it proves nothing.

Duplicate entries are resolved the way the loaders resolve them, never widened: glibc
(``_dl_map_object_from_fd``) and musl keep only the LAST ``PT_GNU_RELRO`` entry (each one overwrites the
range of the one before), so only that entry's range is :attr:`ProgramHeaders.protected`; the ranges of
the earlier entries stay writable at run time and prove nothing (``relro`` still lists every requested
range, and the adapter names the ones left out in a warning).  Two ``PT_DYNAMIC`` entries that disagree,
or two ``DT_FLAGS_1`` entries that disagree, make the table or the flags unknown (``None``), so a decision
that would rest on entry order (static-pie or shared object) is never taken as proven.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Optional, Tuple

from .byte_reader import ByteReader
from .errors import ParseError, Poller, checked, sorted_polled

PT_LOAD = 1
PT_DYNAMIC = 2
PT_INTERP = 3
PT_GNU_RELRO = 0x6474E552
#: ``e_type`` of a shared object or position-independent executable.
ET_DYN = 3
DT_NULL = 0
DT_FLAGS_1 = 0x6FFFFFFB
#: ``DT_FLAGS_1`` bit of a position-independent executable (a static-pie included), never of a shared library.
DF_1_PIE = 0x08000000
#: Bytes of the ``PT_DYNAMIC`` table read at most (4096 entries of 16 bytes); a longer table proves nothing.
MAX_DYNAMIC_BYTES = 1 << 16
ELF_MAGIC = b"\x7fELF"
#: Page size the end of a RELRO range is rounded down to on architectures with 4 KiB pages only.
RELRO_PAGE = 0x1000
#: Page size used for a machine not listed in :data:`MAX_PAGE_BY_MACHINE` (the largest Linux supports).
MAX_PAGE = 0x40000
#: ``e_machine`` -> the largest run-time page size of that architecture (see the module notes).
MAX_PAGE_BY_MACHINE = MappingProxyType({
    3: RELRO_PAGE,  # EM_386
    62: RELRO_PAGE,  # EM_X86_64
    40: RELRO_PAGE,  # EM_ARM
    243: RELRO_PAGE,  # EM_RISCV
    22: RELRO_PAGE,  # EM_S390
    43: 0x2000,  # EM_SPARCV9
    183: 0x10000,  # EM_AARCH64
    21: 0x10000,  # EM_PPC64
    8: 0x10000,  # EM_MIPS
    258: 0x10000,  # EM_LOONGARCH
    50: 0x10000,  # EM_IA_64
})
#: Bytes of program header table read at most (65535 entries of 64 bytes would be 4 MiB).
MAX_HEADER_BYTES = 1 << 20
#: Size of the ELF file header (the 64-bit one, which is the larger).
IDENT_BYTES = 64


@dataclass(frozen=True, slots=True)
class ProgramHeaders:
    """``loads``: ``(vaddr, memsz)`` of every ``PT_LOAD``; ``relro``: ``(start, end)`` requested ranges.

    ``interp``: the file names a dynamic loader (``PT_INTERP``); ``shared_object``: ``e_type`` is ``ET_DYN``;
    ``dynamic``: ``(file offset, file size)`` of the ``PT_DYNAMIC`` table, ``None`` when there is none or
    when several ``PT_DYNAMIC`` entries disagree (``dynamic_conflict``).  ``protected``: the one range a
    loader applies, that of the LAST ``PT_GNU_RELRO`` entry (empty when there is none or it is shorter than
    a page); ``relro_entries``: the number of ``PT_GNU_RELRO`` entries (see the module notes).
    """

    loads: Tuple[Tuple[int, int], ...]
    relro: Tuple[Tuple[int, int], ...]
    interp: bool = False
    shared_object: bool = False
    dynamic: Optional[Tuple[int, int]] = None
    protected: Tuple[Tuple[int, int], ...] = ()
    relro_entries: int = 0
    dynamic_conflict: bool = False


def is_elf(head) -> bool:
    return isinstance(head, (bytes, bytearray, memoryview)) and bytes(head[:4]) == ELF_MAGIC


def _layout(reader: ByteReader):
    klass = reader.u8(4)
    if klass not in (1, 2):
        raise ParseError(f"unknown ELF class {klass}")
    wide = klass == 2
    phoff = reader.uint(0x20, 8) if wide else reader.u32(0x1C)
    phentsize = reader.u16(0x36 if wide else 0x2A)
    phnum = reader.u16(0x38 if wide else 0x2C)
    minimum = 56 if wide else 32
    if phnum and phentsize < minimum:
        raise ParseError(f"program header entries of {phentsize} bytes are too small")
    if phnum == 0xFFFF:
        raise ParseError("extended program header numbering is not supported")
    return wide, phoff, phentsize, phnum


def _reader(head) -> ByteReader:
    if not is_elf(head):
        raise ParseError("not an ELF file")
    data = memoryview(head)
    if len(data) < 6:
        raise ParseError("truncated ELF header")
    encoding = data[5]
    if encoding not in (1, 2):
        raise ParseError(f"unknown ELF data encoding {encoding}")
    return ByteReader(data, little_endian=encoding == 1)


@checked
def relro_page(machine: int) -> int:
    """The page size the end of a RELRO range is rounded down to for ``e_machine`` ``machine``."""
    return MAX_PAGE_BY_MACHINE.get(machine, MAX_PAGE)


@checked
def header_bytes_needed(head) -> int:
    """Bytes from the start of the file that hold the program header table (at most :data:`MAX_HEADER_BYTES`)."""
    _, phoff, phentsize, phnum = _layout(_reader(head))
    needed = phoff + phentsize * phnum
    if needed > MAX_HEADER_BYTES:
        raise ParseError(f"the program header table ends past {MAX_HEADER_BYTES:#x} bytes")
    return max(needed, IDENT_BYTES)


@checked
def program_headers(data) -> ProgramHeaders:
    """The ``PT_LOAD`` and ``PT_GNU_RELRO`` entries of the ELF file starting with ``data``."""
    reader = _reader(data)
    wide, phoff, phentsize, phnum = _layout(reader)
    page = relro_page(reader.u16(0x12))
    shared_object = reader.u16(0x10) == ET_DYN
    loads = []
    relro = []
    interp = False
    dynamics = set()
    protected: Tuple[Tuple[int, int], ...] = ()
    entries = 0
    for index in range(phnum):
        base = phoff + index * phentsize
        kind = reader.u32(base)
        if kind == PT_INTERP:
            interp = True
            continue
        if kind == PT_DYNAMIC:
            if wide:
                dynamics.add((reader.u64(base + 0x08), reader.u64(base + 0x20)))
            else:
                dynamics.add((reader.u32(base + 0x04), reader.u32(base + 0x10)))
            continue
        if kind not in (PT_LOAD, PT_GNU_RELRO):
            continue
        if wide:
            vaddr, memsz = reader.u64(base + 0x10), reader.u64(base + 0x28)
        else:
            vaddr, memsz = reader.u32(base + 0x08), reader.u32(base + 0x14)
        if kind == PT_LOAD:
            if memsz:
                loads.append((vaddr, memsz))
            continue
        entries += 1
        end = (vaddr + memsz) & ~(page - 1)
        # every entry overwrites the range of the one before in the loader: only the last one is applied
        protected = ((vaddr, end),) if end > vaddr else ()
        if end > vaddr:
            relro.append((vaddr, end))
    # entries that disagree leave the table unknown: the loader's pick would rest on entry order alone
    dynamic = next(iter(dynamics)) if len(dynamics) == 1 else None
    return ProgramHeaders(tuple(loads), tuple(sorted(relro)), interp, shared_object, dynamic, protected, entries,
                          len(dynamics) > 1)


#: :attr:`DynamicFlags.unknown` reasons: the table passes :data:`MAX_DYNAMIC_BYTES` before its ``DT_NULL``
#: entry, the table bytes end before it, or several ``DT_FLAGS_1`` entries disagree.
UNKNOWN_CAPPED = "capped"
UNKNOWN_TRUNCATED = "truncated"
UNKNOWN_CONFLICT = "conflict"


@dataclass(frozen=True, slots=True)
class DynamicFlags:
    """``DT_FLAGS_1`` of a dynamic table (``value``; 0 when the table has none), or why it is not known
    (``value`` is ``None`` and ``unknown`` is one of :data:`UNKNOWN_CAPPED`, :data:`UNKNOWN_TRUNCATED`,
    :data:`UNKNOWN_CONFLICT`); ``values`` lists every distinct ``DT_FLAGS_1`` value seen (sorted)."""

    value: Optional[int]
    unknown: str = ""
    values: Tuple[int, ...] = ()


@checked
def dynamic_flags(head, table, *, declared_size: Optional[int] = None, cancelled=None) -> DynamicFlags:
    """``DT_FLAGS_1`` of the ``PT_DYNAMIC`` ``table`` of the ELF file whose header is ``head``, with the reason
    when it is not known (the one decision :func:`dynamic_flags_1` and the adapter both use).

    At most :data:`MAX_DYNAMIC_BYTES` are read.  A table without ``DT_NULL`` in them is ``capped`` when all of
    them were given and the table is longer than the cap (``declared_size``, the ``PT_DYNAMIC`` file size, or the
    bytes given), else ``truncated`` (the bytes end first); several ``DT_FLAGS_1`` entries that disagree are a
    ``conflict`` (which one a loader uses depends on entry order).  So no decision rests on bytes not read or on
    entry order.
    """
    wide, _, _, _ = _layout(_reader(head))
    reader = ByteReader(bytes(table[:MAX_DYNAMIC_BYTES]), little_endian=_reader(head).little_endian)
    size = 8 if wide else 4
    poll = Poller(cancelled, message="cancelled while reading the ELF dynamic table")
    found = set()
    for offset in poll.each(range(0, len(reader) - 2 * size + 1, 2 * size)):
        tag = reader.uint(offset, size)
        if tag == DT_NULL:
            values = tuple(sorted_polled(list(found), poll=poll))
            if len(found) > 1:
                return DynamicFlags(None, UNKNOWN_CONFLICT, values)
            return DynamicFlags(values[0] if values else 0, "", values)
        if tag == DT_FLAGS_1:
            found.add(reader.uint(offset + size, size))
    # capped: the cap stopped the read (all of it was read and the table is longer); else the bytes simply end
    longest = max(len(table), declared_size if isinstance(declared_size, int) else 0)
    reason = UNKNOWN_CAPPED if len(table) >= MAX_DYNAMIC_BYTES and longest > MAX_DYNAMIC_BYTES else UNKNOWN_TRUNCATED
    return DynamicFlags(None, reason, tuple(sorted_polled(list(found), poll=poll)))


@checked
def dynamic_flags_1(head, table, *, cancelled=None) -> Optional[int]:
    """``DT_FLAGS_1`` of the ``PT_DYNAMIC`` ``table`` of the ELF file whose header is ``head``.

    0 when the table has no ``DT_FLAGS_1`` entry; ``None`` when the table ends (or passes
    :data:`MAX_DYNAMIC_BYTES`) before its ``DT_NULL`` entry, or when several ``DT_FLAGS_1`` entries disagree
    (which one a loader uses depends on entry order), so the flags are not known.  :func:`dynamic_flags` also
    says why.
    """
    return dynamic_flags(head, table, cancelled=cancelled).value


@checked
def relro_applied(headers: ProgramHeaders, flags_1: Optional[int] = None) -> bool:
    """True when a dynamic loader, which applies ``PT_GNU_RELRO``, is known to load the file (see the module notes).

    ``flags_1`` is :func:`dynamic_flags_1` of the file's ``PT_DYNAMIC`` table (``None``: not known).
    """
    if not isinstance(headers, ProgramHeaders):
        raise ParseError("relro_applied needs ProgramHeaders")
    if headers.interp:
        return True
    return headers.shared_object and headers.dynamic is not None and flags_1 is not None and \
        not flags_1 & DF_1_PIE
