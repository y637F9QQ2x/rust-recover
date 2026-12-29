"""Synthetic Rust-like images and views for the tests.

The layout follows what rustc emits: string bytes concatenated without NUL in
read-only data, ``&str`` pairs and ``core::panic::Location`` records
(``&str file, u32 line, u32 col``) pointer-aligned in (relocation read-only)
data, and code that refers to the locations.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from rust_recover.core.image import KIND_DATA, KIND_RELRO, KIND_RODATA, Image, Region

RUSTC_COMMIT = "82e1608dfa6e0b5569232559e3d385fea5a93112"
VERSION_TEXT = "rustc version 1.75.0 (82e1608df 2023-12-21)"
STD_OPTION = f"/rustc/{RUSTC_COMMIT}/library/core/src/option.rs"
STD_RAW_VEC = f"/rustc/{RUSTC_COMMIT}/library/alloc/src/raw_vec.rs"
SERDE = "/build/.cargo/registry/src/index.crates.io-6f17d22bba15001f/serde-1.0.188/src/de/mod.rs"
HASHBROWN = "/cargo/registry/src/index.crates.io-6f17d22bba15001f/hashbrown-0.14.0/src/raw/mod.rs"
GIT = "/build/.cargo/git/checkouts/tokio-0123456789abcdef/a1b2c3d/tokio/src/runtime/mod.rs"
MAIN = "src/main.rs"

RODATA = 0x10000
DATA = 0x20000
CODE = 0x30000
PT_LOAD = 1
PT_GNU_RELRO = 0x6474E552


def elf_headers(pointer_size: int = 8, little_endian: bool = True, loads=(), relro=(), *, phentsize=None,
                machine: int = 62, interp=None, e_type: int = 0, dynamic=None) -> bytes:
    """A minimal ELF file header and program header table: ``loads`` and ``relro`` are ``(vaddr, memsz)``.

    ``machine`` is ``e_machine`` (default x86-64, whose pages are 4 KiB).  ``interp`` adds a ``PT_INTERP`` entry
    (default: when there is a RELRO range, as in a dynamically linked program, whose loader applies it);
    ``dynamic`` is ``(file offset, file size)`` of a ``PT_DYNAMIC`` entry; ``e_type`` is written at 0x10."""
    interp = bool(relro) if interp is None else interp
    order = "little" if little_endian else "big"
    wide = pointer_size == 8
    entries = [(PT_LOAD, v, m) for v, m in loads] + [(PT_GNU_RELRO, v, m) for v, m in relro]
    entries += [(3, 0, 0x1C)] if interp else []
    entries += [(2, dynamic[0], dynamic[1])] if dynamic is not None else []
    size = phentsize or (56 if wide else 32)
    phoff = 64 if wide else 52
    head = bytearray(phoff)
    head[0:4] = b"\x7fELF"
    head[4] = 2 if wide else 1
    head[5] = 1 if little_endian else 2
    head[6] = 1
    head[0x10:0x12] = e_type.to_bytes(2, order)
    head[0x12:0x14] = machine.to_bytes(2, order)
    if wide:
        head[0x20:0x28] = phoff.to_bytes(8, order)
        head[0x36:0x38] = size.to_bytes(2, order)
        head[0x38:0x3A] = len(entries).to_bytes(2, order)
    else:
        head[0x1C:0x20] = phoff.to_bytes(4, order)
        head[0x2A:0x2C] = size.to_bytes(2, order)
        head[0x2C:0x2E] = len(entries).to_bytes(2, order)
    for kind, vaddr, memsz in entries:
        entry = bytearray(size)
        entry[0:4] = kind.to_bytes(4, order)
        if kind == 2:  # PT_DYNAMIC: (p_offset, p_filesz)
            if wide:
                entry[0x08:0x10] = vaddr.to_bytes(8, order)
                entry[0x20:0x28] = memsz.to_bytes(8, order)
            else:
                entry[0x04:0x08] = vaddr.to_bytes(4, order)
                entry[0x10:0x14] = memsz.to_bytes(4, order)
        elif wide:
            entry[0x10:0x18] = vaddr.to_bytes(8, order)
            entry[0x28:0x30] = memsz.to_bytes(8, order)
        else:
            entry[0x08:0x0C] = vaddr.to_bytes(4, order)
            entry[0x14:0x18] = memsz.to_bytes(4, order)
        head += entry
    return bytes(head)


SG_READ_ONLY = 0x10


def macho_headers(segments, pointer_size: int = 8, little_endian: bool = True, *, extra_commands=()) -> bytes:
    """A minimal thin Mach-O header with one segment load command per ``(name, vmaddr, vmsize, fileoff, filesize,
    initprot, flags)`` in ``segments``; ``extra_commands`` are raw load commands appended as they are."""
    order = "little" if little_endian else "big"
    wide = pointer_size == 8
    commands = b""
    for name, vmaddr, vmsize, fileoff, filesize, initprot, flags in segments:
        size = 72 if wide else 56
        cmd = bytearray(size)
        cmd[0:4] = (0x19 if wide else 0x1).to_bytes(4, order)
        cmd[4:8] = size.to_bytes(4, order)
        cmd[8:24] = name.encode("ascii").ljust(16, b"\0")
        width = 8 if wide else 4
        offset = 24
        for value in (vmaddr, vmsize, fileoff, filesize):
            cmd[offset:offset + width] = value.to_bytes(width, order)
            offset += width
        cmd[offset:offset + 4] = 7 .to_bytes(4, order)  # maxprot
        cmd[offset + 4:offset + 8] = initprot.to_bytes(4, order)
        cmd[offset + 12:offset + 16] = flags.to_bytes(4, order)
        commands += bytes(cmd)
    for raw in extra_commands:
        commands += raw
    count = len(segments) + len(extra_commands)
    header = bytearray(32 if wide else 28)
    header[0:4] = (0xFEEDFACF if wide else 0xFEEDFACE).to_bytes(4, order)
    header[16:20] = count.to_bytes(4, order)
    header[20:24] = len(commands).to_bytes(4, order)
    return bytes(header) + commands


def macho_parent(segment_name: str, vmaddr: int, vmsize: int, read_only: bool = True, *, more=()) -> bytes:
    """The file behind a Mach-O view: one segment ``segment_name`` at ``vmaddr`` that maps the start of the file
    (``SG_READ_ONLY`` when ``read_only``), plus the segment commands ``more``."""
    segments = [(segment_name, vmaddr, vmsize, 0, vmsize, 3, SG_READ_ONLY if read_only else 0)] + list(more)
    return macho_headers(segments)


class Builder:
    def __init__(self, pointer_size: int = 8, little_endian: bool = True, rodata: int = RODATA,
                 data: int = DATA, data_kind: str = KIND_RELRO) -> None:
        self.ps = pointer_size
        #: The kind of the data region of :meth:`image` (``.data.rel.ro`` is relocation read-only).
        self.data_kind = data_kind
        self.order = "little" if little_endian else "big"
        self.rodata_base = rodata
        self.data_base = data
        self.rodata = bytearray()
        self.data = bytearray()
        self._strings: Dict[str, int] = {}

    # -- read-only data
    def raw_rodata(self, blob: bytes) -> int:
        address = self.rodata_base + len(self.rodata)
        self.rodata += blob
        return address

    def string(self, text: str) -> int:
        if text not in self._strings:
            self._strings[text] = self.raw_rodata(text.encode("utf-8"))
        return self._strings[text]

    # -- data
    def align(self, alignment: Optional[int] = None) -> None:
        alignment = alignment or self.ps
        while len(self.data) % alignment:
            self.data.append(0)

    def word(self, value: int) -> int:
        self.align()
        address = self.data_base + len(self.data)
        self.data += value.to_bytes(self.ps, self.order)
        return address

    def u32(self, value: int) -> None:
        self.data += value.to_bytes(4, self.order)

    def pair(self, pointer: int, length: int) -> int:
        address = self.word(pointer)
        self.word(length)
        return address

    def str_pair(self, text: str) -> Tuple[int, int]:
        target = self.string(text)
        return self.pair(target, len(text.encode("utf-8"))), target

    def location(self, file: str, line: int, column: int) -> int:
        address, _ = self.str_pair(file)
        self.u32(line)
        self.u32(column)
        return address

    def filler(self, count: int = 1) -> None:
        for _ in range(count):
            self.word(0)

    # -- outputs
    def image(self) -> Image:
        regions = [Region(self.rodata_base, bytes(self.rodata), ".rodata", KIND_RODATA)]
        if self.data:
            regions.append(Region(self.data_base, bytes(self.data), ".data.rel.ro" if self.data_kind == KIND_RELRO
                                  else ".data", self.data_kind))
        return Image(regions, pointer_size=self.ps, little_endian=self.order == "little")

    def view(self, bn, *, functions: List[int] = (), code_refs: List[Tuple[int, int]] = (),
             call_edges: List[Tuple[int, int]] = (), code_size: int = 0x1000, raw: Optional[bytes] = None,
             view_type: str = "ELF", relro: bool = True):
        """A fake view: .rodata, .data.rel.ro and .text, with the given functions, code refs and calls.

        The file behind it (``parent_view``) is ``raw`` when given; otherwise, with ``relro``, the ELF
        program headers whose ``PT_GNU_RELRO`` range covers the data (so ``.data.rel.ro`` is proven
        read-only after relocation), and without ``relro`` there is no file view.
        """
        start = self.rodata_base
        end = CODE + code_size
        blob = bytearray(end - start)
        blob[0:len(self.rodata)] = self.rodata
        blob[self.data_base - start:self.data_base - start + len(self.data)] = self.data
        sem = bn.SectionSemantics
        flags = bn.SegmentFlag
        sections = [bn.Section(".rodata", self.rodata_base, max(1, len(self.rodata)), sem.ReadOnlyDataSectionSemantics),
                    bn.Section(".data.rel.ro", self.data_base, max(1, len(self.data)),
                               sem.ReadWriteDataSectionSemantics),
                    bn.Section(".text", CODE, code_size, sem.ReadOnlyCodeSectionSemantics)]
        segments = [bn.Segment(self.rodata_base, self.data_base - self.rodata_base, flags.SegmentReadable),
                    bn.Segment(self.data_base, CODE - self.data_base, flags.SegmentReadable | flags.SegmentWritable),
                    bn.Segment(CODE, code_size, flags.SegmentReadable | flags.SegmentExecutable)]
        arch = bn.Architecture("x86_64" if self.ps == 8 else "x86", self.ps,
                               bn.Endianness.LittleEndian if self.order == "little" else bn.Endianness.BigEndian)
        if raw is None and relro:
            raw = elf_headers(self.ps, self.order == "little",
                              [(start, self.data_base - start), (self.data_base, CODE - self.data_base),
                               (CODE, code_size)], [(self.data_base, CODE - self.data_base)])
        parent = bn.BinaryView(raw, view_type="Raw") if raw is not None else None
        view = bn.BinaryView(bytes(blob), start=start, arch=arch, platform=bn.Platform("linux-x86_64", arch),
                             segments=segments, sections=sections, view_type=view_type, parent_view=parent)
        for function in functions:
            view.add_fake_function(function)
        view.code_refs = list(code_refs)
        view.call_edges = list(call_edges)
        return view


def sample(bn=None, *, pointer_size: int = 8, little_endian: bool = True):
    """A small program: first-party, std, registry and git locations, strings and a call graph.

    Returns ``(builder, info)``; ``info`` names the addresses.  With ``bn`` it also builds the view
    (``info["view"]``).
    """
    b = Builder(pointer_size, little_endian)
    info: Dict[str, object] = {}
    b.raw_rodata(b"\x00" * 8)
    info["hello"] = b.str_pair("Hello, world!\n")
    info["greeting"] = b.str_pair("called `Option::unwrap()` on a `None` value")
    b.filler()
    info["loc_main"] = b.location(MAIN, 10, 5)
    info["loc_main2"] = b.location(MAIN, 22, 13)
    info["loc_option"] = b.location(STD_OPTION, 2000, 5)
    info["loc_raw_vec"] = b.location(STD_RAW_VEC, 25, 5)
    info["loc_serde"] = b.location(SERDE, 1100, 9)
    info["loc_hashbrown"] = b.location(HASHBROWN, 300, 17)
    info["loc_git"] = b.location(GIT, 42, 1)
    b.filler()
    info["path_str"] = b.str_pair("src/lib.rs")
    b.raw_rodata(VERSION_TEXT.encode("ascii") + b"\x00")
    main, serde_fn, std_fn, helper, shared, deep, git_fn, lonely = (CODE + 0x100 * i for i in range(8))
    info.update(main=main, serde_fn=serde_fn, std_fn=std_fn, helper=helper, shared=shared, deep=deep,
                git_fn=git_fn, lonely=lonely)
    code_refs = [
        (main + 0x10, info["loc_main"]), (main + 0x20, info["loc_main2"]), (main + 0x30, info["loc_raw_vec"]),
        (serde_fn + 0x10, info["loc_serde"]), (serde_fn + 0x18, info["loc_option"]),
        (std_fn + 0x10, info["loc_option"]), (std_fn + 0x20, info["loc_hashbrown"]),
        (git_fn + 0x10, info["loc_git"]),
    ]
    call_edges = [(main, helper), (main, shared), (serde_fn, shared), (helper, deep), (deep, deep)]
    info["code_refs"] = code_refs
    info["call_edges"] = call_edges
    if bn is not None:
        info["view"] = b.view(bn, functions=[main, serde_fn, std_fn, helper, shared, deep, git_fn, lonely],
                              code_refs=code_refs, call_edges=call_edges)
    return b, info
