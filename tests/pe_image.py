"""Test helper: a core :class:`Image` from a PE file's sections (for the opt-in real-binary tests).

Read-only initialized data sections become ``rodata`` regions, writable ones
``data`` regions; code sections are skipped, as the adapter does with Binary
Ninja's section semantics.
"""

from __future__ import annotations

import struct

from rust_recover.core.image import KIND_DATA, KIND_RODATA, Image, Region

_EXECUTE = 0x20000000
_WRITE = 0x80000000
_INITIALIZED = 0x00000040


def image_from_pe(blob: bytes) -> Image:
    if blob[:2] != b"MZ":
        raise ValueError("not a PE file")
    pe = struct.unpack_from("<I", blob, 0x3C)[0]
    if blob[pe:pe + 4] != b"PE\x00\x00":
        raise ValueError("no PE signature")
    sections, optional_size = struct.unpack_from("<H12xH", blob, pe + 6)
    optional = pe + 24
    magic = struct.unpack_from("<H", blob, optional)[0]
    pointer_size = 8 if magic == 0x20B else 4
    base = struct.unpack_from("<Q", blob, optional + 24)[0] if pointer_size == 8 else \
        struct.unpack_from("<I", blob, optional + 28)[0]
    table = optional + optional_size
    regions = []
    for index in range(sections):
        name, vsize, rva, rsize, rptr = struct.unpack_from("<8sIIII", blob, table + 40 * index)
        flags = struct.unpack_from("<I", blob, table + 40 * index + 36)[0]
        if flags & _EXECUTE or not flags & _INITIALIZED or not rsize:
            continue
        data = blob[rptr:rptr + min(vsize or rsize, rsize)]
        kind = KIND_DATA if flags & _WRITE else KIND_RODATA
        regions.append(Region(base + rva, data, name.rstrip(b"\x00").decode("ascii", "replace"), kind))
    return Image(regions, pointer_size=pointer_size)
