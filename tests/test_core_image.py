from __future__ import annotations

import pytest

from rust_recover.core import image as image_module
from rust_recover.core.errors import ParseError
from rust_recover.core.image import KIND_DATA, KIND_RODATA, Image, Region


def test_regions_are_sorted_and_looked_up():
    img = Image([Region(0x2000, b"\x01" * 16, "b", KIND_DATA), Region(0x1000, b"abcd", "a"), Region(0x3000, b"")],
                pointer_size=4, little_endian=False, warnings=["w"])
    assert [r.name for r in img.regions] == ["a", "b"]
    assert img.pointer_size == 4 and not img.little_endian and img.warnings == ("w",)
    assert img.total_bytes == 20
    assert img.region_at(0x1003).name == "a"
    assert img.region_at(0x1004) is None and img.region_at(0xfff) is None and img.region_at("x") is None
    assert img.span(0x1001, 3) == (0, 1)
    assert img.span(0x1001, 4) is None and img.span(0x1000, -1) is None
    assert img.read(0x1001, 2) == b"bc"
    assert img.reader(1).u32(0) == 0x01010101
    assert len(img.regions[0]) == 4 and img.regions[0].end == 0x1004
    with pytest.raises(ParseError):
        img.read(0x1003, 2)
    with pytest.raises(ParseError):
        img.reader(5)


@pytest.mark.parametrize("regions, kwargs", [
    ([Region(0, b"x")], {"pointer_size": 2}),
    ([object()], {}),
    ([Region(-1, b"x")], {}),
    ([Region(0, "text")], {}),  # type: ignore[arg-type]
    ([Region(0, b"x", kind="code")], {}),
    ([Region(0, b"xxxx"), Region(2, b"yy")], {}),
    ([Region(0xFFFFFFFF, b"xx")], {"pointer_size": 4}),
])
def test_invalid_models_raise_parse_error(regions, kwargs):
    with pytest.raises(ParseError):
        Image(regions, **kwargs)


def test_size_and_count_caps(monkeypatch):
    monkeypatch.setattr(image_module, "MAX_IMAGE_BYTES", 8)
    with pytest.raises(ParseError):
        Image([Region(0, b"x" * 9)])
    monkeypatch.setattr(image_module, "MAX_IMAGE_BYTES", 1 << 20)
    monkeypatch.setattr(image_module, "MAX_REGIONS", 2)
    with pytest.raises(ParseError):
        Image([Region(i * 16, b"x", kind=KIND_RODATA) for i in range(3)])
