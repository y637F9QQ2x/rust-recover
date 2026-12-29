from __future__ import annotations

import pytest

from rust_recover.core import detect as detect_module
from rust_recover.core.detect import (CONFIDENCE_HIGH, CONFIDENCE_LOW, CONFIDENCE_MEDIUM, CONFIDENCE_NONE, detect,
                                      summarize, windows)
from rust_recover.core.errors import Cancelled, ParseError
from rust_recover.core.image import Image, Region
from rustimage import RUSTC_COMMIT, VERSION_TEXT, sample


def _img(blob: bytes) -> Image:
    return Image([Region(0x1000, blob)])


def test_sample_is_detected_with_version_and_commit():
    builder, _ = sample()
    det = detect(builder.image())
    assert det.confidence == CONFIDENCE_HIGH and det.is_rust
    assert det.rustc_version == "1.75.0" and det.rustc_short_commit == "82e1608df" and det.rustc_date == "2023-12-21"
    assert det.rustc_commit == RUSTC_COMMIT
    assert "called `Option::unwrap()` on a `None` value" in det.markers
    kinds = {e.kind for e in det.evidence}
    assert kinds == {"version", "commit", "marker"}
    assert all(e.where.startswith("0x") for e in det.evidence)
    assert not det.evidence_capped


def test_version_only_in_raw_file_data():
    det = detect(_img(b"nothing here"), b"\x00" * 100 + b"rustc version 1.80.1-nightly (3f5fd8dd4 2024-08-06)\x00")
    assert det.confidence == CONFIDENCE_HIGH and det.rustc_version == "1.80.1-nightly"
    assert det.rustc_commit is None
    assert det.evidence[0].where == "file+0x64"


def test_commit_without_version_and_with_a_mismatching_short_hash():
    other = "a" * 40
    det = detect(_img(f"/rustc/{other}/library/std/src/x.rs and /rustc/{RUSTC_COMMIT}\\library".encode()))
    assert det.confidence == CONFIDENCE_HIGH and det.rustc_version is None
    # two commits and no version string to pick one: none is presented as the rustc commit
    assert det.commits == tuple(sorted({other, RUSTC_COMMIT})) and det.rustc_commit is None
    assert "ambiguous: 2 /rustc/ commits" in det.commit_text() and other in det.commit_text()
    assert det.rustc_label() == "ambiguous rustc commit"
    det = summarize(list(detect(_img(f"/rustc/{other}/x {VERSION_TEXT}".encode())).evidence))
    # no commit matches the short commit of the version string: none is paired with it
    assert det.rustc_short_commit == "82e1608df" and det.rustc_commit is None
    assert det.commit_text().startswith("82e1608df (ambiguous: short commit of the version string")
    single = detect(_img(f"/rustc/{other}/library/std/src/x.rs".encode()))
    assert single.rustc_commit == other and single.commit_text() == other


def test_confidence_levels():
    assert detect(_img(b"plain C program")).confidence == CONFIDENCE_NONE
    low = detect(_img(b"xx RUST_BACKTRACE xx RUST_BACKTRACE"))
    assert low.confidence == CONFIDENCE_LOW and not low.is_rust and low.markers == ("RUST_BACKTRACE",)
    medium = detect(_img(b"RUST_BACKTRACE capacity overflow"))
    assert medium.confidence == CONFIDENCE_MEDIUM and medium.is_rust


def test_matches_across_window_boundaries_are_found_once(monkeypatch):
    monkeypatch.setattr(detect_module, "WINDOW", 64)
    blob = b"x" * 50 + VERSION_TEXT.encode() + b"y" * 70 + b"RUST_BACKTRACE" + b"z" * 200

    def chunked(data, window=64, overlap=512):
        return windows(data, 64, overlap)
    monkeypatch.setattr(detect_module, "windows", chunked)
    det = detect(_img(blob))
    assert det.rustc_version == "1.75.0"
    assert [e.kind for e in det.evidence].count("version") == 1
    assert det.markers == ("RUST_BACKTRACE",)


def test_windows_cover_everything():
    data = memoryview(bytes(range(256)) * 3)
    parts = list(windows(data, 100, 10))
    assert [base for base, _, _ in parts] == list(range(0, 768, 100))
    assert all(len(chunk) <= 110 for _, chunk, _ in parts)
    with pytest.raises(ParseError):
        list(windows(data, 0, 10))


def test_evidence_cap_and_invalid_inputs():
    blob = b" ".join(f"/rustc/{i:040x}/".encode() for i in range(10))
    det = detect(_img(blob), max_evidence=3)
    assert len(det.evidence) == 3 and det.evidence_capped
    with pytest.raises(ParseError):
        detect("image")  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        detect(_img(b""), max_evidence=0)
    with pytest.raises(ParseError):
        detect(_img(b""), raw="text")  # type: ignore[arg-type]


def test_cancel():
    with pytest.raises(Cancelled):
        detect(_img(b"x" * 10), cancelled=lambda: True)


def test_detect_more_scans_only_the_raw_data():
    from rust_recover.core.detect import detect_more
    builder, _ = sample()
    img = builder.image()
    raw = b"zz" + VERSION_TEXT.encode() + b" /rustc/" + b"a" * 40 + b"/x"
    first = detect(_img(b"RUST_BACKTRACE"))
    assert detect_more(first, raw) == detect(_img(b"RUST_BACKTRACE"), raw)
    assert detect_more(detect(img), raw) == detect(img, raw)
    capped = detect(img, max_evidence=1)
    more = detect_more(capped, raw, max_evidence=1)
    assert more.evidence_capped and more.evidence == capped.evidence
    with pytest.raises(ParseError):
        detect_more("x", raw)  # type: ignore[arg-type]
    with pytest.raises(ParseError):
        detect_more(first, raw, max_evidence=0)
    with pytest.raises(ParseError):
        detect_more(first, "text")  # type: ignore[arg-type]
