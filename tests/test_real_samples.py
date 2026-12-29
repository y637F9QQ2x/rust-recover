"""Opt-in: run the core over real Rust PE executables (``RUST_RECOVER_SAMPLES=<folder>``); skipped by default."""

from __future__ import annotations

import os

import pytest

from pe_image import image_from_pe
from rust_recover.core.detect import detect
from rust_recover.core.location import match_locations
from rust_recover.core.paths import KIND_UNKNOWN, classify
from rust_recover.core.report import crate_inventory
from rust_recover.core.strslice import scan

FOLDER = os.environ.get("RUST_RECOVER_SAMPLES", "")
SAMPLES = sorted(os.path.join(FOLDER, name) for name in os.listdir(FOLDER)) if os.path.isdir(FOLDER) else []
pytestmark = pytest.mark.skipif(not SAMPLES, reason="RUST_RECOVER_SAMPLES is not set to a folder of executables")


@pytest.mark.parametrize("path", SAMPLES, ids=os.path.basename)
def test_real_rust_executable(path):
    with open(path, "rb") as handle:
        blob = handle.read()
    img = image_from_pe(blob)
    det = detect(img, blob)
    assert det.is_rust and det.rustc_commit
    strings = scan(img)
    locations = match_locations(img, strings)
    assert strings.strings and locations.locations
    for loc in locations.locations:
        assert classify(loc.file).kind != KIND_UNKNOWN and loc.line >= 1 and loc.column >= 1
    kinds = {crate.kind for crate in crate_inventory(strings, locations)}
    assert "std" in kinds or "registry" in kinds
