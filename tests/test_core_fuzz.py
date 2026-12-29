"""Seeded mutation fuzzing of every parser: only the core's ParseError may escape, and output stays bounded.

Functional checks only; there is no clock in these tests.
"""

from __future__ import annotations

import random

import pytest

from rust_recover.core.byte_reader import ByteReader
from rust_recover.core.detect import detect
from rust_recover.core.errors import ParseError
from rust_recover.core.image import KIND_DATA, KIND_RODATA, Image, Region
from rust_recover.core.location import match_locations
from rust_recover.core.origin import assign, evidence_from_paths, vote
from rust_recover.core.paths import classify
from rust_recover.core.plan import build_plan
from rust_recover.core.report import Analysis, crate_inventory, encode, markdown, to_json
from rust_recover.core.strslice import ScanOptions, scan
from rustimage import Builder, sample

ROUNDS = 2000
SEED = 20261228


def _mutate(rng: random.Random, blob: bytes, ps: int) -> bytes:
    data = bytearray(blob)
    choice = rng.randrange(5)
    if choice == 0 and data:  # bit flips
        for _ in range(rng.randint(1, 8)):
            index = rng.randrange(len(data))
            data[index] ^= 1 << rng.randrange(8)
    elif choice == 1:  # truncation
        del data[rng.randrange(len(data) + 1):]
    elif choice == 2 and len(data) >= ps:  # inflated length field
        offset = rng.randrange(0, len(data) - ps + 1) // ps * ps
        value = rng.choice([0, 1, 4096, 4097, (1 << (8 * ps)) - 1, rng.randrange(1 << (8 * ps))])
        data[offset:offset + ps] = value.to_bytes(ps, "little")
    elif choice == 3:  # random bytes spliced in
        at = rng.randrange(len(data) + 1)
        data[at:at] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 32)))
    elif data:  # pointer redirected into the read-only region
        offset = rng.randrange(0, len(data) - ps + 1) // ps * ps if len(data) >= ps else 0
        data[offset:offset + ps] = (0x10000 + rng.randrange(0x200)).to_bytes(ps, "little")[:ps]
    return bytes(data)


def _images(rng: random.Random):
    for ps in (8, 4):
        builder, _ = sample(pointer_size=ps)
        rodata, data = bytes(builder.rodata), bytes(builder.data)
        for _ in range(ROUNDS // 2):
            yield ps, _mutate(rng, rodata, ps), _mutate(rng, data, ps)


def _bounded_scan(img: Image):
    options = ScanOptions(min_length=1, max_length=256, max_results=500)
    strings = scan(img, options)
    assert len(strings.strings) <= 500
    for item in strings.strings:
        assert 1 <= item.length <= 256 and "\x00" not in item.text
        assert img.span(item.target, item.length) is not None
    locations = match_locations(img, strings, max_results=100)
    assert len(locations.locations) <= 100
    for loc in locations.locations:
        assert loc.line >= 1 and loc.column >= 1
    return strings, locations


def test_scan_and_locations_on_mutated_images():
    rng = random.Random(SEED)
    runs = 0
    for ps, rodata, data in _images(rng):
        try:
            img = Image([Region(0x10000, rodata, ".rodata", KIND_RODATA), Region(0x20000, data, ".data", KIND_DATA)],
                        pointer_size=ps)
        except ParseError:
            continue
        strings, locations = _bounded_scan(img)
        plan = build_plan(strings, locations, {}, {})
        assert len(plan.data_vars) <= 2 * len(strings.strings) + len(locations.locations)
        runs += 1
    assert runs >= ROUNDS * 0.9


def test_detect_on_mutated_data():
    rng = random.Random(SEED + 1)
    builder, _ = sample()
    blob = bytes(builder.rodata)
    for _ in range(ROUNDS):
        mutated = _mutate(rng, blob, 8)
        det = detect(Image([Region(0x1000, mutated)]), mutated[::-1], max_evidence=16)
        assert len(det.evidence) <= 16
        assert det.confidence in ("high", "medium", "low", "none")


def test_paths_and_origins_on_mutated_text():
    rng = random.Random(SEED + 2)
    seeds = ["src/main.rs", "/rustc/" + "a" * 40 + "/library/core/src/x.rs",
             "/h/.cargo/registry/src/idx/serde-1.0.188/src/lib.rs", "/h/.cargo/git/checkouts/x-0123456789abcdef/r/a.rs"]
    alphabet = "/\\.-+_0123456789abcdefrsx \x00\n\u00e9"
    paths = []
    for _ in range(ROUNDS):
        text = list(rng.choice(seeds))
        for _ in range(rng.randint(1, 6)):
            op = rng.randrange(3)
            at = rng.randrange(len(text) + 1)
            if op == 0:
                text.insert(at, rng.choice(alphabet))
            elif op == 1 and text:
                del text[min(at, len(text) - 1)]
            else:
                text = text[:at]
        path = "".join(text)
        source = classify(path)
        assert source.kind in ("std", "registry", "git", "first-party", "unknown")
        paths.append(path)
    origins = assign(evidence_from_paths({i: paths[i:i + 5] for i in range(0, len(paths), 5)}))
    callers = {10_000 + i: [rng.choice(list(origins) or [0]) for _ in range(rng.randint(0, 3))] for i in range(200)}
    result = vote(origins, callers, max_depth=3, max_count=50)
    assert result.voted <= 50


def test_byte_reader_random_reads():
    rng = random.Random(SEED + 3)
    data = bytes(rng.randrange(256) for _ in range(64))
    reader = ByteReader(data)
    for _ in range(ROUNDS):
        offset = rng.randint(-8, 80)
        size = rng.choice([1, 2, 3, 4, 8, 16])
        try:
            value = reader.uint(offset, size)
        except ParseError:
            continue
        assert 0 <= value < 1 << (8 * size)


def test_image_model_fuzz():
    rng = random.Random(SEED + 4)
    for _ in range(ROUNDS):
        regions = [Region(rng.choice([-1, 0, 0x1000, rng.randrange(1 << 33)]), bytes(rng.randrange(0, 64)),
                          kind=rng.choice([KIND_RODATA, KIND_DATA, "code"])) for _ in range(rng.randint(0, 4))]
        try:
            img = Image(regions, pointer_size=rng.choice([4, 8, 2]))
        except ParseError:
            continue
        _bounded_scan(img)


@pytest.mark.parametrize("ps", [4, 8])
def test_reports_on_mutated_images_are_valid_json(ps):
    rng = random.Random(SEED + ps)
    builder, _ = sample(pointer_size=ps)
    for _ in range(50):
        data = _mutate(rng, bytes(builder.data), ps)
        img = Image([Region(0x10000, bytes(builder.rodata)), Region(0x20000, data, kind=KIND_DATA)], pointer_size=ps)
        strings, locations = _bounded_scan(img)
        analysis = Analysis(detect(img), strings, locations, vote({}, {}), crate_inventory(strings, locations))
        assert encode(to_json(analysis)).endswith("\n")
        assert markdown(analysis).startswith("# Rust Metadata Recover")


def test_builder_round_trip_is_stable():
    b = Builder(4, False)
    b.location("src/x.rs", 3, 4)
    img = b.image()
    assert _bounded_scan(img)[1].locations[0].line == 3


def test_macho_load_commands_on_mutated_headers():
    """Mutated Mach-O headers: only ParseError escapes, and every proven range is a flagged segment command."""
    from rust_recover.core import macho
    from rustimage import SG_READ_ONLY, macho_headers

    rng = random.Random(SEED + 5)
    for ps in (8, 4):
        for little in (True, False):
            blob = macho_headers([("__TEXT", 0x1000, 0x1000, 0, 0x1000, 5, 0),
                                  ("__DATA_CONST", 0x2000, 0x1000, 0x1000, 0x1000, 3, SG_READ_ONLY),
                                  ("__DATA", 0x3000, 0x1000, 0x2000, 0x1000, 3, 0)], ps, little)
            for _ in range(ROUNDS // 4):
                data = _mutate(rng, blob, ps)
                try:
                    needed = macho.header_bytes_needed(data)
                    commands = macho.segment_commands(data)
                    found = macho.const_segments(commands)
                except ParseError:
                    continue
                assert needed <= macho.HEADER_BYTES_64 + macho.MAX_COMMAND_BYTES
                assert len(commands) * macho.MIN_COMMAND_BYTES <= len(data)
                flagged = {(s.vmaddr, s.vmaddr + s.vmsize, s.name) for s in commands if s.read_only_after_fixups}
                assert set(found.proven) <= flagged
                for lo, hi, _ in found.proven:  # nothing else claims a proven byte
                    assert sum(1 for s in commands if s.vmsize and s.vmaddr < hi and lo < s.vmaddr + s.vmsize) == 1
