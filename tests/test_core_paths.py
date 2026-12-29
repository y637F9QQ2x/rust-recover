from __future__ import annotations

import pytest

from rust_recover.core.paths import (KIND_FIRST_PARTY, KIND_GIT, KIND_REGISTRY, KIND_STD, KIND_UNKNOWN, SEMVER_RE,
                                     classify, is_rust_source_path, split_crate_dir)
from rustimage import RUSTC_COMMIT

H = RUSTC_COMMIT
IDX = "index.crates.io-6f17d22bba15001f"


@pytest.mark.parametrize("path, kind, crate, version", [
    (f"/rustc/{H}/library/core/src/option.rs", KIND_STD, "core", None),
    (f"/rustc/{H}\\library\\alloc\\src\\raw_vec.rs", KIND_STD, "alloc", None),
    (f"/rustc/{H}/src/libstd/panicking.rs", KIND_STD, "std", None),
    (f"/rustc/{H}/vendor/x/lib.rs", KIND_STD, None, None),
    ("/opt/u/.rustup/toolchains/stable-x86_64-unknown-linux-gnu/lib/rustlib/src/rust/library/std/src/io/mod.rs",
     KIND_STD, "std", None),
    ("library/core/src/fmt/mod.rs", KIND_STD, "core", None),
    (f"/opt/u/.cargo/registry/src/{IDX}/serde-1.0.188/src/de/mod.rs", KIND_REGISTRY, "serde", "1.0.188"),
    (f"D:\\a\\runner\\.cargo\\registry\\src\\{IDX}\\hyper-rustls-0.27.7\\src\\connector.rs", KIND_REGISTRY,
     "hyper-rustls", "0.27.7"),
    (f"/c/registry/src/{IDX}/sha-1-0.10.0/src/lib.rs", KIND_REGISTRY, "sha-1", "0.10.0"),
    (f"/r/registry/src/{IDX}/foo-1.0.0-alpha.1+build.5/src/lib.rs", KIND_REGISTRY, "foo", "1.0.0-alpha.1+build.5"),
    (f"/r/registry/src/{IDX}/odd/src/lib.rs", KIND_REGISTRY, "odd", None),
    ("/h/.cargo/git/checkouts/tokio-0123456789abcdef/a1b2c3d/tokio/src/lib.rs", KIND_GIT, "tokio", "a1b2c3d"),
    ("/h/.cargo/git/checkouts/plain/rev/src/lib.rs", KIND_GIT, "plain", "rev"),
    ("src/main.rs", KIND_FIRST_PARTY, None, None),
    ("crates\\uv-cli\\src\\lib.rs", KIND_FIRST_PARTY, "uv-cli", None),
    ("member/src/lib.rs", KIND_FIRST_PARTY, "member", None),
    ("/opt/u/proj/src/main.rs", KIND_FIRST_PARTY, None, None),
    ("C:\\work\\proj\\src\\main.rs", KIND_FIRST_PARTY, None, None),
    ("library/notstd/src/x.rs", KIND_FIRST_PARTY, None, None),
])
def test_classification_table(path, kind, crate, version):
    source = classify(path)
    assert (source.kind, source.crate, source.version) == (kind, crate, version)
    assert source.path == path


def test_details_and_labels():
    std = classify(f"/rustc/{H}/library/core/src/option.rs")
    assert std.commit == H and std.relative == "src/option.rs" and std.label == KIND_STD
    reg = classify(f"/cargo/registry/src/{IDX}/hashbrown-0.14.0/src/raw/mod.rs")
    assert reg.registry == IDX and reg.relative == "src/raw/mod.rs" and reg.toolchain_build
    assert reg.label == "registry:hashbrown@0.14.0"
    assert classify(f"/r/registry/src/{IDX}/odd/src/lib.rs").label == "registry:odd"
    assert classify("/h/git/checkouts/x-0123456789abcdef/r1/src/lib.rs").label == "git:x@r1"
    assert classify("src/lib.rs").label == KIND_FIRST_PARTY
    unknown = classify("not a path")
    assert unknown.kind == KIND_UNKNOWN and unknown.label is None
    assert classify(42).path == ""  # type: ignore[arg-type]


@pytest.mark.parametrize("text, expected", [
    ("src/main.rs", True), ("a.rs", True), (".rs", False), ("x/ .rs", False), ("src/main.rs\n", False),
    ("src/ma\x01in.rs", False), ("src/main.r", False), ("x" * 5000 + ".rs", False), (b"a.rs", False),
])
def test_is_rust_source_path(text, expected):
    assert is_rust_source_path(text) is expected


@pytest.mark.parametrize("name, expected", [
    ("serde-1.0.188", ("serde", "1.0.188")), ("sha-1-0.10.0", ("sha-1", "0.10.0")),
    ("windows_x86_64_msvc-0.52.6", ("windows_x86_64_msvc", "0.52.6")),
    ("foo-1.2.3-rc.1", ("foo", "1.2.3-rc.1")), ("foo-1.2.3+meta", ("foo", "1.2.3+meta")),
    ("foo", None), ("foo-1.2", None), ("-1.2.3", None), ("foo-01.2.3", None), ("9x-1.0.0", None), ("foo-", None),
])
def test_split_crate_dir(name, expected):
    assert split_crate_dir(name) == expected


def test_semver_rejects_bad_prerelease():
    assert SEMVER_RE.match("1.0.0-alpha")
    assert not SEMVER_RE.match("1.0.0-01")
    assert not SEMVER_RE.match("1.0.0-")


# cargo home layouts (no ``src/``)

#: Paths of the standard library's own dependencies in newer official toolchain builds (seen in uv.exe).
TOOLCHAIN_HASHBROWN = "/cargo/registry/25cdd57fae9f0462\\hashbrown-0.17.1\\src\\raw.rs"
TOOLCHAIN_DEMANGLE = "/cargo/registry/25cdd57fae9f0462/rustc-demangle-0.1.28/src/v0.rs"


@pytest.mark.parametrize("path, crate, version, toolchain", [
    (TOOLCHAIN_HASHBROWN, "hashbrown", "0.17.1", True),
    (TOOLCHAIN_DEMANGLE, "rustc-demangle", "0.1.28", True),
    ("/opt/u/.cargo/registry/0123abcd/serde-1.0.188/src/lib.rs", "serde", "1.0.188", False),
    ("D:\\b\\u\\.cargo\\registry\\idx\\sha-1-0.10.0\\src\\lib.rs", "sha-1", "0.10.0", False),
    ("/opt/u/.cargo/registry/src/idx/odd.rs", None, None, False),
    ("/cargo/registry/cache/thing.rs", None, None, True),
    ("/cargo/registry/src/x.rs", None, None, True),
])
def test_cargo_registry_without_src(path, crate, version, toolchain):
    source = classify(path)
    assert (source.kind, source.crate, source.version, source.toolchain_build) == \
        (KIND_REGISTRY, crate, version, toolchain)
    assert source.label == (f"registry:{crate}@{version}" if crate else "registry:unknown")


def test_toolchain_dependency_layout_details():
    source = classify(TOOLCHAIN_HASHBROWN)
    assert source.registry == "25cdd57fae9f0462" and source.relative == "src/raw.rs"
    git = classify("/cargo/git/checkouts/x-0123456789abcdef/r1/src/lib.rs")
    assert git.kind == KIND_GIT and git.toolchain_build
    odd_git = classify("/h/.cargo/git/db/x.rs")
    assert (odd_git.kind, odd_git.crate, odd_git.label) == (KIND_GIT, None, "git:unknown")


def _cargo_paths(seed: int, count: int):
    """Seeded paths inside cargo homes: every layout, separator style and crate name shape."""
    import random
    rng = random.Random(seed)
    crates = ["serde", "hashbrown", "rustc-demangle", "sha-1", "windows_x86_64_msvc", "a", "x2"]
    versions = ["0.1.0", "1.0.188", "0.17.1", "2.0.0-rc.1", "1.2.3+build.7"]
    homes = ["/cargo", "/opt/u/.cargo", "D:/b/u/.cargo", "/a/b/cargo", ".cargo", "cargo"]
    for _ in range(count):
        home = rng.choice(homes)
        crate, version = rng.choice(crates), rng.choice(versions)
        index = rng.choice(["src/index.crates.io-6f17d22bba15001f", "%016x" % rng.getrandbits(64),
                            "index.crates.io-1949cf8c6b5b557f"])
        tail = rng.choice(["src/lib.rs", "src/raw/mod.rs", "build.rs", "benches/x/y.rs"])
        layout = rng.choice(["registry", "git", "odd"])
        if layout == "registry":
            path = f"{home}/registry/{index}/{crate}-{version}/{tail}"
            expected = (KIND_REGISTRY, crate, version)
        elif layout == "git":
            path = f"{home}/git/checkouts/{crate}-{rng.getrandbits(64):016x}/{rng.getrandbits(28):07x}/{tail}"
            expected = (KIND_GIT, crate, None)
        else:
            path = f"{home}/{rng.choice(['registry', 'git'])}/{tail}"
            expected = None
        if rng.random() < 0.5:
            path = path.replace("/", "\\")
        yield path, home, expected


def test_property_cargo_home_paths_are_never_first_party():
    for path, home, expected in _cargo_paths(20261228, 3000):
        source = classify(path)
        assert source.kind in (KIND_REGISTRY, KIND_GIT), path
        assert source.label is not None and source.label != KIND_FIRST_PARTY, path
        assert source.toolchain_build == (home == "/cargo"), path
        if expected is not None:
            kind, crate, version = expected
            assert (source.kind, source.crate) == (kind, crate), path
            if kind == KIND_REGISTRY:
                assert source.version == version, path


# distribution toolchains and vendoring

@pytest.mark.parametrize("path, kind, crate, version", [
    ("/usr/src/rustc-1.75.0/library/core/src/option.rs", KIND_STD, "core", None),
    ("/builddir/build/BUILD/rustc-1.75.0-src/library/std/src/io/mod.rs", KIND_STD, "std", None),
    ("/build/rustc-1.75.0-src/library/alloc/src/raw_vec.rs", KIND_STD, "alloc", None),
    ("C:\\b\\rustc-1.80.0-src\\library\\std\\src\\sys\\pal\\windows\\mod.rs", KIND_STD, "std", None),
    ("/opt/x/rust/library/stdarch/crates/core_arch/src/x86/mod.rs", KIND_STD, "stdarch", None),
    ("/opt/x/whatever/library/core/src/fmt/mod.rs", KIND_STD, "core", None),
    ("/srv/u/proj/library/mylib/src/x.rs", KIND_FIRST_PARTY, None, None),
    ("/srv/u/rust-tool/library/mylib/src/x.rs", KIND_FIRST_PARTY, None, None),
    ("vendor/serde/src/de.rs", KIND_REGISTRY, "serde", None),
    ("/build/proj/vendor/serde/src/de.rs", KIND_REGISTRY, "serde", None),
    ("vendor\\serde-1.0.188\\src\\de.rs", KIND_REGISTRY, "serde", "1.0.188"),
    ("src/vendor/x.rs", KIND_FIRST_PARTY, None, None),
    ("vendor/bad name/src/x.rs", KIND_FIRST_PARTY, None, None),
    ("vendor/tiny/lib.rs", KIND_REGISTRY, "tiny", None),
    ("/opt/t/lib/rustlib/src/rust/vendor/x/lib.rs", KIND_STD, None, None),
    ("/usr/share/cargo/registry/serde-1.0.188/src/de.rs", KIND_REGISTRY, "serde", "1.0.188"),
])
def test_distribution_and_vendor_layouts(path, kind, crate, version):
    source = classify(path)
    assert (source.kind, source.crate, source.version) == (kind, crate, version), path


def test_vendor_and_debian_details():
    vendored = classify("/build/proj/vendor/serde-1.0.188/src/de.rs")
    assert vendored.registry == "vendor" and vendored.relative == "src/de.rs"
    assert vendored.label == "registry:serde@1.0.188" and not vendored.toolchain_build
    debian = classify("/usr/share/cargo/registry/serde-1.0.188/src/de.rs")
    assert debian.relative == "src/de.rs" and debian.label == "registry:serde@1.0.188"
    std = classify("/usr/src/rustc-1.75.0/library/core/src/option.rs")
    assert std.relative == "src/option.rs" and std.label == KIND_STD


def _std_paths(seed: int, count: int):
    """Seeded standard library paths under every toolchain source prefix style the classifier knows."""
    import random
    from rust_recover.core.paths import STD_CRATES
    rng = random.Random(seed)
    prefixes = [f"/rustc/{H}", "/usr/src/rustc-1.75.0", "/builddir/build/BUILD/rustc-1.75.0-src",
                "/build/rustc-1.80.1-src", "C:/b/rustc-1.82.0-src", "/opt/u/.rustup/toolchains/x/lib/rustlib/src/rust",
                "/opt/rustc-src", "/x/y/z", "D:/w", "/nix/store/abc-rust-1.75.0/rustc-1.75.0-src"]
    tails = ["src/lib.rs", "src/io/mod.rs", "src/fmt/mod.rs", "src/a/b/c.rs"]
    crates = sorted(STD_CRATES)
    for _ in range(count):
        prefix, crate, tail = rng.choice(prefixes), rng.choice(crates), rng.choice(tails)
        path = f"{prefix}/library/{crate}/{tail}"
        if rng.random() < 0.5:
            path = path.replace("/", "\\")
        yield path, crate


def test_property_std_sources_are_std_under_any_prefix():
    for path, crate in _std_paths(20261229, 3000):
        source = classify(path)
        assert (source.kind, source.crate, source.label) == (KIND_STD, crate, KIND_STD), path


def test_property_vendored_dependencies_are_never_first_party():
    import random
    rng = random.Random(4242)
    crates = ["serde", "sha-1", "windows_x86_64_msvc", "rustc-demangle", "a"]
    versions = ["0.1.0", "1.0.188", "2.0.0-rc.1"]
    prefixes = ["", "/build/proj/", "C:/w/p/", "proj/", "/usr/src/app/"]
    for _ in range(2000):
        crate = rng.choice(crates)
        versioned = rng.random() < 0.5
        directory = f"{crate}-{rng.choice(versions)}" if versioned else crate
        path = f"{rng.choice(prefixes)}vendor/{directory}/src/{rng.choice(['lib.rs', 'de/mod.rs'])}"
        if rng.random() < 0.5:
            path = path.replace("/", "\\")
        source = classify(path)
        assert source.kind == KIND_REGISTRY and source.crate == crate and source.registry == "vendor", path
        assert source.label != KIND_FIRST_PARTY, path
