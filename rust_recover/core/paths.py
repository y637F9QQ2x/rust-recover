"""Classify Rust source paths (as stored in panic locations) by where the code came from.

Kinds: ``std`` (the standard library: ``/rustc/<commit>/library/<crate>/...``),
``registry`` (``.../registry/src/<index>/<crate>-<semver>/...``, and the
``/cargo/registry/<hash>/<crate>-<semver>/...`` layout without ``src/`` that
newer official toolchain builds use for the standard library's own
dependencies), ``git`` (``.../git/checkouts/<repo>-<hash>/<rev>/...``),
``first-party`` (any other ``.rs`` path, usually relative to the workspace) and
``unknown`` (not a Rust source path).  Windows backslashes are accepted.

The standard library is also recognized in the source trees of toolchains that
distributions build themselves (``/usr/src/rustc-<ver>/library/core/...``,
``/builddir/build/BUILD/rustc-<ver>-src/library/std/...``): a ``library/<crate>/``
directory below a ``rustc`` source directory, or any ``library/<std crate>/src/``
directory.  Vendored dependencies (``vendor/<crate>[-<semver>]/...``, as
``cargo vendor`` lays them out) and the Debian cargo registry
(``/usr/share/cargo/registry/<crate>-<semver>/...``) are registry code, never
first-party.

A path inside a cargo home (``.cargo/registry/``, ``.cargo/git/``, or the
toolchain builds' ``/cargo/registry/`` and ``/cargo/git/``) is never
first-party: when its layout is not recognized it is a registry (or git) path
whose crate is not known.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from .errors import checked

KIND_STD = "std"
KIND_REGISTRY = "registry"
KIND_GIT = "git"
KIND_FIRST_PARTY = "first-party"
KIND_UNKNOWN = "unknown"
KINDS = (KIND_STD, KIND_REGISTRY, KIND_GIT, KIND_FIRST_PARTY, KIND_UNKNOWN)

#: Longest path that is classified (longer text is ``unknown``).
MAX_PATH = 4096

#: Crates of the standard library's ``library/`` directory (for relative ``library/<crate>/src/...`` paths).
STD_CRATES = frozenset({
    "alloc", "backtrace", "core", "panic_abort", "panic_unwind", "portable-simd", "proc_macro",
    "profiler_builtins", "rtstartup", "rustc-std-workspace-alloc", "rustc-std-workspace-core",
    "rustc-std-workspace-std", "std", "std_detect", "stdarch", "sysroot", "test", "unwind", "compiler-builtins",
})

#: Semantic version: ``MAJOR.MINOR.PATCH[-pre][+build]`` (SemVer 2.0.0).
SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")
_CRATE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_RUSTC_RE = re.compile(r"/rustc/([0-9a-f]{40})/(.*)$")
_RUSTLIB_RE = re.compile(r"/lib/rustlib/src/rust/(.*)$")
_REGISTRY_RE = re.compile(r"(?:^|/)registry/src/([^/]+)/([^/]+)/(.*)$")
#: ``<cargo home>/registry/<index or hash>/<crate>-<semver>/...`` (no ``src/``; the crate directory must parse).
_CARGO_REGISTRY_RE = re.compile(r"(?:^|/)\.?cargo/registry/([^/]+)/([^/]+)/(.*)$")
#: Any path inside a cargo home's registry or git checkouts (never first-party code).
_CARGO_HOME_RE = re.compile(r"(?:^|/)\.?cargo/(registry|git)/(.*)$")
#: The cargo home of the Rust project's own release builds.
TOOLCHAIN_CARGO_HOME = "/cargo/"
_GIT_RE = re.compile(r"(?:^|/)git/checkouts/([^/]+)/([^/]+)/(.*)$")
_GIT_REPO_RE = re.compile(r"^(.+)-([0-9a-f]{16})$")
_WORKSPACE_CRATE_RE = re.compile(r"(?:^|/)crates/([^/]+)/")
_MEMBER_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)/src/")
_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
#: ``<cargo home>/registry/<crate>-<semver>/...`` (the Debian layout, ``/usr/share/cargo/registry/...``).
_CARGO_FLAT_REGISTRY_RE = re.compile(r"(?:^|/)\.?cargo/registry/([^/]+)/(.*)$")
#: A distribution-built toolchain's source directory: ``rustc``, ``rustc-1.75.0``, ``rustc-1.75.0-src``,
#: ``rust-1.75.0``, ``rustc-src`` ... followed (possibly a few levels down) by ``library/<crate>/<rest>``.
_RUSTC_SRC_LIBRARY_RE = re.compile(
    r"(?:^|/)rustc?(?:-(?:\d[^/]*|src|stable[^/]*|beta[^/]*|nightly[^/]*))?/(?:[^/]+/){0,3}?library/([^/]+)/(.+)$")
#: ``library/<crate>/src/<rest>`` anywhere in a path (accepted only for standard library crate names).
_LIBRARY_SRC_RE = re.compile(r"(?:^|/)library/([^/]+)/(src/.+)$")
#: ``vendor/<crate>[-<semver>]/<rest>`` (``cargo vendor``; the directory must be a valid crate name).
_VENDOR_RE = re.compile(r"(?:^|/)vendor/([^/]+)/(.+)$")


@dataclass(frozen=True)
class SourcePath:
    """A classified path; ``crate`` and ``version`` are ``None`` where the path does not say."""

    path: str
    kind: str
    crate: Optional[str] = None
    version: Optional[str] = None
    registry: Optional[str] = None
    relative: str = ""
    commit: Optional[str] = None
    #: The path is under ``/cargo/registry/`` or ``/cargo/git/``, the cargo home of the Rust project's own
    #: release builds, so the crate may be a dependency of the standard library rather than of the program.
    toolchain_build: bool = False

    @property
    def label(self) -> Optional[str]:
        """The origin label of code at this path (``None`` for unknown paths)."""
        if self.kind == KIND_STD:
            return KIND_STD
        if self.kind == KIND_FIRST_PARTY:
            return KIND_FIRST_PARTY
        if self.kind in (KIND_REGISTRY, KIND_GIT):
            return f"{self.kind}:{self.crate or 'unknown'}" + (f"@{self.version}" if self.version else "")
        return None


def normalize(path: str) -> str:
    return path.replace("\\", "/")


#: A control character (C0 or DEL): a path holding one is not a source path.
_CONTROL_RE = re.compile("[\x00-\x1f\x7f]")


def is_rust_source_path(text: str) -> bool:
    """A plausible ``.rs`` source path: no control characters, no line breaks, not too long.

    Only C-level work (no Python loop per character), at most :data:`MAX_PATH` characters examined: the
    suffix and length tests come first.  Callers that test many slices use :class:`SourcePathMemo`, which
    runs this once per distinct text.
    """
    if not isinstance(text, str) or not 4 <= len(text) <= MAX_PATH or not text.endswith(".rs"):
        return False
    if _CONTROL_RE.search(text) is not None:
        return False
    cut = max(text.rfind("/"), text.rfind("\\"))
    name = text[cut + 1:]
    return len(name) > 3 and not name.startswith(" ")


class SourcePathMemo:
    """:func:`is_rust_source_path` and :func:`classify` remembered per distinct text: the one memo every pass
    over slices and source paths uses.

    Slices that point to the same bytes share one ``str`` (see :mod:`.strslice`), and a ``str`` caches its
    hash, so millions of slices of a few texts cost one check per text, never one per slice.  One memo is kept
    per scan (``ScanResult.source_paths``) and passed to :func:`.origin.evidence_from_paths`; the crate
    inventory of the same scan uses it too, so each distinct path is classified once per analysis, not once
    per pass.  The memory is one entry per distinct text (never more than the slices and locations of one
    scan).
    """

    __slots__ = ("known", "checks", "sources", "classified")

    def __init__(self) -> None:
        self.known: dict = {}
        #: Texts actually tested (the memo answers every other call).
        self.checks = 0
        self.sources: dict = {}
        #: Paths actually classified (the memo answers every other call of :meth:`classify`).
        self.classified = 0

    def classify(self, path: str, compute: Optional[Callable[[str], "SourcePath"]] = None) -> "SourcePath":
        """:func:`classify` of ``path`` (``compute``, when given, is called in its place), computed once per
        distinct path whichever pass asks first."""
        found = self.sources.get(path)
        if found is None:
            self.classified += 1
            found = self.sources[path] = (compute if compute is not None else classify)(path)
        return found

    def __call__(self, text: str) -> bool:
        if not isinstance(text, str):
            return False
        found = self.known.get(text)
        if found is None:
            self.checks += 1
            found = self.known[text] = is_rust_source_path(text)
        return found


#: The longest prefix of a directory name that is a valid crate name (every shorter non-empty prefix is one too).
_CRATE_PREFIX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
#: The ``MAJOR.MINOR.PATCH`` head a version must start with (a cheap test before :data:`SEMVER_RE`).
_SEMVER_HEAD_RE = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:[-+]|$)")
#: Versions tested with :data:`SEMVER_RE` per directory name at most (a real crate directory needs one).
MAX_SEMVER_TRIES = 8


def split_crate_dir(name: str) -> Optional[Tuple[str, str]]:
    """``serde-1.0.188`` -> ``("serde", "1.0.188")``; crate names may contain hyphens and digits.

    Linear in ``name``: the crate name is checked once (a prefix of a valid crate name is a valid crate name,
    so only the hyphens inside the longest valid prefix are candidates), each candidate version is first tested
    by the anchored, cheap :data:`_SEMVER_HEAD_RE`, and at most :data:`MAX_SEMVER_TRIES` candidates run the full
    :data:`SEMVER_RE`.  A crafted name with thousands of ``-<digit>`` positions therefore costs O(len) work,
    not O(len^2).
    """
    prefix = _CRATE_PREFIX_RE.match(name)
    if prefix is None:
        return None
    limit = prefix.end()  # name[:index] is a valid crate name exactly when 1 <= index <= limit
    tries = 0
    index = name.find("-", 1)
    while 0 < index <= limit and index + 1 < len(name):
        if name[index + 1].isdigit() and _SEMVER_HEAD_RE.match(name, index + 1):
            tries += 1
            if tries > MAX_SEMVER_TRIES:
                return None
            version = name[index + 1:]
            if SEMVER_RE.match(version):
                return name[:index], version
        index = name.find("-", index + 1)
    return None


def _std(rest: str, commit: Optional[str], path: str) -> Optional[SourcePath]:
    parts = rest.split("/")
    if len(parts) >= 3 and parts[0] == "library" and parts[1]:
        return SourcePath(path, KIND_STD, parts[1], None, None, "/".join(parts[2:]), commit)
    if len(parts) >= 3 and parts[0] == "src" and parts[1].startswith("lib") and len(parts[1]) > 3:
        return SourcePath(path, KIND_STD, parts[1][3:], None, None, "/".join(parts[2:]), commit)
    return None


def _is_toolchain_build(norm: str) -> bool:
    return norm.startswith(TOOLCHAIN_CARGO_HOME + "registry/") or norm.startswith(TOOLCHAIN_CARGO_HOME + "git/")


def is_toolchain_build_path(path: str) -> bool:
    """``classify(path).toolchain_build`` for a registry or git path, without the regular expressions.

    A path under the toolchain builds' cargo home always matches :func:`_cargo_source` first, so for
    the registry and git kinds the flag is exactly this prefix test (the origin vote uses it per file).
    """
    return _is_toolchain_build(normalize(path))


def _cargo_source(norm: str, path: str) -> Optional[SourcePath]:
    """The registry or git classification of a path from a cargo home (``None``: not such a path).

    This is the one place that decides whether a path is third-party code fetched by cargo; every
    layout it does not recognize but that lies inside a cargo home still comes back as third-party
    (with an unknown crate), never as first-party.
    """
    toolchain = _is_toolchain_build(norm)
    match = _REGISTRY_RE.search(norm)
    if match is not None:
        index, crate_dir, relative = match.groups()
        split = split_crate_dir(crate_dir)
        crate, version = split if split is not None else (crate_dir, None)
        return SourcePath(path, KIND_REGISTRY, crate, version, index, relative, None, toolchain)
    match = _GIT_RE.search(norm)
    if match is not None:
        repo_dir, revision, relative = match.groups()
        repo = _GIT_REPO_RE.match(repo_dir)
        return SourcePath(path, KIND_GIT, repo.group(1) if repo else repo_dir, revision, None, relative, None,
                          toolchain)
    match = _CARGO_REGISTRY_RE.search(norm)
    if match is not None:
        index, crate_dir, relative = match.groups()
        split = split_crate_dir(crate_dir)
        if split is not None and index != "src":
            return SourcePath(path, KIND_REGISTRY, split[0], split[1], index, relative, None, toolchain)
    match = _CARGO_FLAT_REGISTRY_RE.search(norm)
    if match is not None:
        split = split_crate_dir(match.group(1))
        if split is not None:
            return SourcePath(path, KIND_REGISTRY, split[0], split[1], None, match.group(2), None, toolchain)
    match = _CARGO_HOME_RE.search(norm)
    if match is not None:
        kind = KIND_GIT if match.group(1) == "git" else KIND_REGISTRY
        return SourcePath(path, kind, None, None, None, match.group(2), None, toolchain)
    return None


def _distribution_std(norm: str, path: str) -> Optional[SourcePath]:
    """The standard library inside a toolchain source tree outside ``/rustc/<commit>/`` (``None``: not one)."""
    match = _RUSTC_SRC_LIBRARY_RE.search(norm)
    if match is not None and _CRATE_NAME_RE.match(match.group(1)):
        return SourcePath(path, KIND_STD, match.group(1), None, None, match.group(2))
    match = _LIBRARY_SRC_RE.search(norm)
    if match is not None and match.group(1) in STD_CRATES:
        return SourcePath(path, KIND_STD, match.group(1), None, None, match.group(2))
    return None


def _vendored(norm: str, path: str) -> Optional[SourcePath]:
    """A ``cargo vendor`` dependency (``None``: not one); registry code whose registry is ``vendor``."""
    match = _VENDOR_RE.search(norm)
    if match is None:
        return None
    crate_dir, relative = match.groups()
    split = split_crate_dir(crate_dir)
    if split is not None:
        return SourcePath(path, KIND_REGISTRY, split[0], split[1], "vendor", relative)
    if _CRATE_NAME_RE.match(crate_dir):
        return SourcePath(path, KIND_REGISTRY, crate_dir, None, "vendor", relative)
    return None


@checked
def classify(path: str) -> SourcePath:
    """Classify one source path (see the module documentation)."""
    if not is_rust_source_path(path):
        return SourcePath(str(path) if isinstance(path, str) else "", KIND_UNKNOWN)
    norm = normalize(path)
    match = _RUSTC_RE.search(norm)
    if match is not None:
        found = _std(match.group(2), match.group(1), path)
        return found if found is not None else SourcePath(path, KIND_STD, None, None, None, match.group(2),
                                                          match.group(1))
    match = _RUSTLIB_RE.search(norm)
    if match is not None:
        found = _std(match.group(1), None, path)
        return found if found is not None else SourcePath(path, KIND_STD, None, None, None, match.group(1))
    found = _cargo_source(norm, path)
    if found is not None:
        return found
    relative_path = not norm.startswith("/") and not _DRIVE_RE.match(norm)
    parts = norm.split("/")
    if relative_path and len(parts) >= 3 and parts[0] == "library" and parts[1] in STD_CRATES:
        return SourcePath(path, KIND_STD, parts[1], None, None, "/".join(parts[2:]))
    found = _distribution_std(norm, path) or _vendored(norm, path)
    if found is not None:
        return found
    crate = None
    match = _WORKSPACE_CRATE_RE.search(norm)
    if match is not None:
        crate = match.group(1)
    elif relative_path:
        member = _MEMBER_RE.match(norm)
        if member is not None:
            crate = member.group(1)
    return SourcePath(path, KIND_FIRST_PARTY, crate, None, None, norm)
