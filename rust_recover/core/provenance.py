"""Provenance of every value the plugin renders as a fact.

A value is a *static fact* only when it was read from file-backed image bytes that cannot change at run
time: read-only data, or data written only by the loader's relocations and proven read-only afterwards
(an ELF section inside a ``PT_GNU_RELRO`` range, a Mach-O ``__DATA_CONST`` section).  A ``&str`` pair or a
panic location record found in data that is writable at run time holds only its initial value: the
program may overwrite the pointer, the length, the line or the column.  Such a value is still reported
(dropping it would lose data), but every place that renders it (comments, tags, the reports and the
export) goes through :func:`qualify`, which appends :data:`UNCERTAIN_NOTE`.

A value chosen among several candidates that disagree (two rustc version strings, several ``/rustc/``
commits and no version string to pick one) is never rendered as one fact either: :func:`qualify` with
``ambiguity`` appends an ``(ambiguous: ...)`` note that names the candidates.  A value that wins only because
writable data (or the name order) broke a tie in the static evidence gets a ``(static tie: ...)`` note
(``tie``) that names the labels it tied with.

A value whose evidence may be incomplete because a cap cut part of it (a function origin resting on a panic
location or path string whose code references were cut at :data:`~rust_recover.bn_adapter.MAX_REFS_PER_ADDRESS`
or the run-wide cap, so which functions got that evidence, and how much, depends on Binary Ninja's reference
order) gets a ``(cut evidence: ...)`` note (``cut``).

A ``&str`` pair kept only by a tie rule (another reading of the same adjacent slots holds as many pairs) is
not a fact either, and neither is anything derived from it: the panic location whose file field it is, the
function origin evidence and the crate path it names.  :func:`certain` is the one decision of whether such a
value is a fact (static and not ambiguous); every value derived from an ambiguous pair carries
:data:`AMBIGUOUS_PAIR_NOTE` through :func:`qualify` (see :func:`pair_ambiguity`), and every change resting on it
is applied like an initial value in writable data (it never replaces an existing type).

The ``char[len]`` bytes of a slice whose byte range overlaps (but is not the same as) the byte range of another
kept slice are contested: two readings claim them, and which one is right does not depend on their address
order.  :func:`certain` with ``contested`` makes such an array uncertain whichever slice defines it, its comment
carries :data:`OVERLAPPING_BYTES_NOTE` (:func:`bytes_doubt`) and it never replaces an existing type.

This module is the one place that decides how provenance is rendered; the invariant tests assert that every
rendered fact either has static, unambiguous provenance or carries the note.
"""

from __future__ import annotations

from .errors import checked

#: Appended to every rendered value whose provenance is not static.
UNCERTAIN_NOTE = "(uncertain: initial value in writable data)"
#: Start of the note appended to a value picked among candidates that disagree.
AMBIGUOUS_PREFIX = "(ambiguous: "
#: Start of the note appended to a value whose static evidence ties with other values.
STATIC_TIE_PREFIX = "(static tie: "
#: The ambiguity note of a ``&str`` pair kept only by a tie rule, and of every value derived from one.
AMBIGUOUS_PAIR_NOTE = "another reading of the adjacent slots holds as many pairs"
#: Start of the note appended to a value whose evidence a cap may have cut.
CUT_PREFIX = "(cut evidence: "
#: Start of the note appended to a value whose bytes another reading claims too.
DOUBT_PREFIX = "(uncertain bytes: "
#: The doubt note of the ``char[len]`` bytes of a slice whose byte range overlaps (but is not the same as) the
#: byte range of another kept slice: the two readings of the bytes conflict, so neither array is a fact.
OVERLAPPING_BYTES_NOTE = "they overlap the bytes of another string slice"
#: ``provenance`` of a static fact in the export.
STATIC = "static"
#: ``provenance`` of an initial value in writable data in the export.
WRITABLE = "writable-initial-value"


def qualify(text: str, static: bool, ambiguity: str = "", tie: str = "", doubt: str = "", cut: str = "") -> str:
    """``text`` as it is rendered: unchanged for a static, unambiguous fact; with the notes otherwise.

    ``doubt`` (see :func:`bytes_doubt`) names a conflict over the bytes a value points to; ``cut`` says that a cap
    may have cut the evidence the value was chosen from."""
    if not static:
        text = f"{text} {UNCERTAIN_NOTE}"
    if ambiguity:
        text = f"{text} {AMBIGUOUS_PREFIX}{ambiguity})"
    if tie:
        text = f"{text} {STATIC_TIE_PREFIX}{tie})"
    if doubt:
        text = f"{text} {DOUBT_PREFIX}{doubt})"
    if cut:
        text = f"{text} {CUT_PREFIX}{cut})"
    return text


def label(static: bool) -> str:
    """The ``provenance`` value of the export."""
    return STATIC if static else WRITABLE


@checked
def certain(static: bool, ambiguous: bool = False, contested: bool = False) -> bool:
    """True only for a static, unambiguous, uncontested value: the one decision of whether a value derived from a
    ``&str`` pair (or a panic location record) is a fact that may be rendered without a note or replace an
    existing type.  ``contested``: another reading claims overlapping bytes (the ``char[len]`` of a slice whose
    bytes overlap the bytes of another kept slice, see :data:`OVERLAPPING_BYTES_NOTE`), so which reading is right
    is not known whatever the order of the readings."""
    return bool(static) and not bool(ambiguous) and not bool(contested)


@checked
def bytes_doubt(contested: bool) -> str:
    """The doubt note of the ``char[len]`` bytes of a slice whose bytes overlap another slice's (empty otherwise)."""
    return OVERLAPPING_BYTES_NOTE if contested else ""


@checked
def pair_ambiguity(ambiguous: bool) -> str:
    """The ambiguity note of a value derived from a ``&str`` pair kept only by a tie rule (empty otherwise)."""
    return AMBIGUOUS_PAIR_NOTE if ambiguous else ""


@checked
def merged_ambiguous(any_static: bool, any_certain: bool, any_unambiguous: bool) -> bool:
    """Whether a value named by several sources (``&str`` pairs, panic locations) carries the ambiguity note.

    ``any_static``: one source lies in static data; ``any_certain``: one is static and not ambiguous;
    ``any_unambiguous``: one is not ambiguous.  The value is ambiguous when a static source names it but no
    certain one does, or when every source is ambiguous.  So a value rendered without any note
    (``any_static`` and not ambiguous) always has a certain source.
    """
    return bool((any_static and not any_certain) or not any_unambiguous)
