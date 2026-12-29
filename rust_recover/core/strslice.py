"""Find Rust ``&str`` slices: ``(pointer, length)`` pairs in data whose target is UTF-8 text in read-only data.

A ``&str`` is a fat pointer: a pointer-sized address followed by a
pointer-sized byte length.  rustc stores the pairs of string constants in
read-only (or relocation read-only) data and the string bytes, without a NUL
terminator, in read-only data.  A pair is accepted when it is pointer-aligned,
its length is within the configured bounds, its target range lies inside one
read-only data region and the bytes there are valid, printable UTF-8 without a
NUL byte.  Every pointer-sized slot is examined as a pair start, also a pair whose
two slots cross into the next region where regions touch (read with :meth:`Image.read_across`, as
static as the weakest region holding it, never dropped).  A candidate
whose string bytes overlap the bytes of a candidate pair is rejected (pointer
bytes are not text); the rest are accepted in address order, and a candidate
that overlaps an accepted pair is an alternate parse of the same bytes and is
counted, not accepted.  Of the parses of a run of candidates in adjacent
slots, the one holding the most pairs wins, so two genuine pairs are never
lost to one misread pair that straddles them.  Among parses holding equally
many pairs, address order decides, with one exception: when two candidates
start in adjacent slots, the shared slot is the length of the first and the
pointer of the second, so it is a valid text address.  On an image whose
read-only data starts below ``max_length`` a pointer can pass as a length.
When that "length", read as an address, points into the first candidate's own
text (``0 < target <= length``), it is taken as the second candidate's pointer:
the first gives way (and is counted as an alternate pair), unless the second
gives way to a third in turn.  Like the location matcher's ``pointer_like``
check, this keeps a pointer from being taken as a length.  A pair kept only by a tie rule (address order, or
the give-way rule: another reading of the same slots holds as many pairs without it) is not a fact:
``RustStr.ambiguous`` is set, its
comment carries an ``(ambiguous: ...)`` note (:meth:`RustStr.ambiguity`, rendered through
:func:`.provenance.qualify`) and the export marks it; so does every value derived from it (a panic location,
a function origin, a crate), and its data variables never replace an existing type (:func:`.provenance.certain`).  Rejected candidates are kept in the result so the
report and the export can list them.

Provenance: the string bytes always lie in read-only data; the pair itself may lie in read-only,
relocation read-only or writable data.  ``RustStr.static`` is False for a pair in data writable at run
time (its pointer and length are initial values only); every renderer marks such a slice through
:func:`.provenance.qualify`.

Of several kept pairs that point to the same bytes, one defines them (``define_bytes``): a certain pair when
any of them is certain, so the ``char[len]`` bytes are a fact exactly when some pair naming them is, whatever
the address order of the pairs.  Slices whose byte ranges overlap without being the same are a conflict:
two readings claim the same bytes.  The lowest range (then the longest, then a certain pair) defines its
``char[len]`` and the overlapping ones do not, but every slice of such a cluster of chained overlaps gets
``bytes_overlap`` (``bytes_certain`` is False, its comment carries the
:data:`.provenance.OVERLAPPING_BYTES_NOTE` note, counted in ``bytes_uncertain`` and warned about by the
adapter), so no ``char[len]`` that overlaps another slice's bytes is a fact, whatever the order of the targets.

Memory is bounded: slices that point to the same bytes share one decoded
text, failed decodes are remembered, and the decoded text of distinct slices
is kept up to :data:`MAX_TEXT_MEMORY` bytes; past it the scan stops and says so
(``capped`` and ``text_capped``).

Work is bounded too: every candidate costs the bytes it examines (a NUL
search that stops at the first NUL, then the copy and the decode), and the
scan stops after :data:`MAX_DECODE_WORK` such bytes (``capped`` and
``decode_capped``).  Cancellation is polled every :data:`CHECK_WORK` examined
bytes as well as every :data:`CHECK_EVERY` slots, so long candidates (up to
:data:`MAX_LENGTH_LIMIT` bytes each) cannot delay it.
"""

from __future__ import annotations

import bisect
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .errors import ParseError, Poller, checked, sorted_polled
from .image import KIND_DATA, KIND_RELRO, KIND_RODATA, STATIC_KINDS, Image
from .paths import SourcePathMemo
from .provenance import AMBIGUOUS_PAIR_NOTE, bytes_doubt, certain, pair_ambiguity  # noqa: F401 - AMBIGUOUS_PAIR_NOTE is re-exported

#: Slots between cancellation checks.
CHECK_EVERY = 1 << 16
#: Pointer-sized slots decoded at a time (bounds the memory of a scan).
BLOCK = 1 << 16
#: Hard upper bound of ``max_length`` (1 MiB).
MAX_LENGTH_LIMIT = 1 << 20
#: Hard upper bound of ``max_results``.
MAX_RESULTS_LIMIT = 5_000_000
#: Memory of the decoded text of distinct slices one scan keeps at most (64 MiB of ``str`` objects).
MAX_TEXT_MEMORY = 64 * 1024 * 1024
#: Failed decodes remembered at most (the memory is cleared when full).
MAX_FAILED_CACHE = 1 << 16
#: Bytes of candidate text one scan examines at most (NUL search, copy and decode).  Every step is C-level
#: work linear in the bytes (``_printable_bytes`` strips tab and line breaks from the bytes, never from the
#: decoded text, so non-ASCII text costs the same), about 2 to 6 s per 2 GiB measured on adversarial text that
#: fails ``str.isprintable``; cancellation is polled every :data:`CHECK_WORK` bytes.
MAX_DECODE_WORK = 1 << 31
#: Examined bytes between cancellation checks.
CHECK_WORK = 1 << 24
#: Items sorted by one C-level ``sorted`` call at most (see :func:`_sorted_polled` and :func:`.errors.sorted_polled`).
SORT_RUN = 1 << 16

CancelCheck = Optional[Callable[[], bool]]
Progress = Optional[Callable[[str], None]]


@dataclass(frozen=True)
class ScanOptions:
    min_length: int = 2
    max_length: int = 4096
    max_results: int = 200_000

    def validated(self) -> "ScanOptions":
        if not isinstance(self.min_length, int) or not isinstance(self.max_length, int) or \
                not isinstance(self.max_results, int):
            raise ParseError("scan options are integers")
        if not 1 <= self.min_length <= self.max_length <= MAX_LENGTH_LIMIT:
            raise ParseError(f"need 1 <= min_length <= max_length <= {MAX_LENGTH_LIMIT}")
        if not 0 <= self.max_results <= MAX_RESULTS_LIMIT:
            raise ParseError(f"max_results must be between 0 and {MAX_RESULTS_LIMIT}")
        return self


@dataclass(frozen=True, slots=True)
class RustStr:
    """A ``&str`` pair at ``address`` pointing to ``length`` bytes at ``target`` that decode to ``text``.

    ``define_bytes`` is False when another accepted slice already covers an
    overlapping byte range (the bytes are typed once).  ``static`` is False when the pair lies in data
    writable at run time (see :mod:`.provenance`).  ``ambiguous`` is True when the pair was kept only by a tie
    rule (address order or the give-way rule) among readings of adjacent slots that hold equally many pairs (see
    the module notes).
    """

    address: int
    target: int
    length: int
    text: str
    define_bytes: bool = True
    static: bool = True
    ambiguous: bool = False
    #: The byte range overlaps (but is not the same as) the byte range of another kept slice (see the module notes).
    bytes_overlap: bool = False

    @property
    def certain(self) -> bool:
        """Static and not ambiguous (:func:`.provenance.certain`): only then is the pair a fact."""
        return certain(self.static, self.ambiguous)

    @property
    def bytes_certain(self) -> bool:
        """The ``char[len]`` bytes are a fact: the pair is certain and no other kept slice claims overlapping bytes
        (:func:`.provenance.certain` with ``contested``)."""
        return certain(self.static, self.ambiguous, self.bytes_overlap)

    def ambiguity(self) -> str:
        """The text of the ambiguity note (empty when the pair is not ambiguous)."""
        return pair_ambiguity(self.ambiguous)

    def bytes_doubt(self) -> str:
        """The doubt note of the bytes (empty unless :attr:`bytes_overlap`)."""
        return bytes_doubt(self.bytes_overlap)


@dataclass(frozen=True)
class ScanResult:
    strings: Tuple[RustStr, ...] = ()
    #: ``max_results`` (also 0, which turns the scan off) or the text memory cap stopped the scan: there are at
    #: least ``len(strings)`` slices.
    capped: bool = False
    #: Slices whose bytes overlap (but are not the same as) the bytes of another slice.
    overlapping: int = 0
    #: Slices that point to the same bytes as an earlier slice.
    shared: int = 0
    #: Candidates dropped because their bytes overlap an accepted pair.
    rejected_pair_overlap: int = 0
    scanned_bytes: int = 0
    by_address: dict = field(default_factory=dict, compare=False, repr=False)
    #: :data:`MAX_TEXT_MEMORY` stopped the scan (``capped`` is set too).
    text_capped: bool = False
    #: The candidates counted in ``rejected_pair_overlap`` (their bytes overlap a pair), in address order.
    rejected: Tuple[RustStr, ...] = ()
    #: Candidates that overlap an accepted pair (another parse of the same pointer-sized slots).
    alternate_pairs: int = 0
    #: :data:`MAX_DECODE_WORK` (or the ``max_decode_work`` of :func:`scan`) stopped the scan (``capped`` is set too).
    decode_capped: bool = False
    #: Bytes of candidate text examined (charged against ``max_decode_work``).
    examined_bytes: int = 0
    #: :func:`.paths.is_rust_source_path` per distinct text, shared by every pass over these slices.
    source_paths: SourcePathMemo = field(default_factory=SourcePathMemo, compare=False, repr=False)
    #: Accepted pairs kept only by a tie rule (``RustStr.ambiguous``).
    ambiguous_pairs: int = 0
    #: Slices whose ``char[len]`` is defined although their bytes overlap another slice's bytes
    #: (``RustStr.bytes_overlap`` and ``define_bytes``): those arrays are typed as uncertain.
    bytes_uncertain: int = 0

    def at(self, address: int) -> Optional[RustStr]:
        return self.by_address.get(address)

    def is_source_path(self, item: RustStr) -> bool:
        """``item`` is a ``.rs`` source path; tested once per distinct text for all passes (see
        :class:`.paths.SourcePathMemo`), so the passes stay linear in the slices whatever their lengths."""
        return self.source_paths(item.text)


_LINE_BYTES = b"\t\n\r"


def _printable_bytes(text: str, data: bytes) -> bool:
    """``text`` (the strict UTF-8 decode of ``data``) is printable apart from tabs and line breaks.

    Tab, line feed and carriage return are allowed although ``str.isprintable`` rejects them.  They are
    single ASCII bytes that never occur inside a multi-byte UTF-8 sequence, so they are deleted from the
    bytes (``bytes.translate``, C-level and fast for any text) and the rest is decoded again: linear C-level
    work with no Python loop per character (``str.translate`` would be one for non-ASCII text).
    """
    if text.isprintable():
        return True
    stripped = data.translate(None, _LINE_BYTES)
    return len(stripped) != len(data) and stripped.decode("utf-8", "surrogatepass").isprintable()


def _printable(text: str) -> bool:
    """Every character is printable or a tab/newline (see :func:`_printable_bytes`)."""
    return _printable_bytes(text, text.encode("utf-8", "surrogatepass"))


def decode_text(data: bytes) -> Optional[str]:
    """``data`` as text when it is valid UTF-8 without NUL and every character is printable (or a tab/newline)."""
    if not data or b"\x00" in data:
        return None
    try:
        text = data.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None
    return text if _printable_bytes(text, data) else None


_CANCEL_MESSAGE = "cancelled while scanning for string slices"


class _TextCache:
    """Decoded text per ``(target, length)``: shared slices share one ``str``; the kept text is bounded."""

    def __init__(self, image: Image, limit: int, work_limit: int = MAX_DECODE_WORK) -> None:
        self.image = image
        self.limit = limit
        self.memory = 0
        self.texts: Dict[Tuple[int, int], str] = {}
        self.failed: set = set()
        self.full = False
        self.work_limit = work_limit
        #: Bytes examined so far (charged for every decode that is not answered from the cache).
        self.work = 0
        self.work_full = False

    def text(self, region: int, offset: int, target: int, length: int) -> Optional[str]:
        key = (target, length)
        found = self.texts.get(key)
        if found is not None:
            return found
        if key in self.failed:
            return None
        if self.work + length > self.work_limit:
            self.work_full = True
            return None
        data = self.image.regions[region].data
        nul = data.find(b"\x00", offset, offset + length)  # stops at the first NUL: no copy of failing text
        if nul >= 0:
            self.work += nul - offset + 1
            text = None
        else:
            self.work += 2 * length  # the copy and the decode
            text = decode_text(self.image.reader(region).bytes_at(offset, length))
        if text is None:
            if len(self.failed) >= MAX_FAILED_CACHE:
                self.failed.clear()
            self.failed.add(key)
            return None
        cost = sys.getsizeof(text)
        if self.memory + cost > self.limit:
            self.full = True
            return None
        self.memory += cost
        self.texts[key] = text
        return text


@checked
def scan(image: Image, options: ScanOptions = ScanOptions(), *, cancelled: CancelCheck = None,
         progress: Progress = None, max_decode_work: int = MAX_DECODE_WORK) -> ScanResult:
    """Every accepted ``&str`` pair in the data regions of ``image``, in address order.

    ``max_decode_work`` bounds the bytes of candidate text examined (see the module notes).
    """
    if not isinstance(image, Image):
        raise ParseError("scan needs an Image")
    if not isinstance(max_decode_work, int) or isinstance(max_decode_work, bool) or \
            not 0 < max_decode_work <= MAX_DECODE_WORK:
        raise ParseError(f"max_decode_work must be between 1 and {MAX_DECODE_WORK}")
    opts = options.validated()
    ps = image.pointer_size
    found: List[RustStr] = []
    capped = False
    scanned = 0
    if opts.max_results == 0:
        # turned off: the cap of 0 stopped the scan before its first slot, so the result is cut (partial), and
        # a plan built from it never takes away what an earlier run found
        return ScanResult(capped=True)
    cache = _TextCache(image, MAX_TEXT_MEMORY, max_decode_work)
    poll = Poller(cancelled, CHECK_EVERY, _CANCEL_MESSAGE)
    next_work_check = [CHECK_WORK]

    def consider(address: int, target: int, length: int, static: bool) -> bool:
        """Accept the candidate pair at ``address`` when its target is text; True when a cap stops the scan."""
        if length < opts.min_length or length > opts.max_length:
            return False
        span = image.span(target, length)
        if span is None or image.regions[span[0]].kind != KIND_RODATA:
            return False
        text = cache.text(span[0], span[1], target, length)
        if cache.work >= next_work_check[0]:
            poll.check()
            next_work_check[0] = cache.work + CHECK_WORK
        if cache.full or cache.work_full:
            return True
        if text is None:
            return False
        found.append(RustStr(address, target, length, text, True, static))
        return len(found) >= opts.max_results
    for index, region in enumerate(image.regions):
        if region.kind not in (KIND_RODATA, KIND_RELRO, KIND_DATA):
            continue  # pragma: no cover - Image only accepts these kinds
        static = region.kind in STATIC_KINDS
        reader = image.reader(index)
        first = (-region.start) % ps
        count = max(0, (len(region) - first) // ps)
        scanned += count * ps
        if progress is not None:
            progress(f"scanning {region.name or hex(region.start)} for string slices")
        block = 0
        values: List[int] = []
        for i in range(count - 1):  # every slot is a possible pair start; slots [block, block + len(values)) loaded
            if i + 1 >= block + len(values):
                block = i
                values = list(reader.iter_uints(first + block * ps, min(BLOCK + 1, count - block), ps))
                poll.check()
            poll()
            stop = consider(region.start + first + i * ps, values[i - block], values[i + 1 - block], static)
            if stop:
                capped = True
                break
        if not capped:
            # pairs whose two slots cross into the next region when it starts where this one ends (regions are
            # split where the kind or the section name changes): read across, as static as the weakest region
            capped = _across(image, index, consider)
        if capped:
            break
    return _resolve(found, ps, capped, scanned, cache.full, cache.work_full, cache.work, cancelled=cancelled)


def _across(image: Image, index: int, consider: Callable[[int, int, int, bool], bool]) -> bool:
    """Examine the pointer-aligned pairs that start in region ``index`` and end in the regions that follow it
    without a gap (at most two per region boundary, in address order); True when ``consider`` stops the scan.

    A pair whose slots lie in two regions is never dropped: its bytes are read with :meth:`Image.read_across` and
    it is static only when every region holding it is.  A pair starting below the region's start crosses the
    boundary before it and was examined there."""
    region = image.regions[index]
    following = index + 1
    if following >= len(image.regions) or image.regions[following].start != region.end:
        return False
    ps = image.pointer_size
    order = "little" if image.little_endian else "big"
    low = max(region.start, region.end - 2 * ps + 1)
    for address in range(low + (-low) % ps, region.end, ps):
        found = image.read_across(address, 2 * ps)
        if found is None:
            continue
        data, kind = found
        if consider(address, int.from_bytes(data[:ps], order), int.from_bytes(data[ps:], order),
                    kind in STATIC_KINDS):
            return True
    return False


def _length_is_pointer(item: RustStr, following: RustStr, ps: int) -> bool:
    """True when ``item``'s length slot is better read as the pointer of ``following`` (see the module notes)."""
    return following.address == item.address + ps and 0 < item.target <= item.length


def _select_pairs(usable: List[RustStr], ps: int, poll: Poller, ambiguous: Optional[set] = None) -> List[RustStr]:
    """The largest set of non-overlapping candidates; ties are broken by address order and the give-way rule.

    ``ambiguous`` (a set, when given) receives the addresses of the kept candidates that a tie rule chose:
    a reading without one of them holds as many pairs.  That covers a candidate kept by address order and the
    candidate kept because the one before it gave way (the give-way rule breaks the tie, it does not make the
    kept pair a fact).

    ``usable`` is in address order and each candidate covers two pointer-sized slots, so only candidates in
    adjacent slots conflict.  ``best[p]`` is the most pairs the candidates from ``p`` on can hold
    (linear dynamic programming); the walk then takes each candidate unless taking it would lose a pair,
    or it gives way to the next one and skipping it loses none.  When the plain address-order walk already
    holds the most pairs, its choice is returned unchanged.
    """
    count = len(usable)
    # right to left: a candidate gives way only to a following one that does not give way itself
    gives_way = [False] * count
    for position in range(count - 2, -1, -1):
        poll()
        gives_way[position] = not gives_way[position + 1] and \
            _length_is_pointer(usable[position], usable[position + 1], ps)
    after = [0] * count
    for position in range(count):
        poll()
        after[position] = position + 1 if position + 1 >= count or \
            usable[position + 1].address >= usable[position].address + 2 * ps else position + 2
    best = [0] * (count + 2)
    for position in range(count - 1, -1, -1):
        poll()
        best[position] = max(1 + best[after[position]], best[position + 1])
    kept: List[RustStr] = []
    position = 0
    while position < count:
        poll()
        take = 1 + best[after[position]] == best[position]
        if take and gives_way[position] and best[position + 1] == best[position]:
            take = False
            if ambiguous is not None:
                # the give-way rule broke a tie: the reading that takes this candidate instead of the next holds
                # as many pairs, so the next one (always taken here, see the notes) is kept by a rule, not a fact
                ambiguous.add(usable[position + 1].address)
        if take:
            kept.append(usable[position])
            if ambiguous is not None and best[position + 1] == best[position]:
                ambiguous.add(usable[position].address)  # a reading without it holds as many pairs
            position = after[position]
        else:
            position += 1
    return kept


def _sorted_polled(items: List[RustStr], key: Callable[[RustStr], tuple], poll: Poller) -> List[RustStr]:
    """``sorted(items, key=key)`` with cancellation polled throughout.

    One ``sorted`` call over millions of items is a C-level call that never polls (seconds for 2 million
    slices), so the items are sorted in runs of :data:`SORT_RUN` (each a short C-level call, polled between
    runs) and the runs are merged by :func:`heapq.merge`, polled per item: ``O(n log n)`` overall.
    """
    return sorted_polled(items, key, poll=poll, run=SORT_RUN)


def _resolve(found: List[RustStr], ps: int, capped: bool, scanned: int, text_capped: bool,
             decode_capped: bool = False, examined: int = 0, *, cancelled: CancelCheck = None) -> ScanResult:
    """Every pass is polled (:class:`~.errors.Poller`), so a cancel request is honored within a bounded number of
    items even with millions of candidates."""
    poll = Poller(cancelled, message=_CANCEL_MESSAGE)
    pair_starts = [s.address for s in poll.each(found)]  # sorted: regions and slots are visited in address order
    usable: List[RustStr] = []
    rejected: List[RustStr] = []
    for item in poll.each(found):
        # a string whose bytes overlap any candidate pair (including its own) is pointer data, not text
        index = bisect.bisect_left(pair_starts, item.target - 2 * ps + 1)
        if index < len(pair_starts) and pair_starts[index] < item.target + item.length:
            rejected.append(item)
        else:
            usable.append(item)
    ambiguous: set = set()
    kept = _select_pairs(usable, ps, poll, ambiguous)
    alternates = len(usable) - len(kept)
    # the pair that defines shared bytes is a certain one whenever any pair sharing them is certain, so whether
    # the bytes are a fact never depends on which of those pairs lies at the lower address
    order = _sorted_polled(kept, lambda s: (s.target, -s.length, not certain(s.static, s.address in ambiguous),
                                            s.address), poll)
    flags = {}
    covered_end = -1
    last: Optional[Tuple[int, int]] = None
    overlapping = shared = 0
    # A cluster is a run (in byte order) of slices whose byte ranges chain into each other by overlap.  A cluster
    # that holds more than one distinct (target, length) is contested: two readings claim the same bytes, so no
    # char[len] in it is a fact, whichever slice defines it and whatever the order of the targets.
    contested: set = set()
    cluster: List[int] = []
    cluster_key: Optional[Tuple[int, int]] = None
    cluster_end = -1
    mixed = False
    for item in poll.each(order):
        key = (item.target, item.length)
        if item.target >= cluster_end:
            if mixed:
                contested.update(cluster)
            cluster, cluster_key, mixed = [], key, False
        cluster.append(item.address)
        mixed = mixed or key != cluster_key
        cluster_end = max(cluster_end, item.target + item.length)
        if key == last:
            shared += 1
            flags[item.address] = False
            continue
        if item.target < covered_end:
            overlapping += 1
            flags[item.address] = False
        else:
            flags[item.address] = True
            covered_end = item.target + item.length
            last = key
    if mixed:
        contested.update(cluster)
    result = tuple(RustStr(s.address, s.target, s.length, s.text, flags[s.address], s.static,
                           s.address in ambiguous, s.address in contested) for s in poll.each(kept))
    by_address = {s.address: s for s in poll.each(result)}
    bytes_uncertain = sum(1 for s in poll.each(result) if s.bytes_overlap and s.define_bytes)
    return ScanResult(result, capped, overlapping, shared, len(rejected), scanned, by_address,
                      text_capped, tuple(rejected), alternates, decode_capped, examined,
                      ambiguous_pairs=len(ambiguous), bytes_uncertain=bytes_uncertain)
