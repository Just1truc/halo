"""Exact raw-text encoding for byte-level BPE tokenizers that caches the ids of each space-led chunk of a text, so a
corpus's recurring words skip the backend's pre-tokenizer regex. A tokenizer qualifies only where its pre-tokenizer
provably splits at every chunk cut; the rest, and any text the cache cannot vouch for, encode through the backend."""

import array
import itertools
import json
import logging
import queue
import re
import re._constants as sre_constants
import re._parser as sre_parser
import unicodedata
import weakref
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import regex
from tokenizers import Tokenizer, models

from halo.data.pipeline.native_chunk_bpe import NativeChunkBpe, NativeUnavailable, build_native_chunk_bpe
from halo.log import warn_once

logger = logging.getLogger(__name__)

# Cuts before every space that follows a non-space character, so each chunk after the first starts with its space.
_CHUNK_CUT = re.compile(r"(?<=\S)(?= )")

# A space after whitespace, where no cut falls: a text without one cuts before every space but a leading one, as
# ``str.split(" ")`` does. Found from the space, which the scan reaches faster than the whitespace before it.
_SPACE_AFTER_WHITESPACE = re.compile(r" (?<=\s )")

# Entries a cache holds before it is emptied, about 150 bytes each; a worker's corpus share rarely holds more.
_CACHE_LIMIT = 1 << 20

# Chunks and pieces the C encoder's threads cache together, about 80 bytes each, before each caches more on its own.
_SHARED_CACHE_LIMIT = 1 << 22

# Every character ``str.isspace`` accepts, which is what ``\s`` and ``\S`` mean to the stdlib ``re`` cutting chunks.
_WHITESPACE = "".join(c for c in map(chr, range(0x3001)) if c.isspace())

# A whitespace-free ``\p{...}`` class, as the stdlib parser reads the pattern for the cut analysis.
_PROPERTY_STAND_IN = "\\ue000"

_PROPERTY_CLASS = re.compile(r"\\([pP])\{([^}]*)\}")

# The property classes the stdlib engine lacks, spelled out by their ASCII members for the ASCII splitter. Under
# ``re.ASCII`` its ``\s``, ``\d`` and ``\w`` hold the ASCII members ``regex`` gives them (U+001C to U+001F not spaces).
_CLASS_ESCAPE = re.compile(r"\\[pP]\{[^}]*\}")

_ASCII = tuple(map(chr, range(128)))

# Where each ASCII character sits in the probe the ASCII splitter must split as ``regex`` does.
_ASCII_CONTEXTS = ("{c}", "a{c}", "{c} ", "A{c}b", "'{c}", "{c}'S", "\n{c}  x", "1{c}.", " {c}{c}", "{c}\r\n")

# The two characters the cut analysis tells apart: the space it cuts before, and any non-whitespace character.
_SPACE, _NON_SPACE = "space", "non-space"

_REPEATS = (sre_constants.MAX_REPEAT, sre_constants.MIN_REPEAT, sre_constants.POSSESSIVE_REPEAT)

# Texts each qualifying tokenizer encodes both ways before it is used: scripts, marks, digits, contractions, runs of
# whitespace and the control characters ``str.isspace`` counts as whitespace.
_PROBE_TEXTS = (
    "Hello world, it's 2024! I'M here and THEY'LL see. We've 1234567 items: 12,345.67",
    "  leading  and   inner   spaces\tand\ttabs \n\n\n  new  lines \r\n end  ",
    "中文字符 日本語のテキスト 한국어 텍스트 Ελληνικά русский العربية हिन्दी",
    "e\u0301 cafe\u0301 naïve Å ﬁ ǅ ǈ ʰ 𝐀𝐁 ⅷ ½ ²",
    "emoji 🚀🔥 x👩‍👩‍👧 /path/to//file\n/next ...?! ¿qué? «quote» — dash",
    "\x1c\x1d x \x85 y \u00a0 z \u2003 w \u3000 v\x0b\x0c u",
)

# This process's encoder per tokenizer, with the special-token mode it was built for (``None``: the tokenizer does
# not qualify).
_encoders: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

_native_off_warned: set[str] = set()


class _BackendOnly(Exception):
    """A chunk whose ids the cache cannot vouch for: its text encodes through the backend."""


class _Reach(NamedTuple):
    """What a pattern node can match: whether the empty string, which of the two analysed characters can start or end
    a match, and whether a match can hold a non-whitespace character followed by a space."""

    nullable: bool
    first: frozenset
    last: frozenset
    crosses: bool


_EMPTY_REACH = _Reach(True, frozenset(), frozenset(), False)


class _UnsupportedPattern(Exception):
    """A pre-tokenizer pattern the cut analysis cannot prove safe."""


def _byte_level_table() -> dict[int, str]:
    """``str.translate`` table from a latin-1 decoded byte to the character ByteLevel maps that byte to (GPT-2's)."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    shifted = (byte for byte in range(256) if byte not in printable)
    mapping = {byte: chr(byte) for byte in printable}
    mapping.update({byte: chr(256 + offset) for offset, byte in enumerate(shifted)})
    return mapping


_BYTE_LEVEL = _byte_level_table()


def _symbols(char: str) -> frozenset:
    if char == " ":
        return frozenset({_SPACE})
    return frozenset() if char.isspace() else frozenset({_NON_SPACE})


def _range_symbols(low: int, high: int) -> set:
    found = set()
    if low <= ord(" ") <= high:
        found.add(_SPACE)
    if high > 0x3000 or any(not chr(code).isspace() for code in range(low, high + 1)):
        found.add(_NON_SPACE)
    return found


def _class_symbols(items: list) -> frozenset:
    """The analysed characters a ``[...]`` set can match, over-approximated; a negated set is complemented against
    what its items surely hold."""
    negated, maybe, surely = False, set(), set()
    for op, arg in items:
        if op is sre_constants.NEGATE:
            negated = True
        elif op is sre_constants.LITERAL:
            maybe |= _symbols(chr(arg))
            surely |= _symbols(chr(arg)) - {_NON_SPACE}
        elif op is sre_constants.RANGE:
            maybe |= _range_symbols(*arg)
            surely |= _range_symbols(*arg) - {_NON_SPACE}
        elif op is sre_constants.CATEGORY and arg is sre_constants.CATEGORY_SPACE:
            maybe.add(_SPACE)
            surely.add(_SPACE)
        elif op is sre_constants.CATEGORY and arg is sre_constants.CATEGORY_NOT_SPACE:
            maybe.add(_NON_SPACE)
            surely.add(_NON_SPACE)
        elif op is sre_constants.CATEGORY and arg in (sre_constants.CATEGORY_DIGIT, sre_constants.CATEGORY_WORD):
            maybe.add(_NON_SPACE)
        else:
            maybe |= {_SPACE, _NON_SPACE}
    if not negated:
        return frozenset(maybe)
    return frozenset({_SPACE, _NON_SPACE} - surely)


def _char_reach(symbols: frozenset) -> _Reach:
    return _Reach(False, symbols, symbols, False)


def _concat(left: _Reach, right: _Reach) -> _Reach:
    return _Reach(
        left.nullable and right.nullable,
        left.first | (right.first if left.nullable else frozenset()),
        right.last | (left.last if right.nullable else frozenset()),
        left.crosses or right.crosses or (_NON_SPACE in left.last and _SPACE in right.first),
    )


def _sequence_reach(nodes) -> _Reach:
    reach = _EMPTY_REACH
    for op, arg in nodes:
        reach = _concat(reach, _node_reach(op, arg))
    return reach


def _node_reach(op, arg) -> _Reach:
    """Over-approximates what one parsed node matches; refuses what could see past a cut or behind one."""
    if op is sre_constants.LITERAL:
        return _char_reach(_symbols(chr(arg)))
    if op is sre_constants.NOT_LITERAL:
        return _char_reach(frozenset({_NON_SPACE} | ({_SPACE} if chr(arg) != " " else set())))
    if op is sre_constants.ANY:
        return _char_reach(frozenset({_SPACE, _NON_SPACE}))
    if op is sre_constants.IN:
        return _char_reach(_class_symbols(arg))
    if op is sre_constants.BRANCH:
        branches = [_sequence_reach(branch) for branch in arg[1]]
        return _Reach(
            any(branch.nullable for branch in branches),
            frozenset().union(*(branch.first for branch in branches)),
            frozenset().union(*(branch.last for branch in branches)),
            any(branch.crosses for branch in branches),
        )
    if op is sre_constants.SUBPATTERN:
        return _sequence_reach(arg[3])
    if op is sre_constants.ATOMIC_GROUP:
        return _sequence_reach(arg)
    if op in _REPEATS:
        low, high, body = arg
        inner = _sequence_reach(body)
        return _Reach(
            low == 0 or inner.nullable,
            inner.first,
            inner.last,
            inner.crosses or (high > 1 and _NON_SPACE in inner.last and _SPACE in inner.first),
        )
    if op in (sre_constants.ASSERT, sre_constants.ASSERT_NOT):
        direction, body = arg
        # A one-character lookahead that cannot match a space reads a cut's space as it reads the chunk's end.
        if direction < 0 or body.getwidth()[1] > 1 or _SPACE in _sequence_reach(body).first:
            raise _UnsupportedPattern(f"lookaround {op} reaches past a chunk cut")
        return _EMPTY_REACH
    raise _UnsupportedPattern(f"pattern node {op} is not analysed")


def _property_stand_in(match: re.Match) -> str:
    if match.group(1) == "P" or regex.search(rf"\p{{{match.group(2)}}}", _WHITESPACE):
        raise _UnsupportedPattern(f"class {match.group(0)} can match whitespace")
    return _PROPERTY_STAND_IN


def _verify_cut_safe(pattern: str) -> None:
    """Raises unless no match of ``pattern`` can be empty or hold a non-space followed by a space, and nothing it
    asserts reads behind a position or more than one character ahead: then a split at a cut before a space that
    follows a non-space joins the split of the two sides, as the regex scans each side alone exactly as it scans
    them joined."""
    try:
        parsed = sre_parser.parse(_PROPERTY_CLASS.sub(_property_stand_in, pattern))
    except re.error as exc:
        raise _UnsupportedPattern(f"the stdlib parser refuses the pattern ({exc})") from exc
    reach = _sequence_reach(parsed)
    if reach.nullable or reach.crosses:
        raise _UnsupportedPattern("a match can be empty or run from a non-space into a space")


def _ascii_classes(pattern: str) -> str:
    """``pattern`` with each class escape (:data:`_CLASS_ESCAPE`) spelled out as the ASCII characters ``regex`` matches
    with it: its members inside a set, a set of them alone. One that holds none is spelled U+0080, which no ASCII text
    holds, so no set is left empty."""
    out, position, in_set = [], 0, False
    while position < len(pattern):
        escape = _CLASS_ESCAPE.match(pattern, position)
        if escape:
            held = "".join(re.escape(char) for char in _ASCII if regex.fullmatch(escape.group(), char))
            held = held or "\\x80"
            out.append(held if in_set else f"[{held}]")
            position = escape.end()
            continue
        char = pattern[position]
        if char == "\\":
            out.append(pattern[position : position + 2])
            position += 2
            continue
        out.append(char)
        position += 1
        if char == "[" and not in_set:
            in_set = True
            # A ``]`` first in a set, after any ``^``, is a member.
            for literal in ("^", "]"):
                if pattern.startswith(literal, position):
                    out.append(literal)
                    position += 1
        elif char == "]" and in_set:
            in_set = False
    return "".join(out)


def _ascii_splitter(pattern: str, splitter: regex.Pattern) -> re.Pattern | None:
    """``pattern`` for the stdlib engine, whose call costs less, on ASCII text (:func:`_ascii_classes`); None when it
    does not compile or splits a probe of every ASCII character in :data:`_ASCII_CONTEXTS` otherwise than ``regex``."""
    try:
        ascii_splitter = re.compile(_ascii_classes(pattern), re.ASCII)
    except re.error as exc:
        logger.debug("Raw-text chunk cache splits ASCII chunks with regex: the stdlib refuses the pattern (%s)", exc)
        return None
    probe = "".join(context.format(c=char) for char in _ASCII for context in _ASCII_CONTEXTS)
    return ascii_splitter if ascii_splitter.findall(probe) == splitter.findall(probe) else None


def _split_pattern(backend: Tokenizer) -> str | None:
    """The regex of a ``Split`` (isolated) then ``ByteLevel`` (no regex, no prefix space) pre-tokenizer, else None."""
    if backend.normalizer is not None or backend.pre_tokenizer is None:
        return None
    state = json.loads(backend.pre_tokenizer.__getstate__())
    steps = state.get("pretokenizers") if state.get("type") == "Sequence" else None
    if not steps or len(steps) != 2:
        return None
    split, byte_level = steps
    if (
        split.get("type") != "Split"
        or split.get("behavior") != "Isolated"
        or split.get("invert")
        or "Regex" not in split.get("pattern", {})
        or byte_level.get("type") != "ByteLevel"
        or byte_level.get("add_prefix_space")
        or byte_level.get("use_regex")
    ):
        return None
    return split["pattern"]["Regex"]


def _is_plain_bpe(model: Any) -> bool:
    return (
        isinstance(model, models.BPE)
        and model.dropout is None
        and not model.continuing_subword_prefix
        and not model.end_of_word_suffix
    )


def int32_ids(ids) -> bytes:
    """Token ids as native-order int32 bytes, the form this module's encodings take."""
    return array.array("i", ids).tobytes()


class _PieceIds(dict):
    """A pre-token's ids as :func:`int32_ids` bytes: its UTF-8 bytes through ByteLevel's map, then the BPE model."""

    def __init__(self, model: models.BPE):
        super().__init__()
        self._model = model
        # A model that ignores merges returns a word its vocabulary holds as that one token.
        self._whole_word = model.token_to_id if model.ignore_merges else None

    def __missing__(self, piece: str) -> bytes:
        word = piece.encode("utf-8").decode("latin-1").translate(_BYTE_LEVEL)
        whole = self._whole_word(word) if self._whole_word is not None else None
        ids = int32_ids((whole,) if whole is not None else [token.id for token in self._model.tokenize(word)])
        if len(self) >= _CACHE_LIMIT:
            self.clear()
        self[piece] = ids
        return ids


class _ChunkIds(dict):
    """A chunk's ids as :func:`int32_ids` bytes, keyed by the chunk less ``prefix``, from the isolated split of the
    chunk alone, an ASCII chunk's by ``ascii_splitter`` where there is one; a chunk the split cannot vouch for is never
    cached, so every text holding it encodes through the backend."""

    def __init__(self, splitter: regex.Pattern, ascii_splitter: re.Pattern | None, piece_ids: _PieceIds, prefix: str):
        super().__init__()
        self._splitter = splitter
        self._ascii_findall = (ascii_splitter or splitter).findall
        self._piece_ids = piece_ids
        self._prefix = prefix

    def _pieces(self, chunk: str) -> list[str]:
        """The isolated split: each match and each unmatched run between matches. A chunk that does not open with a
        match could continue the unmatched run ending the chunk before it."""
        pieces, position = [], 0
        for match in self._splitter.finditer(chunk):
            start, end = match.span()
            if start > position:
                if position == 0:
                    raise _BackendOnly
                pieces.append(chunk[position:start])
            pieces.append(chunk[start:end])
            position = end
        if chunk and position == 0:
            raise _BackendOnly
        if position < len(chunk):
            pieces.append(chunk[position:])
        return pieces

    def __missing__(self, key: str) -> bytes:
        chunk = self._prefix + key
        if chunk.isascii():
            pieces = self._ascii_findall(chunk)
        else:
            # A character this interpreter's Unicode tables leave unassigned may be classed otherwise by the
            # backend's regex engine.
            if any(unicodedata.category(char) == "Cn" for char in chunk):
                raise _BackendOnly
            pieces = self._splitter.findall(chunk)
        # Matches covering the whole chunk leave no unmatched run, so they are the isolated split.
        if sum(map(len, pieces)) != len(chunk):
            pieces = self._pieces(chunk)
        ids = b"".join(map(self._piece_ids.__getitem__, pieces))
        if len(self) >= _CACHE_LIMIT:
            self.clear()
        self[key] = ids
        return ids


class _ColumnPart(NamedTuple):
    """One Arrow string array of a column as the C encoder reads it: its data's address and bytes, each row's byte
    offsets, the rows it skips (null or empty) and those the backend encodes, and a row's text."""

    blob: int
    data: memoryview
    offsets: np.ndarray
    blank: np.ndarray
    backend: np.ndarray
    text_of: Callable[[int], str]


def _packed_rows(rows: tuple[int | None, int | None] | None, backend: np.ndarray) -> tuple | None:
    """``rows``, the (cap, eos) the C encoder packs the rows with; None when a row goes to the backend, whose ids come
    after the call."""
    return rows if rows is not None and not backend.any() else None


class ChunkCachedBpe:
    """``backend.encode_batch_fast(texts, add_special_tokens=False)``'s ids as :func:`int32_ids` bytes per text, from
    cached chunk ids where it can, so a text's ids are one join of its chunks' bytes. With ``native``, the C encoder
    encodes and hands back only the chunks it cannot split, which this encodes; it then also encodes Arrow text columns
    (:meth:`encode_column`) on C threads of its own, and callers may share it across threads."""

    def __init__(self, backend: Tokenizer, pattern: str, native: NativeChunkBpe | None = None):
        self._backend = backend
        self._native = native
        # C encoders no thread holds, each with its own caches; ``native`` itself only lends them its tables.
        self._free_natives: queue.SimpleQueue[NativeChunkBpe] = queue.SimpleQueue()
        extracted = [
            token.content
            for token in backend.get_added_tokens_decoder().values()
            if not (token.special and backend.encode_special_tokens)
        ]
        # The backend cuts an added token out of a text before pre-tokenization; none holds a space, so none spans a
        # cut.
        self._added_tokens = re.compile("|".join(map(re.escape, extracted))) if extracted else None
        # The same alternation for Arrow's RE2, each character an escape.
        self._added_tokens_re2 = (
            "|".join("".join(f"\\x{{{ord(char):x}}}" for char in token) for token in extracted) if extracted else None
        )
        splitter, piece_ids = regex.compile(pattern), _PieceIds(backend.model)
        ascii_splitter = _ascii_splitter(pattern, splitter)
        self._chunk_ids = _ChunkIds(splitter, ascii_splitter, piece_ids, "").__getitem__
        # Chunks after a space, keyed without it, for the texts ``str.split(" ")`` cuts.
        self._spaced_chunk_ids = _ChunkIds(splitter, ascii_splitter, piece_ids, " ").__getitem__

    @property
    def native_content_sig(self) -> str | None:
        """The backend's content signature as the C encoder was built from it; None without the C encoder."""
        return self._native.content_sig if self._native is not None else None

    def encode(self, texts: list[str]) -> list[bytes]:
        if self._native is not None:
            return self._encode_natively(texts)
        chunk_ids, spaced_chunk_ids = self._chunk_ids, self._spaced_chunk_ids
        cut, uncut, join, rest = _CHUNK_CUT.split, _SPACE_AFTER_WHITESPACE.search, b"".join, itertools.islice
        added = self._added_tokens.search if self._added_tokens is not None else None
        encoded, refused = [], []
        for index, text in enumerate(texts):
            try:
                if added is not None and added(text):
                    raise _BackendOnly
                if uncut(text) is None:
                    parts = text.split(" ")
                    encoded.append(chunk_ids(parts[0]) + join(map(spaced_chunk_ids, rest(parts, 1, None))))
                else:
                    encoded.append(join(map(chunk_ids, cut(text))))
            except _BackendOnly:
                encoded.append(None)
                refused.append(index)
        if refused:
            backend_ids = self._backend.encode_batch_fast([texts[i] for i in refused], add_special_tokens=False)
            for index, encoding in zip(refused, backend_ids, strict=True):
                encoded[index] = int32_ids(encoding.ids)
        return encoded

    def encode_column(
        self,
        texts: pa.Array | pa.ChunkedArray,
        cap: int | None,
        eos_id: int | None,
        threads: int,
        block_rows: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The rows a bake writes from an Arrow ``string`` or ``large_string`` column: each row's ids as :meth:`encode`
        gives them, the first ``cap`` kept (all when None), then ``eos_id`` (none when None), a row without ids left
        out; their int32 ids and int32 offsets. The C encoder runs blocks of at most ``block_rows`` rows on
        ``threads`` threads in one call that holds no GIL; Python then encodes the chunks it hands back. Needs the C
        encoder."""
        parts = [self._column_part(chunk) for chunk in getattr(texts, "chunks", [texts]) if len(chunk)]
        blocks = [
            (part, start, min(start + block_rows, len(part.blank)))
            for part in parts
            for start in range(0, len(part.blank), block_rows)
        ]
        if not blocks:
            return np.zeros(0, np.int32), np.zeros(1, np.int32)
        natives = [self._take_native() for _ in range(min(threads, len(blocks)) or 1)]
        try:
            results = natives[0].encode_blocks(
                natives,
                [
                    (
                        part.blob,
                        part.offsets[start : end + 1],
                        part.blank[start:end] | part.backend[start:end],
                        _packed_rows((cap, eos_id), part.backend[start:end]),
                    )
                    for part, start, end in blocks
                ],
                learn=True,
            )
            encoded = [
                self._finish_rows(
                    natives[0],
                    part.blob,
                    part.data,
                    part.offsets[start : end + 1],
                    part.blank[start:end],
                    part.backend[start:end].copy(),
                    part.text_of,
                    start,
                    (cap, eos_id),
                    result,
                )  # fmt: skip
                for (part, start, end), result in zip(blocks, results, strict=True)
            ]
        finally:
            for native in natives:
                self._free_natives.put(native)
        if len(encoded) == 1:
            return encoded[0]
        shifts = np.cumsum([0] + [len(ids) for ids, _ in encoded], dtype=np.int64)
        if shifts[-1] > np.iinfo(np.int32).max:
            raise ValueError(
                f"one table of rows holds {shifts[-1]} ids, past the int32 offsets of an Arrow list column: set "
                "max_length to cut its documents, or split the source's longest texts"
            )
        row_offsets = [np.zeros(1, np.int32)]
        row_offsets += [offsets[1:] + shift for (_, offsets), shift in zip(encoded, shifts[:-1], strict=True)]
        return np.concatenate([ids for ids, _ in encoded]), np.concatenate(row_offsets).astype(np.int32)

    def _column_part(self, texts: pa.Array) -> _ColumnPart:
        width = np.int64 if pa.types.is_large_string(texts.type) else np.int32
        _, offsets, data = texts.buffers()
        offsets = np.frombuffer(offsets, width)[texts.offset : texts.offset + len(texts) + 1].astype(np.int64)
        blank = offsets[1:] == offsets[:-1]
        if texts.null_count:
            blank |= texts.is_null().to_numpy(zero_copy_only=False)
        backend = np.zeros(len(texts), bool)
        if self._added_tokens_re2 is not None:
            found = pc.match_substring_regex(texts, self._added_tokens_re2).fill_null(False)
            backend |= found.to_numpy(zero_copy_only=False)
        return _ColumnPart(
            data.address if data is not None else 0,
            memoryview(data) if data is not None else memoryview(b""),
            offsets,
            blank & ~backend,
            backend,
            lambda row: texts[row].as_py(),
        )

    def _take_native(self) -> NativeChunkBpe:
        """A C encoder no other thread holds, to give back to :attr:`_free_natives`."""
        try:
            return self._free_natives.get_nowait()
        except queue.Empty:
            return self._native.clone()

    def _encode_natively(self, texts: list[str]) -> list[bytes]:
        added = self._added_tokens.search if self._added_tokens is not None else None
        raws, backend = [], np.zeros(len(texts), bool)
        for index, text in enumerate(texts):
            try:
                raws.append(text.encode())
            except UnicodeEncodeError:  # a lone surrogate, which the backend refuses on its own terms
                raws.append(b"")
                backend[index] = True
            if added is not None and added(text):
                backend[index] = True
        offsets = np.zeros(len(raws) + 1, np.int64)
        np.cumsum(np.fromiter(map(len, raws), np.int64, len(raws)), out=offsets[1:])
        blob = np.frombuffer(b"".join(raws) or b"\0", np.uint8)
        blank = (offsets[1:] == offsets[:-1]) & ~backend
        ids, counts = self._encode_rows(blob.ctypes.data, memoryview(blob), offsets, blank, backend, texts.__getitem__)
        ends = np.cumsum(counts).tolist()
        return [ids[end - count : end].tobytes() for end, count in zip(ends, counts.tolist(), strict=True)]

    def _encode_rows(
        self,
        blob: int,
        data: memoryview,
        offsets: np.ndarray,
        blank: np.ndarray,
        backend: np.ndarray,
        text_of: Callable[[int], str],
        rows: tuple[int | None, int | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Each row's ids and count from a C encoder no other thread holds: row ``i`` is the UTF-8 bytes from
        ``offsets[i]`` to ``offsets[i + 1]`` past the address ``blob`` (``data`` from there), none where ``blank`` is
        set, the backend's of ``text_of(i)`` where ``backend`` is set or the row holds a chunk the cache refuses.
        Given ``rows``, a ``(cap, eos)`` pair, the rows :meth:`NativeChunkBpe.pack_rows` makes of them instead."""
        native = self._take_native()
        try:
            return self._encode_rows_with(native, blob, data, offsets, blank, backend.copy(), text_of, 0, rows)
        finally:
            self._free_natives.put(native)

    def _encode_rows_with(
        self,
        native: NativeChunkBpe,
        blob: int,
        data: memoryview,
        offsets: np.ndarray,
        blank: np.ndarray,
        backend: np.ndarray,
        text_of: Callable[[int], str],
        first: int,
        rows: tuple[int | None, int | None] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        result = native.encode(blob, offsets, blank | backend, _packed_rows(rows, backend))
        return self._finish_rows(native, blob, data, offsets, blank, backend, text_of, first, rows, result)

    def _finish_rows(
        self,
        native: NativeChunkBpe,
        blob: int,
        data: memoryview,
        offsets: np.ndarray,
        blank: np.ndarray,
        backend: np.ndarray,
        text_of: Callable[[int], str],
        first: int,
        rows: tuple[int | None, int | None] | None,
        result: tuple[np.ndarray, np.ndarray, list | None, np.ndarray | None],
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`_encode_rows_with` from what the C encoder made of the rows, ``result`` as
        :meth:`NativeChunkBpe.encode` returns it."""
        ids, counts, requests, row_offsets = result
        if row_offsets is not None:
            return ids, row_offsets
        if requests is None:  # more chunks for Python than one call returns: halve the rows
            if len(blank) == 1:
                backend[0] = True
            else:
                half = len(blank) // 2
                head = self._encode_rows_with(
                    native, blob, data, offsets[: half + 1], blank[:half], backend[:half], text_of, first, None
                )
                tail = self._encode_rows_with(
                    native, blob, data, offsets[half:], blank[half:], backend[half:], text_of, first + half, None
                )
                return self._packed(
                    native, np.concatenate([head[0], tail[0]]), np.concatenate([head[1], tail[1]]), rows
                )
        inserts: dict[int, list[tuple[int, bytes]]] = {}
        for row, position, start, length in requests or ():
            if backend[row]:
                continue
            at = int(offsets[row]) + start
            chunk = bytes(data[at : at + length])
            chunk_text = chunk.decode()
            try:
                chunk_ids = self._chunk_ids(chunk_text)
            except _BackendOnly:
                backend[row] = True
                continue
            native.put_chunk(chunk, chunk_ids)
            # Its characters are assigned here, so the regex engines agree on them: the next chunk holding them, or
            # their neighbours, stays in C, in every thread.
            native.learn(chunk_text)
            inserts.setdefault(row, []).append((position, chunk_ids))
        refused = np.flatnonzero(backend).tolist()
        if not inserts and not refused:
            return self._packed(native, ids, counts, rows)
        texts = np.split(ids, np.cumsum(counts)[:-1])
        for row, pieces in inserts.items():
            if backend[row]:
                continue
            own, parts, at = texts[row], [], 0
            for position, chunk_ids in pieces:
                parts += [own[at:position], np.frombuffer(chunk_ids, np.int32)]
                at = position
            texts[row] = np.concatenate([*parts, own[at:]])
        if refused:
            encodings = self._backend.encode_batch_fast(
                [text_of(first + row) for row in refused], add_special_tokens=False
            )
            for row, encoding in zip(refused, encodings, strict=True):
                texts[row] = np.array(encoding.ids, np.int32)
        return self._packed(native, np.concatenate(texts), np.fromiter(map(len, texts), np.int64, len(texts)), rows)

    @staticmethod
    def _packed(
        native: NativeChunkBpe, ids: np.ndarray, counts: np.ndarray, rows: tuple[int | None, int | None] | None
    ) -> tuple[np.ndarray, np.ndarray]:
        return (ids, counts) if rows is None else native.pack_rows(ids, counts, *rows)


def _native_encoder(pattern: str, backend: Tokenizer) -> NativeChunkBpe | None:
    """The C encoder for a qualifying backend, its program checked against ``regex`` on every ASCII character and every
    assigned character of the probe texts, in :data:`_ASCII_CONTEXTS`; None, warned once per reason, where the host or
    the pattern rules it out."""
    try:
        native = build_native_chunk_bpe(pattern, backend, _BYTE_LEVEL, _WHITESPACE, _CACHE_LIMIT, _SHARED_CACHE_LIMIT)
        probed = {char for text in _PROBE_TEXTS for char in text if unicodedata.category(char) != "Cn"}
        native.learn("".join(probed))
        splitter = regex.compile(pattern)
        for char in sorted(probed.union(_ASCII)):
            for probe in (context.format(c=char) for context in _ASCII_CONTEXTS):
                if native.split(probe.encode()) != list(
                    itertools.accumulate(map(len, map(str.encode, splitter.findall(probe))))
                ):
                    raise NativeUnavailable(f"its regex program splits {probe!r} otherwise than regex")
    except NativeUnavailable as exc:
        warn_once(logger, _native_off_warned, str(exc), "Raw-text chunk cache encodes in Python: %s", exc)
        return None
    return native


def _build_chunk_cached_bpe(backend: Tokenizer) -> ChunkCachedBpe | None:
    pattern = _split_pattern(backend)
    if pattern is None or not _is_plain_bpe(backend.model):
        return None
    if any(" " in token.content for token in backend.get_added_tokens_decoder().values()):
        return None
    try:
        _verify_cut_safe(pattern)
        regex.compile(pattern)
    except (_UnsupportedPattern, regex.error) as exc:
        logger.debug("Raw-text chunk cache off for this pre-tokenizer: %s", exc)
        return None
    encoder = ChunkCachedBpe(backend, pattern, _native_encoder(pattern, backend))
    probes = backend.encode_batch_fast(list(_PROBE_TEXTS), add_special_tokens=False)
    expected = [int32_ids(encoding.ids) for encoding in probes]
    if encoder.encode(list(_PROBE_TEXTS)) != expected:
        raise RuntimeError(
            "The raw-text chunk cache and the tokenizer backend disagree on a probe text, so the cut analysis passed "
            "a pre-tokenizer it should refuse: report the tokenizer, and set text_batch_size: 0 to encode per row."
        )
    return encoder


def find_chunk_cached_bpe(tokenizer: Any) -> ChunkCachedBpe | None:
    """This process's chunk-cached encoder for a fast tokenizer, built on first use, or None when its backend does
    not qualify (a normalizer, another pre-tokenizer or model, or a regex the cut analysis cannot prove safe).
    Raises when a qualifying backend still encodes a probe text differently."""
    backend = tokenizer.backend_tokenizer
    special_mode = backend.encode_special_tokens
    built = _encoders.get(tokenizer)
    if built is None or built[0] != special_mode:
        built = (special_mode, _build_chunk_cached_bpe(backend))
        _encoders[tokenizer] = built
    return built[1]
