"""The C build of the chunk-cached encoder (``native_chunk_bpe.c``): compiled with the host's C compiler when a
tokenizer first qualifies, loaded through ctypes and driven one batch of texts at a time, without the GIL. The
pre-tokenizer regex runs in it as a backtracking program compiled here from the pattern's parse, with the classes of
the characters Python teaches it, and the BPE model from the tokenizer's own vocabulary and merges."""

import ctypes
import re
import re._constants as sre_constants
import re._parser as sre_parser
import shlex
import subprocess
import sysconfig
import tempfile
import threading
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import regex
from tokenizers import Tokenizer

from halo.data.pipeline.map_cache_key import backend_content_sig
from halo.hardware import available_cpu_count

_SOURCE = Path(__file__).with_suffix(".c")

# Seconds the compiler may take before the encoder falls back to Python.
_COMPILE_TIMEOUT_S = 120

# Chunks one call hands back to Python at most; a batch with more is encoded again with the excess cached.
_REQUESTS_CAP = 1 << 12

_OP_CLASS, _OP_SPLIT, _OP_JMP, _OP_MATCH, _OP_LOOKNOT, _OP_LOOK = range(6)

_ASCII = tuple(map(chr, range(128)))

# A ``\p{...}`` or ``\P{...}`` class, which the stdlib parser lacks: a private-use stand-in takes its place there.
_PROPERTY = re.compile(r"\\[pP]\{[^}]*\}")
_STAND_IN_BASE = 0xF0000

# Classes one character's mask can tell apart.
_MAX_CLASSES = 64

# Code points the C encoder is taught at once, and code points up to U+10FFFF.
_BLOCK = 256
_CHARS = 0x110000

# Distinct masks the encoder's one-byte ids can name, id 0 naming none.
_MAX_MASKS = 255

# The stdlib parse's class escapes, as ``regex`` source.
_CATEGORY_SOURCE = {
    sre_constants.CATEGORY_SPACE: r"\s",
    sre_constants.CATEGORY_NOT_SPACE: r"\S",
    sre_constants.CATEGORY_DIGIT: r"\d",
    sre_constants.CATEGORY_NOT_DIGIT: r"\D",
    sre_constants.CATEGORY_WORD: r"\w",
    sre_constants.CATEGORY_NOT_WORD: r"\W",
}

_P = ctypes.c_void_p
_SIZE = ctypes.c_size_t
_LONG = ctypes.c_long


class _Block(ctypes.Structure):
    """``block_t`` of the C source: one block of texts, what its encoding returns and counts."""

    _fields_ = [
        ("blob", _P),
        ("offsets", _P),
        ("ntexts", _LONG),
        ("skip", _P),
        ("rows", ctypes.c_int),
        ("cap", _LONG),
        ("eos", _LONG),
        ("out", _P),
        ("out_cap", _SIZE),
        ("lengths", _P),
        ("requests", _P),
        ("requests_cap", _SIZE),
        ("row_offsets", _P),
        ("nrequests", ctypes.c_int64),
        ("nrows", ctypes.c_int64),
        ("written", _LONG),
    ]


class NativeUnavailable(Exception):
    """The C encoder cannot serve this tokenizer or host; the message names why."""


class _ProgramBuilder:
    """Instructions and classes of the backtracking program ``native_chunk_bpe.c`` runs, from a parsed pattern whose
    ``properties`` stand-ins mark its property classes. Each class is a one-character ``regex`` that decides it for
    any character; alternation, greedy and lazy repeats and one-character lookaheads keep the order the backtracking
    engines try."""

    def __init__(self, properties: Mapping[int, str]):
        self.code: list[list[int]] = []
        self.classes: list[regex.Pattern] = []
        self._class_ids: dict[str, int] = {}
        self._properties = properties

    def emit(self, op: int, a: int = 0, b: int = 0) -> int:
        self.code.append([op, a, b])
        return len(self.code) - 1

    def class_id(self, source: str, ignore_case: bool) -> int:
        source = f"(?i:{source})" if ignore_case else source
        if source not in self._class_ids:
            self._class_ids[source] = len(self.classes)
            self.classes.append(regex.compile(source))
        return self._class_ids[source]

    def char(self, code: int) -> str:
        """A character of the parse as ``regex`` source: the property it stands in for, else the code point."""
        return self._properties.get(code) or f"\\U{code:08x}"

    def category(self, category) -> str:
        if category not in _CATEGORY_SOURCE:
            raise NativeUnavailable(f"the pattern uses the class {category}")
        return _CATEGORY_SOURCE[category]

    def set_source(self, items) -> str:
        negated, parts = "", []
        for op, arg in items:
            if op is sre_constants.NEGATE:
                negated = "^"
            elif op is sre_constants.LITERAL:
                parts.append(self.char(arg))
            elif op is sre_constants.RANGE and not {*arg} & self._properties.keys():
                parts.append(f"\\U{arg[0]:08x}-\\U{arg[1]:08x}")
            elif op is sre_constants.CATEGORY:
                parts.append(self.category(arg))
            else:
                raise NativeUnavailable(f"the pattern's sets use {op}")
        return f"[{negated}{''.join(parts)}]"

    def atom(self, op, arg, ignore_case: bool) -> int | None:
        """The class of a one-character node, or None for any other node."""
        if op is sre_constants.LITERAL:
            return self.class_id(self.char(arg), ignore_case)
        if op is sre_constants.NOT_LITERAL:
            return self.class_id(f"[^{self.char(arg)}]", ignore_case)
        if op is sre_constants.IN:
            return self.class_id(self.set_source(arg), ignore_case)
        if op is sre_constants.ANY:
            return self.class_id(".", False)
        if op is sre_constants.CATEGORY:
            return self.class_id(self.category(arg), False)
        return None

    def sequence(self, nodes, ignore_case: bool) -> None:
        for op, arg in nodes:
            self.node(op, arg, ignore_case)

    def node(self, op, arg, ignore_case: bool) -> None:
        k = self.atom(op, arg, ignore_case)
        if k is not None:
            self.emit(_OP_CLASS, k)
        elif op is sre_constants.SUBPATTERN:
            _, add_flags, del_flags, body = arg
            ignore = sre_constants.SRE_FLAG_IGNORECASE
            self.sequence(body, (ignore_case or bool(add_flags & ignore)) and not del_flags & ignore)
        elif op is sre_constants.BRANCH:
            self.branch(arg[1], ignore_case)
        elif op in (sre_constants.MAX_REPEAT, sre_constants.MIN_REPEAT):
            self.repeat(*arg, greedy=op is sre_constants.MAX_REPEAT, ignore_case=ignore_case)
        elif op in (sre_constants.ASSERT, sre_constants.ASSERT_NOT):
            direction, body = arg
            looked = self.atom(*body[0], ignore_case) if direction > 0 and len(body) == 1 else None
            if looked is None:
                raise NativeUnavailable("the pattern looks behind, or ahead past one character")
            self.emit(_OP_LOOKNOT if op is sre_constants.ASSERT_NOT else _OP_LOOK, looked)
        else:
            raise NativeUnavailable(f"the pattern uses {op}")

    def branch(self, alternatives, ignore_case: bool) -> None:
        ends = []
        for alternative in alternatives[:-1]:
            split = self.emit(_OP_SPLIT, len(self.code) + 1)
            self.sequence(alternative, ignore_case)
            ends.append(self.emit(_OP_JMP))
            self.code[split][2] = len(self.code)
        self.sequence(alternatives[-1], ignore_case)
        for jump in ends:
            self.code[jump][1] = len(self.code)

    def repeat(self, low: int, high, body, *, greedy: bool, ignore_case: bool) -> None:
        for _ in range(low):
            self.sequence(body, ignore_case)
        if high is sre_constants.MAXREPEAT:
            loop = self.emit(_OP_SPLIT)
            self.sequence(body, ignore_case)
            self.emit(_OP_JMP, loop)
            self.code[loop][1:] = [loop + 1, len(self.code)] if greedy else [len(self.code), loop + 1]
            return
        splits = []
        for _ in range(high - low):
            splits.append(self.emit(_OP_SPLIT, len(self.code) + 1))
            self.sequence(body, ignore_case)
        for split in splits:
            self.code[split][2] = len(self.code)
            if not greedy:
                self.code[split][1], self.code[split][2] = self.code[split][2], self.code[split][1]


def _program(pattern: str) -> tuple[np.ndarray, np.ndarray, list[regex.Pattern]]:
    """The instructions (op, a, b) for ``pattern``, its classes' ASCII masks (two 64-bit words each) and the
    one-character regex of each class, for the masks of characters past ASCII."""
    properties: dict[int, str] = {}
    stand_ins: dict[str, str] = {}
    for source in dict.fromkeys(_PROPERTY.findall(pattern)):
        stand_in = chr(_STAND_IN_BASE + len(stand_ins))
        if stand_in in pattern:
            raise NativeUnavailable("the pattern holds the private-use characters that stand in for its properties")
        stand_ins[source] = stand_in
        properties[ord(stand_in)] = source
    parsed = sre_parser.parse(_PROPERTY.sub(lambda match: stand_ins[match.group()], pattern))
    builder = _ProgramBuilder(properties)
    builder.sequence(parsed, False)
    builder.emit(_OP_MATCH)
    if len(builder.classes) > _MAX_CLASSES:
        raise NativeUnavailable(f"the pattern has more than {_MAX_CLASSES} character classes")
    masks = np.zeros((len(builder.classes), 2), np.uint64)
    for k, matches in enumerate(builder.classes):
        for char in _ASCII:
            if matches.fullmatch(char):
                masks[k, ord(char) >> 6] |= np.uint64(1) << np.uint64(ord(char) & 63)
    return np.array(builder.code, np.int32), masks, builder.classes


class _CharTeacher:
    """What Python has taught one C encoder of the characters past ASCII, which its clones share: each block of 256
    code points is taught once, each character the id of its classes' mask, id 0 for a character this interpreter's
    Unicode tables leave unassigned, so a chunk holding one still comes back to Python."""

    def __init__(self, lib: ctypes.CDLL, handle: int, classes: Sequence[regex.Pattern]):
        self._lib = lib
        self._handle = handle
        self._classes = classes
        self._taught: set[int] = set()
        self._mask_ids: dict[int, int] = {}
        self._lock = threading.Lock()

    def learn(self, text: str) -> None:
        """Teaches the blocks of ``text``'s characters past ASCII, unless another thread is teaching: the chunk that
        asked is encoded already, and the next one holding them asks again. Give it only text whose splits ``regex``
        and the backend agree on; a block whose masks the one-byte ids cannot name stays untaught."""
        blocks = {ord(char) >> 8 for char in text if char > "\x7f"}.difference(self._taught)
        if not blocks or not self._lock.acquire(blocking=False):
            return
        try:
            self._teach(sorted(blocks.difference(self._taught)))
        finally:
            self._lock.release()

    def learn_blocks(self, blocks: Iterable[int]) -> None:
        """Teaches ``blocks``, as :meth:`learn` would the characters of each, once any other thread is done teaching."""
        with self._lock:
            self._teach(sorted(set(blocks).difference(self._taught)))

    def _teach(self, blocks: list[int]) -> None:
        if not blocks:
            return
        codes = np.array([block * _BLOCK + offset for block in blocks for offset in range(_BLOCK)])
        chars = list(map(chr, codes.tolist()))
        assigned = [
            index
            for index, char in enumerate(chars)
            if char > "\x7f" and not "\ud800" <= char <= "\udfff" and unicodedata.category(char) != "Cn"
        ]
        joined = "".join(chars[index] for index in assigned)
        masks = np.zeros(len(assigned), np.uint64)
        for k, matches in enumerate(self._classes):
            # One substitution marks each character the class holds with a NUL, which ``joined`` lacks.
            marked = matches.sub("\0", joined)
            if len(marked) != len(joined):
                return
            masks[np.frombuffer(marked.encode("utf-32-le"), np.uint32) == 0] |= np.uint64(1) << np.uint64(k)
        new = [mask for mask in dict.fromkeys(masks.tolist()) if mask not in self._mask_ids]
        if len(self._mask_ids) + len(new) > _MAX_MASKS:
            return
        first = len(self._mask_ids) + 1
        self._mask_ids.update((mask, first + offset) for offset, mask in enumerate(new))
        new_masks = np.array(new, np.uint64)  # held until C has read it: ``.ctypes.data`` alone keeps no reference
        self._lib.ncb_set_masks(self._handle, first, new_masks.ctypes.data, len(new_masks))
        ids = np.zeros(len(codes), np.uint8)
        ids[assigned] = [self._mask_ids[mask] for mask in masks.tolist()]
        for row, block in enumerate(blocks):
            self._lib.ncb_set_block(self._handle, block, ids[row * _BLOCK :].ctypes.data)
        self._taught.update(blocks)


def _compile(directory: str) -> tuple[subprocess.Popen, Path]:
    """Starts the C compiler on ``native_chunk_bpe.c``; the shared library lands in ``directory``."""
    if not _SOURCE.is_file():
        raise NativeUnavailable(f"{_SOURCE.name} is not beside {Path(__file__).name}")
    compiler = shlex.split(sysconfig.get_config_var("CC") or "cc")
    library = Path(directory) / "native_chunk_bpe.so"
    # -O1: gcc builds the library in about 60 % of -O2's time, which the bake waits on, for little slower encoding.
    command = [*compiler, "-O1", "-std=c11", "-pthread", "-shared", "-fPIC", str(_SOURCE), "-o", str(library)]
    try:
        return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), library
    except OSError as exc:
        raise NativeUnavailable(f"no C compiler ({exc})") from exc


def _load(process: subprocess.Popen, library: Path) -> ctypes.CDLL:
    try:
        _, errors = process.communicate(timeout=_COMPILE_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        raise NativeUnavailable(f"the C compiler ran past {_COMPILE_TIMEOUT_S} s") from exc
    if process.returncode:
        raise NativeUnavailable(f"the C compiler failed: {errors.decode(errors='replace').strip()[:500]}")
    lib = ctypes.CDLL(str(library))
    lib.ncb_new.restype = _P
    lib.ncb_new.argtypes = [
        _P,
        _LONG,
        _P,
        _LONG,
        _P,
        _LONG,
        ctypes.c_char_p,
        _LONG,
        _LONG,
        _LONG,
        _LONG,
        _LONG,
        _P,
        ctypes.c_int,
        _LONG,
        _LONG,
        _LONG,
    ]
    lib.ncb_split.restype = _LONG
    lib.ncb_split.argtypes = [_P, ctypes.c_char_p, _SIZE, _P]
    lib.ncb_bpe.restype = _LONG
    lib.ncb_bpe.argtypes = [_P, ctypes.c_char_p, _SIZE, _P]
    lib.ncb_set_masks.restype = None
    lib.ncb_set_masks.argtypes = [_P, _LONG, _P, _LONG]
    lib.ncb_mark_untaught.restype = None
    lib.ncb_mark_untaught.argtypes = [_P, _LONG, _P, _LONG, _P]
    lib.ncb_set_block.restype = None
    lib.ncb_set_block.argtypes = [_P, _LONG, _P]
    lib.ncb_clone.restype = _P
    lib.ncb_clone.argtypes = [_P, _LONG]
    lib.ncb_put_chunk.restype = ctypes.c_int
    lib.ncb_put_chunk.argtypes = [_P, ctypes.c_char_p, _SIZE, ctypes.c_char_p, _SIZE]
    lib.ncb_encode_blocks.restype = None
    lib.ncb_encode_blocks.argtypes = [_P, _LONG, _P, _LONG]
    lib.ncb_pack_rows.restype = _LONG
    lib.ncb_pack_rows.argtypes = [_P, _P, _P, _LONG, _LONG, _LONG, _P, _P]
    return lib


def _model_json(backend: Tokenizer) -> tuple[str, bytes, int, int, int]:
    """The backend's JSON as text and as bytes, where its model's vocabulary object and merges list start in the
    bytes, and a bound on the number of merges (one comma at least separates two)."""
    text = backend.to_str()
    serialized = text.encode()
    model = serialized.index(b'"model":')
    vocab_at = serialized.index(b'"vocab":', model)
    merges_at = serialized.index(b'"merges":', model)
    return text, serialized, vocab_at, merges_at, serialized.count(b",", merges_at) + 1


class NativeChunkBpe:
    """A C encoder: its chunk and piece caches fill as it encodes. One thread uses it at a time; :meth:`clone` gives
    another thread one that shares its tables and fills caches of its own. A forked worker inherits the parent's and
    fills its own copy."""

    def __init__(
        self, lib: ctypes.CDLL, handle: int, cache_limit: int, teacher: _CharTeacher, content_sig: str, tables: object
    ):
        self.content_sig = content_sig  # the backend's, as built (:func:`backend_content_sig`)
        self._lib = lib
        self._handle = handle
        self._cache_limit = cache_limit
        self._teacher = teacher
        self._tables = tables  # what the handle's tables live in: the arrays they copy, or the encoder cloned

    def clone(self) -> "NativeChunkBpe":
        """An encoder on this one's tables, the characters taught to either included, with empty caches, for another
        thread."""
        handle = self._lib.ncb_clone(self._handle, self._cache_limit)
        if not handle:
            raise MemoryError("the C encoder could not allocate a clone's caches")
        return NativeChunkBpe(self._lib, handle, self._cache_limit, self._teacher, self.content_sig, self)

    def learn(self, text: str) -> None:
        """Teaches the encoder and its clones the classes of ``text``'s characters past ASCII and of those beside them
        (:class:`_CharTeacher`), which a chunk then needs no Python for."""
        self._teacher.learn(text)

    def split(self, text: bytes) -> list[int] | None:
        """The piece ends, in bytes, of a text as the program splits it; None when a run is left unmatched or a
        character past ASCII was never :meth:`learn` ed."""
        ends = np.empty(len(text) + 1, np.uint32)
        count = self._lib.ncb_split(self._handle, text, len(text), ends.ctypes.data)
        return None if count < 0 else ends[:count].tolist()

    def bpe(self, word: bytes) -> list[int]:
        """The BPE ids of one raw-byte pre-token."""
        ids = np.empty(len(word) + 1, np.int32)
        count = self._lib.ncb_bpe(self._handle, word, len(word), ids.ctypes.data)
        if count < 0:
            raise ValueError(f"the C BPE takes 1 to 512 bytes, got {len(word)}")
        return ids[:count].tolist()

    def put_chunk(self, chunk: bytes, ids: bytes) -> None:
        """Caches a chunk's int32 ids, encoded outside the C encoder."""
        if self._lib.ncb_put_chunk(self._handle, chunk, len(chunk), ids, len(ids) // 4):
            raise MemoryError("the C encoder could not grow its chunk cache")

    def encode(
        self, blob: int, offsets: np.ndarray, skip: np.ndarray, rows: tuple[int | None, int | None] | None = None
    ) -> tuple[np.ndarray, np.ndarray, list | None, np.ndarray | None]:
        """Every text's int32 ids in one buffer, each text's count (0 where ``skip`` is set), the
        ``[text, position, start, length]`` of each chunk left for Python to encode and insert at that position in the
        text's ids (None when there are more than :data:`_REQUESTS_CAP`), and None. Text ``i`` is the UTF-8 bytes from
        ``offsets[i]`` to ``offsets[i + 1]`` past the address ``blob``. Given ``rows``, a ``(cap, eos)`` pair, and no
        chunk left to Python, the buffer instead holds the rows :meth:`pack_rows` makes, and the last item their
        offsets, all in the one C call."""
        return self.encode_blocks([self], [(blob, offsets, skip, rows)])[0]

    def encode_blocks(
        self,
        encoders: Sequence["NativeChunkBpe"],
        blocks: Sequence[tuple[int, np.ndarray, np.ndarray, tuple[int | None, int | None] | None]],
        learn: bool = False,
    ) -> list[tuple[np.ndarray, np.ndarray, list | None, np.ndarray | None]]:
        """:meth:`encode` of each ``(blob, offsets, skip, rows)`` block, in one C call that holds no GIL and runs one
        thread per encoder of ``encoders``, clones of one encoder that no other thread uses meanwhile. With ``learn``,
        a pass of those threads first finds the blocks of 256 code points the texts' characters fall in that no
        character was taught for, which :meth:`learn` then teaches, so a chunk holding them needs no Python."""
        layout, buffers = (_Block * len(blocks))(), []
        for block, (blob, offsets, skip, rows) in zip(layout, blocks, strict=True):
            eos = -1 if rows is None or rows[1] is None else rows[1]
            ids = np.empty(
                int(offsets[-1] - offsets[0]) + (len(skip) if rows is not None and eos >= 0 else 0) + 1, np.int32
            )
            lengths = np.zeros(len(skip), np.int64)
            requests = np.empty(4 * _REQUESTS_CAP, np.uint32)
            row_offsets = np.empty(len(skip) + 1, np.int32)
            offsets = np.ascontiguousarray(offsets, np.int64)
            skip = np.ascontiguousarray(skip, np.uint8)
            buffers.append((ids, lengths, requests, row_offsets, offsets, skip))
            block.blob, block.offsets, block.ntexts, block.skip = (
                blob,
                offsets.ctypes.data,
                len(skip),
                skip.ctypes.data,
            )
            block.rows = rows is not None
            block.cap = -1 if rows is None or rows[0] is None else rows[0]
            block.eos = eos
            block.out, block.out_cap, block.lengths = ids.ctypes.data, len(ids), lengths.ctypes.data
            block.requests, block.requests_cap = requests.ctypes.data, _REQUESTS_CAP
            block.row_offsets = row_offsets.ctypes.data
        handles = (_P * len(encoders))(*(encoder._handle for encoder in encoders))
        if learn:
            marks = np.zeros(_CHARS >> 8, np.uint8)
            self._lib.ncb_mark_untaught(handles, len(encoders), layout, len(blocks), marks.ctypes.data)
            if marks.any():
                self._teacher.learn_blocks(np.flatnonzero(marks).tolist())
        self._lib.ncb_encode_blocks(handles, len(encoders), layout, len(blocks))
        results = []
        for block, (ids, lengths, requests, row_offsets, _, _) in zip(layout, buffers, strict=True):
            if block.written < 0:
                raise RuntimeError("the C encoder wrote more ids than the text has bytes")
            if block.nrows >= 0:
                results.append((ids[: block.written], lengths, [], row_offsets[: block.nrows + 1]))
            elif block.nrequests > _REQUESTS_CAP:
                results.append((ids[: block.written], lengths, None, None))
            else:
                asked = requests[: 4 * block.nrequests].reshape(-1, 4).tolist()
                results.append((ids[: block.written], lengths, asked, None))
        return results

    def pack_rows(
        self, ids: np.ndarray, counts: np.ndarray, cap: int | None, eos: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The rows a bake writes from texts' int32 ``ids``, ``counts`` of them per text in order: a text without ids
        left out, the first ``cap`` of each kept (all when None), then ``eos`` (none when None); their ids and int32
        offsets."""
        ids = np.ascontiguousarray(ids, np.int32)
        packed = np.empty(len(ids) + len(counts) + 1, np.int32)
        counts = np.ascontiguousarray(counts, np.int64)
        row_offsets = np.empty(len(counts) + 1, np.int32)
        nrows = np.zeros(1, np.int64)
        kept = self._lib.ncb_pack_rows(
            ids.ctypes.data, packed.ctypes.data, counts.ctypes.data, len(counts), -1 if cap is None else cap,
            -1 if eos is None else eos, row_offsets.ctypes.data, nrows.ctypes.data,
        )  # fmt: skip
        return packed[:kept], row_offsets[: int(nrows[0]) + 1]


def build_native_chunk_bpe(
    pattern: str,
    backend: Tokenizer,
    byte_level: Mapping[int, str],
    whitespace: Sequence[str],
    cache_limit: int,
    shared_limit: int,
) -> NativeChunkBpe:
    """The C encoder for ``backend``'s plain BPE model behind a ByteLevel pre-tokenizer whose regex is ``pattern``;
    ``whitespace`` holds every character the chunk cut counts as whitespace. The encoder and its clones cache up to
    ``shared_limit`` chunks together, then up to ``cache_limit`` chunks and pieces each. Raises
    :class:`NativeUnavailable` when the host has no working C compiler or the pattern uses what the program does not
    run."""
    code, classes, matchers = _program(pattern)
    with tempfile.TemporaryDirectory(prefix="halo-native-chunk-bpe-") as directory:
        process, library = _compile(directory)
        text, serialized, vocab_at, merges_at, nmerges = _model_json(backend)
        byte_of = np.full(512, -1, np.int16)
        for byte, char in byte_level.items():
            byte_of[ord(char)] = byte
        spaces = np.fromiter(map(ord, whitespace), np.uint32, len(whitespace))
        lib = _load(process, library)  # the library stays mapped once its file is gone
    buffers = (code, classes, spaces, byte_of)
    with ThreadPoolExecutor(1) as pool:  # the C tables build without the GIL while the serialization is hashed
        built = pool.submit(
            lib.ncb_new, code.ctypes.data, len(code), classes.ctypes.data, len(classes), spaces.ctypes.data,
            len(spaces), serialized, len(serialized), vocab_at, backend.get_vocab_size(with_added_tokens=False),
            merges_at, nmerges, byte_of.ctypes.data, int(bool(backend.model.ignore_merges)), cache_limit,
            shared_limit, available_cpu_count(),
        )  # fmt: skip
        content_sig = backend_content_sig(text)
        handle = built.result()
    if not handle:
        raise NativeUnavailable("the vocabulary misses a byte or a merge names a token it lacks")
    teacher = _CharTeacher(lib, handle, matchers)
    return NativeChunkBpe(lib, handle, cache_limit, teacher, content_sig, buffers)
