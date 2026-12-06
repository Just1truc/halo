"""The C build of the chunk-cached encoder (``native_chunk_bpe.c``): compiled with the host's C compiler when a
tokenizer first qualifies, loaded through ctypes and driven one batch of texts at a time. The pre-tokenizer regex runs
in it as a backtracking program compiled here from the pattern's parse, and the BPE model from the tokenizer's own
vocabulary and merges."""

import ctypes
import re
import re._constants as sre_constants
import re._parser as sre_parser
import shlex
import subprocess
import sysconfig
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

_SOURCE = Path(__file__).with_suffix(".c")

# Seconds the compiler may take before the encoder falls back to Python.
_COMPILE_TIMEOUT_S = 120

# Chunks a scan hands back to Python per call; a batch holding more is scanned again.
_REQUESTS_CAP = 1 << 16

_OP_CLASS, _OP_SPLIT, _OP_JMP, _OP_MATCH, _OP_LOOKNOT, _OP_LOOK = range(6)

_ASCII = tuple(map(chr, range(128)))

# The stdlib's class escapes, which ``re.ASCII`` gives the ASCII members ``regex`` does.
_CATEGORY = {
    sre_constants.CATEGORY_SPACE: re.compile(r"\s", re.ASCII),
    sre_constants.CATEGORY_NOT_SPACE: re.compile(r"\S", re.ASCII),
    sre_constants.CATEGORY_DIGIT: re.compile(r"\d", re.ASCII),
    sre_constants.CATEGORY_NOT_DIGIT: re.compile(r"\D", re.ASCII),
    sre_constants.CATEGORY_WORD: re.compile(r"\w", re.ASCII),
    sre_constants.CATEGORY_NOT_WORD: re.compile(r"\W", re.ASCII),
}

_P = ctypes.c_void_p
_SIZE = ctypes.c_size_t
_LONG = ctypes.c_long


class NativeUnavailable(Exception):
    """The C encoder cannot serve this tokenizer or host; the message names why."""


def _category_member(category, char: str) -> bool:
    if category not in _CATEGORY:
        raise NativeUnavailable(f"the pattern uses the class {category}")
    return _CATEGORY[category].fullmatch(char) is not None


def _set_member(items, char: str) -> bool:
    negated, held = False, False
    for op, arg in items:
        if op is sre_constants.NEGATE:
            negated = True
        elif op is sre_constants.LITERAL:
            held |= ord(char) == arg
        elif op is sre_constants.RANGE:
            held |= arg[0] <= ord(char) <= arg[1]
        elif op is sre_constants.CATEGORY:
            held |= _category_member(arg, char)
        else:
            raise NativeUnavailable(f"the pattern's sets use {op}")
    return held != negated


def _swapped(char: str) -> str:
    return char.swapcase() if char.isascii() and char.isalpha() else char


class _ProgramBuilder:
    """Instructions and ASCII classes of the backtracking program ``native_chunk_bpe.c`` runs, from a parsed pattern;
    alternation, greedy and lazy repeats and one-character lookaheads keep the order the backtracking engines try."""

    def __init__(self):
        self.code: list[list[int]] = []
        self.classes: list[frozenset[str]] = []
        self._class_ids: dict[frozenset[str], int] = {}

    def emit(self, op: int, a: int = 0, b: int = 0) -> int:
        self.code.append([op, a, b])
        return len(self.code) - 1

    def class_id(self, holds, ignore_case: bool) -> int:
        members = frozenset(char for char in _ASCII if holds(char) or (ignore_case and holds(_swapped(char))))
        if members not in self._class_ids:
            self._class_ids[members] = len(self.classes)
            self.classes.append(members)
        return self._class_ids[members]

    def atom(self, op, arg, ignore_case: bool) -> int | None:
        """The class of a one-character node, or None for any other node."""
        if op is sre_constants.LITERAL:
            return self.class_id(lambda char: ord(char) == arg, ignore_case)
        if op is sre_constants.NOT_LITERAL:
            excluded = {arg, ord(_swapped(chr(arg)))} if ignore_case else {arg}
            return self.class_id(lambda char: ord(char) not in excluded, False)
        if op is sre_constants.IN:
            return self.class_id(lambda char: _set_member(arg, char), ignore_case)
        if op is sre_constants.ANY:
            return self.class_id(lambda char: char != "\n", False)
        if op is sre_constants.CATEGORY:
            return self.class_id(lambda char: _category_member(arg, char), False)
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


def _program(ascii_pattern: str) -> tuple[np.ndarray, np.ndarray]:
    """The instructions (op, a, b) and class masks (two 64-bit words each) for ``ascii_pattern``, a pattern spelled
    with ASCII classes only, as the stdlib parses it under ``re.ASCII``."""
    builder = _ProgramBuilder()
    builder.sequence(sre_parser.parse(ascii_pattern, re.ASCII), False)
    builder.emit(_OP_MATCH)
    masks = np.zeros((len(builder.classes), 2), np.uint64)
    for k, members in enumerate(builder.classes):
        for char in members:
            masks[k, ord(char) >> 6] |= np.uint64(1) << np.uint64(ord(char) & 63)
    return np.array(builder.code, np.int32), masks


def _compile(directory: str) -> tuple[subprocess.Popen, Path]:
    """Starts the C compiler on ``native_chunk_bpe.c``; the shared library lands in ``directory``."""
    if not _SOURCE.is_file():
        raise NativeUnavailable(f"{_SOURCE.name} is not beside {Path(__file__).name}")
    compiler = shlex.split(sysconfig.get_config_var("CC") or "cc")
    library = Path(directory) / "native_chunk_bpe.so"
    command = [*compiler, "-O2", "-std=c11", "-shared", "-fPIC", str(_SOURCE), "-o", str(library)]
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
        _P,
        _P,
        _LONG,
        ctypes.c_char_p,
        _LONG,
        _LONG,
        _P,
        ctypes.c_int,
        _LONG,
    ]
    lib.ncb_split.restype = _LONG
    lib.ncb_split.argtypes = [_P, ctypes.c_char_p, _SIZE, _P]
    lib.ncb_bpe.restype = _LONG
    lib.ncb_bpe.argtypes = [_P, ctypes.c_char_p, _SIZE, _P]
    lib.ncb_trim.restype = None
    lib.ncb_trim.argtypes = [_P]
    lib.ncb_put_chunk.restype = ctypes.c_int
    lib.ncb_put_chunk.argtypes = [_P, ctypes.c_char_p, _SIZE, ctypes.c_char_p, _SIZE]
    lib.ncb_batch.restype = _LONG
    lib.ncb_batch.argtypes = [_P, ctypes.c_char_p, _P, _LONG, _P, _P, _SIZE, _P, _P, _SIZE]
    return lib


def _vocabulary(backend: Tokenizer, byte_level: Mapping[int, str]) -> tuple[bytes, np.ndarray, np.ndarray]:
    """The BPE vocabulary with each token back in raw bytes: a key blob, its offsets and the ids."""
    vocab = backend.get_vocab(with_added_tokens=False)
    tokens = list(vocab)
    raw = {ord(char): byte for byte, char in byte_level.items()}
    keys = "".join(tokens).translate(raw).encode("latin-1")
    offsets = np.zeros(len(tokens) + 1, np.int64)
    np.cumsum(np.fromiter(map(len, tokens), np.int64, len(tokens)), out=offsets[1:])
    return keys, offsets, np.fromiter(vocab.values(), np.int32, len(tokens))


def _merges(serialized: str) -> tuple[bytes, int]:
    """The JSON text from the model's merges list to the end, which the C parser reads up to the list's close, and a
    bound on the number of merges it holds (one comma at least separates two)."""
    start = serialized.index("[", serialized.index('"merges":', serialized.index('"model":')))
    tail = serialized[start:]
    return tail.encode(), tail.count(",") + 1


class NativeChunkBpe:
    """One process's C encoder: its chunk and piece caches fill as it encodes. A forked worker inherits the parent's
    and fills its own copy."""

    def __init__(self, lib: ctypes.CDLL, handle: int, buffers: tuple):
        self._lib = lib
        self._handle = handle
        self._buffers = buffers  # kept alive for the encoder's tables, which copy them
        self._requests = np.empty(3 * _REQUESTS_CAP, np.uint32)

    def split(self, text: bytes) -> list[int] | None:
        """The piece ends of an ASCII text as the program splits it; None when a run is left unmatched."""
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

    def trim(self) -> None:
        """Empties a cache past its entry limit; call before a batch's first :meth:`scan`, never between its scan and
        its :meth:`encode`."""
        self._lib.ncb_trim(self._handle)

    def scan(self, blob: bytes, offsets: np.ndarray, skip: np.ndarray) -> tuple[list[list[int]], bool]:
        """[text, start, length] of each chunk the C encoder cannot encode, at most :data:`_REQUESTS_CAP`, and whether
        more remain past them."""
        count = self._lib.ncb_batch(
            self._handle, blob, offsets.ctypes.data, len(skip), skip.ctypes.data, None, 0, None,
            self._requests.ctypes.data, _REQUESTS_CAP,
        )  # fmt: skip
        return self._requests[: 3 * min(count, _REQUESTS_CAP)].reshape(-1, 3).tolist(), count > _REQUESTS_CAP

    def put_chunk(self, chunk: bytes, ids: bytes) -> None:
        """Caches a chunk's int32 ids, encoded outside the C encoder."""
        if self._lib.ncb_put_chunk(self._handle, chunk, len(chunk), ids, len(ids) // 4):
            raise MemoryError("the C encoder could not grow its chunk cache")

    def encode(self, blob: bytes, offsets: np.ndarray, skip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every text's int32 ids, one buffer, and each text's count (0 where ``skip`` is set). Raises when a chunk
        :meth:`scan` reported was not :meth:`put_chunk` first."""
        ids = np.empty(len(blob) + 1, np.int32)
        lengths = np.zeros(len(skip), np.int64)
        total = self._lib.ncb_batch(
            self._handle, blob, offsets.ctypes.data, len(skip), skip.ctypes.data, ids.ctypes.data, len(ids),
            lengths.ctypes.data, None, 0,
        )  # fmt: skip
        if total < 0:
            raise RuntimeError(f"the C encoder met a chunk it had no ids for ({total}): scan and put it first")
        return ids[:total], lengths


def build_native_chunk_bpe(
    ascii_pattern: str,
    backend: Tokenizer,
    byte_level: Mapping[int, str],
    whitespace: Sequence[str],
    cache_limit: int,
) -> NativeChunkBpe:
    """The C encoder for ``backend``'s plain BPE model behind a ByteLevel pre-tokenizer whose regex, spelled with
    ASCII classes, is ``ascii_pattern``; ``whitespace`` holds every character the chunk cut counts as whitespace.
    Raises :class:`NativeUnavailable` when the host has no working C compiler or the pattern uses what the program
    does not run."""
    code, classes = _program(ascii_pattern)
    with tempfile.TemporaryDirectory(prefix="halo-native-chunk-bpe-") as directory:
        process, library = _compile(directory)
        keys, offsets, ids = _vocabulary(backend, byte_level)
        merges, nmerges = _merges(backend.to_str())
        byte_of = np.full(512, -1, np.int16)
        for byte, char in byte_level.items():
            byte_of[ord(char)] = byte
        spaces = np.fromiter(map(ord, whitespace), np.uint32, len(whitespace))
        lib = _load(process, library)  # the library stays mapped once its file is gone
    buffers = (code, classes, spaces, keys, offsets, ids, merges, byte_of)
    handle = lib.ncb_new(
        code.ctypes.data, len(code), classes.ctypes.data, len(classes), spaces.ctypes.data, len(spaces), keys,
        offsets.ctypes.data, ids.ctypes.data, len(ids), merges, len(merges), nmerges, byte_of.ctypes.data,
        int(bool(backend.model.ignore_merges)), cache_limit,
    )  # fmt: skip
    if not handle:
        raise NativeUnavailable("the vocabulary misses a byte or a merge names a token it lacks")
    return NativeChunkBpe(lib, handle, buffers)
