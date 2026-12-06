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
import regex
from tokenizers import Tokenizer

_SOURCE = Path(__file__).with_suffix(".c")

# Seconds the compiler may take before the encoder falls back to Python.
_COMPILE_TIMEOUT_S = 120

# Chunks one call hands back to Python at most; a batch with more is encoded again with the excess cached.
_REQUESTS_CAP = 1 << 16

_OP_CLASS, _OP_SPLIT, _OP_JMP, _OP_MATCH, _OP_LOOKNOT, _OP_LOOK = range(6)

_ASCII = tuple(map(chr, range(128)))

# A ``\p{...}`` or ``\P{...}`` class, which the stdlib parser lacks: a private-use stand-in takes its place there.
_PROPERTY = re.compile(r"\\[pP]\{[^}]*\}")
_STAND_IN_BASE = 0xF0000

# Classes one character's mask can tell apart.
_MAX_CLASSES = 64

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
    lib.ncb_add_chars.restype = ctypes.c_int
    lib.ncb_add_chars.argtypes = [_P, _P, _P, _LONG]
    lib.ncb_trim.restype = None
    lib.ncb_trim.argtypes = [_P]
    lib.ncb_put_chunk.restype = ctypes.c_int
    lib.ncb_put_chunk.argtypes = [_P, ctypes.c_char_p, _SIZE, ctypes.c_char_p, _SIZE]
    lib.ncb_batch.restype = _LONG
    lib.ncb_batch.argtypes = [_P, ctypes.c_char_p, _P, _LONG, _P, _P, _SIZE, _P, _P, _SIZE, _P]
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

    def __init__(self, lib: ctypes.CDLL, handle: int, classes: list[regex.Pattern], buffers: tuple):
        self._lib = lib
        self._handle = handle
        self._classes = classes
        self._known: set[str] = set()
        self._buffers = buffers  # kept alive for the encoder's tables, which copy them
        self._requests = np.empty(4 * _REQUESTS_CAP, np.uint32)

    def learn(self, text: str) -> None:
        """Teaches the encoder the classes of ``text``'s characters past ASCII, which a chunk then needs no Python for.
        Give it only characters whose splits ``regex`` and the backend agree on."""
        new = [char for char in set(text).difference(self._known) if char > "\x7f"]
        if not new:
            return
        joined = "".join(new)  # one scan per class marks every new character it holds
        masks = np.zeros(len(new), np.uint64)
        for k, matches in enumerate(self._classes):
            held = np.fromiter((match.start() for match in matches.finditer(joined)), np.int64)
            masks[held] |= np.uint64(1) << np.uint64(k)
        cps = np.fromiter(map(ord, new), np.uint32, len(new))
        if self._lib.ncb_add_chars(self._handle, cps.ctypes.data, masks.ctypes.data, len(new)):
            raise MemoryError("the C encoder could not grow its character table")
        self._known.update(new)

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

    def trim(self) -> None:
        """Empties a cache past its entry limit; call between batches."""
        self._lib.ncb_trim(self._handle)

    def put_chunk(self, chunk: bytes, ids: bytes) -> None:
        """Caches a chunk's int32 ids, encoded outside the C encoder."""
        if self._lib.ncb_put_chunk(self._handle, chunk, len(chunk), ids, len(ids) // 4):
            raise MemoryError("the C encoder could not grow its chunk cache")

    def encode(self, blob: bytes, offsets: np.ndarray, skip: np.ndarray) -> tuple[np.ndarray, np.ndarray, list | None]:
        """Every text's int32 ids in one buffer, each text's count (0 where ``skip`` is set), and the
        ``[text, position, start, length]`` of each chunk left for Python to encode and insert at that position in the
        text's ids; None for the last when there are more than :data:`_REQUESTS_CAP`."""
        ids = np.empty(len(blob) + 1, np.int32)
        lengths = np.zeros(len(skip), np.int64)
        count = np.zeros(1, np.int64)
        total = self._lib.ncb_batch(
            self._handle, blob, offsets.ctypes.data, len(skip), skip.ctypes.data, ids.ctypes.data, len(ids),
            lengths.ctypes.data, self._requests.ctypes.data, _REQUESTS_CAP, count.ctypes.data,
        )  # fmt: skip
        if total < 0:
            raise RuntimeError("the C encoder wrote more ids than the text has bytes")
        requests = int(count[0])
        if requests > _REQUESTS_CAP:
            return ids[:total], lengths, None
        return ids[:total], lengths, self._requests[: 4 * requests].reshape(-1, 4).tolist()


def build_native_chunk_bpe(
    pattern: str,
    backend: Tokenizer,
    byte_level: Mapping[int, str],
    whitespace: Sequence[str],
    cache_limit: int,
) -> NativeChunkBpe:
    """The C encoder for ``backend``'s plain BPE model behind a ByteLevel pre-tokenizer whose regex is ``pattern``;
    ``whitespace`` holds every character the chunk cut counts as whitespace. Raises :class:`NativeUnavailable` when
    the host has no working C compiler or the pattern uses what the program does not run."""
    code, classes, matchers = _program(pattern)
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
    return NativeChunkBpe(lib, handle, matchers, buffers)
