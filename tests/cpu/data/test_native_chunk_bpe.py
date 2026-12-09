"""The C encoder of the chunk cache splits text as ``regex`` does, runs the BPE model as the backend does, cuts
chunks at the spaces the Python cut takes, and gives the backend's ids, from lists and from Arrow columns in several
threads at once; a host it cannot compile on, or a pattern its program cannot run, leaves the encoder in Python with
the same ids."""

import itertools
import logging
import random
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pytest
import regex
from datasets import Dataset
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import chunk_cached_bpe, native_chunk_bpe
from halo.data.pipeline.chunk_cached_bpe import find_chunk_cached_bpe, int32_ids
from halo.data.pipeline.native_chunk_bpe import build_native_chunk_bpe
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_block_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.byte_bpe import TEXT_CASES

# gpt-oss-20b's pre-tokenizer regex (o200k), and the cl100k form Llama 3 and Qwen2 share.
_O200K = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

_WORDS = [
    "the",
    "of",
    "and",
    "to",
    "in",
    "is",
    "that",
    "for",
    "it",
    "as",
    "with",
    "was",
    "on",
    "be",
    "by",
    "this",
    "are",
    "or",
    "from",
    "at",
    "an",
    "not",
    "have",
    "which",
    "but",
    "they",
    "all",
    "can",
    "their",
    "more",
    "one",
    "has",
    "been",
    "also",
    "its",
    "were",
    "would",
    "there",
    "what",
    "about",
    "other",
    "than",
    "into",
    "some",
    "these",
    "could",
    "only",
    "time",
    "Learning",
    "learning",
    "LEARNING",
    "students",
    "Student",
    "teacher's",
    "it's",
    "we'VE",
    "THEY'LL",
    "2024",
    "1,234.5",
    "3.14159",
    "(see)",
    "[note]",
    "e.g.",
    "U.S.A.",
    "http://example.org/path?q=1",
    "x/y//z",
    "naïve",
    "café",
    "résumé",
    "Größe",
    "中文",
    "日本語",
    "Ελληνικά",
    "русский",
    "🚀",
]


def _corpus(n_texts: int, seed: int) -> list[str]:
    """Sentences of the word list joined by spaces, newlines, tabs, runs of spaces and punctuation."""
    rng = random.Random(seed)
    joints = [" "] * 12 + ["  ", "\n", "\n\n", "\t", " \n ", ", ", ". ", " ", "　 ", " \r\n"]
    texts = []
    for _ in range(n_texts):
        words = rng.choices(_WORDS, k=rng.randint(1, 60))
        texts.append("".join(word + rng.choice(joints) for word in words).rstrip(" ") or "x")
    return texts


def _trained(pattern: str, ignore_merges: bool) -> PreTrainedTokenizerFast:
    """A byte-level BPE trained on :func:`_corpus`, so its merges overlap and chain as a released vocabulary's do."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    trainer = trainers.BpeTrainer(
        vocab_size=1200, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False
    )
    backend.train_from_iterator(_corpus(400, seed=1), trainer)
    backend.model.ignore_merges = ignore_merges
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def _native(tokenizer: PreTrainedTokenizerFast, pattern: str):
    return build_native_chunk_bpe(
        pattern,
        tokenizer.backend_tokenizer,
        chunk_cached_bpe._BYTE_LEVEL,
        chunk_cached_bpe._WHITESPACE,
        1 << 20,
        1 << 20,
    )


def _backend_ids(tokenizer, texts):
    return [int32_ids(e.ids) for e in tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)]


def _ascii_texts() -> list[str]:
    """Every ASCII character beside every other, then random ASCII runs weighted to the classes the patterns tell
    apart."""
    ascii_chars = [chr(code) for code in range(128)]
    pairs = [a + b for a in ascii_chars for b in ascii_chars]
    rng = random.Random(0)
    weighted = ascii_chars + list("aAzZ09 ' \n\t\r\x1c\x1f.,/sStTdDmM") * 6
    return pairs + ["".join(rng.choices(weighted, k=rng.randint(1, 24))) for _ in range(20_000)]


@pytest.mark.parametrize(
    "pattern",
    [
        _O200K,
        _CL100K,
        r"\p{L}+?\d|\p{L}+|\S|\s+",  # a lazy repeat
        r"\d{2,4}|[a-z]{1,3}?x|\S|\s+",  # bounded greedy and lazy repeats
        r"(?i:ab|cd)+|[^\s]|\s+",  # a case-insensitive group repeated
        r"[^\r\n\S]+(?=\n)|\S+|\s",  # a lookahead
    ],
    ids=["o200k", "cl100k", "lazy", "bounded", "ignore-case", "lookahead"],
)
def test_the_program_splits_ascii_text_as_regex_does(pattern):
    native = _native(_trained(_O200K, True), pattern)
    splitter = regex.compile(pattern)
    for text in _ascii_texts():
        expected = []
        for piece in splitter.findall(text):
            expected.append((expected[-1] if expected else 0) + len(piece))
        covered = (expected[-1] if expected else 0) == len(text)
        assert native.split(text.encode()) == (expected if covered else None), repr(text)


@pytest.mark.parametrize("pattern", [_O200K, _CL100K], ids=["o200k", "cl100k"])
def test_the_program_splits_every_assigned_character_as_regex_does(pattern):
    """A character past ASCII runs in C once taught; the split must then be ``regex``'s around every assigned one, in
    contexts that reach each branch: letters of either case, marks, digits, apostrophes, spaces and newlines."""
    native = _native(_trained(_O200K, True), pattern)
    assigned = [
        chr(code)
        for code in range(0x80, 0x110000)
        if not 0xD800 <= code <= 0xDFFF and unicodedata.category(chr(code)) != "Cn"
    ]
    native.learn("".join(assigned))
    splitter = regex.compile(pattern)
    contexts = ("{c}", "a{c}", "{c} ", "A{c}b", "'{c}", "{c}'S", "\n{c}  x", "1{c}.", " {c}{c}")
    for char in assigned:
        for context in contexts:
            text = context.format(c=char)
            ends = list(itertools.accumulate(len(piece.encode()) for piece in splitter.findall(text)))
            assert native.split(text.encode()) == ends, repr(text)


def test_a_character_is_taught_with_its_block_to_every_clone():
    """Teaching a character teaches the 256 code points of its block, the unassigned ones as unknown, to the encoder
    and to clones made before or after."""
    native = _native(_trained(_O200K, True), _O200K)
    before = native.clone()
    assert native.split("café".encode()) is None
    native.learn("é")
    after = native.clone()
    unassigned = "\u0378"
    assert unicodedata.category(unassigned) == "Cn"
    native.learn("ͷ")  # U+0377, the block of U+0378
    for encoder in (native, before, after):
        assert encoder.split("café".encode()) == [5]
        assert encoder.split("çà ÿ".encode()) == [4, 7]
        assert encoder.split(f"x{unassigned}".encode()) is None
        assert encoder.split("ŵ".encode()) is None


def test_encoding_a_text_teaches_the_encoder_its_characters():
    """A chunk with an untaught character goes to Python once; its block is then taught, so a new chunk of it stays in
    C, while a text with an unassigned character still encodes through the backend."""
    tokenizer = _trained(_O200K, True)
    encoder = find_chunk_cached_bpe(tokenizer)
    probed_blocks = {ord(char) >> 8 for text in chunk_cached_bpe._PROBE_TEXTS for char in text}
    assert ord("ქ") >> 8 not in probed_blocks
    assert encoder._native.split("ქართ".encode()) is None
    texts = ["ენა: ქ ა", "x caf\u0378 y"]
    assert encoder.encode(texts) == _backend_ids(tokenizer, texts)
    assert encoder._native.split("ქართ".encode()) == [12]


@pytest.mark.parametrize("ignore_merges", [False, True])
def test_the_c_bpe_runs_the_model_as_the_backend_does(ignore_merges):
    tokenizer = _trained(_O200K, ignore_merges)
    native = _native(tokenizer, _O200K)
    model = tokenizer.backend_tokenizer.model
    byte_level = chunk_cached_bpe._BYTE_LEVEL
    rng = random.Random(2)
    words = [word.encode() for word in _WORDS] + [
        bytes(rng.randrange(256) for _ in range(rng.randint(1, 40))) for _ in range(5000)
    ]
    words += [b"a" * n for n in range(1, 60)] + [b"ab" * n for n in range(1, 30)]
    for word in words:
        expected = [token.id for token in model.tokenize(word.decode("latin-1").translate(byte_level))]
        assert native.bpe(word) == expected, word


def test_merges_read_on_several_threads_keep_their_ranks():
    """More merges than one thread of the build reads at a time (``MERGE_GROUP``, 4096), each ranked as the backend
    ranks it."""
    rng = random.Random(3)
    tokens = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: id_ for id_, token in enumerate(tokens)}
    merges = []
    while len(merges) < 3 * 4096 + 5:
        left, right = rng.choice(tokens), rng.choice(tokens)
        if len(left + right) <= 6 and left + right not in vocab:
            vocab[left + right] = len(vocab)
            merges.append((left, right))
            tokens.append(left + right)
    backend = Tokenizer(models.BPE(vocab, merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    native = _native(PreTrainedTokenizerFast(tokenizer_object=backend), _O200K)
    byte_of = {char: byte for byte, char in chunk_cached_bpe._BYTE_LEVEL.items()}
    for _ in range(3000):
        text = "".join(rng.choices(tokens, k=rng.randint(1, 12)))
        expected = [token.id for token in backend.model.tokenize(text)]
        assert native.bpe(bytes(byte_of[char] for char in text)) == expected, text


@pytest.mark.parametrize("cache_limit", [1 << 20, 3])
@pytest.mark.parametrize("encode_special_tokens", [False, True])
@pytest.mark.parametrize("ignore_merges", [False, True])
@pytest.mark.parametrize("pattern", [_O200K, _CL100K], ids=["o200k", "cl100k"])
def test_the_native_encoder_gives_the_backend_ids(
    monkeypatch, pattern, ignore_merges, encode_special_tokens, cache_limit
):
    monkeypatch.setattr(chunk_cached_bpe, "_CACHE_LIMIT", cache_limit)
    tokenizer = _trained(pattern, ignore_merges)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|end|>"]})
    tokenizer.backend_tokenizer.encode_special_tokens = encode_special_tokens
    encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder._native is not None
    texts = [*TEXT_CASES, *_corpus(300, seed=3), "x <|end|> y", "a　 \nb", "ab᫏c d", "  lead\n trail  "]
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        assert encoder.encode(batch) == _backend_ids(tokenizer, batch)


@pytest.mark.parametrize("requests_cap", [0, 2])
def test_a_batch_with_more_chunks_for_python_than_one_call_returns_is_halved(monkeypatch, requests_cap):
    """A batch is encoded in halves until each holds few enough non-ASCII chunks; a lone text with too many goes to
    the backend whole."""
    monkeypatch.setattr(native_chunk_bpe, "_REQUESTS_CAP", requests_cap)
    tokenizer = _trained(_O200K, True)
    encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder._native is not None
    texts = _corpus(40, seed=6)
    assert encoder.encode(texts) == _backend_ids(tokenizer, texts)


@pytest.mark.parametrize("shared_limit", [1 << 22, 40])
@pytest.mark.parametrize("cap, eos", [(None, None), (5, 7), (None, 7), (5, None)])
@pytest.mark.parametrize("text_type", [pa.string(), pa.large_string()])
def test_threads_encoding_arrow_columns_give_the_backend_rows(monkeypatch, text_type, cap, eos, shared_limit):
    """Rows of sliced Arrow columns, nulls, empty texts, added tokens and unassigned characters among them, encoded by
    several C threads and callers at once on clones of one encoder: each text with ids is a row of the backend's ids,
    the first ``cap`` kept, then ``eos``, whether C packs the block or Python splices chunks into it first, and
    whether the threads' shared chunk cache holds them all or fills, leaving the rest to each clone's own."""
    monkeypatch.setattr(chunk_cached_bpe, "_SHARED_CACHE_LIMIT", shared_limit)
    tokenizer = _trained(_O200K, False)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|end|>"]})
    encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder._native is not None
    texts = [*TEXT_CASES, *_corpus(600, seed=7), "x <|end|> y", "caf\u0378 z", "", None, "a　 \nb"]
    random.Random(8).shuffle(texts)
    column = pa.array(["head", *texts], text_type).slice(1)
    parts = [column.slice(start, 150) for start in range(0, len(column), 150)]
    with ThreadPoolExecutor(3) as pool:  # callers at once, each running blocks of 11 rows on 2 C threads
        encoded = list(pool.map(lambda part: encoder.encode_column(part, cap, eos, 2, 11), parts))
    # The parts again as the chunks of one column, which one call runs in blocks across them.
    encoded.append(encoder.encode_column(pa.chunked_array(parts), cap, eos, 3, 11))
    rows = [ids[start:end].tobytes() for ids, offsets in encoded for start, end in itertools.pairwise(offsets)]
    tail = [] if eos is None else [eos]
    expected = [
        np.array([*np.frombuffer(ids, np.int32)[:cap], *tail], np.int32).tobytes()
        for ids in _backend_ids(tokenizer, [text for text in texts if text])
    ]
    assert rows == expected * 2
    assert encoder._free_natives.qsize() <= 6
    # A null row may still span bytes, which it does not encode.
    offsets = np.array([0, 2, 6, 8], np.int64 if text_type == pa.large_string() else np.int32)
    validity = np.packbits([1, 0, 1], bitorder="little")
    spanning = pa.Array.from_buffers(
        text_type, 3, [pa.py_buffer(validity), pa.py_buffer(offsets), pa.py_buffer(b"abjunkcd")]
    )
    ids, offsets = encoder.encode_column(spanning, None, None, 1, 256)
    assert [ids[start:end].tobytes() for start, end in itertools.pairwise(offsets)] == _backend_ids(
        tokenizer, ["ab", "cd"]
    )


def test_a_column_s_characters_are_taught_before_it_encodes(monkeypatch):
    """The blocks of a column's characters past ASCII are taught before the C call, so none of its chunks goes to
    Python."""
    tokenizer = _trained(_O200K, True)
    encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder._native.split("ქართ".encode()) is None

    def unexpected(chunk: str) -> bytes:
        raise AssertionError(f"{chunk!r} went to Python")

    monkeypatch.setattr(encoder, "_chunk_ids", unexpected)
    texts = ["ენა: ქ ა", "x ქართ y"]
    ids, offsets = encoder.encode_column(pa.array(texts), None, None, 1, 256)
    assert [ids[start:end].tobytes() for start, end in itertools.pairwise(offsets)] == _backend_ids(tokenizer, texts)
    assert encoder._native.split("ქართ".encode()) == [12]


def test_an_added_token_changes_the_block_processor_s_cache_identity():
    """The block processor names its tokenizer by the serialization its encoder was built from, which holds the
    added tokens, so a tokenizer that only adds one keys apart."""
    plain, added = _trained(_O200K, True), _trained(_O200K, True)
    added.add_tokens(["zzqx"])
    identities = [build_text_block_processor(tokenizer, 64).keywords["encoder"] for tokenizer in (plain, added)]
    assert None not in identities and identities[0] != identities[1]


def test_a_unicode_space_before_a_space_is_no_cut():
    """o200k reads U+3000, the space and the newline as one pre-token; a cut before that space would part it, which the
    merge of U+3000's last UTF-8 byte with the space shows."""
    tokenizer = _trained(_O200K, True)
    backend = tokenizer.backend_tokenizer
    vocab = backend.get_vocab(with_added_tokens=False)
    left, right = chunk_cached_bpe._BYTE_LEVEL[0x80], "Ġ"
    vocab[left + right] = len(vocab)
    backend.model = models.BPE(vocab, [(left, right)])  # the only merge, the one across the would-be cut
    texts = ["a　 \nb", "x a　 \nb y"]
    encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder._native is not None
    assert encoder.encode(texts) == _backend_ids(tokenizer, texts)


def test_a_host_that_cannot_compile_encodes_in_python(monkeypatch, caplog):
    monkeypatch.setattr(native_chunk_bpe.sysconfig, "get_config_var", lambda name: "halo-no-such-compiler")
    monkeypatch.setattr(chunk_cached_bpe, "_native_off_warned", set())
    tokenizer = _trained(_O200K, True)
    with caplog.at_level(logging.WARNING, logger=chunk_cached_bpe.__name__):
        encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder._native is None
    assert "encodes in Python: no C compiler" in caplog.text
    texts = _corpus(50, seed=4)
    assert encoder.encode(texts) == _backend_ids(tokenizer, texts)


def test_a_pattern_the_program_cannot_run_encodes_in_python():
    """A possessive repeat passes the cut analysis; the program runs no possessive repeat."""
    pattern = r"\p{L}++|\p{N}+|\s+|[^\s\p{L}\p{N}]+"
    tokenizer = _trained(pattern, True)
    encoder = find_chunk_cached_bpe(tokenizer)
    assert encoder is not None and encoder._native is None
    texts = _corpus(50, seed=5)
    assert encoder.encode(texts) == _backend_ids(tokenizer, texts)


@pytest.mark.parametrize("num_proc", [1, 3])
@pytest.mark.parametrize("pack_sequences", [False, True])
def test_the_threaded_bake_keeps_the_row_paths_rows(tmp_path, monkeypatch, num_proc, pack_sequences):
    """Where the C encoder serves the tokenizer, the batched raw-text bake runs its blocks in threads, with no worker
    process, and keeps the per-row path's rows, budgets and types."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = _trained(_O200K, False)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|end|>"]})
    tokenizer.eos_token = "<|end|>"
    texts = [None, "", *TEXT_CASES, *_corpus(150, seed=9), "x <|end|> y", "caf\u0378 z", None, "ab " * 40]
    source = Dataset.from_dict({"text": texts, "labels": [[999]] * len(texts)})
    options = {
        "model_name_or_path": "synthetic",
        "mode": "text",
        "max_length": 17,
        "num_proc": num_proc,
        "pack_sequences": pack_sequences,
    }
    reference = tokenization.tokenize_dataset(source, tokenizer, PreprocessingConfig(**options, text_batch_size=0))

    def no_process_map(*args, **kwargs):
        raise AssertionError("the C encoder's bake must run its blocks in threads")

    monkeypatch.setattr(tokenization, "coordinated_map", no_process_map)
    for text_batch_size in (1, 7, 256):
        config = PreprocessingConfig(**options, text_batch_size=text_batch_size)
        result = tokenization.tokenize_dataset(source, tokenizer, config)
        assert result.to_dict() == reference.to_dict()
        assert result.features == reference.features
        assert result.format == reference.format


def test_the_batch_map_builds_the_encoder_before_its_workers_fork():
    tokenizer = _trained(_O200K, True)
    build_text_batch_processor(tokenizer, 1 << 16)
    assert chunk_cached_bpe._encoders.get(tokenizer) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
