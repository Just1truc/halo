"""The chunk-cached encoder returns the backend's ids for every text, takes only pre-tokenizers whose regex provably
splits at each chunk cut, and refuses loudly when a probe disagrees."""

import random
import unicodedata

import pytest
import regex
from tokenizers import Regex, models, normalizers, pre_tokenizers

from halo.data.pipeline import chunk_cached_bpe
from halo.data.pipeline.chunk_cached_bpe import find_chunk_cached_bpe, int32_ids
from halo.data.pipeline.text_rows import build_text_batch_processor
from tests.common.byte_bpe import TEXT_CASES, build_byte_bpe_tokenizer

# gpt-oss-20b's pre-tokenizer regex (o200k), and the cl100k form Llama 3 and Qwen2 share.
_O200K = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_CL100K = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

# Each cut case twice (a hit after a miss), runs of whitespace before and after spaces, added tokens, a character
# Unicode 15 leaves unassigned and a control character ``str.isspace`` counts as whitespace.
_TEXTS = [
    *TEXT_CASES,
    "It's THEY'LL we'VE I'M 12345 1,234.5 a/b//c\n/d ...?! -- x",
    "It's THEY'LL we'VE I'M 12345 1,234.5 a/b//c\n/d ...?! -- x",
    "  two  spaces \t tab\t \n\n  newline \r\n  crlf   end   ",
    " one leading space, single spaces only, and one trailing ",
    "word\n word\t word\x0b word\x1c word  word　 word ՘ x ab᫏c",
    "中文 字符 é café ǅungla 🚀 🔥x x<|end|> y <|end|>extra z",
]


def _tokenizer(pattern: str, ignore_merges: bool = True):
    tokenizer = build_byte_bpe_tokenizer()
    backend = tokenizer.backend_tokenizer
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(pattern), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    backend.model.ignore_merges = ignore_merges
    return tokenizer


def _with_one_merge(tokenizer, left: str, right: str):
    """``tokenizer`` with ``left + right`` its only merge, so its ids show whether the two met in one pre-token."""
    backend = tokenizer.backend_tokenizer
    vocab = backend.get_vocab(with_added_tokens=False)
    vocab[left + right] = len(backend.get_vocab())
    backend.model = models.BPE(vocab, [(left, right)])
    return tokenizer


def _backend_ids(tokenizer, texts):
    return [int32_ids(e.ids) for e in tokenizer.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)]


def test_a_character_unassigned_here_leaves_its_text_to_the_backend():
    """U+1ACF is a mark to ``regex`` and unassigned to this interpreter and the backend, so the engines split
    ``ab\\u1acfc`` apart; the merge of ``b`` with its first UTF-8 byte shows which split the ids came from."""
    texts = ["ab᫏c", "x ab᫏c y"]
    tokenizer = _with_one_merge(_tokenizer(_O200K), "b", "\xe1")
    backend_split = [piece for piece, _ in tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(texts[0])]
    assert len(backend_split) > len(_isolated_split(regex.compile(_O200K), texts[0]))
    assert find_chunk_cached_bpe(tokenizer).encode(texts) == _backend_ids(tokenizer, texts)


def test_only_a_space_after_a_non_space_cuts():
    """o200k reads ``  \\n`` as one pre-token, so a cut at a space after whitespace would part the merged spaces."""
    texts = ["a  \nb", "x   y", "a \t b", "c\n  d  "]
    tokenizer = _with_one_merge(_tokenizer(_O200K), "Ġ", "Ġ")
    assert find_chunk_cached_bpe(tokenizer).encode(texts) == _backend_ids(tokenizer, texts)


@pytest.mark.parametrize(
    ("pattern", "texts"),
    [
        (r"\p{L}+", ["ab. cd", "ab.  cd .", "ab cd"]),
        # The middle chunk ` .` holds no match and the next opens with one.
        (r"\p{L}+| \p{L}+", ["ab. . cd", "ab cd"]),
    ],
)
def test_an_unmatched_run_at_a_cut_leaves_its_text_to_the_backend(pattern, texts):
    """The pattern leaves runs such as ``. .`` unmatched, one pre-token across the cuts that the merge of ``.`` and
    the space reads."""
    tokenizer = _with_one_merge(_tokenizer(pattern), ".", "Ġ")
    assert find_chunk_cached_bpe(tokenizer).encode(texts) == _backend_ids(tokenizer, texts)


@pytest.mark.parametrize("encode_special_tokens", [False, True])
@pytest.mark.parametrize("ignore_merges", [False, True])
@pytest.mark.parametrize("pattern", [_O200K, _CL100K], ids=["o200k", "cl100k"])
def test_every_text_gets_the_backend_ids(monkeypatch, pattern, ignore_merges, encode_special_tokens):
    tokenizer = _tokenizer(pattern, ignore_merges)
    tokenizer.backend_tokenizer.encode_special_tokens = encode_special_tokens
    # A cache emptied every few entries still returns the ids it returned full.
    for limit in (1 << 20, 3):
        monkeypatch.setattr(chunk_cached_bpe, "_CACHE_LIMIT", limit)
        chunk_cached_bpe._encoders.pop(tokenizer, None)
        encoder = find_chunk_cached_bpe(tokenizer)
        assert encoder is not None
        assert encoder.encode(_TEXTS) == _backend_ids(tokenizer, _TEXTS)


def test_the_batch_map_encodes_through_the_chunk_cache_with_the_calls_ids():
    tokenizer = _tokenizer(_O200K)
    texts = [text for text in _TEXTS if text]
    produced = build_text_batch_processor(tokenizer, 1 << 16, append_eos=False)({"text": texts}).to_pydict()
    assert find_chunk_cached_bpe(tokenizer) is not None
    assert produced["input_ids"] == tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]


@pytest.mark.parametrize(
    "pattern",
    [
        r"\p{L}+(?: \p{L}+)*|\p{N}+|\s+|[^\s\p{L}\p{N}]+",  # a match runs across a space
        r"[^\r\n]+|[\r\n]+",  # a negated set holds the space after a word
        r"(?<=\S)\s+|\S+|\s+",  # looks behind a cut
        r"^\s+|\S+|\s+",  # anchored
        r"\S+(?!  )|\s+",  # looks two characters ahead
        r"\S+(?= )|\S+|\s+",  # its lookahead can match the space
        r"\s*|\S+",  # empty matches
        r"\P{L}+|\p{L}+",  # a negated property holds whitespace
        r"\p{Zs}+|\S+|\s+",  # a property holding whitespace
    ],
)
def test_a_regex_the_cut_could_change_is_refused(pattern):
    assert find_chunk_cached_bpe(_tokenizer(pattern)) is None


def test_other_backends_are_refused():
    assert find_chunk_cached_bpe(build_byte_bpe_tokenizer()) is None  # ByteLevel's own regex
    normalized = _tokenizer(_O200K)
    normalized.backend_tokenizer.normalizer = normalizers.NFC()
    assert find_chunk_cached_bpe(normalized) is None
    spaced = _tokenizer(_O200K)
    spaced.add_tokens(["a b"])
    assert find_chunk_cached_bpe(spaced) is None


def test_a_probe_disagreement_raises(monkeypatch):
    """A regex the analysis wrongly passed changes a probe's ids, and the build refuses rather than serve them."""
    monkeypatch.setattr(chunk_cached_bpe, "_verify_cut_safe", lambda pattern: None)
    # A merge across a word's trailing space ("and THEY"), which only the uncut split can apply.
    tokenizer = _with_one_merge(_tokenizer(r"\p{L}+(?: \p{L}+)*|\p{N}+|\s+|[^\s\p{L}\p{N}]+"), "d", "Ġ")
    with pytest.raises(RuntimeError, match="disagree on a probe text"):
        find_chunk_cached_bpe(tokenizer)


def _isolated_split(pattern: regex.Pattern, text: str) -> list[str]:
    pieces, position = [], 0
    for match in pattern.finditer(text):
        if match.start() > position:
            pieces.append(text[position : match.start()])
        pieces.append(match.group())
        position = match.end()
    return pieces + ([text[position:]] if position < len(text) else [])


def _ascii_texts() -> list[str]:
    """Every ASCII character beside every other, then random ASCII runs weighted to the classes the patterns tell
    apart (letters of each case, digits, punctuation, the apostrophe and whitespace, U+001C to U+001F among it)."""
    ascii_chars = [chr(code) for code in range(128)]
    pairs = ["".join(pair) for pair in zip(ascii_chars * 128, sorted(ascii_chars * 128), strict=True)]
    rng = random.Random(0)
    weighted = ascii_chars + list("aAzZ09 ' \n\t\x1c\x1f.,/") * 8
    runs = ["".join(rng.choices(weighted, k=rng.randint(1, 24))) for _ in range(20_000)]
    return pairs + runs


@pytest.mark.parametrize(
    "pattern",
    [_O200K, _CL100K, r"[\p{Lt}]+|\S+|\s+", r"\p{Lt}+|[^\p{Lt}\s]+|\s+", r"[]\p{L}]+|\s+|\S"],
    ids=["o200k", "cl100k", "set-without-ascii-member", "class-without-ascii-member", "set-opening-with-bracket"],
)
def test_the_ascii_splitter_splits_ascii_text_as_regex_does(pattern):
    """ASCII chunks split with the stdlib engine, on the pattern spelled out by the classes' ASCII members; ``\\s``
    alone holds U+001C to U+001F for the stdlib and not for ``regex``."""
    splitter = regex.compile(pattern)
    ascii_splitter = chunk_cached_bpe._ascii_splitter(pattern, splitter)
    assert ascii_splitter is not None
    for text in _ascii_texts():
        assert ascii_splitter.findall(text) == splitter.findall(text), repr(text)


def test_a_non_ascii_chunk_splits_with_regex():
    """The ASCII splitter reads ``é`` as no letter, so ``café`` would part before it; the merge of ``f`` with the first
    UTF-8 byte of ``é`` applies only where the chunk stays one pre-token, as the backend keeps it."""
    texts = ["café", "x café au lait"]
    tokenizer = _with_one_merge(_tokenizer(_O200K), "f", "\xc3")
    assert find_chunk_cached_bpe(tokenizer).encode(texts) == _backend_ids(tokenizer, texts)


def test_without_an_ascii_splitter_every_text_gets_the_backend_ids(monkeypatch):
    monkeypatch.setattr(chunk_cached_bpe, "_ascii_splitter", lambda pattern, splitter: None)
    tokenizer = _tokenizer(_O200K)
    assert find_chunk_cached_bpe(tokenizer).encode(_TEXTS) == _backend_ids(tokenizer, _TEXTS)


@pytest.mark.parametrize("pattern", [_O200K, _CL100K], ids=["o200k", "cl100k"])
def test_regex_splits_every_assigned_character_as_the_backend_does(pattern):
    """The encoder splits with ``regex`` and leaves the backend only texts holding a character this interpreter's
    Unicode tables leave unassigned, so the two engines must split alike around every assigned one."""
    assigned = [
        chr(code)
        for code in range(0x110000)
        if not 0xD800 <= code <= 0xDFFF and unicodedata.category(chr(code)) != "Cn"
    ]
    contexts = ("a{c}", "{c} ", "A{c}b", "'{c}", "{c}'S", "\n{c}  x", "1{c}.")
    text = "".join(context.format(c=char) for char in assigned for context in contexts)
    backend = pre_tokenizers.Split(Regex(pattern), behavior="isolated")
    assert _isolated_split(regex.compile(pattern), text) == [piece for piece, _ in backend.pre_tokenize_str(text)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
