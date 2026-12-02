"""Refuse tokenizer semantics the CUDA BPE experiment cannot reproduce."""

import pytest
from tokenizers import AddedToken, normalizers, pre_tokenizers

from halo.model_loading.byte_bpe import ByteBPEPlan
from tests.common.byte_bpe import build_byte_bpe_tokenizer


def test_split_preserves_literal_added_tokens_and_byte_symbols():
    tokenizer = build_byte_bpe_tokenizer()
    plan = ByteBPEPlan(tokenizer)
    assert plan.split("") == []
    assert plan.split("<|end|>extra<|end|>") == [
        [tokenizer.convert_tokens_to_ids("<|end|>extra")],
        [tokenizer.eos_token_id],
    ]
    assert plan.split("a") == [[tokenizer.convert_tokens_to_ids("a")]]
    assert sum(map(len, plan.split("🚀"))) == len("🚀".encode())
    vocab = tokenizer.get_vocab()
    left, right = vocab["a"], vocab["b"]
    slots = (plan.keys == ((left << 32) | right)).nonzero()[0]
    assert len(slots) == 1
    assert plan.ranks[slots[0]] == 0
    assert plan.merged[slots[0]] == vocab["ab"]


@pytest.mark.parametrize("flag", ["normalized", "single_word", "lstrip", "rstrip"])
def test_refuse_added_token_flags(flag):
    tokenizer = build_byte_bpe_tokenizer()
    options = {"normalized": False, flag: True}
    tokenizer.backend_tokenizer.add_tokens([AddedToken("unsupported", **options)])
    with pytest.raises(ValueError, match="literal added tokens"):
        ByteBPEPlan(tokenizer)


def test_nfc_normalizes_only_ordinary_text():
    tokenizer = build_byte_bpe_tokenizer()
    tokenizer.backend_tokenizer.normalizer = normalizers.NFC()
    tokenizer.backend_tokenizer.add_tokens([AddedToken("e\u0301", normalized=False)])
    plan = ByteBPEPlan(tokenizer)
    assert plan.split("e\u0301") == [[tokenizer.convert_tokens_to_ids("e\u0301")]]
    assert plan.split("o\u0301") == plan.split("ó")


def test_refuse_unsupported_normalization_prefix_space_and_slow_tokenizer():
    tokenizer = build_byte_bpe_tokenizer()
    tokenizer.backend_tokenizer.normalizer = normalizers.Lowercase()
    with pytest.raises(ValueError, match="optional NFC"):
        ByteBPEPlan(tokenizer)
    tokenizer.backend_tokenizer.normalizer = None
    tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    with pytest.raises(ValueError, match="add_prefix_space"):
        ByteBPEPlan(tokenizer)
    with pytest.raises(ValueError, match="fast tokenizer"):
        ByteBPEPlan(object())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
