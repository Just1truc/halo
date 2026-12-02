"""A complete byte alphabet with deliberately non-rank-ordered token ids and overlapping merges."""

from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

TEXT_CASES = (
    "",
    "a",
    "abc aba ababa aaaaaaaa",
    " café\t中文 🚀 e\u0301\r\n",
    "<|end|>a<|end|>extra<|end|>",
    "\x00\x01 \n\t   ",
    "a" * 257,
)


def build_byte_bpe_tokenizer():
    vocab = {symbol: index for index, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    merges = [("a", "b"), ("a", "a"), ("ab", "a"), ("aa", "aa"), ("b", "c"), ("a", "bc")]
    for index, (left, right) in enumerate(reversed(merges), start=len(vocab)):
        vocab[left + right] = index
    backend = Tokenizer(models.BPE(vocab, merges))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.add_special_tokens([AddedToken("<|end|>", normalized=False), AddedToken("<|end|>extra", normalized=False)])
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|end|>")
