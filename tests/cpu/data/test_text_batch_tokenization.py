"""Raw-text batch encoding keeps the per-row token stream and EOS budget, and drops rejected rows in the map."""

import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.byte_bpe import TEXT_CASES, build_byte_bpe_tokenizer

_COLUMNS = ("input_ids", "attention_mask")


@pytest.mark.parametrize("append_eos", [False, True])
@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("max_length", [1, 7, 1024])
@pytest.mark.parametrize("has_eos", [False, True])
def test_batch_matches_rows(append_eos, truncate, max_length, has_eos):
    tokenizer = build_byte_bpe_tokenizer()
    if not has_eos:
        tokenizer.eos_token = None
    options = {"max_length": max_length, "append_eos": append_eos, "truncate": truncate, "text_field": "body"}
    row_processor = build_text_row_processor(tokenizer, **options)
    batch_processor = build_text_batch_processor(tokenizer, **options)
    texts = [*TEXT_CASES, None, 42, ""]
    expected = [row for row in (row_processor({"body": text}) for text in texts) if is_valid_example(row)]
    assert len(expected) == len(TEXT_CASES) - 1
    assert batch_processor({"body": texts}) == {key: [row[key] for row in expected] for key in _COLUMNS}


def test_empty_and_missing_column_batches():
    processor = build_text_batch_processor(build_byte_bpe_tokenizer(), 8)
    assert processor({"text": []}) == {"input_ids": [], "attention_mask": []}
    assert processor({"wrong": ["a", "b"]}) == {"input_ids": [], "attention_mask": []}


def test_encoder_receives_only_valid_text_and_must_preserve_row_count():
    seen = []

    def encode(texts):
        seen.append(texts)
        return [[7] if text != "b" else [] for text in texts]

    processor = build_text_batch_processor(build_byte_bpe_tokenizer(), 8, append_eos=False, encode_batch=encode)
    # "b" encodes to no token, so its row is rejected like the row path's empty ids.
    assert processor({"text": [None, "", "a", "b", "c"]})["input_ids"] == [[7], [7]]
    assert seen == [["a", "b", "c"]]
    broken = build_text_batch_processor(build_byte_bpe_tokenizer(), 8, encode_batch=lambda texts: [])
    with pytest.raises(ValueError, match="one token sequence"):
        broken({"text": ["a"]})


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("pack_sequences", [False, True])
def test_offline_bake_matches_row_path(tmp_path, monkeypatch, num_proc, pack_sequences):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = build_byte_bpe_tokenizer()
    # The leading rejected rows fill a whole first batch and, at two workers, a whole first shard.
    texts = [None, "", None, "", *TEXT_CASES, None, *TEXT_CASES]
    source = Dataset.from_dict({"text": texts, "labels": [[999]] * len(texts)})
    options = {
        "model_name_or_path": "synthetic",
        "mode": "text",
        "max_length": 17,
        "num_proc": num_proc,
        "pack_sequences": pack_sequences,
    }
    reference = tokenize_dataset(source, tokenizer, PreprocessingConfig(**options))
    assert len(reference) == 2 * (len(TEXT_CASES) - 1)

    def no_filter_pass(*args, **kwargs):
        raise AssertionError("the batched text path must not run a filter pass")

    monkeypatch.setattr(tokenization, "coordinated_filter", no_filter_pass)
    for batch_size in (1, 3, 32):
        result = tokenize_dataset(source, tokenizer, PreprocessingConfig(**options, text_batch_size=batch_size))
        assert result.to_dict() == reference.to_dict()
        assert result.features == reference.features


@pytest.mark.parametrize("num_proc", [1, 2])
def test_batched_split_that_keeps_no_row_is_refused(tmp_path, monkeypatch, num_proc):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    source = Dataset.from_dict({"text": [None, "", None, ""]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic", mode="text", max_length=17, num_proc=num_proc, text_batch_size=2
    )
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(source, build_byte_bpe_tokenizer(), config)


@pytest.mark.parametrize(
    "options",
    [{"text_batch_size": -1}, {"text_batch_size": 4}, {"mode": "text", "is_vlm": True, "text_batch_size": 4}],
)
def test_refuse_unused_or_invalid_batch_size(options):
    with pytest.raises(ValueError, match="text_batch_size"):
        PreprocessingConfig(model_name_or_path="synthetic", **options)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
