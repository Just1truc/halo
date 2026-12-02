"""CUDA BPE must match HF token ids exactly, including overlapping merges and added-token boundaries."""

import random

from tokenizers import normalizers

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.model_loading.byte_bpe import CudaByteBPEEncoder
from tests.common.byte_bpe import TEXT_CASES, build_byte_bpe_tokenizer
from tests.common.harness import gpu_test_main


@gpu_test_main(exact_world_size=1, partial_state=False)
def main(ctx):
    tokenizer = build_byte_bpe_tokenizer()
    encoder = CudaByteBPEEncoder(tokenizer, pieces_per_launch=3)
    rng = random.Random(17)
    texts = [*TEXT_CASES, *["".join(rng.choices("abc é中文🚀\n\t", k=rng.randrange(1, 200))) for _ in range(64)]]
    texts.extend("a" * length for length in (31, 32, 33, 63, 64, 65, 511, 512, 513, 1025, 2049, 4096))
    reference = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    checks = {"exact_ids": encoder(texts) == reference, "empty_batch": encoder([]) == []}
    tokenizer.backend_tokenizer.normalizer = normalizers.NFC()
    normalized_encoder = CudaByteBPEEncoder(tokenizer, pieces_per_launch=3)
    checks["nfc_exact_ids"] = normalized_encoder(texts) == tokenizer(texts, add_special_tokens=False)["input_ids"]
    tokenizer.backend_tokenizer.normalizer = None
    for append_eos in (False, True):
        for truncate in (False, True):
            options = {"max_length": 9, "append_eos": append_eos, "truncate": truncate}
            batched = build_text_batch_processor(tokenizer, **options, encode_batch=encoder)
            row = build_text_row_processor(tokenizer, **options)
            batch = {"text": [None, "", *texts[:10]]}
            expected = [item for item in (row({"text": text}) for text in batch["text"]) if is_valid_example(item)]
            checks[f"rows_eos_{append_eos}_truncate_{truncate}"] = batched(batch) == {
                key: [item[key] for item in expected] for key in ("input_ids", "attention_mask")
            }
    try:
        encoder(["a" * 4097])
    except ValueError as error:
        checks["oversized_piece_rejected"] = "above warmed limit" in str(error)
    else:
        checks["oversized_piece_rejected"] = False
    return {"checks": checks}


if __name__ == "__main__":
    main()
