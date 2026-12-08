#!/usr/bin/env python
"""The fused loss's row chunks: Liger's default cuts any row count into about ``vocab / hidden`` chunks, each re-reading
the whole weight gradient, so the toolkit hands it a ``chunk_mem_const`` sized for at least ``HEAD_CHUNK_ROWS`` rows."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import liger_kernel.ops.fused_linear_cross_entropy as liger_flce
import pytest
import torch
import triton
from liger_kernel.transformers.functional import CrossEntropyOutput

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import HEAD_CHUNK_ROWS, resolve_head_chunk_mem_const
from halo.models.head_transform import HeadTransform

# (vocab, hidden): Nemotron 3.5 Lightning, a Qwen3 head, a Llama 2 head.
HEADS = ((131072, 2688), (151936, 4096), (32000, 4096))
ROW_COUNTS = (1, 300, 1024, 2048, 3072, 8192, 12288, 32768, 49152, 200_000)


def _liger_chunk_rows(rows: int, vocab: int, hidden: int, chunk_mem_const: int) -> int:
    """The chunk ``fused_linear_cross_entropy_forward`` cuts for this ``chunk_mem_const``."""
    inc_factor = triton.cdiv(vocab, chunk_mem_const * hidden)
    return min(triton.next_power_of_2(triton.cdiv(rows, inc_factor)), rows)


@pytest.mark.parametrize(("vocab", "hidden"), HEADS)
@pytest.mark.parametrize("rows", ROW_COUNTS)
def test_chunks_hold_the_row_target_and_never_shrink(vocab: int, hidden: int, rows: int) -> None:
    chunk_mem_const = resolve_head_chunk_mem_const(rows, torch.empty(vocab, hidden, device="meta"))
    chunk = _liger_chunk_rows(rows, vocab, hidden, chunk_mem_const)
    default = _liger_chunk_rows(rows, vocab, hidden, liger_flce._CHUNK_MEM_CONST)
    assert chunk >= min(rows, HEAD_CHUNK_ROWS), f"{rows} rows cut into {chunk}-row chunks"
    assert chunk >= default, f"{chunk}-row chunks are smaller than Liger's default {default}"
    # The transient logits stay bounded: at most twice the target, unless Liger's own default is larger.
    assert chunk <= max(default, 2 * HEAD_CHUNK_ROWS), f"{rows} rows took {chunk}-row chunks"


def test_the_causal_lm_loss_passes_the_chunk_budget() -> None:
    """The SFT forward's fused loss reaches Liger with the resolved ``chunk_mem_const``."""
    vocab, hidden, rows = 131072, 2688, 8192
    model = SimpleNamespace(lm_head=torch.nn.Linear(hidden, vocab, bias=False, device="meta"))
    seen = {}

    def spy(**kwargs):
        seen.update(kwargs)
        return CrossEntropyOutput(loss=torch.zeros(()), token_accuracy=None)

    with patch.object(cross_entropy, "LigerForCausalLMLoss", spy):
        cross_entropy._fused_causal_lm_loss(
            model, HeadTransform(), torch.empty(1, rows, hidden, device="meta"), None, None, {}
        )
    assert seen["chunk_mem_const"] == resolve_head_chunk_mem_const(rows, model.lm_head.weight)
    assert seen["chunk_mem_const"] > liger_flce._CHUNK_MEM_CONST


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
