#!/usr/bin/env python
"""Nemotron-H's Mamba blocks train through CUDA graphs under FSDP2 and a reentrant checkpoint: they capture after the
first optimizer step, every later step matches an eager run (losses and weights) as the live weights move, a row of
another length runs eager, and ``HALO_LAYER_GRAPHS=0`` captures nothing."""

import os

import torch
import torch.nn as nn
from torch.distributed.fsdp import fully_shard

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.graphed_layers import is_layer_graphed
from halo.models.segment_markers import single_row_varlen_kwargs
from tests.common.harness import gpu_test_main, record_check
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

BATCH, SEQ, OTHER_SEQ, STEPS = 1, 256, 128, 5
# Shapes the Triton scan and the fused gated norm tile, so the graphs hold the kernels the release trains with.
SCAN_SHAPES = {"mamba_num_heads": 8, "mamba_head_dim": 32, "ssm_state_size": 32, "chunk_size": 128}
# Two eager runs already differ by atomically accumulated conv and gated-norm weight gradients; a graph replaying stale
# weights or overwritten activations misses by orders of magnitude more.
RTOL = 1e-4


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides=SCAN_SHAPES).cuda().train()
    apply_ep_layers(model, single_process_ep_config())
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    for layer in model.model.layers:
        fully_shard(layer, reshard_after_forward=False)
    fully_shard(model, reshard_after_forward=False)
    return model


def _train(graphs: bool) -> tuple[nn.Module, list[float]]:
    os.environ["HALO_LAYER_GRAPHS"] = "1" if graphs else "0"
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    generator = torch.Generator(device="cuda").manual_seed(1)
    losses = []
    for step in range(STEPS):
        length = OTHER_SEQ if step == STEPS - 1 else SEQ
        ids = torch.randint(0, model.config.vocab_size, (BATCH, length), device="cuda", generator=generator)
        # As the SFT trainer calls it: the collator's one-document varlen set and the loss normalizer reach every block.
        varlen = {
            key: value.cuda() if isinstance(value, torch.Tensor) else value
            for key, value in single_row_varlen_kwargs({"input_ids": ids}).items()
        }
        tokens = torch.tensor(ids.numel(), device="cuda")
        loss = model(input_ids=ids, labels=ids, num_items_in_batch=tokens, **varlen).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return model, losses


def _mamba_layers(model: nn.Module) -> list[nn.Module]:
    return [layer for layer in model.model.layers if layer.block_type == "linear_attention"]


def _relative_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.full_tensor().float(), b.full_tensor().float()
    return ((a - b).abs().max() / a.abs().max().clamp_min(1e-12)).item()


def _check_matches_eager() -> None:
    eager, eager_losses = _train(graphs=False)
    if any(is_layer_graphed(layer) for layer in eager.model.layers):
        raise AssertionError("HALO_LAYER_GRAPHS=0 still captured a graph")
    graphed, graphed_losses = _train(graphs=True)
    mamba = _mamba_layers(graphed)
    if not mamba or not all(is_layer_graphed(layer) for layer in mamba):
        raise AssertionError(f"graphed Mamba blocks: {[is_layer_graphed(layer) for layer in mamba]}")
    if any(is_layer_graphed(layer) for layer in graphed.model.layers if layer not in mamba):
        raise AssertionError("a non-Mamba block captured a graph")
    log(f"  losses eager {eager_losses}\n  losses graph {graphed_losses}")
    for step, (a, b) in enumerate(zip(eager_losses, graphed_losses, strict=True)):
        if abs(a - b) > RTOL * abs(a):
            raise AssertionError(f"step {step}: loss {b} against eager {a}")
    eager_params = dict(eager.named_parameters())
    worst = max((_relative_gap(eager_params[name], param), name) for name, param in graphed.named_parameters())
    log(f"  largest weight gap {worst[0]:.2e} ({worst[1]})")
    if worst[0] > RTOL:
        raise AssertionError(f"{worst[1]}: differs from eager by {worst[0]:.2e} of its largest entry")


@gpu_test_main(exact_world_size=1, prefix="graphed_layers")
def run(ctx):
    checks = {}
    record_check(checks, "graphed_mamba_matches_eager", _check_matches_eager)
    log(f"  {sum(checks.values())}/{len(checks)} checks pass")
    return {"checks": checks}


if __name__ == "__main__":
    run()
