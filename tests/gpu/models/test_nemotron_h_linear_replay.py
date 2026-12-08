#!/usr/bin/env python
"""Nemotron-H's projections replay their first-pass outputs in a checkpoint recompute: every replayed projection skips
its recompute GEMM, the gradients match a run that recomputes them, and an output edited in place after it was cached
refuses to replay. The weight gradient comes out in the weight's layout, which autograd accumulates without a copy."""

import os

import torch
import torch.nn as nn

from halo.models import replayed_linear
from halo.models.gradient_checkpointing import RecomputeScope, enable_scoped_gradient_checkpointing
from halo.models.replayed_linear import ReplayedLinear, apply_replayed_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

BATCH, SEQ = 2, 256
# Two identical runs already differ by about 2.6e-7 of a gradient's largest entry (the conv and gated-norm weight
# gradients accumulate atomically), and replay against recompute by about 3e-7.
GRAD_RTOL = 2e-6


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).cuda().train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def _step(model: nn.Module, replay: bool) -> int:
    """One forward and backward; returns how many projections the recompute replayed."""
    replays = 0
    apply = replayed_linear._ReplayedLinearFunction.apply

    def counted(*args):
        nonlocal replays
        replays += 1
        return apply(*args)

    os.environ["HALO_RECOMPUTE_REPLAY"] = "1" if replay else "0"
    replayed_linear._ReplayedLinearFunction.apply = counted
    try:
        vocab = model.get_input_embeddings().num_embeddings
        ids = torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1)).cuda()
        model(input_ids=ids).logits.float().square().mean().backward()
    finally:
        replayed_linear._ReplayedLinearFunction.apply = apply
        os.environ.pop("HALO_RECOMPUTE_REPLAY")
    return replays


def _check_projections_take_it() -> None:
    names = [name for name, module in _model().named_modules() if isinstance(module, ReplayedLinear)]
    for suffix in ("in_proj", "out_proj", "up_proj", "down_proj", "q_proj", "o_proj"):
        if not any(name.endswith(suffix) for name in names):
            raise AssertionError(f"no {suffix} took the replayed linear: {names}")


def _check_replay_matches_recompute() -> None:
    replayed, recomputed = _model(), _model()
    expected = sum(isinstance(module, ReplayedLinear) for module in replayed.modules())
    count = _step(replayed, replay=True)
    if count != expected:
        raise AssertionError(f"the recompute replayed {count} of {expected} projections")
    if _step(recomputed, replay=False):
        raise AssertionError("HALO_RECOMPUTE_REPLAY=0 still replayed")
    for (name, param), (_, reference) in zip(replayed.named_parameters(), recomputed.named_parameters(), strict=True):
        if (param.grad is None) != (reference.grad is None):
            raise AssertionError(f"{name}: gradient presence differs")
        if param.grad is not None:
            gap = (param.grad - reference.grad).abs().max() / reference.grad.abs().max().clamp_min(1e-30)
            if gap > GRAD_RTOL:
                raise AssertionError(f"{name}: differs by {gap:.2e} of its largest entry")


def _check_in_place_edit_refuses() -> None:
    linear = nn.Linear(64, 32, device="cuda")
    apply_replayed_linear(linear)
    x = torch.randn(8, 64, device="cuda")
    scope = RecomputeScope()
    with scope, torch.no_grad():
        linear(x).add_(1.0)
    try:
        with scope:
            linear(x.requires_grad_(True))
    except RuntimeError as error:
        if "modified in place" in str(error):
            return
        raise
    raise AssertionError("a cached output edited in place replayed")


def _check_weight_grad_needs_no_copy() -> None:
    x = torch.randn(4, 16, 64, device="cuda", requires_grad=True)
    weight = torch.randn(32, 64, device="cuda", requires_grad=True)
    output = torch.nn.functional.linear(x, weight).detach()
    replayed = replayed_linear._ReplayedLinearFunction.apply(x, weight, None, output)
    (grad_weight,) = torch.autograd.grad(replayed, weight, torch.randn_like(output))
    if grad_weight.stride() != weight.stride():
        raise AssertionError(f"weight gradient strides {grad_weight.stride()}, the weight's {weight.stride()}")


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_linear_replay")
def run(ctx):
    checks = {}
    record_check(checks, "projections_take_the_replayed_linear", _check_projections_take_it)
    record_check(checks, "replay_matches_recompute", _check_replay_matches_recompute)
    record_check(checks, "in_place_edit_refuses", _check_in_place_edit_refuses)
    record_check(checks, "weight_grad_needs_no_copy", _check_weight_grad_needs_no_copy)
    log(f"  {sum(checks.values())}/{len(checks)} checks pass")
    return {"checks": checks}


if __name__ == "__main__":
    run()
