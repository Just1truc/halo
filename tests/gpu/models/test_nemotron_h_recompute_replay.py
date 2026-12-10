#!/usr/bin/env python
"""Nemotron-H's projections and relu2 replay their first-pass outputs in a checkpoint recompute: each skips its
recompute, the gradients match a run that recomputes them, and an output edited in place after it was cached refuses
to replay. The weight gradient comes out in the weight's layout, which autograd accumulates without a copy."""

import os

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import relu_squared
from halo.models import recompute_replay
from halo.models.gradient_checkpointing import RecomputeScope, enable_scoped_gradient_checkpointing
from halo.models.recompute_replay import ReplayedLinear, ReplayedReluSquared, apply_replayed_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

BATCH, SEQ = 2, 256
# Two identical runs already differ by about 2.6e-7 of a gradient's largest entry (the conv and gated-norm weight
# gradients accumulate atomically), and replay against recompute by about 3e-7.
GRAD_RTOL = 2e-6


def _model() -> nn.Module:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).cuda().train()
    apply_ep_layers(model, single_process_ep_config())
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def _step(model: nn.Module, replay: bool) -> tuple[int, int]:
    """One forward and backward; returns how many linears and relu2s the recompute replayed."""
    counts = [0, 0]
    originals = (recompute_replay._ReplayedLinearFunction.apply, relu_squared._ReluSquaredOfOutput.apply)

    def counted(index):
        def apply(*args):
            counts[index] += 1
            return originals[index](*args)

        return apply

    os.environ["HALO_RECOMPUTE_REPLAY"] = "1" if replay else "0"
    recompute_replay._ReplayedLinearFunction.apply = counted(0)
    relu_squared._ReluSquaredOfOutput.apply = counted(1)
    try:
        vocab = model.get_input_embeddings().num_embeddings
        ids = torch.randint(0, vocab, (BATCH, SEQ), generator=torch.Generator().manual_seed(1)).cuda()
        model(input_ids=ids).logits.float().square().mean().backward()
    finally:
        recompute_replay._ReplayedLinearFunction.apply, relu_squared._ReluSquaredOfOutput.apply = originals
        os.environ.pop("HALO_RECOMPUTE_REPLAY")
    return counts[0], counts[1]


def _check_projections_take_it() -> None:
    model = _model()
    names = [name for name, module in model.named_modules() if isinstance(module, ReplayedLinear)]
    for suffix in ("in_proj", "out_proj", "up_proj", "down_proj", "q_proj", "o_proj"):
        if not any(name.endswith(suffix) for name in names):
            raise AssertionError(f"no {suffix} took the replayed linear: {names}")
    if not any(isinstance(module, ReplayedReluSquared) for module in model.modules()):
        raise AssertionError("no expert took the replayed relu2")


def _check_replay_matches_recompute() -> None:
    replayed, recomputed = _model(), _model()
    moe_layers = sum(type(module).__name__ == "EPNemotronHMoELayer" for module in replayed.modules())
    expected = sum(isinstance(module, ReplayedLinear) for module in replayed.modules())
    linears, relus = _step(replayed, replay=True)
    if linears != expected:
        raise AssertionError(f"the recompute replayed {linears} of {expected} linears")
    if relus < moe_layers:
        raise AssertionError(f"the recompute replayed {relus} relu2s across {moe_layers} MoE layers")
    if any(_step(recomputed, replay=False)):
        raise AssertionError("HALO_RECOMPUTE_REPLAY=0 still replayed")
    for (name, param), (_, reference) in zip(replayed.named_parameters(), recomputed.named_parameters(), strict=True):
        if (param.grad is None) != (reference.grad is None):
            raise AssertionError(f"{name}: gradient presence differs")
        if param.grad is not None:
            gap = (param.grad - reference.grad).abs().max() / reference.grad.abs().max().clamp_min(1e-30)
            if gap > GRAD_RTOL:
                raise AssertionError(f"{name}: differs by {gap:.2e} of its largest entry")


def _check_cheap_outputs_take_their_share() -> None:
    """With no share for cheap outputs, the relu2s recompute while every linear still replays."""
    model = _model()
    expected = sum(isinstance(module, ReplayedLinear) for module in model.modules())
    os.environ["HALO_RECOMPUTE_REPLAY_CHEAP_SHARE"] = "0"
    try:
        linears, relus = _step(model, replay=True)
    finally:
        os.environ.pop("HALO_RECOMPUTE_REPLAY_CHEAP_SHARE")
    if relus:
        raise AssertionError(f"the recompute replayed {relus} relu2s with no cheap share")
    if linears != expected:
        raise AssertionError(f"the recompute replayed {linears} of {expected} linears with no cheap share")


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
    replayed = recompute_replay._ReplayedLinearFunction.apply(x, weight, None, output)
    (grad_weight,) = torch.autograd.grad(replayed, weight, torch.randn_like(output))
    if grad_weight.stride() != weight.stride():
        raise AssertionError(f"weight gradient strides {grad_weight.stride()}, the weight's {weight.stride()}")


@gpu_test_main(exact_world_size=1, prefix="nemotron_h_linear_replay")
def run(ctx):
    checks = {}
    record_check(checks, "projections_take_the_replayed_linear", _check_projections_take_it)
    record_check(checks, "replay_matches_recompute", _check_replay_matches_recompute)
    record_check(checks, "cheap_outputs_take_their_share", _check_cheap_outputs_take_their_share)
    record_check(checks, "in_place_edit_refuses", _check_in_place_edit_refuses)
    record_check(checks, "weight_grad_needs_no_copy", _check_weight_grad_needs_no_copy)
    log(f"  {sum(checks.values())}/{len(checks)} checks pass")
    return {"checks": checks}


if __name__ == "__main__":
    run()
