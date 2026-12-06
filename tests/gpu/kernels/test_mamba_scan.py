#!/usr/bin/env python
"""The Triton Mamba-2 scan against upstream's eager ``mamba2_chunk_scan`` at fp32: the output and every input's gradient,
the per-head ``D``, ``A`` and ``dt_bias`` included, at head counts equal to and unlike the head width."""

import math

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.kernels.mamba_scan import mamba_chunk_scan
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# Bound before any Halo patch replaces the module attribute.
STOCK_SCAN = nemotron_modeling.mamba2_chunk_scan
CHUNK = 128
# Three-pass TF32 inside the kernel against upstream's fp32 einsums.
FP32_SCAN = 1e-2
# (heads, head width, groups, state, tokens): Lightning, where heads equal the width, and Super VL, where they do not.
SHAPES = ((64, 64, 8, 128, 1024), (128, 64, 8, 128, 1024))


def _mamba2_dt_bias(heads: int, g: torch.Generator) -> torch.Tensor:
    """Mamba-2's initialization: softplus(dt_bias) log-uniform in [1e-3, 1e-1]. Normal-drawn A and dt decay by up to
    e^-9 a token, where the chunk cumsum the kernel differences loses fp32's digits and no trained layer runs."""
    dt = torch.empty(heads, device="cuda").uniform_(math.log(1e-3), math.log(1e-1), generator=g).exp()
    return dt + torch.log(-torch.expm1(-dt))


def _check_matches_upstream(heads: int, width: int, groups: int, state: int, tokens: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(heads)

    def draw(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    inputs = {
        "hidden_states": draw(1, tokens, heads, width),
        "dt": 0.1 * draw(1, tokens, heads),
        "A": -torch.empty(heads, device="cuda").uniform_(0.0, math.log(16.0), generator=g).exp(),
        "B": draw(1, tokens, groups, state),
        "C": draw(1, tokens, groups, state),
        "D": draw(heads),
        "dt_bias": _mamba2_dt_bias(heads, g),
    }
    results = []
    for kernel in (False, True):
        leaves = {name: value.clone().requires_grad_(True) for name, value in inputs.items()}
        if kernel:
            x = leaves
            output = mamba_chunk_scan(x["hidden_states"], x["dt"], x["A"], x["B"], x["C"], CHUNK, x["D"], x["dt_bias"])
        else:
            output = STOCK_SCAN(**leaves, chunk_size=CHUNK, dt_softplus=True)
        output = output[0] if isinstance(output, tuple) else output
        output.float().pow(2).sum().backward()
        results.append((output.detach(), {name: leaf.grad for name, leaf in leaves.items()}))
    (upstream, upstream_grads), (ours, grads) = results
    errors = {"output": fro_rel_err(ours, upstream)}
    errors |= {name: fro_rel_err(grads[name], grad) for name, grad in upstream_grads.items()}
    log(f"  heads {heads} width {width}: " + " ".join(f"{k} {v:.1e}" for k, v in errors.items()))
    bad = {name: error for name, error in errors.items() if not error <= FP32_SCAN}
    if bad:
        raise AssertionError(f"the scan departs from upstream's at heads {heads}, width {width}: {bad}")


@gpu_test_main(exact_world_size=1, prefix="mamba_scan")
def run(ctx):
    # The reference must be true fp32: the image defaults matmuls to TF32, which model loading pins back.
    torch.set_float32_matmul_precision("highest")
    checks = {}
    for shape in SHAPES:
        record_check(checks, f"matches_upstream_h{shape[0]}_p{shape[1]}", lambda s=shape: _check_matches_upstream(*s))
    log(f"  {sum(checks.values())}/{len(checks)} checks pass")
    return {"checks": checks}


if __name__ == "__main__":
    run()
