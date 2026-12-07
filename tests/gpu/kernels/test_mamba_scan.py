#!/usr/bin/env python
"""The Triton Mamba-2 scan against upstream's eager ``mamba2_chunk_scan``: at fp32 the output and every input's
gradient, the per-head ``D``, ``A`` and ``dt_bias`` included, at head counts equal to and unlike the head width; on the
mixer's bf16 inputs, its distance from an fp64 run of the same values against upstream's."""

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

from halo.kernels.mamba_scan import mamba_chunk_scan
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

# Bound before any Halo patch replaces the module attribute.
STOCK_SCAN = nemotron_modeling.mamba2_chunk_scan
CHUNK = 128
# Three-pass TF32 inside the kernel against upstream's fp32 einsums: both sit about 1e-6 from an fp64 run.
FP32_SCAN = 1e-4
# TF32 dots on bf16 inputs sit at 0.6-1.7x the distance of upstream's bf16 einsums from an fp64 run of the same values,
# most of it the bf16 rounding both return; a wrong inter-chunk decay lands at 3x or more.
BF16_SCAN_VS_UPSTREAM = 2.0
# The tensors the mixer hands the scan in bf16; A, D and dt_bias stay fp32 parameters.
BF16_INPUTS = ("hidden_states", "dt", "B", "C")
# (heads, head width, groups, state, tokens, dt shift): Lightning, where heads equal the width, and Super VL, where they
# do not. A dt shifted down decays slowly, so each chunk's start state carries most of the output: a wrong inter-chunk
# decay hides under a fast one.
SHAPES = ((64, 64, 8, 128, 1024, 0.0), (128, 64, 8, 128, 1024, 0.0), (64, 64, 8, 128, 1024, -4.0))


def _draw_inputs(heads: int, width: int, groups: int, state: int, tokens: int, dt_shift: float) -> dict:
    g = torch.Generator(device="cuda").manual_seed(heads)

    def draw(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    return {
        "hidden_states": draw(1, tokens, heads, width),
        "dt": draw(1, tokens, heads) + dt_shift,
        "A": -draw(heads).abs(),
        "B": draw(1, tokens, groups, state),
        "C": draw(1, tokens, groups, state),
        "D": draw(heads),
        "dt_bias": draw(heads),
    }


def _run(inputs: dict, kernel: bool, grad_output: torch.Tensor):
    """The scan's output and every input's gradient under ``grad_output``, on the kernel or on upstream's body."""
    x = {name: value.clone().requires_grad_(True) for name, value in inputs.items()}
    if kernel:
        output = mamba_chunk_scan(x["hidden_states"], x["dt"], x["A"], x["B"], x["C"], CHUNK, x["D"], x["dt_bias"])
    else:
        output = STOCK_SCAN(**x, chunk_size=CHUNK, dt_softplus=True)
    output = output[0] if isinstance(output, tuple) else output
    output.backward(grad_output.to(output.dtype))
    return {"output": output.detach()} | {name: leaf.grad for name, leaf in x.items()}


def _check_matches_upstream(heads: int, width: int, groups: int, state: int, tokens: int, dt_shift: float) -> None:
    inputs = _draw_inputs(heads, width, groups, state, tokens, dt_shift)
    grad_output = torch.randn(1, tokens, heads, width, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    upstream, ours = (_run(inputs, kernel, grad_output) for kernel in (False, True))
    errors = {name: fro_rel_err(ours[name], value) for name, value in upstream.items()}
    log(f"  heads {heads} width {width}: " + " ".join(f"{k} {v:.1e}" for k, v in errors.items()))
    bad = {name: error for name, error in errors.items() if not error <= FP32_SCAN}
    if bad:
        raise AssertionError(f"the scan departs from upstream's at heads {heads}, width {width}: {bad}")


def _check_bf16_within_upstream(heads: int, width: int, groups: int, state: int, tokens: int, dt_shift: float) -> None:
    inputs = _draw_inputs(heads, width, groups, state, tokens, dt_shift)
    low = {name: value.bfloat16() if name in BF16_INPUTS else value for name, value in inputs.items()}
    grad_output = torch.randn(1, tokens, heads, width, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    exact = _run({name: value.double() for name, value in low.items()}, False, grad_output.double())
    upstream, ours = (_run(low, kernel, grad_output.bfloat16()) for kernel in (False, True))
    ratios = {
        name: fro_rel_err(ours[name], value) / fro_rel_err(upstream[name], value) for name, value in exact.items()
    }
    log(
        f"  bf16 heads {heads} width {width}: error / upstream's "
        + " ".join(f"{k} {v:.2f}" for k, v in ratios.items())
    )
    bad = {name: ratio for name, ratio in ratios.items() if not ratio <= BF16_SCAN_VS_UPSTREAM}
    if bad:
        raise AssertionError(
            f"the bf16 scan sits further from fp64 than upstream's at heads {heads}, width {width}: {bad}"
        )


def _check_conv_views_match_copies() -> None:
    """``hidden``, ``B`` and ``C`` as the mixer passes them, views of one conv output, give what their copies give."""
    heads, width, groups, state, tokens = SHAPES[0][:5]
    inputs = _draw_inputs(heads, width, groups, state, tokens, 0.0)
    packed = torch.cat([inputs[name].flatten(2) for name in ("hidden_states", "B", "C")], dim=-1).bfloat16()
    grad_output = torch.randn(1, tokens, heads, width, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    results = []
    for copied in (False, True):
        base = packed.clone().requires_grad_(True)
        hidden, B, C = base.split([heads * width, groups * state, groups * state], dim=-1)
        views = (
            hidden.view(1, tokens, heads, width),
            B.view(1, tokens, groups, state),
            C.view(1, tokens, groups, state),
        )
        hidden, B, C = (view.contiguous() if copied else view for view in views)
        output = mamba_chunk_scan(
            hidden, inputs["dt"].bfloat16(), inputs["A"], B, C, CHUNK, inputs["D"], inputs["dt_bias"]
        )
        output.backward(grad_output.to(output.dtype))
        results.append((output.detach(), base.grad))
    if not (torch.equal(results[0][0], results[1][0]) and torch.equal(results[0][1], results[1][1])):
        raise AssertionError("the scan reads the conv output's views differently from their contiguous copies")


@gpu_test_main(exact_world_size=1, prefix="mamba_scan")
def run(ctx):
    # The reference must be true fp32: the image defaults matmuls to TF32, which model loading pins back.
    torch.set_float32_matmul_precision("highest")
    checks = {}
    record_check(checks, "conv_views_match_copies", _check_conv_views_match_copies)
    for shape in SHAPES:
        record_check(
            checks,
            f"matches_upstream_h{shape[0]}_p{shape[1]}_dt{shape[5]:+g}",
            lambda s=shape: _check_matches_upstream(*s),
        )
        record_check(
            checks,
            f"bf16_within_upstream_h{shape[0]}_p{shape[1]}_dt{shape[5]:+g}",
            lambda s=shape: _check_bf16_within_upstream(*s),
        )
    log(f"  {sum(checks.values())}/{len(checks)} checks pass")
    return {"checks": checks}


if __name__ == "__main__":
    run()
