#!/usr/bin/env python
"""The fused relu2 against transformers' ``ReLUSquaredActivation``, forward and backward, bit for bit per dtype; one
compiled variant across the row counts an EP receive takes; and Nemotron-H's patched experts and shared expert holding
it."""

import json
from pathlib import Path

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from transformers.activations import ReLUSquaredActivation

from halo.kernels import relu_squared as kernels
from halo.kernels.relu_squared import ReluSquared
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# Lightning's expert width; row counts from one, off the block, up to a batch-max receive's order.
WIDTH = 1856
ROWS = (1, 7, 4096, 49_152)
LIGHTNING_CONFIG = Path(__file__).resolve().parents[2] / "common" / "nemotron_h_lightning_config.json"


def _check_bitwise(dtype: torch.dtype, rows: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn(rows, WIDTH, device="cuda", generator=g).to(dtype)
    grad = torch.randn(rows, WIDTH, device="cuda", generator=g).to(dtype)
    xf, xe = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    yf, ye = ReluSquared()(xf), ReLUSquaredActivation()(xe)
    yf.backward(grad)
    ye.backward(grad)
    if not torch.equal(yf, ye) or yf.dtype != ye.dtype:
        raise AssertionError(f"{dtype} rows {rows}: forward differs by {(yf.float() - ye.float()).abs().max():.3e}")
    if not torch.equal(xf.grad, xe.grad):
        raise AssertionError(f"{dtype} rows {rows}: backward differs by {(xf.grad - xe.grad).float().abs().max():.3e}")


def _check_negative_half_is_zero() -> None:
    x = (-torch.rand(64, WIDTH, device="cuda")).bfloat16().requires_grad_(True)
    y = ReluSquared()(x)
    y.backward(torch.ones_like(y))
    if y.count_nonzero() or x.grad.count_nonzero():
        raise AssertionError("a negative input passed a value or a gradient")


def _check_one_variant() -> None:
    for fn in (kernels._relu_squared_fwd, kernels._relu_squared_bwd):
        fn.device_caches.clear()
    for rows in (3, 128, 1001, 4096):
        x = torch.randn(rows, WIDTH, device="cuda").bfloat16().requires_grad_(True)
        ReluSquared()(x).sum().backward()
    for fn in (kernels._relu_squared_fwd, kernels._relu_squared_bwd):
        compiled = sum(len(cache[0]) for cache in fn.device_caches.values())
        if compiled != 1:
            raise AssertionError(f"{fn.fn.__name__} compiled {compiled} variants across row counts")


def _check_patched_modules() -> None:
    apply_nemotron_h_patches()
    config = nemotron_modeling.NemotronHConfig(**json.loads(LIGHTNING_CONFIG.read_text()))
    experts = nemotron_modeling.NemotronHExperts(config)
    shared = nemotron_modeling.NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)
    for name, module in (("experts", experts), ("shared expert", shared)):
        if not isinstance(module.act_fn, ReluSquared):
            raise AssertionError(f"Nemotron-H's {name} kept {type(module.act_fn).__name__}")


@gpu_test_main(exact_world_size=1, prefix="relu_squared")
def run(ctx):
    checks = {}
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for rows in ROWS:
            if dtype is torch.float32 and rows == ROWS[-1]:
                continue
            record_check(checks, f"bitwise_{str(dtype)[6:]}_{rows}", lambda d=dtype, r=rows: _check_bitwise(d, r))
    record_check(checks, "negative_half_is_zero", _check_negative_half_is_zero)
    record_check(checks, "one_variant_across_row_counts", _check_one_variant)
    record_check(checks, "nemotron_h_experts_take_the_kernel", _check_patched_modules)
    log(f"  {sum(checks.values())}/{len(checks)} checks pass")
    return {"checks": checks}


if __name__ == "__main__":
    run()
