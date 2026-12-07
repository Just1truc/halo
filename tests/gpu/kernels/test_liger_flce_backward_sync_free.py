#!/usr/bin/env python
"""Liger's fused linear cross-entropy backward, as the toolkit patches it, scales the gradients without a host sync and
bit-identically to Liger's own.

Stock Liger tests ``torch.equal(grad_output, 1.0)`` first, which reads a device scalar and blocks the host until the
stream drains at the start of every backward. The stock control must still sync; once it stops, Liger dropped the test
and ``patch_fused_linear_cross_entropy_backward`` can go.
"""

import liger_kernel.ops
import liger_kernel.ops.fused_linear_cross_entropy as liger_flce
import torch
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

from halo.model_loading.liger.cross_entropy import _scale_flce_grads
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 42
# A Nemotron 3.5 Lightning head on one 1024-token row.
ROWS, HIDDEN, VOCAB = 1024, 2688, 131072
# 1.0 is Liger's shortcut; any other factor is the scaled path every normalized SFT loss takes.
FACTORS = (1.0, 0.37)


def _grads(device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.randn(ROWS, HIDDEN, device=device, dtype=torch.bfloat16),
        torch.randn(VOCAB, HIDDEN, device=device, dtype=torch.bfloat16),
        torch.randn(VOCAB, device=device, dtype=torch.bfloat16),
    )


def _syncs(fn) -> bool:
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
    except RuntimeError as e:
        if "synchroniz" not in str(e):
            raise
        return True
    finally:
        torch.cuda.set_sync_debug_mode("default")
    return False


def _check_bit_identical(stock, device) -> None:
    for factor in FACTORS:
        grad_output = torch.tensor(factor, device=device)
        source = _grads(device)
        expected = stock(grad_output, *(t.clone() for t in source))
        actual = _scale_flce_grads(grad_output, *(t.clone() for t in source))
        names = ("grad_input", "grad_weight", "grad_bias")
        differing = [name for name, e, a in zip(names, expected, actual, strict=True) if not torch.equal(e, a)]
        log(f"  factor {factor}: differing {differing or 'none'}")
        assert not differing, f"at grad_output={factor} the patched scaling differs from Liger's in {differing}"


def _check_backward_sync_free(device) -> None:
    assert liger_flce.fused_linear_cross_entropy_backward is _scale_flce_grads, "the toolkit patch is not installed"
    hidden = torch.randn(ROWS, HIDDEN, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, device=device, dtype=torch.bfloat16, requires_grad=True) * 0.02
    weight = weight.detach().requires_grad_(True)
    targets = torch.randint(0, VOCAB, (ROWS,), device=device)
    loss = liger_fused_linear_cross_entropy(hidden, weight, targets, accum_dtype=torch.float32) * FACTORS[1]
    assert not _syncs(loss.backward), "the fused linear cross-entropy backward synchronized with the host"
    assert hidden.grad is not None and weight.grad is not None, "the backward left a gradient unset"


def _check_stock_control(stock, device) -> None:
    grad_output = torch.tensor(FACTORS[1], device=device)
    source = _grads(device)
    assert _syncs(lambda: stock(grad_output, *source)), (
        "Liger's stock backward no longer synchronizes: Liger dropped its grad_output == 1.0 test, so "
        "patch_fused_linear_cross_entropy_backward in halo/model_loading/liger/cross_entropy.py can go"
    )


@gpu_test_main(min_world_size=1, prefix="test_liger_flce_backward_sync_free")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    torch.manual_seed(SEED)
    # liger_kernel.ops binds the stock function at its own import, before the toolkit patches the submodule.
    stock = liger_kernel.ops.fused_linear_cross_entropy_backward
    assert stock is not _scale_flce_grads, "liger_kernel.ops re-exports the patched function: no stock reference"

    log("\n--- stock control ---")
    record_check(checks, "stock_backward_syncs", lambda: _check_stock_control(stock, ctx.device))
    log("\n--- patched scaling against stock ---")
    record_check(checks, "patched_scaling_bit_identical", lambda: _check_bit_identical(stock, ctx.device))
    log("\n--- fused linear cross-entropy backward ---")
    record_check(checks, "backward_sync_free", lambda: _check_backward_sync_free(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
