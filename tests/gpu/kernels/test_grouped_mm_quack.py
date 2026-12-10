#!/usr/bin/env python
"""On Hopper the bf16 grouped forward and input gradient run QuACK's varlen GEMM: the same bits as torch's grouped GEMM
over the group shapes the expert path hands it, and one compiled kernel for every routed row count. Elsewhere torch's
grouped GEMM keeps the product."""

import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as grouped
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# (rows per group, K, N): routed counts as they come (odd, empty, none at all), LoRA ranks, other families' widths.
SHAPES = (
    ([64, 128, 256, 32], 2688, 1856),
    ([37, 1, 250, 99], 2688, 1856),
    ([0, 77, 0, 13], 1856, 2688),
    ([0, 0, 0, 0], 2688, 1856),
    ([37, 1, 250, 99], 2688, 16),
    ([37, 1, 250, 99], 16, 1856),
    ([300, 7, 0, 512], 2880, 5760),
)


def _uses_quack() -> bool:
    return grouped._quack_gemm(torch.cuda.get_device_capability()) is not None


def _check_routing() -> None:
    capability = torch.cuda.get_device_capability()
    expected = capability in grouped._QUACK_GROUPED_CAPABILITIES
    if _uses_quack() != expected:
        raise AssertionError(f"QuACK serves the grouped GEMM on {capability}: {_uses_quack()}, expected {expected}")


def _check_matches_torch() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    for rows, k, n in SHAPES:
        offs = torch.tensor(rows, device="cuda").cumsum(0).to(torch.int32)
        m, experts = int(offs[-1]), len(rows)
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_(True)
        w = torch.randn(experts, k, n, device="cuda", dtype=torch.bfloat16, generator=generator).requires_grad_(True)
        grad = torch.randn(m, n, device="cuda", dtype=torch.bfloat16, generator=generator)
        out = grouped.grouped_mm(a, w, offs=offs)
        out.backward(grad)
        expected = (
            ("output", out, F.grouped_mm(a.detach(), w.detach(), offs=offs)),
            ("input gradient", a.grad, F.grouped_mm(grad, w.detach().transpose(-2, -1), offs=offs)),
            ("weight gradient", w.grad, F.grouped_mm(a.detach().transpose(-2, -1), grad, offs=offs)),
        )
        for name, got, want in expected:
            if not torch.equal(got, want):
                gap = (got.float() - want.float()).abs().max().item()
                raise AssertionError(f"rows {rows}, K {k}, N {n}: {name} differs from torch's by {gap:.3e}")


def _check_one_kernel_per_layout() -> None:
    """A new routed row count neither compiles a kernel nor runs QuACK's autotuner, whose benchmark launches would stall
    the peers in the next collective."""
    from quack.gemm import _compile_gemm  # noqa: PLC0415 — optional dependency, present where QuACK serves
    from quack.gemm_interface import gemm_tuned  # noqa: PLC0415

    def run(rows: int) -> None:
        offs = torch.tensor([rows // 4, rows // 2, rows // 2, rows], device="cuda", dtype=torch.int32)
        a = torch.randn(rows, 2688, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(4, 2688, 1856, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        grouped.grouped_mm(a, w, offs=offs).sum().backward()

    run(1024)
    compiled, tuned = _compile_gemm.cache_info().currsize, len(gemm_tuned.cache)
    for rows in (1032, 7777, 65536, 294912):
        run(rows)
    torch.cuda.synchronize()
    if _compile_gemm.cache_info().currsize != compiled:
        raise AssertionError(
            f"new routed row counts compiled {_compile_gemm.cache_info().currsize - compiled} more QuACK kernels"
        )
    if len(gemm_tuned.cache) != tuned:
        raise AssertionError(f"new routed row counts ran QuACK's autotuner {len(gemm_tuned.cache) - tuned} more times")


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_quack")
def run(ctx):
    checks = {}
    record_check(checks, "quack_serves_where_measured", _check_routing)
    record_check(checks, "same_bits_as_torch", _check_matches_torch)
    if _uses_quack():
        record_check(checks, "one_kernel_per_layout", _check_one_kernel_per_layout)
    else:
        log("  QuACK does not serve this GPU: the kernel-reuse check needs it")
    return {"checks": checks}


if __name__ == "__main__":
    run()
