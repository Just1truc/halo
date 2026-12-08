"""A fused Triton relu2 (``relu(x) ** 2``) for Nemotron-H's experts and shared expert: one pass per direction, bitwise
equal to transformers' ``ReLUSquaredActivation`` and its autograd."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag

# Four elements per thread: on H200 a 4096-wide block on 4 warps streams at a quarter of copy bandwidth, this at 80%.
_BLOCK = 1024
_NUM_WARPS = 8


def relu_squared_enabled() -> bool:
    """Whether the fused relu2 replaces Nemotron-H's eager activation (``HALO_RELU2_KERNEL``, default on)."""
    return env_flag("HALO_RELU2_KERNEL", True)


# The row count varies per step (the EP receive), so the element count must not select a new variant mid-run.
@triton.jit(do_not_specialize=["n"])
def _relu_squared_fwd(X, Y, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    r = tl.maximum(tl.load(X + offsets, mask=mask).to(tl.float32), 0.0)
    tl.store(Y + offsets, (r * r).to(Y.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _relu_squared_bwd(X, G, DX, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    r = tl.maximum(tl.load(X + offsets, mask=mask).to(tl.float32), 0.0)
    g = tl.load(G + offsets, mask=mask).to(tl.float32)
    # Eager's square backward multiplies the grad by ``2 * r`` (exact) in one rounding; relu's mask then zeroes r <= 0.
    tl.store(DX + offsets, (g * (2.0 * r)).to(DX.dtype.element_ty), mask=mask)


def _relu_squared_grad(x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    grad = grad.contiguous()
    dx = torch.empty_like(x)
    n = x.numel()
    if n:
        _relu_squared_bwd[(triton.cdiv(n, _BLOCK),)](x, grad, dx, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
    return dx


class _ReluSquared(Function):
    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        if n:
            _relu_squared_fwd[(triton.cdiv(n, _BLOCK),)](x, y, n, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return _relu_squared_grad(x, grad)


class _ReluSquaredOfOutput(Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x.contiguous())
        return y

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return _relu_squared_grad(x, grad), None


def relu_squared_supports(x: torch.Tensor) -> bool:
    """Whether the fused kernel runs ``x``: a floating CUDA tensor in a dtype it loads."""
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16, torch.float32)


def relu_squared_of_output(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``y``, already ``relu(x) ** 2`` from the fused forward, with the fused backward to ``x``."""
    return _ReluSquaredOfOutput.apply(x, y)


class ReluSquared(torch.nn.Module):
    """``relu(x) ** 2`` on the fused kernel for a floating CUDA tensor, else transformers' eager body."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if relu_squared_supports(x):
            return _ReluSquared.apply(x)
        return torch.square(torch.relu(x))
