"""A fused Triton gated RMSNorm for Nemotron-H's mixer: one read of hidden+gate, one write, fp32 math."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag

_BR = 4
_WARPS = 4


def gated_rmsnorm_enabled() -> bool:
    """Whether the fused gated RMSNorm replaces the eager ``NemotronHRMSNormGated`` (``HALO_MAMBA_NORM``, default on)."""
    return env_flag("HALO_MAMBA_NORM", True)


def gated_rmsnorm_available(hidden_states: torch.Tensor, gate: torch.Tensor | None, group_size: int) -> bool:
    """Whether the fused kernel covers this call: CUDA, a gate, and a width and row count the tiles divide exactly. A
    group size that is a power of two is what ``tl.arange`` over the group needs."""
    if not (gated_rmsnorm_enabled() and gate is not None and hidden_states.is_cuda):
        return False
    last = hidden_states.shape[-1]
    if last % group_size or group_size & (group_size - 1) or last < group_size:
        return False
    return (hidden_states.numel() // last) % _BR == 0


@triton.jit
def _gated_rmsnorm_fwd(
    Xp, Gp, Wp, Op, D: tl.constexpr, G_STRIDE: tl.constexpr, GS: tl.constexpr, EPS: tl.constexpr, BR: tl.constexpr
):
    pr = tl.program_id(0)
    g = tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    cols = tl.arange(0, GS)
    off = rows[:, None] * D + g * GS + cols[None, :]
    x = tl.load(Xp + off).to(tl.float32)
    gt = tl.load(Gp + rows[:, None] * G_STRIDE + g * GS + cols[None, :]).to(tl.float32)
    h = x * (gt * tl.sigmoid(gt))
    var = tl.sum(h * h, axis=1) / GS
    h = h * tl.rsqrt(var + EPS)[:, None]
    tl.store(Op + off, (h * tl.load(Wp + g * GS + cols).to(tl.float32)[None, :]).to(Op.dtype.element_ty))


@triton.jit
def _gated_rmsnorm_bwd(
    DYp,
    Xp,
    Gp,
    Wp,
    DXp,
    DGp,
    DWp,
    D: tl.constexpr,
    G_STRIDE: tl.constexpr,
    GS: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
):
    pr = tl.program_id(0)
    g = tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    cols = tl.arange(0, GS)
    off = rows[:, None] * D + g * GS + cols[None, :]
    dy = tl.load(DYp + off).to(tl.float32)
    x = tl.load(Xp + off).to(tl.float32)
    gt = tl.load(Gp + rows[:, None] * G_STRIDE + g * GS + cols[None, :]).to(tl.float32)
    w = tl.load(Wp + g * GS + cols).to(tl.float32)
    sig = tl.sigmoid(gt)
    gval = gt * sig
    h = x * gval
    var = tl.sum(h * h, axis=1) / GS
    rstd = tl.rsqrt(var + EPS)
    n = h * rstd[:, None]
    dn = dy * w[None, :]
    a = tl.sum(dn * h, axis=1)
    dh = dn * rstd[:, None] - (rstd[:, None] * rstd[:, None] * rstd[:, None] / GS) * h * a[:, None]
    tl.store(DXp + off, (dh * gval).to(DXp.dtype.element_ty))
    tl.store(DGp + off, (dh * x * (sig * (1.0 + gt * (1.0 - sig)))).to(DGp.dtype.element_ty))
    tl.atomic_add(DWp + g * GS + cols, tl.sum(dy * n, axis=0), sem="relaxed")


class _GatedRMSNorm(Function):
    """Autograd op over ``(hidden_states, gate, weight)``; group size and eps are non-tensor arguments. The output takes
    the gate's dtype: the mixer rounds the norm's output to its input dtype, which the gate shares, and one
    round-to-nearest-even store is the cast it would apply. ``gate`` is read through its row stride, uncopied."""

    @staticmethod
    def forward(ctx, x, gate, weight, group_size, eps):
        d = x.shape[-1]
        x2 = x.reshape(-1, d)
        g2 = gate.reshape(-1, d)
        out = torch.empty(x2.shape, dtype=gate.dtype, device=x2.device)
        _gated_rmsnorm_fwd[(x2.shape[0] // _BR, d // group_size)](
            x2, g2, weight, out, D=d, G_STRIDE=g2.stride(0), GS=group_size, EPS=eps, BR=_BR, num_warps=_WARPS
        )
        ctx.save_for_backward(x2, g2, weight)
        ctx.group_size = group_size
        ctx.eps = eps
        ctx.shape = x.shape
        return out.reshape(x.shape)

    @staticmethod
    def backward(ctx, dout):
        x2, g2, weight = ctx.saved_tensors
        d = x2.shape[-1]
        dx = torch.empty_like(x2)
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)
        dw = torch.zeros_like(weight, dtype=torch.float32)
        _gated_rmsnorm_bwd[(x2.shape[0] // _BR, d // ctx.group_size)](
            dout.reshape(-1, d).contiguous(),
            x2,
            g2,
            weight,
            dx,
            dg,
            dw,
            D=d,
            G_STRIDE=g2.stride(0),
            GS=ctx.group_size,
            EPS=ctx.eps,
            BR=_BR,
            num_warps=_WARPS,
        )
        return dx.reshape(ctx.shape), dg.reshape(ctx.shape), dw.to(weight.dtype), None, None


def gated_rmsnorm(hidden_states, gate, weight, group_size, eps):
    """The fused gated RMSNorm, in the gate's dtype. ``gate`` may be a row-strided slice (the in_proj output)."""
    if gate.stride(-1) != 1:
        gate = gate.contiguous()
    return _GatedRMSNorm.apply(hidden_states.contiguous(), gate, weight, group_size, float(eps))
