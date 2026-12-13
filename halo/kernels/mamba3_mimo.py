"""The Triton Mamba-3 MIMO chunk scan for Olala: the remote fallback's math in fp32, deterministic by construction (no
atomics, one reduction order, ``ieee`` dots) and differentiable through a recomputed vectorised adjoint.

The forward kernels take the mixer's raw group-1 q/k, pre-projection v and pre-sigmoid trap and apply the bias, rotary,
MIMO projection and head projection in registers, so no ``(S, R, H, N)`` fp32 tensor is built.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from triton.language.extra import libdevice

from halo.env import env_flag

# The chunk scan's intra-chunk and state dots run fp32 with ieee precision on the CUDA cores, in one fixed order close
# to the reference's cublas order (rel < 1e-6); the eager scan is the oracle the kernel is compared against.
_PRECISION = "ieee"
_BM = 64
_BS = 32
_BP_STATE = 32
_BN_STATE = 64
_PUSH_WARPS = 8
_STATE_WARPS = 8
_INTRA_WARPS = 8
_STAGES = 1


def mamba3_mimo_kernel_enabled() -> bool:
    """Whether the Triton scan replaces the remote fallback (``HALO_OLALA_MAMBA3``, default on)."""
    return env_flag("HALO_OLALA_MAMBA3", True)


@triton.jit
def _rot_tile(RAW, BIAS, COS, SIN, ti, sg, h, N: tl.constexpr, A: tl.constexpr, H: tl.constexpr,
              R: tl.constexpr):
    """The raw q/k tile for the rows at ``ti``, biased and rotated.

    The remote ``_mamba3_rotate`` rotates the pairs ``(i, i + N/2)`` for ``i < A`` and leaves every other column
    alone, on the biased fp32 tensor. ``ti`` is the row inside the segment (``R`` rows per token), ``sg`` the
    matching sequence row its per-head angle is indexed by.
    """
    n = tl.arange(0, N)
    half = N // 2
    in_a = n < A
    in_b = (n >= half) & (n < half + A)
    part = in_a | in_b
    npr = tl.where(in_a, n, n - half)
    mate = tl.where(part, tl.where(in_a, n + half, n - half), 0)
    base = ti[:, None] * N
    x = tl.load(RAW + base + n[None, :]).to(tl.float32)
    b = tl.load(BIAS + h * R * N + (ti % R)[:, None] * N + n[None, :])
    xb = x + b
    x2 = tl.load(RAW + base + mate[None, :]).to(tl.float32)
    b2 = tl.load(BIAS + h * R * N + (ti % R)[:, None] * N + mate[None, :])
    xb2 = x2 + b2
    ang = (sg[:, None] * H + h) * A + tl.where(part, npr, 0)[None, :]
    c = tl.load(COS + ang)
    s = tl.load(SIN + ang)
    rot = tl.where(in_a[None, :], xb * c - xb2 * s, xb2 * s + xb * c)
    return tl.where(part[None, :], rot, xb)


@triton.jit
def _value_tile(X, MV, xbase, h, ti, H: tl.constexpr, R: tl.constexpr, P: tl.constexpr):
    """``v = x * MIMO_V`` for the rows at ``ti``: the group-1 v is projected per (head, mimo row) in registers."""
    p = tl.arange(0, P)
    lt = ti // R
    x = tl.load(X + xbase + lt[:, None] * H * P + p[None, :]).to(tl.float32)
    return x * tl.load(MV + h * R * P + (ti % R)[:, None] * P + p[None, :])


@triton.jit
def _chunkpush_kernel(
    RAWp, Xp, WENDp, DFNp, KBp, COSp, SINp, MVp, PUSHp,
    C: tl.constexpr, H: tl.constexpr, L: tl.constexpr, R: tl.constexpr,
    N: tl.constexpr, P: tl.constexpr, A: tl.constexpr, BM: tl.constexpr, PREC: tl.constexpr,
):
    """``push[c] = sum_s w_end[s] (k[s] x v[s]) + dlt_first[c+1] (k_last x v_last)`` folded into one (P, N).

    ``RAWp``/``Xp`` are the mixer's raw ``(S, R, 1, N)`` k and ``(S, H, P)`` v, ``KBp``/``MVp`` the fp32 bias and MIMO
    projections, so neither the rotation nor the v projection touches memory. ``DFNp`` is ``dlt_first[c+1]``; the state
    pass folds ``push[c-1]`` into the state entering chunk ``c``.
    """
    c = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.arange(0, N)
    p = tl.arange(0, P)
    raw = c * L * R * N
    xbase = c * L * H * P + h * P
    st = tl.zeros((N, P), dtype=tl.float32)
    for t0 in range(0, L * R, BM):
        ti = t0 + tl.arange(0, BM)
        lt = ti // R
        kk = _rot_tile(RAWp + raw, KBp, COSp, SINp, ti, c * L + lt, h, N, A, H, R)
        vv = _value_tile(Xp, MVp, xbase, h, ti, H, R, P)
        we = tl.load(WENDp + (c * L + lt) * H + h)
        st += tl.dot(tl.trans(kk * we[:, None]), vv, input_precision=PREC)
    ti_last = (L - 1) * R + tl.arange(0, R)
    kk = _rot_tile(RAWp + raw, KBp, COSp, SINp, ti_last, c * L + L - 1, h, N, A, H, R)
    vv = _value_tile(Xp, MVp, xbase, h, ti_last, H, R, P)
    push = st + tl.load(DFNp + c * H + h) * tl.sum(kk[:, :, None] * vv[:, None, :], axis=0)
    tl.store(PUSHp + (c * H + h) * P * N + p[:, None] * N + n[None, :], tl.trans(push))


@triton.jit
def _state_kernel(
    PUSHp, TOTp, HINp,
    C: tl.constexpr, H: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
    BP: tl.constexpr, BN: tl.constexpr,
):
    """The inter-chunk recurrence ``h_in[c] = exp(TOT[c-1]) h_in[c-1] + push[c-1]``, one descended pass."""
    h = tl.program_id(0)
    blk = tl.program_id(1)
    nblocks = N // BN
    p = (blk // nblocks) * BP + tl.arange(0, BP)
    n = (blk % nblocks) * BN + tl.arange(0, BN)
    off = p[:, None] * N + n[None, :]
    hin = tl.zeros((BP, BN), dtype=tl.float32)
    tl.store(HINp + h * P * N + off, hin)
    for c in range(1, C):
        hb = (c - 1) * H + h
        hin = libdevice.exp(tl.load(TOTp + hb)) * hin + tl.load(PUSHp + hb * P * N + off)
        tl.store(HINp + (c * H + h) * P * N + off, hin)


@triton.jit
def _intraoff_kernel(
    RAWQp, RAWKp, Xp, Zp, CSp, GAMp, DLNp, QBp, KBp, COSp, SINp, MVp, MZp, MOp, Dp, HINp, Yp,
    C: tl.constexpr, H: tl.constexpr, L: tl.constexpr, R: tl.constexpr,
    N: tl.constexpr, P: tl.constexpr, A: tl.constexpr, BM: tl.constexpr, BS: tl.constexpr,
    PREC: tl.constexpr,
):
    """The intra-chunk output ``o = (W o (Q K^T)) V``, the off-diagonal ``exp(cs) (Q h_in^T)`` and the head
    projection ``y = sum_r (o + D v) silu(z MIMO_Z) MIMO_Out`` in one pass over the chunk's tokens, one program per
    (chunk, head). The causal weight ``w[t, s] = exp(cs_t - cs_s) (gam_s + dlt_next_s [s < t])`` is built per tile from
    the per-row ``cs``/``gam``/``dlt_next`` (``CSp``/``GAMp``/``DLNp``), so no ``(C, L, L, H)`` matrix is materialized.
    """
    c = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.arange(0, N)
    p = tl.arange(0, P)
    raw = c * L * R * N
    rowbase = c * L * H + h
    xbase = c * L * H * P + h * P
    hin = tl.load(HINp + (c * H + h) * P * N + p[:, None] * N + n[None, :])
    hinT = tl.trans(hin)
    for t0 in range(0, L * R, BM):
        ti = t0 + tl.arange(0, BM)
        lt = ti // R
        qt = _rot_tile(RAWQp + raw, QBp, COSp, SINp, ti, c * L + lt, h, N, A, H, R)
        cs_t = tl.load(CSp + rowbase + lt * H)
        acc = tl.zeros((BM, P), dtype=tl.float32)
        for s0 in range(0, t0 + BM, BS):
            si = s0 + tl.arange(0, BS)
            ls = si // R
            kt = _rot_tile(RAWKp + raw, KBp, COSp, SINp, si, c * L + ls, h, N, A, H, R)
            decay = libdevice.exp(cs_t[:, None] - tl.load(CSp + rowbase + ls * H)[None, :])
            g_s = tl.load(GAMp + rowbase + ls * H)
            d_s = tl.load(DLNp + rowbase + ls * H)
            causal = lt[:, None] >= ls[None, :]
            w = tl.where(causal, decay * (g_s[None, :] + d_s[None, :] * (lt[:, None] > ls[None, :])), 0.0)
            vv = _value_tile(Xp, MVp, xbase, h, si, H, R, P)
            acc += tl.dot(tl.dot(qt, tl.trans(kt), input_precision=PREC) * w, vv, input_precision=PREC)
        o = acc + libdevice.exp(cs_t)[:, None] * tl.dot(qt, hinT, input_precision=PREC)
        vt = _value_tile(Xp, MVp, xbase, h, ti, H, R, P)
        zt = _value_tile(Zp, MZp, xbase, h, ti, H, R, P)
        o = (o + tl.load(Dp + h) * vt) * (zt * tl.sigmoid(zt))
        mo = tl.load(MOp + h * R * P + (ti % R)[:, None] * P + p[None, :])
        y = tl.sum(tl.reshape(o * mo, (BM // R, R, P)), axis=1)
        trow = c * L + t0 // R + tl.arange(0, BM // R)
        tl.store(Yp + (trow[:, None] * H + h) * P + p[None, :], y)


def _usable(Q, V, ADT, chunk):
    """Whether the kernel path can run this call's shapes; anything off falls back to the compiled reference."""
    if chunk <= 0:
        return False
    P = V.shape[3]
    N = Q.shape[4]
    return (
        Q.shape[3] == 1
        and N % 2 == 0
        and N % _BN_STATE == 0
        and N % 16 == 0
        and P % _BP_STATE == 0
        and P % 16 == 0
        and chunk % _BM == 0
        and chunk % _BS == 0
        and (chunk * Q.shape[2]) % _BM == 0
        and _BM % Q.shape[2] == 0
        and (ADT.shape[-1] % chunk == 0)
    )


mamba3_mimo_usable = _usable


def _heads(q, k, v, z, adt, dt, trap, angles, q_bias, k_bias, mimo_v, mimo_z, mimo_out, d, rotate):
    """Rotate q/k, project v, and hand back the fp32 per-head tensors the two segment bodies share."""
    f32 = torch.float32
    q = q.to(f32)
    k = k.to(f32)
    v = v.to(f32)
    z = z.to(f32)
    adt = adt.to(f32)
    dt = dt.to(f32)
    trap = torch.sigmoid(trap.to(f32))
    angle = torch.cumsum(torch.tanh(angles.to(f32)) * dt[..., None] * math.pi, dim=1)
    cos, sin = torch.cos(angle)[:, :, None], torch.sin(angle)[:, :, None]
    q = rotate(q + q_bias.to(f32).transpose(0, 1)[None], cos, sin)
    k = rotate(k + k_bias.to(f32).transpose(0, 1)[None], cos, sin)
    v = v[:, :, None] * mimo_v.to(f32).transpose(0, 1)[None]
    return q, k, v, z, adt, trap, trap * dt, (1 - trap) * dt


def _chunk_tensors(gam, dlt, adt, chunk, ns, seglen):
    """The per-row weights and the state pass's inputs, from the projected v and discretization. The intra-chunk
    ``w`` matrix is built inside the kernel, so only the per-row ``cs``/``gam``/``dlt_next`` are handed over."""
    H = gam.shape[-1]
    C = seglen // chunk
    cs = torch.cumsum(adt.reshape(ns, C, chunk, H), dim=2)
    dlc = dlt.reshape(ns, C, chunk, H)
    dlt_next = torch.cat([dlc[:, :, 1:], dlc.new_zeros(ns, C, 1, H)], dim=2)
    gac = gam.reshape(ns, C, chunk, H)
    idx = torch.arange(chunk, device=gam.device)
    w_end = torch.exp(cs[:, :, -1][:, :, None, :] - cs) * (
        gac + dlt_next * (idx[None, :, None] < chunk - 1)
    )
    dlt_first = dlc[:, :, 0]
    dlt_next_first = torch.cat([dlt_first[:, 1:], dlt_first.new_zeros(ns, 1, H)], dim=1)
    return cs, gac, dlt_next, w_end, dlt_next_first


def _kernel_segment(Q, K, V, Z, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, rotate,
                    chunk, ns, seglen):
    """The fused forward on the mixer's raw projections."""
    f32 = torch.float32
    if ns != 1:
        raise ValueError(f"the fused scan takes one packed row of segments, got {ns}")
    R, N = Q.shape[2], Q.shape[4]
    H, P = V.shape[2], V.shape[3]
    A = Angles.shape[-1]
    C = seglen // chunk
    adt = ADT[0].to(f32).t().contiguous()
    dt = DT[0].to(f32).t().contiguous()
    trap = torch.sigmoid(Trap[0].to(f32)).t().contiguous()
    angle = torch.cumsum(torch.tanh(Angles[0].to(f32)) * dt[..., None] * math.pi, dim=0)
    gam, dlt = trap * dt, (1 - trap) * dt
    cs, gac, dln, w_end, dlt_next_first = _chunk_tensors(gam, dlt, adt, chunk, ns, seglen)
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    dev = Q.device
    push = torch.empty(C, H, P, N, device=dev, dtype=f32)
    hin = torch.empty(C, H, P, N, device=dev, dtype=f32)
    y = torch.empty(seglen, H, P, device=dev, dtype=f32)
    _chunkpush_kernel[(C, H)](K, V, w_end, dlt_next_first, K_bias, cos, sin, MIMO_V, push,
                              C=C, H=H, L=chunk, R=R, N=N, P=P, A=A, BM=_BM, PREC=_PRECISION,
                              num_warps=_PUSH_WARPS, num_stages=_STAGES)
    _state_kernel[(H, (P // _BP_STATE) * (N // _BN_STATE))](push, cs[:, :, -1].reshape(C, H).contiguous(), hin,
                                                           C=C, H=H, P=P, N=N, BP=_BP_STATE, BN=_BN_STATE,
                                                           num_warps=_STATE_WARPS)
    _intraoff_kernel[(C, H)](Q, K, V, Z, cs, gac, dln, Q_bias, K_bias, cos, sin, MIMO_V, MIMO_Z, MIMO_Out, D, hin, y,
                             C=C, H=H, L=chunk, R=R, N=N, P=P, A=A, BM=_BM, BS=_BS, PREC=_PRECISION,
                             num_warps=_INTRA_WARPS, num_stages=_STAGES)
    return y.reshape(1, seglen, H, P)


def _vectorised_segment(q, k, v, z, adt, dt, trap, angles, q_bias, k_bias, mimo_v, mimo_z, mimo_out, d, rotate,
                        chunk, ns, seglen):
    """The deterministic vectorised scan, bit-identical to the remote reference, as the adjoint's recompute."""
    f32 = torch.float32
    q, k, v, z, adt, trap, gam, dlt = _heads(q, k, v, z, adt, dt, trap, angles, q_bias, k_bias, mimo_v, mimo_z,
                                             mimo_out, d, rotate)
    R, H, N = q.shape[2], q.shape[3], q.shape[4]
    P = v.shape[4]
    C = seglen // chunk
    L = chunk
    cs = torch.cumsum(adt.reshape(ns, C, L, H), dim=2)
    dlc = dlt.reshape(ns, C, L, H)
    dlt_next = torch.cat([dlc[:, :, 1:], dlc.new_zeros(ns, C, 1, H)], dim=2)
    gac = gam.reshape(ns, C, L, H)
    idx = torch.arange(L, device=q.device)
    strict = idx[:, None] > idx[None, :]
    causal = idx[:, None] >= idx[None, :]
    decay = torch.exp((cs[:, :, :, None, :] - cs[:, :, None, :, :]).masked_fill(~causal[..., None], float("-inf")))
    w = decay * (gac[:, :, None, :, :] + dlt_next[:, :, None, :, :] * strict[..., None])
    qc = q.reshape(ns, C, L, R, H, N)
    kc = k.reshape(ns, C, L, R, H, N)
    vc = v.reshape(ns, C, L, R, H, P)
    scores = torch.einsum("bctrhn,bcsjhn->bchtsrj", qc, kc)
    o = torch.einsum("bchts,bchtsrj,bcsjhp->bctrhp", w.permute(0, 1, 4, 2, 3), scores, vc)
    w_end = torch.exp(cs[:, :, -1][:, :, None, :] - cs) * (gac + dlt_next * (idx[None, :, None] < L - 1))
    big_u = torch.einsum("bcsh,bcsjhn,bcsjhp->bchpn", w_end, kc, vc)
    u = torch.einsum("bcrhn,bcrhp->bchpn", kc[:, :, -1], vc[:, :, -1])
    a = torch.exp(cs[:, :, -1])
    h = q.new_zeros(ns, H, P, N)
    starts = []
    for c in range(C):
        if c:
            h = h + dlc[:, c, 0][:, :, None, None] * u[:, c - 1]
        starts.append(h)
        h = a[:, c][:, :, None, None] * h + big_u[:, c]
    starts = torch.stack(starts, dim=1)
    o = o + torch.exp(cs)[:, :, :, None, :, None] * torch.einsum("bchpn,bctrhn->bctrhp", starts, qc)
    o = o + d.to(f32)[None, None, None, None, :, None] * vc
    o = o * F.silu(z.reshape(ns, C, L, H, P)[:, :, :, None] * mimo_z.to(f32).transpose(0, 1)[None, None, None])
    o = torch.einsum("bctrhp,rhp->bcthp", o, mimo_out.to(f32).transpose(0, 1))
    return o.reshape(1, ns * seglen, H, P)


def _split(Q, K, V, ADT, DT, Trap, Angles, Z, ns, seglen):
    """View every argument as ``(ns, seglen, ...)``; a packed row's equal-length segments are contiguous blocks."""
    H = ADT.shape[1]
    R, G, N = Q.shape[2], Q.shape[3], Q.shape[4]
    return (
        Q.reshape(ns, seglen, R, G, N),
        K.reshape(ns, seglen, R, G, N),
        V.reshape(ns, seglen, V.shape[2], V.shape[3]),
        Z.reshape(ns, seglen, Z.shape[2], Z.shape[3]),
        ADT[0].reshape(H, ns, seglen).permute(1, 2, 0),
        DT[0].reshape(H, ns, seglen).permute(1, 2, 0),
        Trap[0].reshape(H, ns, seglen).permute(1, 2, 0),
        Angles.reshape(ns, seglen, H, Angles.shape[3]),
    )


def _run(body, Q, K, V, ADT, DT, Trap, Angles, Z, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, D, rotate, chunk, ns,
         seglen):
    """Split, expand groups to heads, and call a segment body."""
    q, k, v, z, adt, dt, trap, angles = _split(Q, K, V, ADT, DT, Trap, Angles, Z, ns, seglen)
    G, H = q.shape[3], Q_bias.shape[0]
    if G != H:
        repeat = H // G
        q = q.repeat_interleave(repeat, dim=3)
        k = k.repeat_interleave(repeat, dim=3)
    return body(q, k, v, z, adt, dt, trap, angles, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, D, rotate, chunk, ns,
                seglen)


_COMPILED_BACKWARD = None


def _backward_body():
    """The adjoint's recompute: a compiled vectorised scan, or (``HALO_OLALA_MAMBA3_BWD_COMPILED=0``) the eager one.
    Compiling fuses the whole unrolled chunk loop, which is what keeps the kernel forward's cheaper call from being
    swallowed by an eager adjoint; ``HALO_OLALA_MAMBA3_BWD_COMPILED=0`` keeps the bit-exact eager recompute."""
    global _COMPILED_BACKWARD
    if not env_flag("HALO_OLALA_MAMBA3_BWD_COMPILED", True):
        return _vectorised_segment
    if _COMPILED_BACKWARD is None:
        _COMPILED_BACKWARD = torch.compile(_vectorised_segment, dynamic=False)
    return _COMPILED_BACKWARD


class _Mamba3MimoScan(Function):
    """The Triton scan as an autograd op. The backward recomputes the exact vectorised scan through autograd, so the
    gradient is the reference's gradient and the forward stays deterministic across a checkpointing recompute."""

    @staticmethod
    def forward(ctx, Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z,
                ns, seglen, rotate, chunk, dtype):
        ctx.save_for_backward(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z)
        ctx.ns = ns
        ctx.seglen = seglen
        ctx.rotate = rotate
        ctx.chunk = chunk
        ctx.dtype = dtype
        with torch.no_grad():
            y = _kernel_segment(Q, K, V, Z, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D,
                                rotate, chunk, ns, seglen)
        return y.to(dtype)

    @staticmethod
    def backward(ctx, grad_output):
        saved = ctx.saved_tensors
        needed = [index for index, tensor in enumerate(saved) if tensor.requires_grad]
        if not needed:
            return (None,) * 19
        with torch.enable_grad():
            y = _run(_backward_body(), saved[0], saved[1], saved[2], saved[3], saved[4], saved[5], saved[11],
                     saved[13], saved[6], saved[7], saved[8], saved[9], saved[10], saved[12],
                     ctx.rotate, ctx.chunk, ctx.ns, ctx.seglen).to(ctx.dtype)
            grads = torch.autograd.grad(y, [saved[i] for i in needed], grad_output, allow_unused=True)
        out = [None] * len(saved)
        for slot, index in enumerate(needed):
            out[index] = grads[slot]
        return tuple(out) + (None, None, None, None, None)


def kernel_scan(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z, rotate, chunk, ns,
                seglen, dtype):
    """The differentiable Triton scan for one packed row of ``ns`` equal-length segments."""
    return _Mamba3MimoScan.apply(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z,
                                 ns, seglen, rotate, chunk, dtype)


def debug_forward(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D, Z, rotate, chunk, ns,
                  seglen):
    """Forward only (no autograd), for the correctness probe."""
    return _kernel_segment(Q, K, V, Z, ADT, DT, Trap, Q_bias, K_bias, MIMO_V, MIMO_Z, MIMO_Out, Angles, D,
                           rotate, chunk, ns, seglen)
