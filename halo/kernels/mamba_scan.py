"""A Triton Mamba-2 chunked scan for Nemotron-H: the per-group state contractions, the intra-chunk diagonal and the
off-diagonal output on tiled kernels, with a fused adjoint, on CUDA. The forward keeps no ``[chunk, chunk]`` decay
matrix and the backward is one descended pass; ``HALO_MAMBA_SCAN=0`` restores the eager per-group body."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from triton.language.extra import libdevice

from halo.env import env_flag

# Three-pass TF32 (near-fp32 accuracy on tensor cores); the elementwise bodies stay fp32.
PRECISION = "tf32x3"
# The backward's accumulations are order-independent, so their `atomic_add`s take relaxed ordering (the default
# `acq_rel` emits a fence per atomic on the hot triangular reductions, ~1.7x the diagonal kernel for no gain).
_WARPS = 4
_STAGES = 1
# Tile shapes. The diagonal backward keeps small blocks for registers; the state pass streams [P, N] tiles.
_BM_BWD = 32
_BS_BWD = 32
_BK_BWD = 64
_BM_OFF = 32
_BS_STATE = 16
_BK_STATE = 32
_BP_STATE = 32
_BN_STATE = 64
_BM_FWD = 64
_BS_FWD = 32
_BK_FWD = 32
_BM_FWD_OFF = 64
_BS_FWD_STATE = 32


def mamba_scan_enabled() -> bool:
    """Whether the Triton scan replaces the eager body (``HALO_MAMBA_SCAN``, default on)."""
    return env_flag("HALO_MAMBA_SCAN", True)


@triton.jit
def _chunkstate_kernel(
    Bp,
    ACp,
    TOTp,
    Xp,
    STp,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BS: tl.constexpr,
    PREC: tl.constexpr,
):
    """The per-chunk end state ``ST = Xᵀ·(B·exp(TOT − AC))``."""
    bc = tl.program_id(0)
    h = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    tot = tl.load(TOTp + bc * H + h)
    st = tl.zeros((P, N), dtype=tl.float32)
    for s0 in range(0, L, BS):
        si = s0 + tl.arange(0, BS)
        acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
        Xb = tl.load(Xp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + op[None, :])
        Xd = Xb * libdevice.exp(tot - acu_s)[:, None]
        Bb = tl.load(Bp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + on[None, :])
        st += tl.dot(tl.trans(Xd), Bb, input_precision=PREC)
    tl.store(STp + bc * (H * P * N) + h * P * N + op[:, None] * N + on[None, :], st)


@triton.jit
def _intra_kernel(
    Bp,
    Cp,
    ACp,
    Xp,
    YDp,
    Gsp,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
):
    """The intra-chunk diagonal ``y_diag = (C·Bᵀ ⊙ L)·X``."""
    bc = tl.program_id(0)
    h = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    tl.arange(0, N)
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        acu_l = tl.load(ACp + bc * (H * L) + h * L + li)
        acc = tl.zeros((BM, P), dtype=tl.float32)
        for s0 in range(0, l0 + BM, BS):
            si = s0 + tl.arange(0, BS)
            Gsub = tl.zeros((BM, BS), dtype=tl.float32)
            for k0 in range(0, N, BK):
                ki = k0 + tl.arange(0, BK)
                Ck = tl.load(Cp + bc * (L * G * N) + g * N + li[:, None] * (G * N) + ki[None, :])
                Bk = tl.load(Bp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + ki[None, :])
                Gsub += tl.dot(Ck, tl.trans(Bk), input_precision=PREC)
            tl.store(Gsp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :], Gsub)
            acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
            Lmsub = tl.where(si[None, :] <= li[:, None], libdevice.exp(acu_l[:, None] - acu_s[None, :]), 0.0)
            Msub = Gsub * Lmsub
            Xs = tl.load(Xp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + op[None, :])
            acc += tl.dot(Msub, Xs, input_precision=PREC)
        tl.store(YDp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :], acc)


@triton.jit
def _off_kernel(
    Cp,
    STp,
    ACp,
    Hp,
    YDp,
    Dp,
    OUTp,
    Qp,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
):
    """The off-diagonal output ``y_off = exp(AC)·(C·startᵀ)`` and ``out = y_off + y_diag + D·hidden``; ``Q`` (the
    pre-``exp`` ``C·start``) is saved for the adjoint."""
    bc = tl.program_id(0)
    h = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    d = tl.load(Dp + h)
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        acu = tl.load(ACp + bc * (H * L) + h * L + li)
        yo = tl.zeros((BM, P), dtype=tl.float32)
        for k0 in range(0, N, BK):
            ki = k0 + tl.arange(0, BK)
            Ck = tl.load(Cp + bc * (L * G * N) + g * N + li[:, None] * (G * N) + ki[None, :])
            Sk = tl.load(STp + bc * (H * P * N) + h * P * N + op[:, None] * N + ki[None, :])
            yo += tl.dot(Ck, tl.trans(Sk), input_precision=PREC)
        tl.store(Qp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :], yo)
        yo = yo * libdevice.exp(acu)[:, None]
        sd = li[:, None] * (H * P) + op[None, :]
        yd = tl.load(YDp + bc * (L * H * P) + h * P + sd)
        hd = tl.load(Hp + bc * (L * H * P) + h * P + sd)
        tl.store(OUTp + bc * (L * H * P) + h * P + sd, yo + yd + d * hd)


@triton.jit
def _state_kernel(
    STp,
    TOTp,
    OUTp,
    Cs: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    """The inter-chunk recurrence ``start[c] = exp(TOT_c)·start[c-1] + ST[c-1]``, one descended pass."""
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    b = bh // H
    h = bh % H
    nblocks = N // BN
    pb = blk // nblocks
    nb = blk % nblocks
    op = pb * BP + tl.arange(0, BP)
    on = nb * BN + tl.arange(0, BN)
    stride = H * P * N
    start = tl.zeros((BP, BN), dtype=tl.float32)
    tl.store(OUTp + (b * Cs) * stride + h * P * N + op[:, None] * N + on[None, :], start)
    for c in tl.range(1, Cs):
        tot = tl.load(TOTp + (b * Cs + c) * H + h)
        prev = tl.load(STp + (b * Cs + c - 1) * stride + h * P * N + op[:, None] * N + on[None, :])
        start = libdevice.exp(tot) * start + prev
        tl.store(OUTp + (b * Cs + c) * stride + h * P * N + op[:, None] * N + on[None, :], start)


@triton.jit
def _bwd_intra_kernel(
    Bp,
    Cp,
    ACp,
    Xp,
    DYp,
    DCp,
    DBp,
    DXp,
    DACp,
    Gsp,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
):
    """Adjoint of the diagonal: ``dX += Mᵀ·dy``, ``dG = dM⊙L ⟹ dC = dG·B, dB = dGᵀ·C``, and the dAC row/col sums."""
    bc = tl.program_id(0)
    h = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        acu_l = tl.load(ACp + bc * (H * L) + h * L + li)
        dy_l = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :])
        dA_l = tl.zeros((BM,), dtype=tl.float32)
        dC_l = tl.zeros((BM, N), dtype=tl.float32)
        for s0 in range(0, l0 + BM, BS):
            si = s0 + tl.arange(0, BS)
            Gsub = tl.load(Gsp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :])
            acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
            Lsub = tl.where(si[None, :] <= li[:, None], libdevice.exp(acu_l[:, None] - acu_s[None, :]), 0.0)
            Msub = Gsub * Lsub
            Xs = tl.load(Xp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + op[None, :])
            dMsub = tl.dot(dy_l, tl.trans(Xs), input_precision=PREC)
            dXs = tl.dot(tl.trans(Msub), dy_l, input_precision=PREC)
            tl.atomic_add(DXp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + op[None, :], dXs, sem="relaxed")
            dGsub = dMsub * Lsub
            Bs = tl.load(Bp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + on[None, :])
            dC_l += tl.dot(dGsub, Bs, input_precision=PREC)
            Cl = tl.load(Cp + bc * (L * G * N) + g * N + li[:, None] * (G * N) + on[None, :])
            dBblk = tl.dot(tl.trans(dGsub), Cl, input_precision=PREC)
            tl.atomic_add(DBp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + on[None, :], dBblk, sem="relaxed")
            dMM = dMsub * Msub
            dA_l += tl.sum(dMM, axis=1)
            tl.atomic_add(DACp + bc * (H * L) + h * L + si, -tl.sum(dMM, axis=0), sem="relaxed")
        tl.atomic_add(DCp + bc * (L * G * N) + g * N + li[:, None] * (G * N) + on[None, :], dC_l, sem="relaxed")
        tl.atomic_add(DACp + bc * (H * L) + h * L + li, dA_l, sem="relaxed")


@triton.jit
def _bwd_off_kernel(
    Qp,
    Cp,
    ACp,
    STp,
    DYp,
    DCp,
    DACp,
    DSTp,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
):
    """Adjoint of the off-diagonal: ``dC += exp(AC)·dy·startᵀ``, ``dstart = exp(AC)·dyᵀ·C``, ``dAC += dy⊙yo``; the
    ``C·start`` resolves from the forward's saved ``Q``."""
    bc = tl.program_id(0)
    h = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    dstart = tl.zeros((P, N), dtype=tl.float32)
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        e = libdevice.exp(tl.load(ACp + bc * (H * L) + h * L + li))
        dy_l = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :])
        Q = tl.load(Qp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :])
        yo = Q * e[:, None]
        tl.atomic_add(DACp + bc * (H * L) + h * L + li, tl.sum(dy_l * yo, axis=1), sem="relaxed")
        dCblk = tl.zeros((BM, N), dtype=tl.float32)
        for k0 in range(0, P, BK):
            ki = k0 + tl.arange(0, BK)
            DYk = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + ki[None, :])
            Sk = tl.load(STp + bc * (H * P * N) + h * P * N + ki[:, None] * N + on[None, :])
            dCblk += tl.dot(DYk * e[:, None], Sk, input_precision=PREC)
        tl.atomic_add(DCp + bc * (L * G * N) + g * N + li[:, None] * (G * N) + on[None, :], dCblk, sem="relaxed")
        for k0 in range(0, BM, BK):
            lk = l0 + k0 + tl.arange(0, BK)
            ek = libdevice.exp(tl.load(ACp + bc * (H * L) + h * L + lk))
            DYk = tl.load(DYp + bc * (L * H * P) + lk[:, None] * (H * P) + h * P + op[None, :])
            Ck = tl.load(Cp + bc * (L * G * N) + g * N + lk[:, None] * (G * N) + on[None, :])
            dstart += tl.dot(tl.trans(DYk * ek[:, None]), Ck, input_precision=PREC)
    tl.store(DSTp + bc * (H * P * N) + h * P * N + op[:, None] * N + on[None, :], dstart)


@triton.jit
def _bwd_state_kernel(
    Bp,
    ACp,
    TOTp,
    Xp,
    DSTp,
    DXp,
    DBp,
    DACp,
    DTOTp,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    PREC: tl.constexpr,
):
    """Adjoint of the chunk state: ``dBd = Xᵀ·dst``, ``dX += Bd·dstᵀ``, ``dB += dBd·decay``, ``dAC −= …``,
    ``dTOT = Σ dBd·Bd``."""
    bc = tl.program_id(0)
    h = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    tot = tl.load(TOTp + bc * H + h)
    dTOT = 0.0
    for s0 in range(0, L, BS):
        si = s0 + tl.arange(0, BS)
        dec = libdevice.exp(tot - tl.load(ACp + bc * (H * L) + h * L + si))
        Bb = tl.load(Bp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + on[None, :])
        dBd = tl.zeros((BS, N), dtype=tl.float32)
        for k0 in range(0, P, BK):
            ki = k0 + tl.arange(0, BK)
            Xk = tl.load(Xp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + ki[None, :])
            Dk = tl.load(DSTp + bc * (H * P * N) + h * P * N + ki[:, None] * N + on[None, :])
            dBd += tl.dot(Xk, Dk, input_precision=PREC)
        dXb = tl.zeros((BS, P), dtype=tl.float32)
        for k0 in range(0, N, BK):
            ki = k0 + tl.arange(0, BK)
            Bk = tl.load(Bp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + ki[None, :])
            Dk = tl.load(DSTp + bc * (H * P * N) + h * P * N + op[:, None] * N + ki[None, :])
            dXb += tl.dot(Bk * dec[:, None], tl.trans(Dk), input_precision=PREC)
        tl.atomic_add(DXp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + op[None, :], dXb, sem="relaxed")
        tl.atomic_add(
            DBp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + on[None, :], dBd * dec[:, None], sem="relaxed"
        )
        tl.atomic_add(DACp + bc * (H * L) + h * L + si, -tl.sum(dBd * Bb * dec[:, None], axis=1), sem="relaxed")
        dTOT += tl.sum(tl.sum(dBd * Bb * dec[:, None], axis=1), axis=0)
    tl.atomic_add(DTOTp + bc * H + h, dTOT, sem="relaxed")


@triton.jit
def _bwd_statepass_kernel(
    DSTARTP,
    STP,
    STARTP,
    TOTP,
    DSP,
    DTOTP,
    Cs: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    BP: tl.constexpr,
    BN: tl.constexpr,
):
    """Adjoint of the inter-chunk recurrence: ``dst[c-1] = dstart[c]``, ``dTOT[c] += Σ dstart[c]·(start[c]−ST[c-1])``,
    ``dstart[c-1] += exp(TOT_c)·dstart[c]``, one descended pass."""
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    b = bh // H
    h = bh % H
    nblocks = N // BN
    pb = blk // nblocks
    nb = blk % nblocks
    op = pb * BP + tl.arange(0, BP)
    on = nb * BN + tl.arange(0, BN)
    stride = H * P * N
    carry = tl.zeros((BP, BN), dtype=tl.float32)
    for c in tl.range(Cs - 1, 0, -1):
        o = (b * Cs + c) * stride + h * P * N + op[:, None] * N + on[None, :]
        ds = tl.load(DSTARTP + o) + carry
        tl.store(DSP + (b * Cs + c - 1) * stride + h * P * N + op[:, None] * N + on[None, :], ds)
        sc = tl.load(STARTP + o)
        sp = tl.load(STP + (b * Cs + c - 1) * stride + h * P * N + op[:, None] * N + on[None, :])
        tl.atomic_add(DTOTP + (b * Cs + c) * H + h, tl.sum(tl.sum(ds * (sc - sp), axis=1), axis=0), sem="relaxed")
        carry = libdevice.exp(tl.load(TOTP + (b * Cs + c) * H + h)) * ds


@triton.jit
def _rounded(value, DT: tl.constexpr):
    """``value`` rounded to the step input's dtype and back, as an eager op on that dtype stores it."""
    return value.to(DT).to(tl.float32)


@triton.jit
def _discretize(dt, bias, DT: tl.constexpr):
    """``dt + dt_bias`` as eager torch adds them in ``dt``'s dtype."""
    return _rounded(dt.to(tl.float32) + bias.to(DT).to(tl.float32), DT)


@triton.jit
def _prepare_kernel(
    DTp,
    DTBp,
    Ap,
    HIDp,
    Bp,
    Cp,
    DTPp,
    ADTp,
    Xp,
    HDp,
    BMp,
    CMp,
    lo,
    hi,
    dt_sb,
    dt_sl,
    hid_sb,
    hid_sl,
    b_sb,
    b_sl,
    c_sb,
    c_sl,
    SEQ: tl.constexpr,
    CHUNK: tl.constexpr,
    H: tl.constexpr,
    P: tl.constexpr,
    GN: tl.constexpr,
    SOFTPLUS: tl.constexpr,
):
    """One token of the discretization in one pass: ``dtp`` (eager torch's dtype roundings and softplus), ``A·dtp``
    in the chunk-transposed layout the cumsum reads, and the fp32 ``X``, ``Hd``, ``B`` and ``C``."""
    row = tl.program_id(0)
    bi = row // SEQ
    t = row % SEQ
    DT: tl.constexpr = DTp.dtype.element_ty
    oh = tl.arange(0, H)
    v = _discretize(tl.load(DTp + bi * dt_sb + t * dt_sl + oh), tl.load(DTBp + oh), DT)
    if SOFTPLUS:
        v = _rounded(tl.where(v > 20.0, v, libdevice.log1p(libdevice.exp(v))), DT)
    v = _rounded(tl.minimum(tl.maximum(v, lo), hi), DT)
    tl.store(DTPp + row * H + oh, v)
    a = tl.load(Ap + oh).to(tl.float32)
    cs = SEQ // CHUNK
    tl.store(ADTp + ((bi * cs + t // CHUNK) * H + oh) * CHUNK + t % CHUNK, a * v)
    hp = oh[:, None] * P + tl.arange(0, P)[None, :]
    x = tl.load(HIDp + bi * hid_sb + t * hid_sl + hp).to(tl.float32)
    tl.store(HDp + row * H * P + hp, x)
    tl.store(Xp + row * H * P + hp, x * v[:, None])
    og = tl.arange(0, GN)
    tl.store(BMp + row * GN + og, tl.load(Bp + bi * b_sb + t * b_sl + og).to(tl.float32))
    tl.store(CMp + row * GN + og, tl.load(Cp + bi * c_sb + t * c_sl + og).to(tl.float32))


@triton.jit
def _tail_kernel(
    dXp,
    Hdp,
    DTPp,
    Ap,
    DYp,
    Dp,
    RCSp,
    dTOTp,
    DTp,
    DTBp,
    DDTPREp,
    PAp,
    PDp,
    DHp,
    dt_sb,
    dt_sl,
    SEQ: tl.constexpr,
    CHUNK: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
):
    """The backward tail in one pass per (token, head): ``d_adt`` read off the reversed cumsum of ``dAC`` plus
    ``dTOT``, then ``d_dt`` through the softplus derivative, ``d_hidden``, and the products whose sums give ``d_A``
    and ``d_D`` (summed by torch, so their order is eager torch's)."""
    row = tl.program_id(0)
    h = row % H
    token = row // H
    bi = token // SEQ
    t = token % SEQ
    chunk = bi * (SEQ // CHUNK) + t // CHUNK
    up = tl.arange(0, P)
    base = row * P
    dx = tl.load(dXp + base + up).to(tl.float32)
    hd = tl.load(Hdp + base + up).to(tl.float32)
    dtp = tl.load(DTPp + row).to(tl.float32)
    a = tl.load(Ap + h).to(tl.float32)
    adt = tl.load(RCSp + (chunk * H + h) * CHUNK + CHUNK - 1 - t % CHUNK) + tl.load(dTOTp + chunk * H + h)
    ddt = tl.sum(dx * hd, axis=0) + adt * a
    DT: tl.constexpr = DTp.dtype.element_ty
    pre = _discretize(tl.load(DTp + bi * dt_sb + t * dt_sl + h), tl.load(DTBp + h), DT)
    tl.store(DDTPREp + row, ddt * libdevice.div_rn(1.0, 1.0 + libdevice.exp(-pre)))
    tl.store(PAp + row, adt * dtp)
    d = tl.load(Dp + h).to(tl.float32)
    dy = tl.load(DYp + base + up).to(tl.float32)
    tl.store(DHp + base + up, (dx * dtp + d * dy).to(DHp.dtype.element_ty))
    tl.store(PDp + base + up, dy * hd)


def _is_pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _token_rows(tensor: torch.Tensor, head: int) -> torch.Tensor:
    """``tensor`` with each token's trailing ``[heads, head]`` block dense, the layout the per-token kernels index by
    batch and token stride; copied only when it is not."""
    if tensor.stride(-1) == 1 and (tensor.dim() < 4 or tensor.stride(-2) == head):
        return tensor
    return tensor.contiguous()


def _prepare(hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit):
    """The discretization and the chunk-layout tensors both directions share."""
    b, L, H, P = hidden.shape
    G = B.shape[2]
    N = B.shape[3]
    Cs = L // chunk_size
    dev = hidden.device
    if _is_pow2(H) and _is_pow2(P) and _is_pow2(G * N):
        dt, hidden, B, C = _token_rows(dt, 1), _token_rows(hidden, P), _token_rows(B, N), _token_rows(C, N)
        dtp = torch.empty((b, L, H), dtype=torch.float32, device=dev)
        adt = torch.empty((b, Cs, H, chunk_size), dtype=torch.float32, device=dev)
        X = torch.empty((b, Cs, chunk_size, H, P), dtype=torch.float32, device=dev)
        Hd = torch.empty_like(X)
        Bm = torch.empty((b, Cs, chunk_size, G, N), dtype=torch.float32, device=dev)
        Cm = torch.empty_like(Bm)
        _prepare_kernel[(b * L,)](
            dt,
            dt_bias,
            A,
            hidden,
            B,
            C,
            dtp,
            adt,
            X,
            Hd,
            Bm,
            Cm,
            float(dt_limit[0]),
            float(dt_limit[1]),
            dt.stride(0),
            dt.stride(1),
            hidden.stride(0),
            hidden.stride(1),
            B.stride(0),
            B.stride(1),
            C.stride(0),
            C.stride(1),
            SEQ=L,
            CHUNK=chunk_size,
            H=H,
            P=P,
            GN=G * N,
            SOFTPLUS=dt_softplus,
            num_warps=_WARPS,
        )
        # torch's cumsum, so the decay's summation order is eager torch's.
        AC = adt.cumsum(-1)
        return b, H, P, G, N, Cs, dtp, AC, AC[..., -1].contiguous(), X, Hd, Bm, Cm
    dtp = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dtp = F.softplus(dtp)
    dtp = torch.clamp(dtp, dt_limit[0], dt_limit[1]).float()
    adt = (A[None, None, :] * dtp).float()
    AC = adt.reshape(b, Cs, chunk_size, H).permute(0, 1, 3, 2).cumsum(-1).contiguous()
    TOT = AC[..., -1].contiguous()
    hf = hidden.float()
    X = (hf * dtp[..., None]).reshape(b, Cs, chunk_size, H, P).contiguous()
    Hd = hf.reshape(b, Cs, chunk_size, H, P).contiguous()
    Bm = B.reshape(b, Cs, chunk_size, G, N).float().contiguous()
    Cm = C.reshape(b, Cs, chunk_size, G, N).float().contiguous()
    return b, H, P, G, N, Cs, dtp, AC, TOT, X, Hd, Bm, Cm


def mamba_scan_forward(
    hidden,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    dt_softplus=True,
    dt_limit=(0.0, float("inf")),
    return_state=False,
    return_g=False,
):
    """The fused scan forward; returns the output, ``(output, G, Q, ST, start)`` for the adjoint, or ``(output, ST, start)``."""
    b, H, P, G, N, Cs, dtp, AC, TOT, X, Hd, Bm, Cm = _prepare(
        hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit
    )
    HPG = H // G
    YD = torch.empty_like(X)
    Gs = torch.empty((b, Cs, G, chunk_size, chunk_size), dtype=torch.float32, device=X.device)
    ST = torch.empty((b, Cs, H, P, N), dtype=torch.float32, device=X.device)
    _chunkstate_kernel[(b * Cs, H)](
        Bm,
        AC,
        TOT,
        X,
        ST,
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        BS=_BS_FWD_STATE,
        PREC=PRECISION,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )
    _intra_kernel[(b * Cs, H)](
        Bm,
        Cm,
        AC,
        X,
        YD,
        Gs,
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        BM=_BM_FWD,
        BS=_BS_FWD,
        BK=_BK_FWD,
        PREC=PRECISION,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )
    states = torch.empty_like(ST)
    bp = _BP_STATE if P % _BP_STATE == 0 else P
    bn = _BN_STATE if N % _BN_STATE == 0 else N
    _state_kernel[(b * H, (P // bp) * (N // bn))](
        ST, TOT, states, Cs=Cs, H=H, P=P, N=N, BP=bp, BN=bn, num_warps=_WARPS
    )
    OUT = torch.empty_like(X)
    Qs = torch.empty((b, Cs, chunk_size, H, P), dtype=torch.float32, device=X.device)
    _off_kernel[(b * Cs, H)](
        Cm,
        states,
        AC,
        Hd,
        YD,
        D,
        OUT,
        Qs,
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        BM=_BM_FWD_OFF,
        BK=_BK_FWD,
        PREC=PRECISION,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )
    out = OUT.reshape(b, -1, H, P)
    if return_g:
        return out, Gs, Qs, ST, states
    if return_state:
        return out, ST, states
    return out


def mamba_scan_backward(hidden, dt, A, B, C, chunk_size, D, dt_bias, dout, Gs, Qs, ST, start):
    """The fused scan adjoint; returns the gradients of the differentiable inputs. ``ST``/``start`` are the forward's
    chunk-end states and running state, so the adjoint never re-materializes them."""
    b, H, P, G, N, Cs, dtp, AC, TOT, X, Hd, Bm, Cm = _prepare(
        hidden, dt, A, B, C, chunk_size, D, dt_bias, True, (0.0, float("inf"))
    )
    HPG = H // G
    dev = hidden.device
    bp = _BP_STATE if P % _BP_STATE == 0 else P
    bn = _BN_STATE if N % _BN_STATE == 0 else N
    DY = dout.float().reshape(b, Cs, chunk_size, H, P).contiguous()

    # Every atomic accumulator from one zero fill.
    dX, dC, dB, dAC, dTOT, dst = _zeros(
        dev,
        X.shape,
        (b, Cs, chunk_size, G, N),
        (b, Cs, chunk_size, G, N),
        (b, Cs, H, chunk_size),
        (b, Cs, H),
        ST.shape,
    )
    dstart = torch.empty_like(ST)

    _bwd_off_kernel[(b * Cs, H)](
        Qs,
        Cm,
        AC,
        start,
        DY,
        dC,
        dAC,
        dstart,
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        BM=_BM_OFF,
        BK=_BK_STATE,
        PREC=PRECISION,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )
    _bwd_statepass_kernel[(b * H, (P // bp) * (N // bn))](
        dstart, ST, start, TOT, dst, dTOT, Cs=Cs, H=H, P=P, N=N, BP=bp, BN=bn, num_warps=_WARPS
    )
    _bwd_state_kernel[(b * Cs, H)](
        Bm,
        AC,
        TOT,
        X,
        dst,
        dX,
        dB,
        dAC,
        dTOT,
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        BS=_BS_STATE,
        BK=_BK_STATE,
        PREC=PRECISION,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )
    _bwd_intra_kernel[(b * Cs, H)](
        Bm,
        Cm,
        AC,
        X,
        DY,
        dC,
        dB,
        dX,
        dAC,
        Gs,
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        BM=_BM_BWD,
        BS=_BS_BWD,
        BK=_BK_BWD,
        PREC=PRECISION,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )

    # torch's cumsum of the flipped dAC; the tail reads it back to front and adds dTOT, as flip-cumsum-flip-add does.
    reversed_cumsum = dAC.flip(-1).cumsum(-1)
    dt_rows = _token_rows(dt, 1)
    d_dtpre = torch.empty((b, Cs * chunk_size, H), dtype=torch.float32, device=dev)
    a_terms = torch.empty((b, Cs, chunk_size, H), dtype=torch.float32, device=dev)
    d_terms = torch.empty_like(X)
    # In the input's dtype: one round-to-nearest-even store is the cast autograd would apply to an fp32 gradient.
    d_hidden = torch.empty(b, Cs, chunk_size, H, P, dtype=hidden.dtype, device=dev)
    _tail_kernel[(b * Cs * chunk_size * H,)](
        dX,
        Hd,
        dtp,
        A,
        DY,
        D,
        reversed_cumsum,
        dTOT,
        dt_rows,
        dt_bias,
        d_dtpre,
        a_terms,
        d_terms,
        d_hidden,
        dt_rows.stride(0),
        dt_rows.stride(1),
        SEQ=Cs * chunk_size,
        CHUNK=chunk_size,
        P=P,
        H=H,
    )
    return (
        d_hidden.reshape(b, -1, H, P),
        d_dtpre,
        a_terms.sum(dim=(0, 1, 2)),
        dB.reshape(b, -1, G, N),
        dC.reshape(b, -1, G, N),
        d_terms.sum(dim=(0, 1, 2, 4)),
        d_dtpre.sum(dim=(0, 1)),
    )


def _zeros(device: torch.device, *shapes) -> list[torch.Tensor]:
    """Zero-filled fp32 tensors of ``shapes`` carved from one allocation, each 16-byte aligned."""
    sizes = [torch.Size(shape).numel() for shape in shapes]
    padded = [-(-size // 4) * 4 for size in sizes]
    flat = torch.zeros(sum(padded), dtype=torch.float32, device=device)
    out, offset = [], 0
    for shape, size, step in zip(shapes, sizes, padded, strict=True):
        out.append(flat[offset : offset + size].view(shape))
        offset += step
    return out


class SavedScan(NamedTuple):
    """What the scan's adjoint reads besides its inputs: the forward's output, the diagonal ``G``, the off-diagonal
    ``Q``, the chunk-end states ``ST`` and the running ``start``."""

    out: torch.Tensor
    gs: torch.Tensor
    qs: torch.Tensor
    st: torch.Tensor
    states: torch.Tensor

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self)


class MambaChunkScan(Function):
    """The Triton scan as an autograd op over ``(hidden, dt, A, B, C, D, dt_bias)``; ``chunk_size``, ``dt_softplus``
    and ``dt_limit`` are non-tensor arguments. ``saved`` is a :class:`SavedScan` of the same inputs, which replaces
    the forward kernels."""

    @staticmethod
    def forward(ctx, hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, saved):
        ctx.chunk_size = chunk_size
        if saved is None:
            saved = SavedScan(
                *mamba_scan_forward(hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, return_g=True)
            )
        ctx.save_for_backward(hidden, dt, A, B, C, D, dt_bias, saved.gs, saved.qs, saved.st, saved.states)
        return saved.out

    @staticmethod
    def backward(ctx, grad_output):
        hidden, dt, A, B, C, D, dt_bias, Gs, Qs, ST, states = ctx.saved_tensors
        d_hidden, d_dt, d_A, d_B, d_C, d_D, d_dt_bias = mamba_scan_backward(
            hidden, dt, A, B, C, ctx.chunk_size, D, dt_bias, grad_output, Gs, Qs, ST, states
        )
        return d_hidden, d_dt, d_A, d_B, d_C, None, d_D, d_dt_bias, None, None, None


def mamba_chunk_scan(
    hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus=True, dt_limit=(0.0, float("inf")), saved=None
):
    """The fused scan, differentiable in ``hidden``/``dt``/``A``/``B``/``C``/``D``/``dt_bias``; ``saved`` replays a
    :func:`mamba_scan_saved` of these inputs instead of running the forward."""
    return MambaChunkScan.apply(hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, saved)


@torch.no_grad()
def mamba_scan_saved(
    hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus=True, dt_limit=(0.0, float("inf"))
) -> SavedScan:
    """The forward's output with everything the adjoint reads, for a later :func:`mamba_chunk_scan` replay."""
    return SavedScan(
        *mamba_scan_forward(hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, return_g=True)
    )
