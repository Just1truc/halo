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
# Each kernel's tile shapes with its ``num_warps``/``num_stages``, tunable per SM major; any other takes the default.
# The diagonal backward keeps small blocks for registers; the state passes stream ``[P, N]`` tiles.
DEFAULT_LAUNCH_CONFIG = {
    "chunkstate": {"BS": 32, "num_warps": 4, "num_stages": 1},
    "intra": {"BM": 64, "BS": 32, "BK": 32, "num_warps": 4, "num_stages": 1},
    "state": {"BP": 32, "BN": 64, "num_warps": 4},
    "off": {"BM": 64, "BK": 32, "num_warps": 4, "num_stages": 1},
    "bwd_off": {"BM": 32, "BK": 32, "num_warps": 4, "num_stages": 1},
    "statepass": {"BP": 32, "BN": 64, "num_warps": 4},
    "bwd_state": {"BS": 16, "BK": 32, "num_warps": 4, "num_stages": 1},
    "bwd_intra": {"BM": 32, "BS": 32, "BK": 64, "num_warps": 4, "num_stages": 1},
}
LAUNCH_CONFIGS: dict[int, dict[str, dict[str, int]]] = {
    9: {
        "chunkstate": {"BS": 32, "num_warps": 2, "num_stages": 1},
        "intra": {"BM": 64, "BS": 32, "BK": 32, "num_warps": 4, "num_stages": 2},
        "state": {"BP": 16, "BN": 64, "num_warps": 8},
        "off": {"BM": 128, "BK": 32, "num_warps": 8, "num_stages": 3},
        "statepass": {"BP": 16, "BN": 64, "num_warps": 8},
        "bwd_state": {"BS": 32, "BK": 32, "num_warps": 4, "num_stages": 3},
    },
}


def mamba_scan_enabled() -> bool:
    """Whether the Triton scan replaces the eager body (``HALO_MAMBA_SCAN``, default on)."""
    return env_flag("HALO_MAMBA_SCAN", True)


def launch_configs(device: torch.device) -> dict[str, dict[str, int]]:
    """Each kernel's launch keywords on ``device``: its SM major's entries over the default."""
    return DEFAULT_LAUNCH_CONFIG | LAUNCH_CONFIGS.get(torch.cuda.get_device_capability(device)[0], {})


def _state_launch(config: dict[str, int], P: int, N: int) -> dict[str, int]:
    """A state pass's launch keywords, each tile widened to the whole dimension where it does not divide it."""
    return config | {
        "BP": config["BP"] if P % config["BP"] == 0 else P,
        "BN": config["BN"] if N % config["BN"] == 0 else N,
    }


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
    """The inter-chunk recurrence ``start[c] = exp(TOT_{c-1})·start[c-1] + ST[c-1]``, one descended pass."""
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
        tot = tl.load(TOTp + (b * Cs + c - 1) * H + h)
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
    """Adjoint of the inter-chunk recurrence: ``dst[c-1] = dstart[c]``,
    ``dTOT[c-1] += Σ dstart[c]·(start[c]−ST[c-1])``, ``dstart[c-1] += exp(TOT_{c-1})·dstart[c]``, one descended pass."""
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
        tl.atomic_add(DTOTP + (b * Cs + c - 1) * H + h, tl.sum(tl.sum(ds * (sc - sp), axis=1), axis=0), sem="relaxed")
        carry = libdevice.exp(tl.load(TOTP + (b * Cs + c - 1) * H + h)) * ds


@triton.jit
def _tail_kernel(dXp, Hdp, DTPp, Ap, DYp, Dp, ADP, DDTp, DHp, P: tl.constexpr, H: tl.constexpr):
    """The backward tail's ``dX``-consuming part in one pass: ``d_dt`` and ``d_hidden`` share the read of ``dX``."""
    row = tl.program_id(0)
    h = row % H
    up = tl.arange(0, P)
    base = row * P
    dx = tl.load(dXp + base + up).to(tl.float32)
    hd = tl.load(Hdp + base + up).to(tl.float32)
    dtp = tl.load(DTPp + row).to(tl.float32)
    a = tl.load(Ap + h).to(tl.float32)
    adt = tl.load(ADP + row).to(tl.float32)
    tl.store(DDTp + row, tl.sum(dx * hd, axis=0) + adt * a)
    d = tl.load(Dp + h).to(tl.float32)
    dy = tl.load(DYp + base + up).to(tl.float32)
    tl.store(DHp + base + up, (dx * dtp + d * dy).to(DHp.dtype.element_ty))


def _prepare(hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit):
    """The discretization and the chunk-layout tensors both directions share."""
    b, L, H, P = hidden.shape
    G = B.shape[2]
    N = B.shape[3]
    Cs = L // chunk_size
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
    launch = launch_configs(X.device)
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
        PREC=PRECISION,
        **launch["chunkstate"],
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
        PREC=PRECISION,
        **launch["intra"],
    )
    states = torch.empty_like(ST)
    state = _state_launch(launch["state"], P, N)
    _state_kernel[(b * H, (P // state["BP"]) * (N // state["BN"]))](ST, TOT, states, Cs=Cs, H=H, P=P, N=N, **state)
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
        PREC=PRECISION,
        **launch["off"],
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
    launch = launch_configs(dev)
    DY = dout.float().reshape(b, Cs, chunk_size, H, P).contiguous()

    dX = torch.zeros_like(X)
    dC = torch.zeros((b, Cs, chunk_size, G, N), dtype=torch.float32, device=dev)
    dB = torch.zeros((b, Cs, chunk_size, G, N), dtype=torch.float32, device=dev)
    dAC = torch.zeros((b, Cs, H, chunk_size), dtype=torch.float32, device=dev)
    dTOT = torch.zeros((b, Cs, H), dtype=torch.float32, device=dev)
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
        PREC=PRECISION,
        **launch["bwd_off"],
    )
    dst = torch.zeros_like(ST)
    statepass = _state_launch(launch["statepass"], P, N)
    _bwd_statepass_kernel[(b * H, (P // statepass["BP"]) * (N // statepass["BN"]))](
        dstart, ST, start, TOT, dst, dTOT, Cs=Cs, H=H, P=P, N=N, **statepass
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
        PREC=PRECISION,
        **launch["bwd_state"],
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
        PREC=PRECISION,
        **launch["bwd_intra"],
    )

    d_adt = dAC.flip(-1).cumsum(-1).flip(-1) + dTOT.unsqueeze(-1)
    d_adt_lh = d_adt.permute(0, 1, 3, 2).contiguous()
    d_dt_lh = torch.empty(b, Cs, chunk_size, H, dtype=torch.float32, device=dev)
    # In the input's dtype: one round-to-nearest-even store is the cast autograd would apply to an fp32 gradient.
    d_hidden = torch.empty(b, Cs, chunk_size, H, P, dtype=hidden.dtype, device=dev)
    _tail_kernel[(b * Cs * chunk_size * H,)](
        dX, Hd, dtp.reshape(b, Cs, chunk_size, H).contiguous(), A, DY, D, d_adt_lh, d_dt_lh, d_hidden, P=P, H=H
    )
    d_dt = d_dt_lh.reshape(b, -1, H)
    d_A = (d_adt_lh * dtp.reshape(b, Cs, chunk_size, H)).sum(dim=(0, 1, 2))
    d_dtpre = d_dt * torch.sigmoid((dt + dt_bias.to(dt.dtype)).float())
    d_hidden = d_hidden.reshape(b, -1, H, P)
    d_D = (DY * Hd).sum(dim=(0, 1, 2, 4))
    return (
        d_hidden,
        d_dtpre.reshape(b, -1, H),
        d_A,
        dB.reshape(b, -1, G, N),
        dC.reshape(b, -1, G, N),
        d_D,
        d_dtpre.sum(dim=(0, 1)),
    )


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
