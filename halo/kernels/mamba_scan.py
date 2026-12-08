"""A Triton Mamba-2 chunked scan for Nemotron-H: each group's ``C·Bᵀ``, the per-head state contractions, the
intra-chunk diagonal and the off-diagonal output on tiled kernels, with an adjoint whose target-side pass hands the
source-side pass each group's ``Σ_h dG``, each pass owning its outputs, on CUDA. ``HALO_MAMBA_SCAN=0`` restores the
eager per-group body."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd import Function
from triton.language.extra import libdevice

from halo.env import env_flag

# The dots' operand precision for fp32 inputs: three-pass TF32, near fp32 on tensor cores. bf16 inputs carry 8 mantissa
# bits, which one TF32 pass holds; the accumulators and elementwise bodies stay fp32 either way.
PRECISION = "tf32x3"
# Each kernel's tile shapes with its ``num_warps``/``num_stages``, tunable per SM major; any other takes the default.
# The backward passes keep small blocks for registers; the state passes stream ``[P, N]`` tiles.
DEFAULT_LAUNCH_CONFIG = {
    "chunkstate": {"BS": 32, "num_warps": 4, "num_stages": 1},
    "cb": {"BM": 64, "BS": 64, "num_warps": 4, "num_stages": 1},
    "intra": {"BM": 64, "BS": 32, "num_warps": 4, "num_stages": 1},
    "state": {"BP": 32, "BN": 64, "num_warps": 4},
    "off": {"BM": 64, "BK": 32, "num_warps": 4, "num_stages": 1},
    "bwd_off": {"BM": 32, "num_warps": 4, "num_stages": 1},
    "statepass": {"BP": 32, "BN": 64, "num_warps": 4},
    "bwd_dx": {"BS": 32, "BM": 32, "BK": 32, "num_warps": 4, "num_stages": 1},
    "bwd_dc": {"BM": 32, "BS": 32, "BK": 32, "num_warps": 4, "num_stages": 1},
}
LAUNCH_CONFIGS: dict[int, dict[str, dict[str, int]]] = {
    9: {
        "chunkstate": {"BS": 32, "num_warps": 2, "num_stages": 4},
        "cb": {"BM": 128, "BS": 32, "num_warps": 4, "num_stages": 1},
        "intra": {"BM": 64, "BS": 32, "num_warps": 2, "num_stages": 4},
        "state": {"BP": 16, "BN": 64, "num_warps": 8},
        "off": {"BM": 128, "BK": 32, "num_warps": 8, "num_stages": 3},
        "bwd_off": {"BM": 32, "num_warps": 2, "num_stages": 3},
        "statepass": {"BP": 16, "BN": 64, "num_warps": 8},
        "bwd_dx": {"BS": 32, "BM": 32, "BK": 64, "num_warps": 4, "num_stages": 3},
        "bwd_dc": {"BM": 32, "BS": 32, "BK": 32, "num_warps": 2, "num_stages": 3},
    },
}


def mamba_scan_enabled() -> bool:
    """Whether the Triton scan replaces the eager body (``HALO_MAMBA_SCAN``, default on)."""
    return env_flag("HALO_MAMBA_SCAN", True)


def mamba_scan_tiles(head_dim: int, state_size: int, chunk_size: int) -> bool:
    """Whether the launch tables tile these dimensions: powers of two, ``head_dim`` and ``state_size`` at least 32 (a
    tensor-core dot needs 16 per side, and the backward splits them by 32), ``chunk_size`` at least 128 (the widest
    row block)."""
    dims = (head_dim, state_size, chunk_size)
    return all(d & (d - 1) == 0 for d in dims) and min(head_dim, state_size) >= 32 and chunk_size >= 128


def _dot_precision(hidden: torch.Tensor) -> str:
    """The kernels' dot precision for inputs of ``hidden``'s dtype."""
    return "tf32" if hidden.dtype == torch.bfloat16 else PRECISION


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
def _load_x(Hp, SX, DTp, bc, rows, h, cols, L: tl.constexpr, H: tl.constexpr, P: tl.constexpr):
    """``X = hidden·dt`` at ``rows`` × ``cols`` of head ``h`` in chunk ``bc``, in fp32."""
    hd = tl.load(Hp + (bc * L + rows[:, None]) * SX + h * P + cols[None, :]).to(tl.float32)
    return hd * tl.load(DTp + bc * (L * H) + rows * H + h)[:, None]


@triton.jit
def _chunkstate_kernel(
    Bp,
    ACp,
    TOTp,
    Hp,
    DTp,
    STp,
    SX,
    SBC,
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
    h = tl.program_id(0)
    bc = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    tot = tl.load(TOTp + bc * H + h)
    st = tl.zeros((P, N), dtype=tl.float32)
    for s0 in range(0, L, BS):
        si = s0 + tl.arange(0, BS)
        acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
        Xd = _load_x(Hp, SX, DTp, bc, si, h, op, L, H, P) * libdevice.exp(tot - acu_s)[:, None]
        Bb = tl.load(Bp + (bc * L + si[:, None]) * SBC + g * N + on[None, :]).to(tl.float32)
        st += tl.dot(tl.trans(Xd), Bb, input_precision=PREC)
    tl.store(STp + bc * (H * P * N) + h * P * N + op[:, None] * N + on[None, :], st)


@triton.jit
def _cb_kernel(
    Bp,
    Cp,
    Gsp,
    SX,
    SBC,
    L: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    PREC: tl.constexpr,
):
    """Each group's ``G = C·Bᵀ`` over the chunk, once for all the group's heads."""
    bc = tl.program_id(2)
    g = tl.program_id(1)
    li = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.arange(0, N)
    Cl = tl.load(Cp + (bc * L + li[:, None]) * SBC + g * N + on[None, :])
    for s0 in range(0, L, BS):
        si = s0 + tl.arange(0, BS)
        Bs = tl.load(Bp + (bc * L + si[:, None]) * SBC + g * N + on[None, :])
        tl.store(
            Gsp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :],
            tl.dot(Cl, tl.trans(Bs), input_precision=PREC),
        )


@triton.jit
def _intra_kernel(
    ACp,
    Hp,
    DTp,
    YDp,
    Gsp,
    SX,
    SBC,
    L: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    PREC: tl.constexpr,
):
    """The intra-chunk diagonal ``y_diag = (G ⊙ L)·X`` from the group's ``G = C·Bᵀ``."""
    h = tl.program_id(0)
    bc = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        acu_l = tl.load(ACp + bc * (H * L) + h * L + li)
        acc = tl.zeros((BM, P), dtype=tl.float32)
        for s0 in range(0, l0 + BM, BS):
            si = s0 + tl.arange(0, BS)
            Gsub = tl.load(Gsp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :])
            acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
            Lmsub = tl.where(si[None, :] <= li[:, None], libdevice.exp(acu_l[:, None] - acu_s[None, :]), 0.0)
            acc += tl.dot(Gsub * Lmsub, _load_x(Hp, SX, DTp, bc, si, h, op, L, H, P), input_precision=PREC)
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
    SX,
    SBC,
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
    h = tl.program_id(0)
    bc = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    d = tl.load(Dp + h)
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        acu = tl.load(ACp + bc * (H * L) + h * L + li)
        yo = tl.zeros((BM, P), dtype=tl.float32)
        for k0 in range(0, N, BK):
            ki = k0 + tl.arange(0, BK)
            Ck = tl.load(Cp + (bc * L + li[:, None]) * SBC + g * N + ki[None, :]).to(tl.float32)
            Sk = tl.load(STp + bc * (H * P * N) + h * P * N + op[:, None] * N + ki[None, :])
            yo += tl.dot(Ck, tl.trans(Sk), input_precision=PREC)
        tl.store(Qp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :], yo)
        yo = yo * libdevice.exp(acu)[:, None]
        sd = li[:, None] * (H * P) + op[None, :]
        yd = tl.load(YDp + bc * (L * H * P) + h * P + sd)
        hd = tl.load(Hp + (bc * L + li[:, None]) * SX + h * P + op[None, :]).to(tl.float32)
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
def _bwd_off_kernel(
    Cp,
    ACp,
    Hp,
    DYp,
    DSTp,
    DDp,
    SX,
    SBC,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    PREC: tl.constexpr,
):
    """The off-diagonal's adjoint for the start state, ``dstart = (exp(AC)·dy)ᵀ·C``, and ``dD = Σ dy⊙hidden``."""
    h = tl.program_id(0)
    bc = tl.program_id(1)
    g = h // HPG
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    dstart = tl.zeros((P, N), dtype=tl.float32)
    dD = 0.0
    for l0 in range(0, L, BM):
        li = l0 + tl.arange(0, BM)
        e = libdevice.exp(tl.load(ACp + bc * (H * L) + h * L + li))
        dy_l = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :]).to(tl.float32)
        hd = tl.load(Hp + (bc * L + li[:, None]) * SX + h * P + op[None, :]).to(tl.float32)
        dD += tl.sum(tl.sum(dy_l * hd, axis=1), axis=0)
        Cl = tl.load(Cp + (bc * L + li[:, None]) * SBC + g * N + on[None, :]).to(tl.float32)
        dstart += tl.dot(tl.trans(dy_l * e[:, None]), Cl, input_precision=PREC)
    tl.store(DSTp + bc * (H * P * N) + h * P * N + op[:, None] * N + on[None, :], dstart)
    tl.atomic_add(DDp + h, dD, sem="relaxed")


@triton.jit
def _bwd_dc_kernel(
    Bp,
    ACp,
    Hp,
    DTp,
    DYp,
    Gsp,
    Qp,
    STARTp,
    DCp,
    DCBp,
    DCOLp,
    DACp,
    SX,
    SBC,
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
    """The adjoint at target positions ``l`` of one group: ``dC = dCB·B + Σ_h (exp(AC)·dy)·start`` and ``dAC``'s row
    terms, plus what the source pass reads: ``dCB = Σ_h dG_h`` and each head's diagonal column sums over this tile."""
    bc = tl.program_id(2)
    g = tl.program_id(1)
    l0 = tl.program_id(0) * BM
    li = l0 + tl.arange(0, BM)
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    oq = tl.arange(0, HPG)
    dC = tl.zeros((BM, N), dtype=tl.float32)
    rows = tl.zeros((HPG, BM), dtype=tl.float32)
    for s0 in range(0, l0 + BM, BS):
        si = s0 + tl.arange(0, BS)
        Gt = tl.load(Gsp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :])
        dCB = tl.zeros((BM, BS), dtype=tl.float32)
        for q in range(HPG):
            h = g * HPG + q
            acu_l = tl.load(ACp + bc * (H * L) + h * L + li)
            acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
            Lm = tl.where(si[None, :] <= li[:, None], libdevice.exp(acu_l[:, None] - acu_s[None, :]), 0.0)
            dy_l = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :]).to(tl.float32)
            dM = tl.dot(dy_l, tl.trans(_load_x(Hp, SX, DTp, bc, si, h, op, L, H, P)), input_precision=PREC)
            dG = dM * Lm
            dCB += dG
            r = dG * Gt
            rows += tl.where(oq[:, None] == q, tl.sum(r, axis=1)[None, :], 0.0)
            tl.store(DCOLp + ((bc * H + h) * (L // BM) + l0 // BM) * L + si, tl.sum(r, axis=0))
        tl.store(DCBp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :], dCB)
        Bs = tl.load(Bp + (bc * L + si[:, None]) * SBC + g * N + on[None, :]).to(tl.float32)
        dC += tl.dot(dCB, Bs, input_precision=PREC)
    for q in range(HPG):
        h = g * HPG + q
        e = libdevice.exp(tl.load(ACp + bc * (H * L) + h * L + li))
        dy_l = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :]).to(tl.float32)
        Q = tl.load(Qp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :])
        dA = tl.sum(dy_l * Q, axis=1) * e + tl.sum(tl.where(oq[:, None] == q, rows, 0.0), axis=0)
        for k0 in range(0, P, BK):
            ki = k0 + tl.arange(0, BK)
            DYk = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + ki[None, :]).to(tl.float32)
            Sk = tl.load(STARTp + bc * (H * P * N) + h * P * N + ki[:, None] * N + on[None, :])
            dC += tl.dot(DYk * e[:, None], Sk, input_precision=PREC)
        tl.store(DACp + bc * (H * L) + h * L + li, dA)
    tl.store(DCp + bc * (L * G * N) + g * N + li[:, None] * (G * N) + on[None, :], dC.to(DCp.dtype.element_ty))


@triton.jit
def _bwd_dx_kernel(
    Bp,
    Cp,
    ACp,
    TOTp,
    Hp,
    DTp,
    DYp,
    Gsp,
    DCBp,
    DCOLp,
    DSTp,
    DXp,
    DBp,
    DACp,
    DTOTp,
    SX,
    SBC,
    L: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    HPG: tl.constexpr,
    P: tl.constexpr,
    BS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    TM: tl.constexpr,
    PREC: tl.constexpr,
):
    """The adjoint at source positions ``s`` of one group: ``dB = dCBᵀ·C + Σ_h (X·dst)·decay``,
    ``dX = Mᵀ·dy + (B·decay)·dstᵀ`` per head and ``dAC``'s column terms, the diagonal's summed over the target pass's
    ``TM``-row tiles in order."""
    bc = tl.program_id(2)
    g = tl.program_id(1)
    s0 = tl.program_id(0) * BS
    si = s0 + tl.arange(0, BS)
    op = tl.arange(0, P)
    on = tl.arange(0, N)
    dB = tl.zeros((BS, N), dtype=tl.float32)
    for l0 in range(s0 // BM * BM, L, BM):
        li = l0 + tl.arange(0, BM)
        # Only the lower triangle is written; the strict upper one is never read.
        dcb = tl.load(DCBp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :])
        dcb = tl.where(si[None, :] <= li[:, None], dcb, 0.0)
        Cl = tl.load(Cp + (bc * L + li[:, None]) * SBC + g * N + on[None, :]).to(tl.float32)
        dB += tl.dot(tl.trans(dcb), Cl, input_precision=PREC)
    for q in range(HPG):
        h = g * HPG + q
        acu_s = tl.load(ACp + bc * (H * L) + h * L + si)
        dX = tl.zeros((BS, P), dtype=tl.float32)
        for l0 in range(s0 // BM * BM, L, BM):
            li = l0 + tl.arange(0, BM)
            acu_l = tl.load(ACp + bc * (H * L) + h * L + li)
            Lm = tl.where(si[None, :] <= li[:, None], libdevice.exp(acu_l[:, None] - acu_s[None, :]), 0.0)
            M = tl.load(Gsp + bc * (G * L * L) + g * (L * L) + li[:, None] * L + si[None, :]) * Lm
            dy_l = tl.load(DYp + bc * (L * H * P) + li[:, None] * (H * P) + h * P + op[None, :]).to(tl.float32)
            dX += tl.dot(tl.trans(M), dy_l, input_precision=PREC)
        dA = tl.zeros((BS,), dtype=tl.float32)
        for t in range(s0 // TM, L // TM):
            dA -= tl.load(DCOLp + ((bc * H + h) * (L // TM) + t) * L + si, mask=si < (t + 1) * TM, other=0.0)
        dec = libdevice.exp(tl.load(TOTp + bc * H + h) - acu_s)
        dBd = tl.zeros((BS, N), dtype=tl.float32)
        for k0 in range(0, P, BK):
            ki = k0 + tl.arange(0, BK)
            Dk = tl.load(DSTp + bc * (H * P * N) + h * P * N + ki[:, None] * N + on[None, :])
            dBd += tl.dot(_load_x(Hp, SX, DTp, bc, si, h, ki, L, H, P), Dk, input_precision=PREC)
        for k0 in range(0, N, BK):
            ki = k0 + tl.arange(0, BK)
            Bk = tl.load(Bp + (bc * L + si[:, None]) * SBC + g * N + ki[None, :]).to(tl.float32)
            Dk = tl.load(DSTp + bc * (H * P * N) + h * P * N + op[:, None] * N + ki[None, :])
            dX += tl.dot(Bk * dec[:, None], tl.trans(Dk), input_precision=PREC)
        Bs = tl.load(Bp + (bc * L + si[:, None]) * SBC + g * N + on[None, :]).to(tl.float32)
        dBd = dBd * dec[:, None]
        dB += dBd
        t = tl.sum(dBd * Bs, axis=1)
        tl.atomic_add(DTOTp + bc * H + h, tl.sum(t, axis=0), sem="relaxed")
        tl.store(DACp + bc * (H * L) + h * L + si, dA - t)
        tl.store(DXp + bc * (L * H * P) + si[:, None] * (H * P) + h * P + op[None, :], dX)
    tl.store(DBp + bc * (L * G * N) + g * N + si[:, None] * (G * N) + on[None, :], dB.to(DBp.dtype.element_ty))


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
def _tail_kernel(
    dXp, Hdp, SX, DTPp, Ap, DYp, Dp, ADP, DDTp, DHp, ROWS, P: tl.constexpr, H: tl.constexpr, BR: tl.constexpr
):
    """The backward tail's ``dX``-consuming part over ``BR`` (token, head) rows: ``d_dt`` and ``d_hidden`` share the
    read of ``dX``."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    ok = rows < ROWS
    h = rows % H
    up = tl.arange(0, P)
    at = rows[:, None] * P + up[None, :]
    dx = tl.load(dXp + at, mask=ok[:, None]).to(tl.float32)
    hd = tl.load(Hdp + (rows // H)[:, None] * SX + h[:, None] * P + up[None, :], mask=ok[:, None]).to(tl.float32)
    dtp = tl.load(DTPp + rows, mask=ok).to(tl.float32)
    a = tl.load(Ap + h, mask=ok).to(tl.float32)
    adt = tl.load(ADP + rows, mask=ok).to(tl.float32)
    tl.store(DDTp + rows, tl.sum(dx * hd, axis=1) + adt * a, mask=ok)
    d = tl.load(Dp + h, mask=ok).to(tl.float32)
    dy = tl.load(DYp + at, mask=ok[:, None]).to(tl.float32)
    tl.store(DHp + at, (dx * dtp[:, None] + d[:, None] * dy).to(DHp.dtype.element_ty), mask=ok[:, None])


def _token_strided(x: torch.Tensor) -> torch.Tensor:
    """``x`` ``[b, L, heads, width]`` as the kernels address it, each token's row dense at a stride of its own; a view
    of the conv output (``hidden``, ``B``, ``C``) passes through uncopied."""
    b, L, heads, width = x.shape
    if x.stride(3) == 1 and x.stride(2) == width and (b == 1 or x.stride(0) == L * x.stride(1)):
        return x
    return x.contiguous()


def _prepare(hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit):
    """The discretization and the chunk-layout tensors both directions share; ``hidden``, ``B`` and ``C`` keep their
    dtype, and the kernels form ``X = hidden·dt`` as they read it."""
    b, L, H, P = hidden.shape
    G = B.shape[2]
    N = B.shape[3]
    Cs = L // chunk_size
    dtp = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dtp = F.softplus(dtp)
    dtp = torch.clamp(dtp, dt_limit[0], dt_limit[1]).float().contiguous()
    adt = (A[None, None, :] * dtp).float()
    AC = adt.reshape(b, Cs, chunk_size, H).permute(0, 1, 3, 2).cumsum(-1).contiguous()
    TOT = AC[..., -1].contiguous()
    Bm, Cm = _token_strided(B), _token_strided(C)
    if Bm.stride(1) != Cm.stride(1):  # the kernels take one token stride for both
        Bm, Cm = B.contiguous(), C.contiguous()
    return b, H, P, G, N, Cs, dtp, AC, TOT, _token_strided(hidden), Bm, Cm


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
    b, H, P, G, N, Cs, dtp, AC, TOT, Hd, Bm, Cm = _prepare(
        hidden, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit
    )
    HPG = H // G
    dev = hidden.device
    launch = launch_configs(dev)
    prec = _dot_precision(hidden)
    YD = torch.empty((b, Cs, chunk_size, H, P), dtype=torch.float32, device=dev)
    Gs = torch.empty((b, Cs, G, chunk_size, chunk_size), dtype=torch.float32, device=dev)
    ST = torch.empty((b, Cs, H, P, N), dtype=torch.float32, device=dev)
    # The chunk sits on the slowest grid axis, so blocks running together share its G, B, C and dy in L2.
    _chunkstate_kernel[(H, b * Cs)](
        Bm,
        AC,
        TOT,
        Hd,
        dtp,
        ST,
        SX=Hd.stride(1),
        SBC=Bm.stride(1),
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        PREC=prec,
        **launch["chunkstate"],
    )
    cb = launch["cb"]
    _cb_kernel[(chunk_size // cb["BM"], G, b * Cs)](
        Bm, Cm, Gs, SX=Hd.stride(1), SBC=Bm.stride(1), L=chunk_size, N=N, G=G, PREC=prec, **cb
    )
    _intra_kernel[(H, b * Cs)](
        AC,
        Hd,
        dtp,
        YD,
        Gs,
        SX=Hd.stride(1),
        SBC=Bm.stride(1),
        L=chunk_size,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        PREC=prec,
        **launch["intra"],
    )
    states = torch.empty_like(ST)
    state = _state_launch(launch["state"], P, N)
    _state_kernel[(b * H, (P // state["BP"]) * (N // state["BN"]))](ST, TOT, states, Cs=Cs, H=H, P=P, N=N, **state)
    OUT = torch.empty_like(YD)
    Qs = torch.empty_like(YD)
    _off_kernel[(H, b * Cs)](
        Cm,
        states,
        AC,
        Hd,
        YD,
        D,
        OUT,
        Qs,
        SX=Hd.stride(1),
        SBC=Bm.stride(1),
        L=chunk_size,
        N=N,
        H=H,
        G=G,
        HPG=HPG,
        P=P,
        PREC=prec,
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
    b, H, P, G, N, Cs, dtp, AC, TOT, Hd, Bm, Cm = _prepare(
        hidden, dt, A, B, C, chunk_size, D, dt_bias, True, (0.0, float("inf"))
    )
    HPG = H // G
    dev = hidden.device
    launch = launch_configs(dev)
    prec = _dot_precision(hidden)
    DY = dout.contiguous()

    dX = torch.empty((b, Cs, chunk_size, H, P), dtype=torch.float32, device=dev)
    dB = torch.empty((b, Cs, chunk_size, G, N), dtype=B.dtype, device=dev)
    dC = torch.empty_like(dB, dtype=C.dtype)
    dAC = torch.empty((2, b, Cs, H, chunk_size), dtype=torch.float32, device=dev)
    d_D = torch.zeros(H, dtype=torch.float32, device=dev)
    dTOT = torch.zeros((b, Cs, H), dtype=torch.float32, device=dev)
    dstart = torch.empty_like(ST)
    shape = {"SX": Hd.stride(1), "SBC": Bm.stride(1), "L": chunk_size, "N": N, "H": H, "G": G, "HPG": HPG, "P": P}
    shape["PREC"] = prec

    _bwd_off_kernel[(H, b * Cs)](Cm, AC, Hd, DY, dstart, d_D, **shape, **launch["bwd_off"])
    dst = torch.empty_like(ST)
    dst[:, -1].zero_()  # the last chunk's end state feeds no later chunk
    statepass = _state_launch(launch["statepass"], P, N)
    _bwd_statepass_kernel[(b * H, (P // statepass["BP"]) * (N // statepass["BN"]))](
        dstart, ST, start, TOT, dst, dTOT, Cs=Cs, H=H, P=P, N=N, **statepass
    )
    dc = launch["bwd_dc"]
    dCB = torch.empty_like(Gs)
    dcol = torch.empty((b, Cs, H, chunk_size // dc["BM"], chunk_size), dtype=torch.float32, device=dev)
    _bwd_dc_kernel[(chunk_size // dc["BM"], G, b * Cs)](
        Bm, AC, Hd, dtp, DY, Gs, Qs, start, dC, dCB, dcol, dAC[1], **shape, **dc
    )
    dx = launch["bwd_dx"]
    _bwd_dx_kernel[(chunk_size // dx["BS"], G, b * Cs)](
        Bm, Cm, AC, TOT, Hd, dtp, DY, Gs, dCB, dcol, dst, dX, dB, dAC[0], dTOT, TM=dc["BM"], **shape, **dx
    )

    d_adt = dAC.sum(0).flip(-1).cumsum(-1).flip(-1) + dTOT.unsqueeze(-1)
    d_adt_lh = d_adt.permute(0, 1, 3, 2).contiguous()
    d_dt_lh = torch.empty(b, Cs, chunk_size, H, dtype=torch.float32, device=dev)
    # In the input's dtype: one round-to-nearest-even store is the cast autograd would apply to an fp32 gradient.
    d_hidden = torch.empty(b, Cs, chunk_size, H, P, dtype=hidden.dtype, device=dev)
    rows = b * Cs * chunk_size * H
    _tail_kernel[(triton.cdiv(rows, 16),)](
        dX, Hd, Hd.stride(1), dtp, A, DY, D, d_adt_lh, d_dt_lh, d_hidden, rows, P=P, H=H, BR=16
    )
    d_dt = d_dt_lh.reshape(b, -1, H)
    d_A = (d_adt_lh * dtp.reshape(b, Cs, chunk_size, H)).sum(dim=(0, 1, 2))
    d_dtpre = d_dt * torch.sigmoid((dt + dt_bias.to(dt.dtype)).float())
    d_hidden = d_hidden.reshape(b, -1, H, P)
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
