"""Toolkit patches for OVH AI's Olala (``model_type: olala``), a Mamba-3 hybrid MoE. The remote modeling file falls back
to a per-expert Python loop for the MoE expert FFN and to a pure-torch Mamba-3 chunk scan when ``scattermoe`` and
``mamba_ssm`` are absent, which Halo's images are: the loop becomes a grouped-GEMM path on Halo's sync-free histogram,
and the scan is compiled. Set ``HALO_OLALA_PATCHES=0`` to leave both remote fallbacks in place. Idempotent."""

from __future__ import annotations

import inspect
import logging
from types import ModuleType

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.histogram import sync_free_bincount
from halo.model_loading.remote_code import register_remote_class_hook

logger = logging.getLogger(__name__)

_ENABLED = "HALO_OLALA_PATCHES"
_PATCHED = "_halo_grouped_experts"
_FORWARD_PARAMETERS = ("self", "x", "expert_p", "expert_idxs")


def _relu_squared(hidden: torch.Tensor) -> torch.Tensor:
    """Olala's expert activation, the lambda the remote file passes to ``TorchMoEMLP``."""
    return F.relu(hidden).square()


def _grouped_experts(self, x: torch.Tensor, expert_p: torch.Tensor, expert_idxs: torch.Tensor) -> torch.Tensor:
    """``y[t] = sum_k p[t, k] * W_out[e] @ act(W_in[e] @ x[t])`` with ``e = idx[t, k]``, as ``TorchMoEMLP`` computes it:
    rows sorted by expert, one grouped GEMM per projection, and one weighted scatter-add into fp32. The loop and its
    ``bincount(...).tolist()`` host read are gone, so the layer no longer syncs on its expert counts."""
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    top_k = expert_idxs.shape[-1]
    flat = expert_idxs.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    token_of = order // top_k
    gate = expert_p.reshape(-1)[order].float()
    counts = sync_free_bincount(flat, self.num_experts, dtype=torch.int64)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    activation = self.activation or _relu_squared
    hidden = activation(F.grouped_mm(x[token_of], self.experts.weight.transpose(1, 2).to(x.dtype), offs=offs))
    routed = F.grouped_mm(hidden, self.output_experts.weight.transpose(1, 2).to(x.dtype), offs=offs)
    out = torch.zeros(x.shape[0], x.shape[-1], device=x.device, dtype=torch.float32)
    out.index_add_(0, token_of, routed.float() * gate[:, None])
    return out.to(x.dtype).view(*shape[:-1], x.shape[-1])


def _patch_scan(module: ModuleType) -> None:
    """Compile the remote pure-torch Mamba-3 scan, which the wrapper runs when ``mamba_ssm``'s chunk kernel is absent.
    Its whole-sequence loop is unrolled into one graph, so the per-chunk launches collapse; ``mamba_ssm``'s own kernel,
    when it imported, is never touched."""
    if getattr(module, "_mamba3_mimo", "missing") is None and hasattr(module, "_mamba3_mimo_torch"):
        module._mamba3_mimo = torch.compile(module._mamba3_mimo_torch, dynamic=False)
        logger.info("Olala: the Mamba-3 chunk scan the remote file falls back to is compiled")


def _patch_moe_experts(module: ModuleType) -> None:
    """Replace ``TorchMoEMLP.forward`` on the remote module that defines it, refusing one whose signature moved, and
    compile the Mamba-3 fallback scan. A module already patched is left alone, and ``HALO_OLALA_PATCHES=0`` leaves the
    remote fallbacks untouched."""
    if not env_flag(_ENABLED, True):
        return
    patch_experts = getattr(module, "TorchMoEMLP", None)
    if patch_experts is not None and not getattr(patch_experts, _PATCHED, False):
        parameters = tuple(inspect.signature(patch_experts.forward).parameters)
        if parameters[: len(_FORWARD_PARAMETERS)] != _FORWARD_PARAMETERS:
            raise RuntimeError(
                f"Olala's TorchMoEMLP.forward takes {parameters}, not {_FORWARD_PARAMETERS}: the remote modeling file "
                f"moved, so the grouped-GEMM expert path cannot take its place"
            )
        patch_experts.forward = _grouped_experts
        setattr(patch_experts, _PATCHED, True)
        logger.info("Olala: grouped-GEMM MoE experts take the per-expert fallback loop's place")
    _patch_scan(module)


def apply_olala_patches() -> None:
    """Idempotent: register the remote-module hook that patches the MoE block and the Mamba-3 scan."""
    register_remote_class_hook(_patch_moe_experts)
