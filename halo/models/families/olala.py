"""Toolkit patches for OVH AI's Olala (``model_type: olala``), a Mamba-3 hybrid MoE. The remote modeling file falls back
to a per-expert Python loop for the MoE expert FFN and to a pure-torch Mamba-3 chunk scan when ``scattermoe`` and
``mamba_ssm`` are absent, which Halo's images are. The loop becomes a grouped-GEMM path on Halo's sync-free histogram,
the scan is compiled, and the three device-to-host reads the dense forward takes (an expert-count ``bincount``, a
``cu_seqlens.tolist()``, and two host-built ``cu_seqlens`` tensors) are removed so capture is possible. Set
``HALO_OLALA_PATCHES=0`` to leave every remote fallback in place. Idempotent."""

from __future__ import annotations

import functools
import inspect
import logging
from types import ModuleType

import torch
import torch.nn.functional as F
from transformers.modeling_utils import PreTrainedModel

from halo.env import env_flag, env_int
from halo.kernels.histogram import sync_free_bincount
from halo.model_loading.remote_code import register_remote_class_hook

logger = logging.getLogger(__name__)

_ENABLED = "HALO_OLALA_PATCHES"
_PATCHED = "_halo_grouped_experts"
_FORWARD_PARAMETERS = ("self", "x", "expert_p", "expert_idxs")
_MOE_FORWARD_PARAMETERS = ("self", "x")
# Per-expert row cap for the padded batched-GEMM expert path; a batch whose busiest expert exceeds it falls back to
# F.grouped_mm, whose tiny per-expert groups are far slower but have no padding bound.
_MAX_PADDED_ROWS = 2048
# Set once a model's gradient checkpointing is turned on: the padded expert path's batch-dependent shapes cannot
# survive a recompute (the router shifts a row, so the padded width differs by one), so it falls back to grouped_mm.
_CHECKPOINTING = {"on": False}


def _relu_squared(hidden: torch.Tensor) -> torch.Tensor:
    """Olala's expert activation, the lambda the remote file passes to ``TorchMoEMLP``."""
    return F.relu(hidden).square()


def _grouped_experts(self, x: torch.Tensor, expert_p: torch.Tensor, expert_idxs: torch.Tensor) -> torch.Tensor:
    """``y[t] = sum_k p[t, k] * W_out[e] @ act(W_in[e] @ x[t])`` with ``e = idx[t, k]``, as ``TorchMoEMLP`` computes it,
    with the rows sorted by expert and one weighted scatter-add into fp32.

    The experts are evaluated as one batched GEMM over per-expert padded blocks, not ``F.grouped_mm``: with 256 experts
    and six rows each the groups are a few dozen rows, where the batched GEMM runs ~9x faster than grouped_mm's
    per-group kernels even after padding every expert to the busiest one. A batch whose busiest expert is past
    :data:`_MAX_PADDED_ROWS` falls back to ``F.grouped_mm``, and so does a run under gradient checkpointing, whose
    recompute rejects the padded path's batch-dependent shapes."""
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    top_k = expert_idxs.shape[-1]
    flat = expert_idxs.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    token_of = order // top_k
    gate = expert_p.reshape(-1)[order].float()
    counts = sync_free_bincount(flat, self.num_experts, dtype=torch.int64)
    activation = self.activation or _relu_squared
    w_in = self.experts.weight.transpose(1, 2).to(x.dtype)
    w_out = self.output_experts.weight.transpose(1, 2).to(x.dtype)
    rows = x[token_of]
    widest = int(counts.max())
    if widest > _MAX_PADDED_ROWS or (_CHECKPOINTING["on"] and not env_flag("HALO_OLALA_PADDED_CKPT", False)):
        offs = torch.cumsum(counts, 0).to(torch.int32)
        hidden = activation(F.grouped_mm(rows, w_in, offs=offs))
        routed = F.grouped_mm(hidden, w_out, offs=offs)
    else:
        # Scatter each row into its expert's padded block in place. Gathering rows[index] instead would put a bf16
        # gather here whose backward is a bf16 atomic scatter into every source row -- one of the step's most
        # expensive kernels; the in-place scatter's backward is a plain gather. A padded slot keeps token 0 with a
        # zero weight, so it adds nothing.
        starts = torch.cumsum(counts, 0) - counts
        expert = flat[order]  # (N,) the expert of each sorted row
        rank = torch.arange(rows.shape[0], device=x.device) - starts[expert]
        total = self.num_experts * widest
        slot = expert * widest + rank  # (N,) each row's slot in the padded block
        padded = x.new_zeros(self.num_experts, widest, x.shape[-1])
        padded.view(-1, x.shape[-1])[slot] = rows
        hidden = activation(torch.bmm(padded, w_in))
        routed = torch.bmm(hidden, w_out)
        slot_token = torch.zeros(total, dtype=torch.int64, device=x.device)
        slot_gate = torch.zeros(total, dtype=torch.float32, device=x.device)
        slot_token[slot] = token_of
        slot_gate[slot] = gate
        token_of, gate = slot_token, slot_gate
    out = torch.zeros(x.shape[0], x.shape[-1], device=x.device, dtype=torch.float32)
    out.index_add_(0, token_of, routed.reshape(-1, routed.shape[-1]).float() * gate[:, None])
    return out.to(x.dtype).view(*shape[:-1], x.shape[-1])


def _moe_forward(self, x: torch.Tensor) -> torch.Tensor:
    """``OlalaMoE.forward`` verbatim, with the training-time expert count taken by Halo's sync-free histogram instead of
    ``torch.bincount(...).to(device)``, which reads the largest index back to the host and copies the result up."""
    bs, slen, dim = x.shape
    input_dtype = x.dtype
    x = x.view(-1, dim)

    logits = torch.matmul(x.float(), self.moe_gate.weight.float().t())
    scores = torch.sigmoid(logits.float()).type_as(logits)
    scores_for_routing = scores + self.expert_bias.float()
    _, top_indices = torch.topk(scores_for_routing, k=self.config.moe_num_active_experts, dim=1)
    scores = torch.gather(scores, dim=1, index=top_indices).type_as(logits)
    probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if self.config.moe_num_active_experts > 1 else scores
    probs = probs * self.config.moe_routed_scaling_factor
    probs = probs.to(input_dtype)

    if self.training:
        with torch.no_grad():
            idx = top_indices.reshape(-1)
            tpe = sync_free_bincount(idx, self.config.moe_num_routed_experts, dtype=self.tokens_per_expert.dtype)
            self.tokens_per_expert.add_(tpe)

    x0 = x
    if self.config.moe_routed_input_dim:
        x0 = self.down_proj(x).to(x.dtype)
    out_experts = self.experts(x0, probs, top_indices)
    if self.config.moe_routed_input_dim:
        out_experts = self.up_proj(out_experts).to(out_experts.dtype)
    out = None
    if self.shared_experts is not None:
        out = self.shared_experts(x)
        if self.config.moe_shared_expert_gate:
            logits = self.shared_gate(x)
            scores = torch.sigmoid(logits.float()).type_as(logits)
            out = out * scores
    if out is None:
        return out_experts.reshape(bs, slen, dim)
    return (out + out_experts).reshape(bs, slen, dim)


def _pack_cu_seqlens(module: ModuleType) -> None:
    """``_pack_cu_seqlens`` builds its single-document offsets as ``torch.tensor([0, seqlen], device=...)``, a
    host-to-device copy on every mixer forward; ``torch.arange`` builds the same ``[0, seqlen]`` on the device."""
    original = getattr(module, "_pack_cu_seqlens", None)
    if original is None:
        return

    def packed(cu_seqlens, batch, seqlen, device, _inner=original):
        if cu_seqlens is None:
            inner = torch.arange(2, dtype=torch.int32, device=device) * seqlen
        else:
            inner = cu_seqlens.to(device=device, dtype=torch.int32).flatten()
        if batch == 1:
            return inner.contiguous()
        offsets = torch.arange(batch, device=device, dtype=torch.int32) * seqlen
        return torch.cat(
            [
                (inner[:-1].unsqueeze(0) + offsets.unsqueeze(1)).reshape(-1),
                torch.full((1,), batch * seqlen, dtype=torch.int32, device=device),
            ]
        )

    module._pack_cu_seqlens = packed


def _patch_packed_cu_seqlens(module: ModuleType) -> None:
    """``_packed_doc_cu_seqlens`` finds document boundaries with ``(position_ids[0] == 0).nonzero()``, a data-dependent
    host read the model forward takes on every batch-1 step. It cannot run inside a capture, and a single-document row
    -- the only shape a graph holds -- needs no boundaries, so under capture it answers dense."""
    original = getattr(module, "_packed_doc_cu_seqlens", None)
    if original is None:
        return

    def packed(position_ids, device, _original=original):
        if torch.cuda.is_current_stream_capturing():
            return None, None
        return _original(position_ids, device)

    module._packed_doc_cu_seqlens = packed


def _patch_scan(module: ModuleType) -> None:
    """Compile the remote pure-torch Mamba-3 scan, which the wrapper runs when ``mamba_ssm``'s chunk kernel is absent.
    Its whole-sequence loop is unrolled into one graph, so the per-chunk launches collapse. ``HALO_OLALA_CHUNK`` sets the
    chunk length the loop steps by: a longer chunk is fewer, larger einsums, trading intra-chunk work for launch count.
    64 is the fastest here (651 ms at 256 is ~5% better but does not fit memory). A ``cu_seqlens`` that holds a single
    ``[0, S]`` segment (a dense batch-1 row) is dropped before the call, since reading its bounds back with ``tolist``
    would be a device sync inside the graph. ``mamba_ssm``'s own kernel, when it imported, is never touched."""
    reference = getattr(module, "_mamba3_mimo_torch", None)
    if getattr(module, "_mamba3_mimo", "missing") is not None or reference is None:
        return
    block = env_int("HALO_OLALA_CHUNK", 64)
    segment = module._mamba3_mimo_torch_segment if block != 64 else None

    def scan(*args, **kwargs):
        cu_seqlens = kwargs.get("cu_seqlens")
        if cu_seqlens is not None and cu_seqlens.numel() == 2:
            kwargs = {key: value for key, value in kwargs.items() if key != "cu_seqlens"}
        return reference(*args, **kwargs)

    if segment is not None:

        def chunked(*args, **kwargs):
            kwargs.setdefault("block", block)
            return segment(*args, **kwargs)

        module._mamba3_mimo_torch_segment = chunked
    if env_flag("HALO_OLALA_SCAN_COMPILE", True):
        module._mamba3_mimo = torch.compile(scan, dynamic=False)
    logger.info(f"Olala: the Mamba-3 chunk scan is compiled at chunk length {block} with no cu_seqlens host read")


def _install_checkpointing_watch() -> None:
    """Wrap the model's own checkpoint-enabling entry points so :data:`_CHECKPOINTING` reflects the run. transformers
    records the flag on the checkpointed layers, which the expert modules cannot read, and the recompute's router can
    shift a row between experts, so the padded path's width must not depend on the batch."""
    for name in ("gradient_checkpointing_enable", "activation_checkpointing_enable"):
        original = getattr(PreTrainedModel, name, None)
        if original is None or getattr(original, "_halo_olala_watch", False):
            continue

        @functools.wraps(original)
        def enable(self, *args, __original=original, **kwargs):
            _CHECKPOINTING["on"] = True
            return __original(self, *args, **kwargs)

        enable._halo_olala_watch = True
        setattr(PreTrainedModel, name, enable)


def _patch_moe_experts(module: ModuleType) -> None:
    """Replace ``TorchMoEMLP.forward`` and ``OlalaMoE.forward`` on the remote module that defines them, refusing one
    whose signature moved, and compile the Mamba-3 fallback scan. A module already patched is left alone, and
    ``HALO_OLALA_PATCHES=0`` leaves the remote fallbacks untouched."""
    if not env_flag(_ENABLED, True):
        return
    experts = getattr(module, "TorchMoEMLP", None)
    moe = getattr(module, "OlalaMoE", None)
    if experts is not None and not getattr(experts, _PATCHED, False):
        parameters = tuple(inspect.signature(experts.forward).parameters)
        if parameters[: len(_FORWARD_PARAMETERS)] != _FORWARD_PARAMETERS:
            raise RuntimeError(
                f"Olala's TorchMoEMLP.forward takes {parameters}, not {_FORWARD_PARAMETERS}: the remote modeling file "
                f"moved, so the grouped-GEMM expert path cannot take its place"
            )
        experts.forward = _grouped_experts
        setattr(experts, _PATCHED, True)
        logger.info("Olala: grouped-GEMM MoE experts take the per-expert fallback loop's place")
    if (
        moe is not None
        and tuple(inspect.signature(moe.forward).parameters)[: len(_MOE_FORWARD_PARAMETERS)] == _MOE_FORWARD_PARAMETERS
    ):
        moe.forward = _moe_forward
        logger.info("Olala: the MoE forward takes its expert count through the sync-free histogram")
    _pack_cu_seqlens(module)
    _patch_packed_cu_seqlens(module)
    _patch_scan(module)


def apply_olala_patches() -> None:
    """Idempotent: register the remote-module hook that patches the MoE block, the sync-free counts and the scan."""
    if env_flag("HALO_OLALA_DETERMINISTIC", False):
        torch.use_deterministic_algorithms(True)
    _install_checkpointing_watch()
    register_remote_class_hook(_patch_moe_experts)
