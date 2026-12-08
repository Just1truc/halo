"""A linear whose output an activation checkpoint's recompute replays from the original pass, so a checkpointed layer
runs the GEMM once per step instead of twice; its backward is the linear's own."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm import replay_budget_ok
from halo.models.gradient_checkpointing import active_recompute_scope


def recompute_replay_enabled() -> bool:
    """Whether checkpoint recomputes replay first-pass results (``HALO_RECOMPUTE_REPLAY``, default on)."""
    return env_flag("HALO_RECOMPUTE_REPLAY", True)


class _ReplayedLinearFunction(Function):
    """``F.linear``'s autograd with the forward output given: the gradients run the products aten's addmm backward
    runs on the flattened rows."""

    @staticmethod
    def forward(ctx, x, weight, bias, output):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return output

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        rows = grad_output.reshape(-1, grad_output.shape[-1])
        grad_x = rows.mm(weight).view(x.shape) if ctx.needs_input_grad[0] else None
        # In the weight's own row-major layout, so autograd accumulates it without a copy.
        grad_weight = rows.t().mm(x.reshape(-1, x.shape[-1])) if ctx.needs_input_grad[1] else None
        grad_bias = rows.sum(0) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return grad_x, grad_weight, grad_bias, None


class ReplayedLinear(nn.Linear):
    """``nn.Linear`` whose original no-grad pass under a recompute scope keeps its output in the scope's slot while
    it fits the replay budget, and whose recompute returns it."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scope = active_recompute_scope()
        if scope is None or not scope.grad_enabled or torch.is_autocast_enabled() or not recompute_replay_enabled():
            return F.linear(x, self.weight, self.bias)
        slot = scope.slot(self, "output")
        if scope.is_recompute:
            cached = slot.get("output")
            if cached is None:
                return F.linear(x, self.weight, self.bias)
            if cached._version != slot["version"]:
                raise RuntimeError(
                    f"{type(self).__name__}: the original pass's output was modified in place after it was cached, "
                    f"so replaying it would feed the backward a different value. Set HALO_RECOMPUTE_REPLAY=0."
                )
            return _ReplayedLinearFunction.apply(x, self.weight, self.bias, cached)
        output = F.linear(x, self.weight, self.bias)
        if (
            output.is_cuda
            and not torch.is_grad_enabled()
            and replay_budget_ok(output.device, output.numel() * output.element_size())
        ):
            slot["output"], slot["version"] = output, output._version
        return output


def apply_replayed_linear(module: nn.Module) -> None:
    """Give a plain ``nn.Linear`` the replayed forward; its parameters, state-dict keys and initialization stay."""
    if type(module) is nn.Linear:
        module.__class__ = ReplayedLinear
