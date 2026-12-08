"""First-pass outputs an activation checkpoint's recompute replays instead of recomputing, for ops whose backward
reads only their inputs: dense projections and the fused relu2. Each keeps its own op's backward."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm import replay_budget_ok
from halo.kernels.relu_squared import ReluSquared, relu_squared_of_output, relu_squared_supports
from halo.models.gradient_checkpointing import active_recompute_scope


def recompute_replay_enabled() -> bool:
    """Whether checkpoint recomputes replay first-pass results (``HALO_RECOMPUTE_REPLAY``, default on)."""
    return env_flag("HALO_RECOMPUTE_REPLAY", True)


def _replay(owner: object, compute: Callable[[], torch.Tensor], replay: Callable[[torch.Tensor], torch.Tensor]):
    """``compute()``, except under a training recompute scope: its original no-grad pass keeps the output in
    ``owner``'s slot while it fits the replay budget, and the recompute hands that output to ``replay``."""
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled or not recompute_replay_enabled():
        return compute()
    slot = scope.slot(owner, "output")
    if scope.is_recompute:
        cached = slot.get("output")
        if cached is None:
            return compute()
        if cached._version != slot["version"]:
            raise RuntimeError(
                f"{type(owner).__name__}: the original pass's output was modified in place after it was cached, "
                f"so replaying it would feed the backward a different value. Set HALO_RECOMPUTE_REPLAY=0."
            )
        return replay(cached)
    output = compute()
    if (
        output.is_cuda
        and not torch.is_grad_enabled()
        and replay_budget_ok(output.device, output.numel() * output.element_size())
    ):
        slot["output"], slot["version"] = output, output._version
    return output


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


def replay_linear(
    owner: object, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """``F.linear(x, weight, bias)`` outside autocast, replayed from the original pass inside a recompute scope."""
    return _replay(
        owner,
        lambda: F.linear(x, weight, bias),
        lambda output: _ReplayedLinearFunction.apply(x, weight, bias, output),
    )


class ReplayedLinear(nn.Linear):
    """``nn.Linear`` whose checkpoint recompute replays its original pass's output."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Autocast casts the operands F.linear sees, which the replay's backward would not.
        if torch.is_autocast_enabled():
            return F.linear(x, self.weight, self.bias)
        return replay_linear(self, x, self.weight, self.bias)


class ReplayedReluSquared(ReluSquared):
    """The fused relu2 whose checkpoint recompute replays its original pass's output."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not relu_squared_supports(x):
            return super().forward(x)
        return _replay(
            self, lambda: super(ReplayedReluSquared, self).forward(x), lambda y: relu_squared_of_output(x, y)
        )


def apply_replayed_linear(module: nn.Module) -> None:
    """Give a plain ``nn.Linear`` the replayed forward; its parameters, state-dict keys and initialization stay."""
    if type(module) is nn.Linear:
        module.__class__ = ReplayedLinear
