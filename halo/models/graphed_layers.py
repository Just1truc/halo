"""CUDA graphs for decoder layers whose training pass holds one shape and syncs no host: a forward and a backward graph
per layer, replayed with the live weights copied in, so a host-bound step stops paying their Python and launches.
Captured after the process's first optimizer step, while the recompute-replay memory budget holds them."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping

import torch
import torch.nn as nn
from torch.autograd import Function
from torch.nn.utils.stateless import _reparametrize_module
from torch.optim.optimizer import register_optimizer_step_post_hook

from halo.env import env_flag
from halo.kernels.grouped_mm import replay_budget_ok
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward

logger = logging.getLogger(__name__)

_GRAPHS_ATTRIBUTE = "_halo_layer_graphs"

# Optimizer state is allocated by the first step, so the memory budget is read only after it.
_optimizer_stepped = False
_step_hook_registered = False
_graph_pool = None
_last_capture_bytes = 0
_captured_layers = 0
_declined = object()


def layer_graphs_enabled() -> bool:
    """Whether eligible layers train through CUDA graphs (``HALO_LAYER_GRAPHS``, default on)."""
    return env_flag("HALO_LAYER_GRAPHS", True)


def is_layer_graphed(layer: nn.Module) -> bool:
    return isinstance(layer.__dict__.get(_GRAPHS_ATTRIBUTE), _LayerGraphs)


def _mark_optimizer_stepped(_optimizer, _args, _kwargs) -> None:
    global _optimizer_stepped
    _optimizer_stepped = True


def _signature(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> tuple:
    mask = None if attention_mask is None else (attention_mask.shape, attention_mask.dtype)
    return hidden_states.shape, hidden_states.dtype, hidden_states.device, mask


class _LayerGraphs:
    """One layer's forward and backward graphs at one input signature and their static buffers. ``busy`` holds from a
    forward replay to its backward: the backward graph reads the activations that replay left in the pool."""

    def __init__(
        self, layer: nn.Module, body: Callable, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None
    ):
        named = list(layer.named_parameters())
        self.signature = _signature(hidden_states, attention_mask)
        self.static_x = hidden_states.detach().clone().requires_grad_(True)
        self.static_mask = None if attention_mask is None else attention_mask.clone()
        self.static_params = [param.detach().clone().requires_grad_(param.requires_grad) for _, param in named]
        self.grad_index = [index for index, param in enumerate(self.static_params) if param.requires_grad]
        targets = [self.static_x, *(self.static_params[index] for index in self.grad_index)]
        weights = {name: param for (name, _), param in zip(named, self.static_params, strict=True)}

        def run() -> torch.Tensor:
            with _reparametrize_module(layer, weights):
                return body(layer, self.static_x, attention_mask=self.static_mask)

        # The warm-up runs on a side stream so the capture sees no lazy initialization (cuBLAS workspaces, autograd).
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.enable_grad():
            for _ in range(2):
                output = run()
                torch.autograd.grad(output, targets, torch.ones_like(output), allow_unused=True)
            del output
        torch.cuda.current_stream().wait_stream(side)
        self.forward_graph = torch.cuda.CUDAGraph()
        with (
            torch.enable_grad(),
            torch.cuda.graph(self.forward_graph, pool=_graph_pool, capture_error_mode="thread_local"),
        ):
            self.static_out = run()
        self.static_grad_out = torch.empty_like(self.static_out)
        self.backward_graph = torch.cuda.CUDAGraph()
        # retain_graph keeps this layer's saved activations out of the pool the other layers' graphs share.
        with torch.cuda.graph(self.backward_graph, pool=_graph_pool, capture_error_mode="thread_local"):
            self.static_grads = torch.autograd.grad(
                self.static_out, targets, self.static_grad_out, retain_graph=True, allow_unused=True
            )
        self.busy = False

    def replay_forward(self, hidden_states, attention_mask, params) -> None:
        with torch.no_grad():
            self.static_x.copy_(hidden_states)
            if self.static_mask is not None:
                self.static_mask.copy_(attention_mask)
            torch._foreach_copy_(self.static_params, list(params))
        self.forward_graph.replay()
        self.busy = True

    def gradients(self, grad_output: torch.Tensor) -> tuple:
        self.static_grad_out.copy_(grad_output)
        self.backward_graph.replay()
        self.busy = False
        grad_x, *param_grads = self.static_grads
        grads: list[torch.Tensor | None] = [None] * len(self.static_params)
        for index, grad in zip(self.grad_index, param_grads, strict=True):
            grads[index] = None if grad is None else grad.clone()
        return (None if grad_x is None else grad_x.clone()), grads


class _GraphedLayerFunction(Function):
    """The layer's autograd node: ``replay`` false reuses the forward a checkpoint's no-grad pass replayed."""

    @staticmethod
    def forward(ctx, graphs: _LayerGraphs, replay: bool, hidden_states, attention_mask, *params):
        if replay:
            graphs.replay_forward(hidden_states, attention_mask, params)
        ctx.graphs = graphs
        return graphs.static_out.clone()

    @staticmethod
    def backward(ctx, grad_output):
        grad_x, grads = ctx.graphs.gradients(grad_output)
        return None, None, grad_x, None, *grads


def _graph_eligible(layer: nn.Module) -> bool:
    """Plain floating parameters only: a tensor subclass (a sharded or quantized weight) runs collectives or casts the
    graph would freeze."""
    return all(
        type(param) is nn.Parameter and type(param.data) is torch.Tensor and param.dtype.is_floating_point
        for param in layer.parameters()
    )


def _capture(layer: nn.Module, body: Callable, hidden_states, attention_mask) -> _LayerGraphs | None:
    global _graph_pool, _last_capture_bytes, _captured_layers
    if not _graph_eligible(layer):
        layer.__dict__[_GRAPHS_ATTRIBUTE] = _declined
        return None
    if not replay_budget_ok(hidden_states.device, _last_capture_bytes):
        logger.info(f"{type(layer).__name__}: the replay memory budget holds no further CUDA graph; it runs eager")
        layer.__dict__[_GRAPHS_ATTRIBUTE] = _declined
        return None
    if _graph_pool is None:
        _graph_pool = torch.cuda.graph_pool_handle()
    before = torch.cuda.memory_allocated(hidden_states.device)
    graphs = _LayerGraphs(layer, body, hidden_states, attention_mask)
    _last_capture_bytes = torch.cuda.memory_allocated(hidden_states.device) - before
    layer.__dict__[_GRAPHS_ATTRIBUTE] = graphs
    if _captured_layers == 0:
        logger.info(f"{type(layer).__name__}: training through CUDA graphs from this step")
    _captured_layers += 1
    return graphs


def _resolve_graphs(layer: nn.Module, body: Callable, hidden_states, attention_mask) -> _LayerGraphs | None:
    """The layer's graphs for this input, captured on its first eligible call after an optimizer step; ``None`` keeps
    the call eager. A layer holds one signature: another shape runs eager rather than capture a second pool."""
    graphs = layer.__dict__.get(_GRAPHS_ATTRIBUTE)
    if graphs is _declined:
        return None
    if graphs is None:
        return _capture(layer, body, hidden_states, attention_mask) if _optimizer_stepped else None
    if graphs.signature != _signature(hidden_states, attention_mask):
        return None
    if graphs.busy:
        logger.warning(
            f"{type(layer).__name__}: a second forward reached the layer before the first one's backward, as a "
            f"pipeline schedule keeping several micro-batches in flight does; one CUDA graph holds one set of "
            f"activations, so this layer runs eager from here on. HALO_LAYER_GRAPHS=0 turns the graphs off."
        )
        layer.__dict__[_GRAPHS_ATTRIBUTE] = _declined
        return None
    return graphs


def graph_layer_forward(owner: type[nn.Module], graphable: Callable[[nn.Module, Mapping], bool]) -> None:
    """Route ``owner``'s training forward through per-layer CUDA graphs on the calls ``graphable(layer, kwargs)``
    admits; the graphed body is the original forward given the hidden states and ``attention_mask`` alone, so
    ``graphable`` must refuse any call carrying another keyword the layer reads. A checkpoint's no-grad pass replays the forward and its
    recompute reuses it, recorded in the recompute scope so both passes take the same path. Idempotent."""
    global _step_hook_registered
    original = owner.forward
    if getattr(original, "_halo_layer_graphs", False):
        return
    if not _step_hook_registered:
        register_optimizer_step_post_hook(_mark_optimizer_stepped)
        _step_hook_registered = True

    @functools.wraps(original)
    def forward(self, hidden_states, *args, **kwargs):
        scope = active_recompute_scope()
        training = self.training and (torch.is_grad_enabled() if scope is None else scope.grad_enabled)
        if not (
            training and not args and hidden_states.is_cuda and layer_graphs_enabled() and graphable(self, kwargs)
        ):
            return original(self, hidden_states, *args, **kwargs)
        attention_mask = kwargs.get("attention_mask")
        slot = None if scope is None else scope.slot(self, "layer_graphs")
        if scope is not None and scope.is_recompute:
            graphs = slot.get("graphs")
            if graphs is None:
                return original(self, hidden_states, *args, **kwargs)
            return _GraphedLayerFunction.apply(graphs, False, hidden_states, attention_mask, *self.parameters())
        graphs = _resolve_graphs(self, original, hidden_states, attention_mask)
        if graphs is None:
            return original(self, hidden_states, *args, **kwargs)
        if slot is not None:
            slot["graphs"] = graphs
        if torch.is_grad_enabled():
            return _GraphedLayerFunction.apply(graphs, True, hidden_states, attention_mask, *self.parameters())
        graphs.replay_forward(hidden_states, attention_mask, self.parameters())
        return graphs.static_out.clone()

    forward._halo_layer_graphs = True
    patch_layer_forward(owner, forward)
