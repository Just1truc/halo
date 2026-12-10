"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires. On Hopper the
bf16 forward and input gradient run QuACK's varlen GEMM, which is faster there and gives the same bits."""

import functools

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag, env_float

# The share of the device's memory a rank's allocation, with the checkpoint-replay caches, may reach before a cacheable
# forward op recomputes instead of replaying. Shared by every replay cache.
REPLAY_MEMORY_FRACTION = 0.45
# The share of that budget an output cheap to recompute (an elementwise pass) may fill. The caches fill in forward
# order, so without it the first layers' cheap outputs would take the room the later layers' GEMM outputs, which save
# several times more recompute per byte, need.
REPLAY_CHEAP_SHARE = 0.5


def replay_budget_ok(device: torch.device, num_bytes: int, *, cheap: bool = False) -> bool:
    """Whether caching ``num_bytes`` more keeps this rank's allocation under ``HALO_RECOMPUTE_REPLAY_FRACTION`` of the
    device, or under ``HALO_RECOMPUTE_REPLAY_CHEAP_SHARE`` of that for a ``cheap`` output. Read at the moment of the
    cache, so the caches bound themselves as the step's activations grow."""
    total = torch.cuda.get_device_properties(device).total_memory
    # torch.cuda.memory_allocated flattens every allocator stat in Python (~40 us); this reads the same counter in ~6.
    allocated = torch._C._cuda_memoryStats(device.index)["allocated_bytes"]["all"]["current"]
    budget = env_float("HALO_RECOMPUTE_REPLAY_FRACTION", REPLAY_MEMORY_FRACTION) * total
    if cheap:
        budget *= env_float("HALO_RECOMPUTE_REPLAY_CHEAP_SHARE", REPLAY_CHEAP_SHARE)
    return allocated + num_bytes <= budget


# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


# Where QuACK's untuned varlen-M GEMM ran the expert forward and input gradient faster than torch's bf16 grouped GEMM
# with identical bits (H200: -13 to -16% at 295k rows). Its varlen-K weight gradient was slower there, so it stays.
_QUACK_GROUPED_CAPABILITIES = frozenset({(9, 0)})


@functools.cache
def _quack_gemm(capability: tuple[int, int]):
    """QuACK's ``gemm`` where it serves the grouped product on ``capability`` (``HALO_QUACK_GROUPED_MM``, default on),
    else ``None``. Untuned only: its autotuner keys on every operand shape and would compile mid-run on each new routed
    row count, while one untuned kernel serves every count."""
    if capability not in _QUACK_GROUPED_CAPABILITIES or not env_flag("HALO_QUACK_GROUPED_MM", True):
        return None
    try:
        from quack.gemm_interface import gemm  # noqa: PLC0415 — optional dependency, pinned by the images
    except ImportError:
        return None
    return functools.partial(gemm, tuned=False)


def _grouped_matmul(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """``F.grouped_mm(mat_a, mat_b, offs=offs)``; a bf16 varlen-M product (rows of ``mat_a`` grouped by the int32 ends
    ``offs``, one ``mat_b`` slice per group) runs QuACK's GEMM where :func:`_quack_gemm` offers it."""
    if (
        offs is not None
        and mat_a.is_cuda
        and mat_a.ndim == 2
        and mat_b.ndim == 3
        and mat_a.dtype == mat_b.dtype == torch.bfloat16
    ):
        gemm = _quack_gemm(torch.cuda.get_device_capability(mat_a.device))
        if gemm is not None:
            return gemm(mat_a, mat_b, cu_seqlens_m=F.pad(offs, (1, 0)))
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _grouped_matmul(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, cached):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return _grouped_matmul(mat_a, mat_b, offs) if cached is None else cached

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None, None


def grouped_mm(mat_a, mat_b, *, offs=None, cached=None):
    """``mat_a @ mat_b`` grouped by ``offs``; ``cached`` replays a stored output of the same operands instead of running
    the kernel, for a checkpoint recompute."""
    return _GroupedMMFunction.apply(mat_a, mat_b, offs, cached)
