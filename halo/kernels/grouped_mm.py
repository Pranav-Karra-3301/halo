"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import functools
import logging
from importlib import import_module

import torch
import torch.nn.functional as F
from torch.autograd import Function

logger = logging.getLogger(__name__)

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


@functools.lru_cache(maxsize=1)
def _short_group_backend():
    """Resolve the optional QuACK interface once when the first eligible bank warms up."""
    try:
        interface = import_module("quack.gemm_interface")
        return interface.GemmConfig, interface.gemm_tuned.fn
    except (ImportError, AttributeError) as exc:
        logger.warning("QuACK unavailable, keeping native grouped GEMM (%s)", exc)
        return None


# Short, irregular experts use a 128-row block. Large groups retain the native grouped GEMM.
def _short_group_mm(a, b, offs):
    if (
        offs is None
        or a.ndim != 2
        or b.ndim != 3
        or not a.is_cuda
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or a.device != b.device
        or offs.device != a.device
        or offs.ndim != 1
        or offs.dtype != torch.int32
        or not offs.is_contiguous()
        or offs.numel() != b.shape[0]
        or a.shape[0] == 0
        or a.shape[0] > 128 * b.shape[0]
        or a.shape[1] != b.shape[1]
        or min(b.shape[1:]) < 512
        or b.shape[1] % 64
        or b.shape[2] % 64
        or not a.is_contiguous()
        or not (b.is_contiguous() or b.mT.is_contiguous())
        or torch.compiler.is_compiling()
        or torch.cuda.get_device_capability(a.device) != (10, 0)
        or a.device.index != torch.cuda.current_device()
        or a.storage_offset() % 8
        or b.storage_offset() % 8
    ):
        return F.grouped_mm(a, b, offs=offs)
    backend = _short_group_backend()
    if backend is None:
        return F.grouped_mm(a, b, offs=offs)
    config_type, gemm = backend
    # Both implementations use BF16 operands, FP32 accumulation and BF16 output.
    # Quack needs a leading zero ahead of torch's cumulative group ends.
    cu = F.pad(offs, (1, 0))
    out = a.new_empty((a.shape[0], b.shape[2]))
    # A wide bank with enough independent groups can share the 128-row tile
    # across a pair of CTAs. Small banks retain their single-CTA tile.
    if b.shape[0] >= 64 and min(b.shape[1:]) >= 1024:
        config = config_type(
            tile_m=128,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            pingpong=False,
            is_dynamic_persistent=True,
            device_capacity=10,
        )
    else:
        config = config_type(tile_m=128, tile_n=192, cluster_m=1, cluster_n=1, device_capacity=10)
    gemm(a, b, out, cu_seqlens_m=cu, config=config)
    return out


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        needs_a, needs_b = mat_a.requires_grad, mat_b.requires_grad
        ctx.save_for_backward(
            mat_a if needs_b else None,
            mat_b if needs_a else None,
            offs if (needs_a or needs_b) else None,
        )
        if not needs_b:
            return _short_group_mm(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        if not ctx.needs_input_grad[1] and ctx.needs_input_grad[0] and grad_output.is_contiguous():
            return _short_group_mm(grad_output, mat_b.transpose(-2, -1), offs), None, None
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
