"""Chunked cross-entropy with optional logit softcapping for frozen output embeddings: large vocab chunks eliminate
repeated reads of ``lm_head.weight``, compute ``dHidden`` in-place in the forward with no fp32 logits buffer, and avoid
host syncs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Cap transient chunk logits to ~1.6 GiB (4096 rows at 200k bf16 vocab = 1.53 GiB -> 1 chunk for <=4k tokens).
_TARGET_LOGITS_BYTES = 1600 * 1024 * 1024
_MAX_CHUNK_ROWS = 4096
_MIN_CHUNK_ROWS = 256


@triton.jit(do_not_specialize=["n_rows", "vocab_size"])
def _softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    preds_ptr,
    valid_count_ptr,
    n_rows,
    vocab_size,
    softcap,
    ignore_index,
    COMPUTE_GRAD: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    SCALE_BY_VALID: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    target = tl.load(targets_ptr + row)
    row_ptr = logits_ptr + row * vocab_size

    if target == ignore_index:
        tl.store(losses_ptr + row, 0.0)
        tl.store(preds_ptr + row, -1)
        if COMPUTE_GRAD:
            zeros = tl.zeros([BLOCK_V], dtype=tl.float32)
            for v0 in range(0, vocab_size, BLOCK_V):
                offs_v = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs_v, zeros, mask=offs_v < vocab_size)
        return

    if (target < 0) | (target >= vocab_size):
        tl.store(losses_ptr + row, float("nan"))
        tl.store(preds_ptr + row, -1)
        if COMPUTE_GRAD:
            nans = tl.full([BLOCK_V], float("nan"), dtype=tl.float32)
            for v0 in range(0, vocab_size, BLOCK_V):
                offs_v = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs_v, nans, mask=offs_v < vocab_size)
        return

    m = float("-inf")
    l_sum = 0.0
    best_val = float("-inf")
    best_idx = 0
    target_val = 0.0

    for v0 in range(0, vocab_size, BLOCK_V):
        offs_v = v0 + tl.arange(0, BLOCK_V)
        v_mask = offs_v < vocab_size
        raw = tl.load(row_ptr + offs_v, mask=v_mask, other=float("-inf")).to(tl.float32)
        if HAS_SOFTCAP:
            z = tl.where(v_mask, softcap * tanh(raw / softcap), float("-inf"))
        else:
            z = tl.where(v_mask, raw, float("-inf"))
        blk_max = tl.max(z, axis=0)
        new_m = tl.maximum(m, blk_max)
        l_sum = l_sum * tl.exp(m - new_m) + tl.sum(tl.where(v_mask, tl.exp(z - new_m), 0.0), axis=0)
        m = new_m

        blk_arg = tl.argmax(z, axis=0)
        better = blk_max > best_val
        best_idx = tl.where(better, v0 + blk_arg, best_idx)
        best_val = tl.where(better, blk_max, best_val)

        target_val += tl.sum(tl.where(offs_v == target, z, 0.0), axis=0)

    tl.store(losses_ptr + row, (tl.log(l_sum) + m) - target_val)
    tl.store(preds_ptr + row, best_idx.to(tl.int64))

    if not COMPUTE_GRAD:
        return

    inv_l = 1.0 / l_sum
    if SCALE_BY_VALID:
        vc = tl.maximum(tl.load(valid_count_ptr), 1)
        grad_scale = 1.0 / vc.to(tl.float32)
    else:
        grad_scale = 1.0

    for v0 in range(0, vocab_size, BLOCK_V):
        offs_v = v0 + tl.arange(0, BLOCK_V)
        v_mask = offs_v < vocab_size
        raw = tl.load(row_ptr + offs_v, mask=v_mask, other=0.0).to(tl.float32)
        is_tgt = tl.where(offs_v == target, 1.0, 0.0)
        if HAS_SOFTCAP:
            t = tanh(raw / softcap)
            p = tl.exp(softcap * t - m) * inv_l
            draw = (p - is_tgt) * (1.0 - t * t) * grad_scale
        else:
            p = tl.exp(raw - m) * inv_l
            draw = (p - is_tgt) * grad_scale
        tl.store(row_ptr + offs_v, draw, mask=v_mask)


def _chunk_rows(vocab_size: int, elem_bytes: int) -> int:
    rows = _TARGET_LOGITS_BYTES // max(1, vocab_size * elem_bytes)
    rows = max(_MIN_CHUNK_ROWS, min(_MAX_CHUNK_ROWS, (rows // 64) * 64 or _MIN_CHUNK_ROWS))
    return rows


class _FrozenHeadChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        softcap: float | None,
        reduction: str,
        ignore_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_rows = hidden.shape[0]
        vocab_size = weight.shape[0]
        if n_rows == 0:
            loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            preds = torch.empty((0,), device=hidden.device, dtype=torch.long)
            ctx.save_for_backward(torch.empty_like(hidden) if ctx.needs_input_grad[0] else None)
            ctx.mark_non_differentiable(preds)
            return loss, preds

        compute_grad = ctx.needs_input_grad[0]
        is_mean = reduction == "mean"
        has_softcap = softcap is not None and softcap > 0.0
        softcap_val = float(softcap) if has_softcap else 0.0

        targets_c = targets.contiguous()
        valid_count = (targets_c != ignore_index).sum()
        losses = torch.empty((n_rows,), device=hidden.device, dtype=torch.float32)
        preds = torch.empty((n_rows,), device=hidden.device, dtype=torch.long)
        dhidden = torch.empty_like(hidden) if compute_grad else None

        chunk = _chunk_rows(vocab_size, hidden.element_size())
        block_v = 4096 if vocab_size >= 4096 else max(64, triton.next_power_of_2(vocab_size))

        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            h_chunk = hidden[start:end]
            logits = F.linear(h_chunk, weight, bias)
            if not logits.is_contiguous():
                logits = logits.contiguous()
            c_rows = end - start
            _softcap_ce_inplace_kernel[(c_rows,)](
                logits,
                targets_c[start:end],
                losses[start:end],
                preds[start:end],
                valid_count,
                c_rows,
                vocab_size,
                softcap_val,
                ignore_index,
                COMPUTE_GRAD=compute_grad,
                HAS_SOFTCAP=has_softcap,
                SCALE_BY_VALID=is_mean,
                BLOCK_V=block_v,
                num_warps=8,
            )
            if compute_grad:
                torch.mm(logits, weight, out=dhidden[start:end])
            del logits

        total_loss = losses.sum()
        if is_mean:
            total_loss = total_loss / valid_count.clamp(min=1).to(torch.float32)
        ctx.save_for_backward(dhidden if compute_grad else None)
        ctx.mark_non_differentiable(preds)
        return total_loss, preds

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_preds):
        (dhidden,) = ctx.saved_tensors
        if dhidden is None:
            return None, None, None, None, None, None, None
        return dhidden * grad_loss.to(dhidden.dtype), None, None, None, None, None, None


def frozen_head_chunked_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    softcap: float | None = None,
    reduction: str = "mean",
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked cross-entropy over a frozen output embedding, returning ``(fp32 loss, predicted_tokens)``."""
    if hidden.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(
            f"frozen_head_chunked_ce expects 2D hidden/weight and 1D targets, got "
            f"{tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if targets.shape[0] != hidden.shape[0] or weight.shape[1] != hidden.shape[1]:
        raise ValueError(
            f"frozen_head_chunked_ce shape mismatch: hidden={tuple(hidden.shape)}, "
            f"weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
        )
    if not hidden.is_cuda or weight.device != hidden.device or targets.device != hidden.device:
        raise ValueError("frozen_head_chunked_ce requires hidden, weight and targets on the same CUDA device")
    if hidden.dtype not in (torch.bfloat16, torch.float32) or weight.dtype != hidden.dtype:
        raise ValueError(
            f"frozen_head_chunked_ce supports matching bf16/fp32 hidden and weight, got {hidden.dtype}/{weight.dtype}"
        )
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0] or bias.device != hidden.device):
        raise ValueError(f"frozen_head_chunked_ce invalid bias shape/device: {tuple(bias.shape)} on {bias.device}")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"frozen_head_chunked_ce supports reduction 'mean' or 'sum', got {reduction!r}")
    return _FrozenHeadChunkedCE.apply(
        hidden.contiguous(),
        weight.detach(),
        None if bias is None else bias.detach(),
        targets,
        softcap,
        reduction,
        ignore_index,
    )


def warm_frozen_head_loss_kernels(
    device: torch.device, dtype: torch.dtype, hidden_size: int, vocab_size: int, softcap: float | None
) -> None:
    """Compile the frozen-head chunked CE kernel at load so step 1 compiles nothing."""
    if device.type != "cuda" or vocab_size < 4096:
        return
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        h = torch.zeros((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((4096, hidden_size), device=device, dtype=dtype)
        t = torch.zeros((4,), device=device, dtype=torch.long)
        for reduction in ("mean", "sum"):
            loss, _ = frozen_head_chunked_ce(h, w, t, softcap=softcap, reduction=reduction)
            torch.autograd.grad(loss, (h,))
        with torch.no_grad():
            for reduction in ("mean", "sum"):
                frozen_head_chunked_ce(h, w, t, softcap=softcap, reduction=reduction)
