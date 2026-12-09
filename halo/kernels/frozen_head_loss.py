"""Chunked cross-entropy with optional logit softcapping for frozen output embeddings: compacts out ignored rows
before the vocabulary GEMMs, computes ``dHidden`` in-place in the forward with no fp32 logits buffer, and returns
exact token entropy alongside loss and argmax predictions."""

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


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "n_valid_total"])
def _softcap_ce_inplace_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    preds_ptr,
    entropies_ptr,
    n_rows,
    vocab_size,
    n_valid_total,
    softcap,
    ignore_index,
    COMPUTE_GRAD: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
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
        if COMPUTE_ENTROPY:
            tl.store(entropies_ptr + row, 0.0)
        if COMPUTE_GRAD:
            zeros = tl.zeros([BLOCK_V], dtype=tl.float32)
            for v0 in range(0, vocab_size, BLOCK_V):
                offs_v = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs_v, zeros, mask=offs_v < vocab_size)
        return

    if (target < 0) | (target >= vocab_size):
        tl.store(losses_ptr + row, float("nan"))
        tl.store(preds_ptr + row, -1)
        if COMPUTE_ENTROPY:
            tl.store(entropies_ptr + row, float("nan"))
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
        # Use != -inf (not > -inf) so leading all--inf tiles scale safely while non-target NaNs propagate like F.cross_entropy.
        scale_prev = tl.where(new_m != float("-inf"), tl.exp(m - new_m), 0.0)
        l_sum = l_sum * scale_prev + tl.sum(tl.where(v_mask & (z != float("-inf")), tl.exp(z - new_m), 0.0), axis=0)
        m = new_m

        blk_arg = tl.argmax(z, axis=0)
        better = blk_max > best_val
        best_idx = tl.where(better, v0 + blk_arg, best_idx)
        best_val = tl.where(better, blk_max, best_val)

        target_val += tl.sum(tl.where(offs_v == target, z, 0.0), axis=0)

    if l_sum == 0.0:
        # Wholly -inf row: match F.cross_entropy (NaN loss, NaN entropy, all-NaN logit gradients).
        tl.store(losses_ptr + row, float("nan"))
        tl.store(preds_ptr + row, 0)
        if COMPUTE_ENTROPY:
            tl.store(entropies_ptr + row, float("nan"))
        if COMPUTE_GRAD:
            nans = tl.full([BLOCK_V], float("nan"), dtype=tl.float32)
            for v0 in range(0, vocab_size, BLOCK_V):
                offs_v = v0 + tl.arange(0, BLOCK_V)
                tl.store(row_ptr + offs_v, nans, mask=offs_v < vocab_size)
        return

    lse_shifted = tl.log(l_sum)
    tl.store(losses_ptr + row, lse_shifted + (m - target_val))
    tl.store(preds_ptr + row, best_idx.to(tl.int64))

    if (not COMPUTE_GRAD) and (not COMPUTE_ENTROPY):
        return

    inv_l = 1.0 / l_sum
    grad_scale = 1.0 / tl.maximum(n_valid_total, 1).to(tl.float32) if SCALE_BY_VALID else 1.0

    ent_dot = 0.0
    for v0 in range(0, vocab_size, BLOCK_V):
        offs_v = v0 + tl.arange(0, BLOCK_V)
        v_mask = offs_v < vocab_size
        raw = tl.load(row_ptr + offs_v, mask=v_mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = tanh(raw / softcap)
            z = softcap * t
            deriv = 1.0 - t * t
        else:
            z = raw
            deriv = 1.0
        z_valid = v_mask & (z != float("-inf"))
        z_shifted = tl.where(z_valid, z - m, float("-inf"))
        p = tl.where(z_valid, tl.exp(z_shifted) * inv_l, 0.0)
        if COMPUTE_ENTROPY:
            ent_dot += tl.sum(tl.where((p != 0.0) & z_valid, p * z_shifted, 0.0), axis=0)
        if COMPUTE_GRAD:
            is_tgt = tl.where(offs_v == target, 1.0, 0.0)
            tl.store(row_ptr + offs_v, (p - is_tgt) * deriv * grad_scale, mask=v_mask)

    if COMPUTE_ENTROPY:
        tl.store(entropies_ptr + row, lse_shifted - ent_dot)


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
        compute_entropy: bool,
        precomputed_valid_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows = hidden.shape[0]
        vocab_size = weight.shape[0]
        compute_grad = ctx.needs_input_grad[0]
        ctx.n_rows = n_rows
        if n_rows == 0:
            zero_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            zero_ent = torch.zeros((), device=hidden.device, dtype=torch.float32)
            preds = torch.empty((0,), device=hidden.device, dtype=torch.long)
            ctx.save_for_backward(torch.empty_like(hidden) if compute_grad else None, None)
            ctx.mark_non_differentiable(preds, zero_ent)
            return zero_loss, preds, zero_ent

        targets_c = targets.contiguous()
        if precomputed_valid_idx is not None:
            valid_idx = precomputed_valid_idx
        else:
            # One compacting sync drops ignored prompt tokens before 200k-wide lm_head GEMMs (saving ~20% GEMM FLOPs).
            valid_idx = torch.nonzero(targets_c != ignore_index, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            zero_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
            zero_ent = torch.zeros((), device=hidden.device, dtype=torch.float32)
            preds = torch.full((n_rows,), -1, device=hidden.device, dtype=torch.long)
            ctx.save_for_backward(torch.zeros_like(hidden) if compute_grad else None, None)
            ctx.mark_non_differentiable(preds, zero_ent)
            return zero_loss, preds, zero_ent

        compacted = n_valid < n_rows
        h_work = hidden.index_select(0, valid_idx) if compacted else hidden
        t_work = targets_c.index_select(0, valid_idx) if compacted else targets_c

        is_mean = reduction == "mean"
        has_softcap = softcap is not None and softcap > 0.0
        softcap_val = float(softcap) if has_softcap else 0.0

        losses = torch.empty((n_valid,), device=hidden.device, dtype=torch.float32)
        preds_work = torch.empty((n_valid,), device=hidden.device, dtype=torch.long)
        entropies = torch.empty((n_valid,), device=hidden.device, dtype=torch.float32) if compute_entropy else losses
        dhidden_work = torch.empty_like(h_work) if compute_grad else None

        chunk = _chunk_rows(vocab_size, hidden.element_size())
        block_v = 4096 if vocab_size >= 4096 else max(64, triton.next_power_of_2(vocab_size))

        # Run chunk GEMMs outside autocast so fp32 hidden+weight never hit a mixed-dtype torch.mm(out=...) error.
        with torch.autocast(hidden.device.type, enabled=False):
            for start in range(0, n_valid, chunk):
                end = min(start + chunk, n_valid)
                logits = F.linear(h_work[start:end], weight, bias)
                if not logits.is_contiguous():
                    logits = logits.contiguous()
                c_rows = end - start
                _softcap_ce_inplace_kernel[(c_rows,)](
                    logits,
                    t_work[start:end],
                    losses[start:end],
                    preds_work[start:end],
                    entropies[start:end],
                    c_rows,
                    vocab_size,
                    n_valid,
                    softcap_val,
                    ignore_index,
                    COMPUTE_GRAD=compute_grad,
                    COMPUTE_ENTROPY=compute_entropy,
                    HAS_SOFTCAP=has_softcap,
                    SCALE_BY_VALID=is_mean,
                    BLOCK_V=block_v,
                    num_warps=8,
                )
                if compute_grad:
                    torch.mm(logits, weight, out=dhidden_work[start:end])
                del logits

        total_loss = losses.sum()
        if is_mean:
            total_loss = total_loss / float(n_valid)
        mean_entropy = (
            entropies.sum() / float(n_valid)
            if compute_entropy
            else torch.zeros((), device=hidden.device, dtype=torch.float32)
        )
        if compacted:
            preds = torch.full((n_rows,), -1, device=hidden.device, dtype=torch.long)
            preds.index_copy_(0, valid_idx, preds_work)
        else:
            preds = preds_work

        ctx.save_for_backward(
            dhidden_work if compute_grad else None, valid_idx if (compute_grad and compacted) else None
        )
        ctx.mark_non_differentiable(preds, mean_entropy)
        return total_loss, preds, mean_entropy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_preds, _grad_entropy):
        dhidden_work, valid_idx = ctx.saved_tensors
        if dhidden_work is None:
            return None, None, None, None, None, None, None, None, None
        scaled = (dhidden_work.float() * grad_loss.float()).to(dhidden_work.dtype)
        if valid_idx is not None:
            dhidden = torch.zeros((ctx.n_rows, scaled.shape[1]), device=scaled.device, dtype=scaled.dtype)
            dhidden.index_copy_(0, valid_idx, scaled)
        else:
            dhidden = scaled
        return dhidden, None, None, None, None, None, None, None, None


def _supports_frozen_head_ce_autocast(device: torch.device) -> bool:
    if torch.is_autocast_enabled(device.type):
        return torch.get_autocast_dtype(device.type) in (torch.bfloat16, torch.float32)
    return True


def supports_frozen_head_ce_operands(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, reduction: str
) -> bool:
    """Whether :func:`frozen_head_chunked_ce` accepts these operands under the active CUDA autocast dtype."""
    return (
        hidden.is_cuda
        and hidden.dtype in (torch.bfloat16, torch.float32)
        and weight.dtype == hidden.dtype
        and targets.dtype == torch.long
        and reduction in ("mean", "sum")
        and _supports_frozen_head_ce_autocast(hidden.device)
    )


def frozen_head_chunked_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    softcap: float | None = None,
    reduction: str = "mean",
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_entropy: bool = False,
    valid_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunked cross-entropy over a frozen output embedding, returning ``(fp32 loss, predicted_tokens)`` or
    ``(fp32 loss, predicted_tokens, fp32 mean_entropy)`` when ``return_entropy=True``."""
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
    if targets.dtype != torch.long:
        raise ValueError(
            f"frozen_head_chunked_ce requires int64 targets matching F.cross_entropy, got {targets.dtype}"
        )
    if hidden.dtype not in (torch.bfloat16, torch.float32) or weight.dtype != hidden.dtype:
        raise ValueError(
            f"frozen_head_chunked_ce supports matching bf16/fp32 hidden and weight, got {hidden.dtype}/{weight.dtype}"
        )
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != weight.shape[0] or bias.device != hidden.device):
        raise ValueError(f"frozen_head_chunked_ce invalid bias shape/device: {tuple(bias.shape)} on {bias.device}")
    if reduction not in ("mean", "sum"):
        raise ValueError(f"frozen_head_chunked_ce supports reduction 'mean' or 'sum', got {reduction!r}")
    h_in, w_in, b_in = hidden, weight, bias
    if not _supports_frozen_head_ce_autocast(hidden.device):
        ac_dtype = torch.get_autocast_dtype(hidden.device.type)
        raise ValueError(
            f"frozen_head_chunked_ce does not support {ac_dtype} autocast; disable autocast or use bfloat16."
        )
    if (
        torch.is_autocast_enabled(hidden.device.type)
        and hidden.dtype == torch.float32
        and torch.get_autocast_dtype(hidden.device.type) == torch.bfloat16
    ):
        # Match stock nn.Linear under bf16 autocast by projecting in bf16 (autograd casts dhidden back to fp32).
        h_in = hidden.to(torch.bfloat16)
        w_in = weight.to(torch.bfloat16)
        b_in = None if bias is None else bias.to(torch.bfloat16)
    loss, preds, entropy = _FrozenHeadChunkedCE.apply(
        h_in.contiguous(),
        w_in.detach(),
        None if b_in is None else b_in.detach(),
        targets,
        softcap,
        reduction,
        ignore_index,
        return_entropy,
        valid_idx,
    )
    return (loss, preds, entropy) if return_entropy else (loss, preds)


def warm_frozen_head_loss_kernels(
    device: torch.device, dtype: torch.dtype, hidden_size: int, vocab_size: int, softcap: float | None
) -> None:
    """Compile the frozen-head chunked CE kernel at load so step 1 compiles nothing."""
    if device.type != "cuda" or vocab_size <= 0 or dtype not in (torch.bfloat16, torch.float32):
        return
    warm_vocab = 4096 if vocab_size >= 4096 else vocab_size
    with torch.enable_grad():
        h = torch.zeros((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        h_nograd = h.detach()
        w = torch.zeros((warm_vocab, hidden_size), device=device, dtype=dtype)
        t = torch.zeros((4,), device=device, dtype=torch.long)
        for ret_ent in (False, True):
            for reduction in ("mean", "sum"):
                out = frozen_head_chunked_ce(h, w, t, softcap=softcap, reduction=reduction, return_entropy=ret_ent)
                torch.autograd.grad(out[0], (h,))
            with torch.no_grad():
                for reduction in ("mean", "sum"):
                    frozen_head_chunked_ce(
                        h_nograd, w, t, softcap=softcap, reduction=reduction, return_entropy=ret_ent
                    )
