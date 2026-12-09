"""Zero-host-sync chunked Triton linear cross-entropy with optional hidden scale, logit scale, tanh softcap,
vocabulary cut, bias, top-1 accuracy, Shannon entropy, and active-row compaction for completion-only SFT."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# Default row chunk size keeping peak chunked logits bounded (~1.2 GiB at 152k vocab in bf16).
DEFAULT_HEAD_CHUNK_ROWS = 4096
_TARGET_CHUNK_ELEMENTS = 1024 * 1024 * 1024

_FUSED_HEAD_CE_ENABLED = env_flag("HALO_FUSED_SFT_HEAD_LOSS", True)


def fused_head_ce_enabled() -> bool:
    return _FUSED_HEAD_CE_ENABLED


def resolve_head_chunk_rows(n_rows: int, vocab_size: int) -> int:
    max_rows = max(64, _TARGET_CHUNK_ELEMENTS // max(vocab_size, 1))
    # Round down to a multiple of 64 for tensor-core alignment when above 64.
    if max_rows >= 64:
        max_rows = (max_rows // 64) * 64
    return min(n_rows, min(DEFAULT_HEAD_CHUNK_ROWS, max_rows))


@triton.jit(do_not_specialize=["n_rows", "vocab_size", "logit_scale", "softcap"])
def _softcap_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    losses_ptr,
    correct_ptr,
    entropy_ptr,
    n_rows,
    vocab_size,
    stride_row,
    logit_scale,
    softcap,
    IGNORE_INDEX: tl.constexpr,
    HAS_LOGIT_SCALE: tl.constexpr,
    HAS_SOFTCAP: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
    COMPUTE_ACCURACY: tl.constexpr,
    COMPUTE_ENTROPY: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """One program per token row: pass 1 computes online log-sum-exp, target logit and optional argmax; pass 2 writes
    ``d(ce_sum) / d(raw_logit)`` in place into ``logits_ptr`` and accumulates exact Shannon entropy in registers."""
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return

    target = tl.load(targets_ptr + row).to(tl.int64)
    row_base = logits_ptr + row * stride_row

    if target == IGNORE_INDEX:
        tl.store(losses_ptr + row, 0.0)
        if COMPUTE_ACCURACY:
            tl.store(correct_ptr + row, 0.0)
        if COMPUTE_ENTROPY:
            tl.store(entropy_ptr + row, 0.0)
        if COMPUTE_GRAD:
            zeros = tl.zeros((BLOCK_V,), dtype=logits_ptr.dtype.element_ty)
            for v0 in range(0, vocab_size, BLOCK_V):
                cols = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
                tl.store(row_base + cols, zeros, mask=cols < vocab_size)
        return

    inv_softcap = 1.0 / softcap if HAS_SOFTCAP else 1.0
    m = -float("inf")
    l_sum = 0.0
    target_val = 0.0
    best_val = -float("inf")
    best_idx = tl.full((), -1, dtype=tl.int64)

    for v0 in range(0, vocab_size, BLOCK_V):
        cols = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
        mask = cols < vocab_size
        raw = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        z = raw * logit_scale if HAS_LOGIT_SCALE else raw
        if HAS_SOFTCAP:
            z = softcap * tanh(z * inv_softcap)
        z_masked = tl.where(mask, z, -float("inf"))

        block_max = tl.max(z_masked, axis=0)
        new_m = tl.maximum(m, block_max)
        l_sum = l_sum * tl.exp(m - new_m) + tl.sum(tl.where(mask, tl.exp(z_masked - new_m), 0.0), axis=0)
        m = new_m

        if target >= v0 and target < v0 + BLOCK_V:
            target_val = tl.sum(tl.where(cols == target, z, 0.0), axis=0)

        if COMPUTE_ACCURACY:
            # First-index tie break matches torch.argmax on equal values.
            block_arg = tl.argmax(z_masked, axis=0).to(tl.int64) + v0
            is_better = block_max > best_val
            best_val = tl.where(is_better, block_max, best_val)
            best_idx = tl.where(is_better, block_arg, best_idx)

    lse = m + tl.log(l_sum)
    tl.store(losses_ptr + row, lse - target_val)
    if COMPUTE_ACCURACY:
        tl.store(correct_ptr + row, tl.where(best_idx == target, 1.0, 0.0))

    if COMPUTE_GRAD or COMPUTE_ENTROPY:
        ent_acc = 0.0
        for v0 in range(0, vocab_size, BLOCK_V):
            cols = (v0 + tl.arange(0, BLOCK_V)).to(tl.int64)
            mask = cols < vocab_size
            raw = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
            scaled = raw * logit_scale if HAS_LOGIT_SCALE else raw
            if HAS_SOFTCAP:
                t = tanh(scaled * inv_softcap)
                z = softcap * t
                dz_dscaled = 1.0 - t * t
            else:
                z = scaled
                dz_dscaled = 1.0
            log_prob = z - lse
            prob = tl.exp(log_prob)
            if COMPUTE_ENTROPY:
                ent_acc += tl.sum(tl.where(mask, -prob * log_prob, 0.0), axis=0)
            if COMPUTE_GRAD:
                grad_z = prob - tl.where(cols == target, 1.0, 0.0)
                grad_raw = grad_z * dz_dscaled
                if HAS_LOGIT_SCALE:
                    grad_raw = grad_raw * logit_scale
                tl.store(row_base + cols, grad_raw.to(logits_ptr.dtype.element_ty), mask=mask)
        if COMPUTE_ENTROPY:
            tl.store(entropy_ptr + row, ent_acc)


def _choose_block_v(vocab_size: int) -> tuple[int, int]:
    if vocab_size >= 32768:
        return 4096, 8
    if vocab_size >= 8192:
        return 2048, 8
    return triton.next_power_of_2(max(vocab_size, 128)), 4


def warm_head_cross_entropy_kernel(
    device: torch.device,
    dtype: torch.dtype,
    vocab_size: int,
    *,
    has_logit_scale: bool,
    has_softcap: bool,
    compute_accuracy: bool = True,
    compute_entropy: bool = True,
) -> None:
    """Compile the chunked softcap+CE+entropy Triton kernel once at trainer setup so step 1 compiles nothing."""
    block_v, num_warps = _choose_block_v(vocab_size)
    n_rows = 4
    logits = torch.zeros((n_rows, vocab_size), device=device, dtype=dtype)
    targets = torch.zeros((n_rows,), device=device, dtype=torch.long)
    row_losses = torch.empty((n_rows,), device=device, dtype=torch.float32)
    row_correct = torch.empty((n_rows,), device=device, dtype=torch.float32)
    row_entropy = torch.empty((n_rows,), device=device, dtype=torch.float32)
    _softcap_ce_fwd_bwd_kernel[(n_rows,)](
        logits,
        targets,
        row_losses,
        row_correct,
        row_entropy,
        n_rows,
        vocab_size,
        logits.stride(0),
        1.0,
        30.0 if has_softcap else 1.0,
        IGNORE_INDEX=LABEL_IGNORE_INDEX,
        HAS_LOGIT_SCALE=has_logit_scale,
        HAS_SOFTCAP=has_softcap,
        COMPUTE_GRAD=True,
        COMPUTE_ACCURACY=compute_accuracy,
        COMPUTE_ENTROPY=compute_entropy,
        BLOCK_V=block_v,
        num_warps=num_warps,
    )


class _FusedChunkedHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        targets: torch.Tensor,
        valid_indices: torch.Tensor | None,
        hidden_scale: float | None,
        logit_scale: float | None,
        softcap: float | None,
        compute_accuracy: bool,
        compute_entropy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_rows, hidden_dim = hidden.shape
        vocab_size = weight.shape[0]
        device = hidden.device
        dtype = weight.dtype

        n_active = n_rows if valid_indices is None else int(valid_indices.numel())
        if n_rows == 0 or n_active == 0:
            loss_zero = torch.zeros((), device=device, dtype=torch.float32)
            acc_zero = torch.zeros((), device=device, dtype=torch.float32)
            ent_zero = torch.zeros((), device=device, dtype=torch.float32)
            ctx.save_for_backward(
                torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(weight) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(bias) if (bias is not None and ctx.needs_input_grad[2]) else None,
            )
            ctx.mark_non_differentiable(acc_zero, ent_zero)
            return loss_zero, acc_zero, ent_zero

        need_dhidden = ctx.needs_input_grad[0]
        need_dweight = ctx.needs_input_grad[1]
        need_dbias = bias is not None and ctx.needs_input_grad[2]
        need_any_grad = need_dhidden or need_dweight or need_dbias

        if need_dhidden:
            dhidden = (
                torch.zeros((n_rows, hidden_dim), device=device, dtype=hidden.dtype)
                if valid_indices is not None
                else torch.empty((n_rows, hidden_dim), device=device, dtype=hidden.dtype)
            )
        else:
            dhidden = None
        dweight = torch.zeros_like(weight, dtype=torch.float32) if need_dweight else None
        dbias = torch.zeros_like(bias, dtype=torch.float32) if need_dbias else None

        chunk_rows = resolve_head_chunk_rows(n_active, vocab_size)
        block_v, num_warps = _choose_block_v(vocab_size)
        has_logit_scale = logit_scale is not None
        has_softcap = softcap is not None
        logit_scale_f = 1.0 if logit_scale is None else float(logit_scale)
        softcap_f = 1.0 if softcap is None else float(softcap)

        loss_total = torch.zeros((), device=device, dtype=torch.float32)
        correct_total = torch.zeros((), device=device, dtype=torch.float32)
        entropy_total = torch.zeros((), device=device, dtype=torch.float32)
        row_losses = torch.empty((chunk_rows,), device=device, dtype=torch.float32)
        row_correct = (
            torch.empty((chunk_rows,), device=device, dtype=torch.float32) if compute_accuracy else row_losses
        )
        row_entropy = (
            torch.empty((chunk_rows,), device=device, dtype=torch.float32) if compute_entropy else row_losses
        )
        logits_buf = torch.empty((chunk_rows, vocab_size), device=device, dtype=dtype) if bias is None else None
        dhidden_chunk = (
            torch.empty((chunk_rows, hidden_dim), device=device, dtype=dtype)
            if (need_dhidden and valid_indices is not None)
            else None
        )
        weight_t = weight.t()

        for start in range(0, n_active, chunk_rows):
            end = min(start + chunk_rows, n_active)
            rows_c = end - start
            if valid_indices is not None:
                idx_c = valid_indices[start:end]
                h_c = hidden.index_select(0, idx_c)
                t_c = targets.index_select(0, idx_c)
            else:
                idx_c = None
                h_c = hidden[start:end]
                t_c = targets[start:end]
            if hidden_scale is not None:
                h_c = h_c * hidden_scale
            if h_c.dtype != dtype:
                h_c = h_c.to(dtype)

            if logits_buf is not None:
                logits_c = logits_buf[:rows_c]
                torch.mm(h_c, weight_t, out=logits_c)
            else:
                logits_c = F.linear(h_c, weight, bias)

            _softcap_ce_fwd_bwd_kernel[(rows_c,)](
                logits_c,
                t_c,
                row_losses,
                row_correct,
                row_entropy,
                rows_c,
                vocab_size,
                logits_c.stride(0),
                logit_scale_f,
                softcap_f,
                IGNORE_INDEX=LABEL_IGNORE_INDEX,
                HAS_LOGIT_SCALE=has_logit_scale,
                HAS_SOFTCAP=has_softcap,
                COMPUTE_GRAD=need_any_grad,
                COMPUTE_ACCURACY=compute_accuracy,
                COMPUTE_ENTROPY=compute_entropy,
                BLOCK_V=block_v,
                num_warps=num_warps,
            )
            loss_total = loss_total + row_losses[:rows_c].sum()
            if compute_accuracy:
                correct_total = correct_total + row_correct[:rows_c].sum()
            if compute_entropy:
                entropy_total = entropy_total + row_entropy[:rows_c].sum()

            if need_dhidden:
                if idx_c is not None:
                    d_c = dhidden_chunk[:rows_c]
                    torch.mm(logits_c, weight, out=d_c)
                    if hidden_scale is not None:
                        d_c.mul_(hidden_scale)
                    dhidden.index_copy_(0, idx_c, d_c.to(hidden.dtype) if d_c.dtype != hidden.dtype else d_c)
                elif hidden.dtype == dtype:
                    torch.mm(logits_c, weight, out=dhidden[start:end])
                    if hidden_scale is not None:
                        dhidden[start:end].mul_(hidden_scale)
                else:
                    d_c = torch.mm(logits_c, weight)
                    if hidden_scale is not None:
                        d_c.mul_(hidden_scale)
                    dhidden[start:end].copy_(d_c.to(hidden.dtype))
            if need_dweight:
                dweight.add_(torch.mm(logits_c.t(), h_c).float())
            if need_dbias:
                dbias.add_(logits_c.sum(dim=0, dtype=torch.float32))
            if logits_buf is None:
                del logits_c

        del logits_buf, dhidden_chunk
        dweight_out = dweight.to(weight.dtype) if dweight is not None else None
        dbias_out = dbias.to(bias.dtype) if dbias is not None else None
        ctx.save_for_backward(dhidden, dweight_out, dbias_out)
        ctx.mark_non_differentiable(correct_total, entropy_total)
        return loss_total, correct_total, entropy_total

    @staticmethod
    def backward(
        ctx, grad_loss_sum: torch.Tensor, _grad_correct: torch.Tensor | None, _grad_entropy: torch.Tensor | None
    ):
        dhidden, dweight, dbias = ctx.saved_tensors
        scale = grad_loss_sum.to(torch.float32)
        if dhidden is not None:
            dhidden = (dhidden.float() * scale).to(dhidden.dtype)
        if dweight is not None:
            dweight = (dweight.float() * scale).to(dweight.dtype)
        if dbias is not None:
            dbias = (dbias.float() * scale).to(dbias.dtype)
        return dhidden, dweight, dbias, None, None, None, None, None, None, None


def fused_chunked_head_ce_sum(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    targets: torch.Tensor,
    *,
    valid_indices: torch.Tensor | None = None,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    softcap: float | None = None,
    vocab_size: int | None = None,
    frozen_head: bool = False,
    compute_accuracy: bool = True,
    compute_entropy: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(ce_sum_fp32, correct_count_fp32, entropy_sum_fp32)`` over ``hidden [N, H]`` and ``targets [N]``."""
    if vocab_size is not None:
        weight = weight[:vocab_size]
        if bias is not None:
            bias = bias[:vocab_size]
    if frozen_head:
        weight = weight.detach()
        bias = None if bias is None else bias.detach()
    if not hidden.is_contiguous():
        hidden = hidden.contiguous()
    if not targets.is_contiguous():
        targets = targets.contiguous()
    if valid_indices is not None and not valid_indices.is_contiguous():
        valid_indices = valid_indices.contiguous()
    return _FusedChunkedHeadCE.apply(
        hidden,
        weight,
        bias,
        targets,
        valid_indices,
        hidden_scale,
        logit_scale,
        softcap,
        compute_accuracy,
        compute_entropy,
    )
