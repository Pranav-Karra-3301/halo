"""Fused Triton kernels for Inkling 2's ``BlockAttentionResidual`` and ``MessageAttentionResidual``: unweighted RMSNorm,
query scoring, softmax and weighted mixing over separate bf16/fp32 inputs in one pass, saving only compact statistics."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_MAX_BLOCKS = 16
_MAX_QUERIES = 8


def _as_3d_blocks(tensor: torch.Tensor, n_tokens: int, m_blocks: int, hidden: int) -> torch.Tensor:
    if m_blocks == 0:
        return tensor.reshape(n_tokens, 0, hidden)
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    try:
        return tensor.view(n_tokens, m_blocks, hidden)
    except RuntimeError:
        return tensor.contiguous().view(n_tokens, m_blocks, hidden)


def _as_2d_tokens(tensor: torch.Tensor, n_tokens: int, hidden: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    try:
        return tensor.view(n_tokens, hidden)
    except RuntimeError:
        return tensor.contiguous().view(n_tokens, hidden)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_q1_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    inv_rms_ptr,
    scores_ptr,
    weights_ptr,
    n_tokens,
    m_total,
    hidden,
    stride_bn,
    stride_bm,
    stride_pn,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    m_b = m_total - 1
    offs_m = tl.arange(0, M_PAD)
    mask_m = offs_m < m_total
    is_part = offs_m == m_b
    is_blk = offs_m < m_b

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot_xq = tl.zeros([M_PAD], dtype=tl.float32)

    b_base = n * stride_bn + offs_m[:, None] * stride_bm
    p_base = n * stride_pn

    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        q_vec = tl.load(query_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x * x, axis=1)
        dot_xq += tl.sum(x * q_vec[None, :], axis=1)

    inv_rms = tl.rsqrt(sum_sq / hidden + eps)
    scores = dot_xq * (inv_rms * scale)
    scores_masked = tl.where(mask_m, scores, float("-inf"))
    max_s = tl.max(scores_masked, axis=0)
    exp_s = tl.where(mask_m, tl.exp(scores_masked - max_s), 0.0)
    weights = exp_s / tl.sum(exp_s, axis=0)

    stat_base = n * m_total + offs_m
    tl.store(inv_rms_ptr + stat_base, inv_rms, mask=mask_m)
    tl.store(scores_ptr + stat_base, scores, mask=mask_m)
    tl.store(weights_ptr + stat_base, weights, mask=mask_m)

    w_scaled = tl.where(mask_m, weights * inv_rms, 0.0)
    out_base = n * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        out = tl.sum(w_scaled[:, None] * x, axis=0)
        tl.store(out_ptr + out_base + offs_h, out, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_qm_fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    inv_rms_ptr,
    scores_ptr,
    weights_ptr,
    n_tokens,
    m_total,
    q_count,
    hidden,
    stride_bn,
    stride_bm,
    stride_pn,
    stride_qq,
    eps,
    scale,
    M_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    m_b = m_total - 1
    offs_m = tl.arange(0, M_PAD)
    offs_q = tl.arange(0, Q_PAD)
    mask_m = offs_m < m_total
    mask_q = offs_q < q_count
    is_part = offs_m == m_b
    is_blk = offs_m < m_b

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot_xq = tl.zeros([M_PAD, Q_PAD], dtype=tl.float32)

    b_base = n * stride_bn + offs_m[:, None] * stride_bm
    p_base = n * stride_pn
    q_base = offs_q[:, None] * stride_qq

    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        q_mat = tl.load(query_ptr + q_base + offs_h[None, :], mask=mask_q[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        sum_sq += tl.sum(x * x, axis=1)
        dot_xq += tl.sum(x[:, None, :] * q_mat[None, :, :], axis=2)

    inv_rms = tl.rsqrt(sum_sq / hidden + eps)
    scores = dot_xq * (inv_rms[:, None] * scale)
    scores_masked = tl.where(mask_m[:, None], scores, float("-inf"))
    max_s = tl.max(scores_masked, axis=0)
    exp_s = tl.where(mask_m[:, None], tl.exp(scores_masked - max_s[None, :]), 0.0)
    weights = exp_s / tl.sum(exp_s, axis=0)[None, :]

    tl.store(inv_rms_ptr + n * m_total + offs_m, inv_rms, mask=mask_m)
    mq_idx = (n * m_total + offs_m[:, None]) * q_count + offs_q[None, :]
    mq_mask = mask_m[:, None] & mask_q[None, :]
    tl.store(scores_ptr + mq_idx, scores, mask=mq_mask)
    tl.store(weights_ptr + mq_idx, weights, mask=mq_mask)

    w_scaled = tl.where(mq_mask, weights * inv_rms[:, None], 0.0)
    out_base = (n * q_count + offs_q[:, None]) * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        out = tl.sum(w_scaled[:, :, None] * x[:, None, :], axis=0)
        tl.store(out_ptr + out_base + offs_h[None, :], out, mask=mask_q[:, None] & mask_h[None, :])


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_q1_bwd_dx_kernel(
    dy_ptr,
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    scores_ptr,
    weights_ptr,
    dblock_ptr,
    dpartial_ptr,
    ds_ptr,
    n_tokens,
    m_total,
    hidden,
    stride_bn,
    stride_bm,
    stride_pn,
    stride_dyn,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SAVE_DS: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    m_b = m_total - 1
    offs_m = tl.arange(0, M_PAD)
    mask_m = offs_m < m_total
    is_part = offs_m == m_b
    is_blk = offs_m < m_b

    stat_base = n * m_total + offs_m
    inv_rms = tl.load(inv_rms_ptr + stat_base, mask=mask_m, other=0.0)
    scores = tl.load(scores_ptr + stat_base, mask=mask_m, other=0.0)
    weights = tl.load(weights_ptr + stat_base, mask=mask_m, other=0.0)

    b_base = n * stride_bn + offs_m[:, None] * stride_bm
    p_base = n * stride_pn
    dy_base = n * stride_dyn

    dot_dy_x = tl.zeros([M_PAD], dtype=tl.float32)
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        dy = tl.load(dy_ptr + dy_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        dot_dy_x += tl.sum(x * dy[None, :], axis=1)

    dw = tl.where(mask_m, dot_dy_x * inv_rms, 0.0)
    w_dot_dw = tl.sum(weights * dw, axis=0)
    ds = tl.where(mask_m, weights * (dw - w_dot_dw), 0.0)
    c_m = (weights * dw + ds * scores) / hidden
    if SAVE_DS:
        tl.store(ds_ptr + stat_base, ds, mask=mask_m)

    db_base = (n * m_b + offs_m[:, None]) * hidden
    dp_base = n * hidden
    c_inv = c_m * inv_rms
    ds_scale = ds * scale
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        dy = tl.load(dy_ptr + dy_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        q_vec = tl.load(query_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        du = weights[:, None] * dy[None, :] + ds_scale[:, None] * q_vec[None, :]
        dx = inv_rms[:, None] * (du - c_inv[:, None] * x)
        tl.store(dblock_ptr + db_base + offs_h[None, :], dx, mask=is_blk[:, None] & mask_h[None, :])
        dx_part = tl.sum(tl.where(is_part[:, None], dx, 0.0), axis=0)
        tl.store(dpartial_ptr + dp_base + offs_h, dx_part, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens"])
def _attn_res_qm_bwd_dx_kernel(
    dy_ptr,
    block_ptr,
    partial_ptr,
    query_ptr,
    inv_rms_ptr,
    scores_ptr,
    weights_ptr,
    dblock_ptr,
    dpartial_ptr,
    ds_ptr,
    n_tokens,
    m_total,
    q_count,
    hidden,
    stride_bn,
    stride_bm,
    stride_pn,
    stride_dyn,
    stride_dyq,
    stride_qq,
    scale,
    M_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SAVE_DS: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    m_b = m_total - 1
    offs_m = tl.arange(0, M_PAD)
    offs_q = tl.arange(0, Q_PAD)
    mask_m = offs_m < m_total
    mask_q = offs_q < q_count
    mq_mask = mask_m[:, None] & mask_q[None, :]
    is_part = offs_m == m_b
    is_blk = offs_m < m_b

    inv_rms = tl.load(inv_rms_ptr + n * m_total + offs_m, mask=mask_m, other=0.0)
    mq_idx = (n * m_total + offs_m[:, None]) * q_count + offs_q[None, :]
    scores = tl.load(scores_ptr + mq_idx, mask=mq_mask, other=0.0)
    weights = tl.load(weights_ptr + mq_idx, mask=mq_mask, other=0.0)

    b_base = n * stride_bn + offs_m[:, None] * stride_bm
    p_base = n * stride_pn
    dy_base = n * stride_dyn + offs_q[:, None] * stride_dyq
    q_base = offs_q[:, None] * stride_qq

    dot_dy_x = tl.zeros([M_PAD, Q_PAD], dtype=tl.float32)
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        dy = tl.load(dy_ptr + dy_base + offs_h[None, :], mask=mask_q[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        dot_dy_x += tl.sum(x[:, None, :] * dy[None, :, :], axis=2)

    dw = tl.where(mq_mask, dot_dy_x * inv_rms[:, None], 0.0)
    w_dot_dw = tl.sum(weights * dw, axis=0)
    ds = tl.where(mq_mask, weights * (dw - w_dot_dw[None, :]), 0.0)
    c_m = tl.sum(weights * dw + ds * scores, axis=1) / hidden
    if SAVE_DS:
        tl.store(ds_ptr + mq_idx, ds, mask=mq_mask)

    db_base = (n * m_b + offs_m[:, None]) * hidden
    dp_base = n * hidden
    c_inv = c_m * inv_rms
    ds_scale = ds * scale
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        x_blk = tl.load(block_ptr + b_base + offs_h[None, :], mask=is_blk[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        x_part = tl.load(partial_ptr + p_base + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        x = tl.where(is_part[:, None], x_part[None, :], x_blk)
        dy = tl.load(dy_ptr + dy_base + offs_h[None, :], mask=mask_q[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        q_mat = tl.load(query_ptr + q_base + offs_h[None, :], mask=mask_q[:, None] & mask_h[None, :], other=0.0).to(
            tl.float32
        )
        du = tl.sum(weights[:, :, None] * dy[None, :, :] + ds_scale[:, :, None] * q_mat[None, :, :], axis=1)
        dx = inv_rms[:, None] * (du - c_inv[:, None] * x)
        tl.store(dblock_ptr + db_base + offs_h[None, :], dx, mask=is_blk[:, None] & mask_h[None, :])
        dx_part = tl.sum(tl.where(is_part[:, None], dx, 0.0), axis=0)
        tl.store(dpartial_ptr + dp_base + offs_h, dx_part, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens", "chunk_size"])
def _attn_res_bwd_dq_kernel(
    block_ptr,
    partial_ptr,
    inv_rms_ptr,
    ds_ptr,
    dq_partial_ptr,
    n_tokens,
    chunk_size,
    m_total,
    q_count,
    hidden,
    stride_bn,
    stride_bm,
    stride_pn,
    scale,
    BLOCK_H: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    h_pid = tl.program_id(1).to(tl.int64)
    q = tl.program_id(2).to(tl.int64)
    offs_h = h_pid * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < hidden

    n_start = split_id * chunk_size
    n_end = tl.minimum(n_start + chunk_size, n_tokens)
    m_b = m_total - 1
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for n in range(n_start, n_end):
        for m in range(0, m_b):
            inv_r = tl.load(inv_rms_ptr + n * m_total + m)
            ds_val = tl.load(ds_ptr + (n * m_total + m) * q_count + q)
            coeff = scale * inv_r * ds_val
            x = tl.load(block_ptr + n * stride_bn + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc += coeff * x
        inv_r_p = tl.load(inv_rms_ptr + n * m_total + m_b)
        ds_val_p = tl.load(ds_ptr + (n * m_total + m_b) * q_count + q)
        x_p = tl.load(partial_ptr + n * stride_pn + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc += (scale * inv_r_p * ds_val_p) * x_p

    out_base = (split_id * q_count + q) * hidden
    tl.store(dq_partial_ptr + out_base + offs_h, acc, mask=mask_h)


def _eager_attention_residual(
    block_states: torch.Tensor, partial_block_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden = stacked.shape[-1]
    q = queries.float()
    weights = (stacked @ q.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        prefix = partial_block_states.shape[:-1]
        hidden = partial_block_states.shape[-1]
        m_b = block_states.shape[-2]
        m_total = m_b + 1
        q_count = queries.shape[0]
        n_tokens = partial_block_states.numel() // hidden

        blocks_3d = _as_3d_blocks(block_states, n_tokens, m_b, hidden)
        partial_2d = _as_2d_tokens(partial_block_states, n_tokens, hidden)
        queries_2d = queries.contiguous()

        out = torch.empty((n_tokens, q_count, hidden), device=partial_2d.device, dtype=torch.float32)
        inv_rms = torch.empty((n_tokens, m_total), device=partial_2d.device, dtype=torch.float32)
        scores = torch.empty((n_tokens, m_total, q_count), device=partial_2d.device, dtype=torch.float32)
        weights = torch.empty((n_tokens, m_total, q_count), device=partial_2d.device, dtype=torch.float32)

        if n_tokens > 0:
            scale = hidden**-0.5
            m_pad = max(2, triton.next_power_of_2(m_total))
            b_ptr = blocks_3d if m_b > 0 else partial_2d
            stride_bn = blocks_3d.stride(0) if m_b > 0 else 0
            stride_bm = blocks_3d.stride(1) if m_b > 0 else 0
            if q_count == 1:
                _attn_res_q1_fwd_kernel[(n_tokens,)](
                    b_ptr,
                    partial_2d,
                    queries_2d,
                    out,
                    inv_rms,
                    scores,
                    weights,
                    n_tokens,
                    m_total,
                    hidden,
                    stride_bn,
                    stride_bm,
                    partial_2d.stride(0),
                    eps,
                    scale,
                    M_PAD=m_pad,
                    BLOCK_H=256,
                )
            else:
                q_pad = max(2, triton.next_power_of_2(q_count))
                _attn_res_qm_fwd_kernel[(n_tokens,)](
                    b_ptr,
                    partial_2d,
                    queries_2d,
                    out,
                    inv_rms,
                    scores,
                    weights,
                    n_tokens,
                    m_total,
                    q_count,
                    hidden,
                    stride_bn,
                    stride_bm,
                    partial_2d.stride(0),
                    queries_2d.stride(0),
                    eps,
                    scale,
                    M_PAD=m_pad,
                    Q_PAD=q_pad,
                    BLOCK_H=128,
                )

        ctx.save_for_backward(blocks_3d, partial_2d, queries_2d, inv_rms, scores, weights)
        ctx.prefix = prefix
        ctx.m_b = m_b
        return out.view(*prefix, q_count, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_3d, partial_2d, queries_2d, inv_rms, scores, weights = ctx.saved_tensors
        prefix = ctx.prefix
        m_b = ctx.m_b
        m_total = m_b + 1
        n_tokens, hidden = partial_2d.shape
        q_count = queries_2d.shape[0]
        needs_block, needs_partial, needs_query = ctx.needs_input_grad[:3]

        dy_3d = grad_out.contiguous().view(n_tokens, q_count, hidden)
        dblock = torch.empty((n_tokens, m_b, hidden), device=blocks_3d.device, dtype=blocks_3d.dtype)
        dpartial = torch.empty((n_tokens, hidden), device=partial_2d.device, dtype=partial_2d.dtype)
        ds = (
            torch.empty((n_tokens, m_total, q_count), device=partial_2d.device, dtype=torch.float32)
            if needs_query
            else weights
        )

        scale = hidden**-0.5
        if n_tokens > 0:
            m_pad = max(2, triton.next_power_of_2(m_total))
            b_ptr = blocks_3d if m_b > 0 else partial_2d
            db_ptr = dblock if m_b > 0 else dpartial
            stride_bn = blocks_3d.stride(0) if m_b > 0 else 0
            stride_bm = blocks_3d.stride(1) if m_b > 0 else 0
            if q_count == 1:
                _attn_res_q1_bwd_dx_kernel[(n_tokens,)](
                    dy_3d,
                    b_ptr,
                    partial_2d,
                    queries_2d,
                    inv_rms,
                    scores,
                    weights,
                    db_ptr,
                    dpartial,
                    ds,
                    n_tokens,
                    m_total,
                    hidden,
                    stride_bn,
                    stride_bm,
                    partial_2d.stride(0),
                    dy_3d.stride(0),
                    scale,
                    M_PAD=m_pad,
                    BLOCK_H=256,
                    SAVE_DS=needs_query,
                )
            else:
                q_pad = max(2, triton.next_power_of_2(q_count))
                _attn_res_qm_bwd_dx_kernel[(n_tokens,)](
                    dy_3d,
                    b_ptr,
                    partial_2d,
                    queries_2d,
                    inv_rms,
                    scores,
                    weights,
                    db_ptr,
                    dpartial,
                    ds,
                    n_tokens,
                    m_total,
                    q_count,
                    hidden,
                    stride_bn,
                    stride_bm,
                    partial_2d.stride(0),
                    dy_3d.stride(0),
                    dy_3d.stride(1),
                    queries_2d.stride(0),
                    scale,
                    M_PAD=m_pad,
                    Q_PAD=q_pad,
                    BLOCK_H=128,
                    SAVE_DS=needs_query,
                )

        dquery = None
        if needs_query:
            if n_tokens == 0:
                dquery = torch.zeros_like(queries_2d)
            else:
                splits = min(64, max(1, math.ceil(n_tokens / 64)))
                chunk_size = math.ceil(n_tokens / splits)
                dq_partial = torch.empty((splits, q_count, hidden), device=queries_2d.device, dtype=torch.float32)
                b_ptr = blocks_3d if m_b > 0 else partial_2d
                stride_bn = blocks_3d.stride(0) if m_b > 0 else 0
                stride_bm = blocks_3d.stride(1) if m_b > 0 else 0
                _attn_res_bwd_dq_kernel[(splits, triton.cdiv(hidden, 128), q_count)](
                    b_ptr,
                    partial_2d,
                    inv_rms,
                    ds,
                    dq_partial,
                    n_tokens,
                    chunk_size,
                    m_total,
                    q_count,
                    hidden,
                    stride_bn,
                    stride_bm,
                    partial_2d.stride(0),
                    scale,
                    BLOCK_H=128,
                )
                dquery = dq_partial.sum(dim=0).to(queries_2d.dtype)

        return (
            dblock.view(*prefix, m_b, hidden) if needs_block else None,
            dpartial.view(*prefix, hidden) if needs_partial else None,
            dquery,
            None,
        )


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused unweighted-RMSNorm + block-attention residual returning fp32 ``[..., Q, H]``."""
    m_total = block_states.shape[-2] + 1
    q_count = queries.shape[0]
    if partial_block_states.is_cuda and 1 <= m_total <= _MAX_BLOCKS and 1 <= q_count <= _MAX_QUERIES:
        return _FusedAttentionResidual.apply(block_states, partial_block_states, queries, float(eps))
    return _eager_attention_residual(block_states, partial_block_states, queries, float(eps))


def warm_attention_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    hidden: int,
    *,
    max_blocks: int = 8,
) -> None:
    """Compile the ``(M_PAD, Q_PAD)`` attention-residual forward and backward kernels at load."""
    if device.type != "cuda":
        return
    m_pads = sorted({max(2, triton.next_power_of_2(m)) for m in range(2, min(max_blocks, _MAX_BLOCKS) + 1)})
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        for m_pad in m_pads:
            m_b = m_pad - 1
            for q_count in (1, 3, 4):
                for partial_dtype in (block_dtype, torch.float32):
                    blocks = torch.zeros((4, m_b, hidden), device=device, dtype=block_dtype, requires_grad=True)
                    partial = torch.zeros((4, hidden), device=device, dtype=partial_dtype, requires_grad=True)
                    queries = torch.zeros((q_count, hidden), device=device, dtype=torch.float32, requires_grad=False)
                    out = fused_attention_residual(blocks, partial, queries)
                    torch.autograd.grad(out.sum(), (blocks, partial))
                    queries_grad = torch.zeros((q_count, hidden), device=device, dtype=torch.float32, requires_grad=True)
                    out_q = fused_attention_residual(blocks, partial, queries_grad)
                    torch.autograd.grad(out_q.sum(), (blocks, partial, queries_grad))
