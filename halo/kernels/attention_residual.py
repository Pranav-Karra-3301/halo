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
    if tensor.ndim == 3:
        return tensor
    if tensor.ndim == 4 and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)):
        return torch.as_strided(
            tensor, (n_tokens, m_blocks, hidden), (tensor.stride(1), tensor.stride(2), 1), tensor.storage_offset()
        )
    try:
        return tensor.view(n_tokens, m_blocks, hidden)
    except RuntimeError:
        return tensor.contiguous().view(n_tokens, m_blocks, hidden)


def as_2d_tokens(tensor: torch.Tensor, n_tokens: int, hidden: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 3 and (tensor.shape[0] == 1 or tensor.stride(0) == tensor.shape[1] * tensor.stride(1)):
        return torch.as_strided(tensor, (n_tokens, hidden), (tensor.stride(1), 1), tensor.storage_offset())
    try:
        return tensor.view(n_tokens, hidden)
    except RuntimeError:
        return tensor.contiguous().view(n_tokens, hidden)


@triton.jit(do_not_specialize=["n_tokens", "m_total", "m_b"])
def _attn_res_q1_fwd_kernel(
    block_ptr,
    extra_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    stats_ptr,
    n_tokens,
    m_total,
    m_b,
    hidden,
    stride_bn,
    stride_bm,
    stride_en,
    stride_pn,
    eps,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    """1D scalar-block loop over ``m`` keeps one ``BLOCK_H`` vector in registers and supports an inline ``extra_block``."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    offs_m = tl.arange(0, M_PAD)
    mask_m = offs_m < m_total

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot_xq = tl.zeros([M_PAD], dtype=tl.float32)
    b_row = n * stride_bn
    e_row = n * stride_en
    p_row = n * stride_pn

    for m in range(0, m_total):
        sq = 0.0
        dot = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            q_vec = tl.load(query_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            sq += tl.sum(x * x, axis=0)
            dot += tl.sum(x * q_vec, axis=0)
        is_m = offs_m == m
        sum_sq = tl.where(is_m, sq, sum_sq)
        dot_xq = tl.where(is_m, dot, dot_xq)

    inv_rms = tl.rsqrt(sum_sq / hidden + eps)
    scores = dot_xq * (inv_rms * scale)
    scores_masked = tl.where(mask_m, scores, float("-inf"))
    max_s = tl.max(scores_masked, axis=0)
    exp_s = tl.where(mask_m, tl.exp(scores_masked - max_s), 0.0)
    weights = exp_s / tl.sum(exp_s, axis=0)

    # Packed stats layout: [N, 3, M] -> [inv_rms, scores, weights]
    stat_base = n * (3 * m_total)
    tl.store(stats_ptr + stat_base + offs_m, inv_rms, mask=mask_m)
    tl.store(stats_ptr + stat_base + m_total + offs_m, scores, mask=mask_m)
    tl.store(stats_ptr + stat_base + 2 * m_total + offs_m, weights, mask=mask_m)

    w_scaled = tl.where(mask_m, weights * inv_rms, 0.0)
    out_base = n * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for m in range(0, m_total):
            ws = tl.sum(tl.where(offs_m == m, w_scaled, 0.0), axis=0)
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc += ws * x
        tl.store(out_ptr + out_base + offs_h, acc, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens", "m_total", "m_b"])
def _attn_res_qm_fwd_kernel(
    block_ptr,
    extra_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    stats_ptr,
    n_tokens,
    m_total,
    m_b,
    q_count,
    hidden,
    stride_bn,
    stride_bm,
    stride_en,
    stride_pn,
    stride_qq,
    eps,
    scale,
    M_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    Q_STATIC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    offs_m = tl.arange(0, M_PAD)
    offs_q = tl.arange(0, Q_PAD)
    mask_m = offs_m < m_total
    mask_q = offs_q < q_count

    sum_sq = tl.zeros([M_PAD], dtype=tl.float32)
    dot_xq = tl.zeros([M_PAD, Q_PAD], dtype=tl.float32)
    b_row = n * stride_bn
    e_row = n * stride_en
    p_row = n * stride_pn

    for m in range(0, m_total):
        sq = 0.0
        dots_m = tl.zeros([Q_PAD], dtype=tl.float32)
        for h0 in range(0, hidden, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            sq += tl.sum(x * x, axis=0)
            for q in tl.static_range(Q_STATIC):
                q_vec = tl.load(query_ptr + q * stride_qq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dq_val = tl.sum(x * q_vec, axis=0)
                dots_m = tl.where(offs_q == q, dots_m + dq_val, dots_m)
        is_m = offs_m == m
        sum_sq = tl.where(is_m, sq, sum_sq)
        dot_xq = tl.where(is_m[:, None], dots_m[None, :], dot_xq)

    inv_rms = tl.rsqrt(sum_sq / hidden + eps)
    scores = dot_xq * (inv_rms[:, None] * scale)
    scores_masked = tl.where(mask_m[:, None], scores, float("-inf"))
    max_s = tl.max(scores_masked, axis=0)
    exp_s = tl.where(mask_m[:, None], tl.exp(scores_masked - max_s[None, :]), 0.0)
    weights = exp_s / tl.sum(exp_s, axis=0)[None, :]

    # Packed stats layout: [N, M * (1 + 2 * Q)] -> [inv_rms(M), scores(M*Q), weights(M*Q)]
    stat_stride = m_total * (1 + 2 * q_count)
    stat_base = n * stat_stride
    mq_off = offs_m[:, None] * q_count + offs_q[None, :]
    mq_mask = mask_m[:, None] & mask_q[None, :]
    tl.store(stats_ptr + stat_base + offs_m, inv_rms, mask=mask_m)
    tl.store(stats_ptr + stat_base + m_total + mq_off, scores, mask=mq_mask)
    tl.store(stats_ptr + stat_base + m_total * (1 + q_count) + mq_off, weights, mask=mq_mask)

    w_scaled = tl.where(mq_mask, weights * inv_rms[:, None], 0.0)
    for q in tl.static_range(Q_STATIC):
        wq = tl.sum(tl.where(offs_q[None, :] == q, w_scaled, 0.0), axis=1)
        out_base = (n * q_count + q) * hidden
        for h0 in range(0, hidden, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for m in range(0, m_total):
                ws = tl.sum(tl.where(offs_m == m, wq, 0.0), axis=0)
                if m < m_b:
                    x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                elif HAS_EXTRA and (m == m_b):
                    x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                else:
                    x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                acc += ws * x
            tl.store(out_ptr + out_base + offs_h, acc, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens", "m_total", "m_b"])
def _attn_res_q1_bwd_dx_kernel(
    dy_ptr,
    block_ptr,
    extra_ptr,
    partial_ptr,
    query_ptr,
    stats_ptr,
    dblock_ptr,
    dextra_ptr,
    dpartial_ptr,
    ds_ptr,
    n_tokens,
    m_total,
    m_b,
    hidden,
    stride_bn,
    stride_bm,
    stride_en,
    stride_pn,
    stride_dyn,
    scale,
    M_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SAVE_DS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    offs_m = tl.arange(0, M_PAD)
    mask_m = offs_m < m_total

    stat_base = n * (3 * m_total)
    inv_rms = tl.load(stats_ptr + stat_base + offs_m, mask=mask_m, other=0.0)
    scores = tl.load(stats_ptr + stat_base + m_total + offs_m, mask=mask_m, other=0.0)
    weights = tl.load(stats_ptr + stat_base + 2 * m_total + offs_m, mask=mask_m, other=0.0)

    b_row = n * stride_bn
    e_row = n * stride_en
    p_row = n * stride_pn
    dy_row = n * stride_dyn

    dot_dy_x = tl.zeros([M_PAD], dtype=tl.float32)
    for m in range(0, m_total):
        dot = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + dy_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            dot += tl.sum(x * dy, axis=0)
        dot_dy_x = tl.where(offs_m == m, dot, dot_dy_x)

    dw = tl.where(mask_m, dot_dy_x * inv_rms, 0.0)
    w_dot_dw = tl.sum(weights * dw, axis=0)
    ds = tl.where(mask_m, weights * (dw - w_dot_dw), 0.0)
    c_m = (weights * dw + ds * scores) / hidden
    if SAVE_DS:
        tl.store(ds_ptr + n * m_total + offs_m, ds, mask=mask_m)

    c_inv = c_m * inv_rms
    ds_scale = ds * scale
    db_row = (n * m_b) * hidden
    de_row = n * hidden
    dp_row = n * hidden

    for h0 in range(0, hidden, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < hidden
        dy = tl.load(dy_ptr + dy_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        q_vec = tl.load(query_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        for m in range(0, m_total):
            is_m = offs_m == m
            wm = tl.sum(tl.where(is_m, weights, 0.0), axis=0)
            dsm = tl.sum(tl.where(is_m, ds_scale, 0.0), axis=0)
            irm = tl.sum(tl.where(is_m, inv_rms, 0.0), axis=0)
            cinvm = tl.sum(tl.where(is_m, c_inv, 0.0), axis=0)
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dx = irm * (wm * dy + dsm * q_vec - cinvm * x)
                tl.store(dblock_ptr + db_row + m * hidden + offs_h, dx, mask=mask_h)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dx = irm * (wm * dy + dsm * q_vec - cinvm * x)
                tl.store(dextra_ptr + de_row + offs_h, dx, mask=mask_h)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dx = irm * (wm * dy + dsm * q_vec - cinvm * x)
                tl.store(dpartial_ptr + dp_row + offs_h, dx, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens", "m_total", "m_b"])
def _attn_res_qm_bwd_dx_kernel(
    dy_ptr,
    block_ptr,
    extra_ptr,
    partial_ptr,
    query_ptr,
    stats_ptr,
    dblock_ptr,
    dextra_ptr,
    dpartial_ptr,
    ds_ptr,
    n_tokens,
    m_total,
    m_b,
    q_count,
    hidden,
    stride_bn,
    stride_bm,
    stride_en,
    stride_pn,
    stride_dyn,
    stride_dyq,
    stride_qq,
    scale,
    M_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    Q_STATIC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SAVE_DS: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    offs_m = tl.arange(0, M_PAD)
    offs_q = tl.arange(0, Q_PAD)
    mask_m = offs_m < m_total
    mask_q = offs_q < q_count
    mq_mask = mask_m[:, None] & mask_q[None, :]

    stat_stride = m_total * (1 + 2 * q_count)
    stat_base = n * stat_stride
    mq_off = offs_m[:, None] * q_count + offs_q[None, :]
    inv_rms = tl.load(stats_ptr + stat_base + offs_m, mask=mask_m, other=0.0)
    scores = tl.load(stats_ptr + stat_base + m_total + mq_off, mask=mq_mask, other=0.0)
    weights = tl.load(stats_ptr + stat_base + m_total * (1 + q_count) + mq_off, mask=mq_mask, other=0.0)

    b_row = n * stride_bn
    e_row = n * stride_en
    p_row = n * stride_pn
    dy_row = n * stride_dyn

    dot_dy_x = tl.zeros([M_PAD, Q_PAD], dtype=tl.float32)
    for m in range(0, m_total):
        dots_m = tl.zeros([Q_PAD], dtype=tl.float32)
        for h0 in range(0, hidden, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            for q in tl.static_range(Q_STATIC):
                dy_q = tl.load(dy_ptr + dy_row + q * stride_dyq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dq_val = tl.sum(x * dy_q, axis=0)
                dots_m = tl.where(offs_q == q, dots_m + dq_val, dots_m)
        dot_dy_x = tl.where((offs_m == m)[:, None], dots_m[None, :], dot_dy_x)

    dw = tl.where(mq_mask, dot_dy_x * inv_rms[:, None], 0.0)
    w_dot_dw = tl.sum(weights * dw, axis=0)
    ds = tl.where(mq_mask, weights * (dw - w_dot_dw[None, :]), 0.0)
    c_m = tl.sum(weights * dw + ds * scores, axis=1) / hidden
    if SAVE_DS:
        tl.store(ds_ptr + (n * m_total + offs_m[:, None]) * q_count + offs_q[None, :], ds, mask=mq_mask)

    c_inv = c_m * inv_rms
    ds_scale = ds * scale
    db_row = (n * m_b) * hidden
    de_row = n * hidden
    dp_row = n * hidden

    for m in range(0, m_total):
        is_m = offs_m == m
        wm_q = tl.sum(tl.where(is_m[:, None], weights, 0.0), axis=0)
        dsm_q = tl.sum(tl.where(is_m[:, None], ds_scale, 0.0), axis=0)
        irm = tl.sum(tl.where(is_m, inv_rms, 0.0), axis=0)
        cinvm = tl.sum(tl.where(is_m, c_inv, 0.0), axis=0)
        for h0 in range(0, hidden, BLOCK_H):
            offs_h = h0 + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            du = tl.zeros([BLOCK_H], dtype=tl.float32)
            for q in tl.static_range(Q_STATIC):
                wq = tl.sum(tl.where(offs_q == q, wm_q, 0.0), axis=0)
                dsq = tl.sum(tl.where(offs_q == q, dsm_q, 0.0), axis=0)
                dy_q = tl.load(dy_ptr + dy_row + q * stride_dyq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                q_vec = tl.load(query_ptr + q * stride_qq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                du += wq * dy_q + dsq * q_vec
            if m < m_b:
                x = tl.load(block_ptr + b_row + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dx = irm * (du - cinvm * x)
                tl.store(dblock_ptr + db_row + m * hidden + offs_h, dx, mask=mask_h)
            elif HAS_EXTRA and (m == m_b):
                x = tl.load(extra_ptr + e_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dx = irm * (du - cinvm * x)
                tl.store(dextra_ptr + de_row + offs_h, dx, mask=mask_h)
            else:
                x = tl.load(partial_ptr + p_row + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                dx = irm * (du - cinvm * x)
                tl.store(dpartial_ptr + dp_row + offs_h, dx, mask=mask_h)


@triton.jit(do_not_specialize=["n_tokens", "chunk_size", "m_total", "m_b"])
def _attn_res_bwd_dq_kernel(
    block_ptr,
    extra_ptr,
    partial_ptr,
    stats_ptr,
    ds_ptr,
    dq_partial_ptr,
    n_tokens,
    chunk_size,
    m_total,
    m_b,
    q_count,
    hidden,
    stride_bn,
    stride_bm,
    stride_en,
    stride_pn,
    scale,
    BLOCK_H: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    h_pid = tl.program_id(1).to(tl.int64)
    q = tl.program_id(2).to(tl.int64)
    offs_h = h_pid * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < hidden

    n_start = split_id * chunk_size
    n_end = tl.minimum(n_start + chunk_size, n_tokens)
    stat_stride = m_total * (1 + 2 * q_count)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)

    for n in range(n_start, n_end):
        for m in range(0, m_b):
            inv_r = tl.load(stats_ptr + n * stat_stride + m)
            ds_val = tl.load(ds_ptr + (n * m_total + m) * q_count + q)
            x = tl.load(block_ptr + n * stride_bn + m * stride_bm + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc += (scale * inv_r * ds_val) * x
        if HAS_EXTRA:
            inv_r_e = tl.load(stats_ptr + n * stat_stride + m_b)
            ds_val_e = tl.load(ds_ptr + (n * m_total + m_b) * q_count + q)
            x_e = tl.load(extra_ptr + n * stride_en + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc += (scale * inv_r_e * ds_val_e) * x_e
        m_last = m_total - 1
        inv_r_p = tl.load(stats_ptr + n * stat_stride + m_last)
        ds_val_p = tl.load(ds_ptr + (n * m_total + m_last) * q_count + q)
        x_p = tl.load(partial_ptr + n * stride_pn + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc += (scale * inv_r_p * ds_val_p) * x_p

    out_base = (split_id * q_count + q) * hidden
    tl.store(dq_partial_ptr + out_base + offs_h, acc, mask=mask_h)


def _eager_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
    extra_block: torch.Tensor | None = None,
) -> torch.Tensor:
    parts = [block_states]
    if extra_block is not None:
        parts.append(extra_block.unsqueeze(-2))
    parts.append(partial_block_states.unsqueeze(-2))
    stacked = torch.cat(parts, dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden = stacked.shape[-1]
    q = queries.float()
    weights = (stacked @ q.T * hidden**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _block_h_for(hidden: int, *, multi_query: bool = False) -> int:
    if multi_query and hidden <= 4096:
        return max(64, triton.next_power_of_2(hidden))
    if hidden >= 1024:
        return 1024
    return max(64, triton.next_power_of_2(hidden))


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
        extra_block: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prefix = partial_block_states.shape[:-1]
        hidden = partial_block_states.shape[-1]
        m_b = block_states.shape[-2]
        has_extra = extra_block is not None
        m_total = m_b + (2 if has_extra else 1)
        q_count = queries.shape[0]
        n_tokens = partial_block_states.numel() // hidden

        blocks_3d = _as_3d_blocks(block_states, n_tokens, m_b, hidden)
        extra_2d = as_2d_tokens(extra_block, n_tokens, hidden) if has_extra else None
        partial_2d = as_2d_tokens(partial_block_states, n_tokens, hidden)
        queries_2d = queries if queries.is_contiguous() else queries.contiguous()

        out = torch.empty((n_tokens, q_count, hidden), device=partial_2d.device, dtype=torch.float32)
        stats = torch.empty((n_tokens, m_total * (1 + 2 * q_count)), device=partial_2d.device, dtype=torch.float32)

        if n_tokens > 0:
            scale = hidden**-0.5
            m_pad = _MAX_BLOCKS if m_total > 8 else 8
            b_ptr = blocks_3d if m_b > 0 else partial_2d
            e_ptr = extra_2d if extra_2d is not None else partial_2d
            stride_bn = blocks_3d.stride(0) if m_b > 0 else 0
            stride_bm = blocks_3d.stride(1) if m_b > 0 else 0
            stride_en = extra_2d.stride(0) if extra_2d is not None else 0
            # On SM100, four warps reduce the synchronization cost of each block's
            # RMS and dot products. The single-query path still streams one block at a time.
            use_short_cta = 2048 <= hidden <= 4096 and torch.cuda.get_device_capability(partial_2d.device) == (10, 0)
            if q_count == 1:
                block_h = 2048 if use_short_cta else _block_h_for(hidden)
                _attn_res_q1_fwd_kernel[(n_tokens,)](
                    b_ptr,
                    e_ptr,
                    partial_2d,
                    queries_2d,
                    out,
                    stats,
                    n_tokens,
                    m_total,
                    m_b,
                    hidden,
                    stride_bn,
                    stride_bm,
                    stride_en,
                    partial_2d.stride(0),
                    eps,
                    scale,
                    M_PAD=m_pad,
                    BLOCK_H=block_h,
                    HAS_EXTRA=has_extra,
                    num_warps=4 if use_short_cta else 8,
                )
            else:
                q_pad = max(2, triton.next_power_of_2(q_count))
                block_h = _block_h_for(hidden, multi_query=True)
                _attn_res_qm_fwd_kernel[(n_tokens,)](
                    b_ptr,
                    e_ptr,
                    partial_2d,
                    queries_2d,
                    out,
                    stats,
                    n_tokens,
                    m_total,
                    m_b,
                    q_count,
                    hidden,
                    stride_bn,
                    stride_bm,
                    stride_en,
                    partial_2d.stride(0),
                    queries_2d.stride(0),
                    eps,
                    scale,
                    M_PAD=m_pad,
                    Q_PAD=q_pad,
                    Q_STATIC=q_count,
                    BLOCK_H=block_h,
                    HAS_EXTRA=has_extra,
                    num_warps=4 if use_short_cta else 8,
                )

        ctx.save_for_backward(blocks_3d, extra_2d, partial_2d, queries_2d, stats)
        ctx.prefix = prefix
        ctx.m_b = m_b
        return out.view(*prefix, q_count, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_3d, extra_2d, partial_2d, queries_2d, stats = ctx.saved_tensors
        prefix = ctx.prefix
        m_b = ctx.m_b
        has_extra = extra_2d is not None
        m_total = m_b + (2 if has_extra else 1)
        n_tokens, hidden = partial_2d.shape
        q_count = queries_2d.shape[0]
        needs_block, needs_partial, needs_query, _, needs_extra = ctx.needs_input_grad

        dy_3d = (grad_out if grad_out.is_contiguous() else grad_out.contiguous()).view(n_tokens, q_count, hidden)
        dblock = torch.empty((n_tokens, m_b, hidden), device=blocks_3d.device, dtype=blocks_3d.dtype)
        dextra = torch.empty((n_tokens, hidden), device=extra_2d.device, dtype=extra_2d.dtype) if has_extra else None
        dpartial = torch.empty((n_tokens, hidden), device=partial_2d.device, dtype=partial_2d.dtype)
        ds = (
            torch.empty((n_tokens, m_total, q_count), device=partial_2d.device, dtype=torch.float32)
            if needs_query
            else stats
        )

        scale = hidden**-0.5
        if n_tokens > 0:
            m_pad = _MAX_BLOCKS if m_total > 8 else 8
            b_ptr = blocks_3d if m_b > 0 else partial_2d
            e_ptr = extra_2d if extra_2d is not None else partial_2d
            db_ptr = dblock if m_b > 0 else dpartial
            de_ptr = dextra if dextra is not None else dpartial
            stride_bn = blocks_3d.stride(0) if m_b > 0 else 0
            stride_bm = blocks_3d.stride(1) if m_b > 0 else 0
            stride_en = extra_2d.stride(0) if extra_2d is not None else 0
            # On SM100, four warps reduce the synchronization cost of each block's
            # RMS and dot products. The single-query path still streams one block at a time.
            use_short_cta = 2048 <= hidden <= 4096 and torch.cuda.get_device_capability(partial_2d.device) == (10, 0)
            if q_count == 1:
                block_h = 2048 if use_short_cta else _block_h_for(hidden)
                _attn_res_q1_bwd_dx_kernel[(n_tokens,)](
                    dy_3d,
                    b_ptr,
                    e_ptr,
                    partial_2d,
                    queries_2d,
                    stats,
                    db_ptr,
                    de_ptr,
                    dpartial,
                    ds,
                    n_tokens,
                    m_total,
                    m_b,
                    hidden,
                    stride_bn,
                    stride_bm,
                    stride_en,
                    partial_2d.stride(0),
                    dy_3d.stride(0),
                    scale,
                    M_PAD=m_pad,
                    BLOCK_H=block_h,
                    SAVE_DS=needs_query,
                    HAS_EXTRA=has_extra,
                    num_warps=4 if use_short_cta else 8,
                )
            else:
                q_pad = max(2, triton.next_power_of_2(q_count))
                block_h = _block_h_for(hidden, multi_query=True)
                _attn_res_qm_bwd_dx_kernel[(n_tokens,)](
                    dy_3d,
                    b_ptr,
                    e_ptr,
                    partial_2d,
                    queries_2d,
                    stats,
                    db_ptr,
                    de_ptr,
                    dpartial,
                    ds,
                    n_tokens,
                    m_total,
                    m_b,
                    q_count,
                    hidden,
                    stride_bn,
                    stride_bm,
                    stride_en,
                    partial_2d.stride(0),
                    dy_3d.stride(0),
                    dy_3d.stride(1),
                    queries_2d.stride(0),
                    scale,
                    M_PAD=m_pad,
                    Q_PAD=q_pad,
                    Q_STATIC=q_count,
                    BLOCK_H=block_h,
                    SAVE_DS=needs_query,
                    HAS_EXTRA=has_extra,
                    num_warps=4 if use_short_cta else 8,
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
                e_ptr = extra_2d if extra_2d is not None else partial_2d
                stride_bn = blocks_3d.stride(0) if m_b > 0 else 0
                stride_bm = blocks_3d.stride(1) if m_b > 0 else 0
                stride_en = extra_2d.stride(0) if extra_2d is not None else 0
                _attn_res_bwd_dq_kernel[(splits, triton.cdiv(hidden, 128), q_count)](
                    b_ptr,
                    e_ptr,
                    partial_2d,
                    stats,
                    ds,
                    dq_partial,
                    n_tokens,
                    chunk_size,
                    m_total,
                    m_b,
                    q_count,
                    hidden,
                    stride_bn,
                    stride_bm,
                    stride_en,
                    partial_2d.stride(0),
                    scale,
                    BLOCK_H=128,
                    HAS_EXTRA=has_extra,
                )
                dquery = dq_partial.sum(dim=0).to(queries_2d.dtype)

        return (
            dblock.view(*prefix, m_b, hidden) if needs_block else None,
            dpartial.view(*prefix, hidden) if needs_partial else None,
            dquery,
            None,
            dextra.view(*prefix, hidden) if (dextra is not None and needs_extra) else None,
        )


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
    *,
    extra_block: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused unweighted-RMSNorm + block-attention residual returning fp32 ``[..., Q, H]``, optionally appending
    ``extra_block`` inline without a ``torch.cat`` copy."""
    m_total = block_states.shape[-2] + (2 if extra_block is not None else 1)
    q_count = queries.shape[0]
    if partial_block_states.is_cuda and 1 <= m_total <= _MAX_BLOCKS and 1 <= q_count <= _MAX_QUERIES:
        return _FusedAttentionResidual.apply(block_states, partial_block_states, queries, float(eps), extra_block)
    return _eager_attention_residual(block_states, partial_block_states, queries, float(eps), extra_block=extra_block)


def warm_attention_residual_kernels(
    device: torch.device,
    block_dtype: torch.dtype,
    hidden: int,
    *,
    max_blocks: int = 16,
) -> None:
    """Compile the attention-residual forward and backward kernels at load (``m_total`` is dynamic)."""
    if device.type != "cuda":
        return
    m_samples = (1, 4) if max_blocks <= 8 else (1, 4, 10)
    query_dtypes = (torch.float32,) if block_dtype == torch.float32 else (torch.float32, block_dtype)
    partial_dtypes = (block_dtype,) if block_dtype == torch.float32 else (block_dtype, torch.float32)
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        for m_total in m_samples:
            m_b = m_total - 1
            for q_count in (1, 3, 4):
                for partial_dtype in partial_dtypes:
                    blocks = torch.zeros((4, m_b, hidden), device=device, dtype=block_dtype, requires_grad=True)
                    partial = torch.zeros((4, hidden), device=device, dtype=partial_dtype, requires_grad=True)
                    for q_dtype in query_dtypes:
                        queries = torch.zeros((q_count, hidden), device=device, dtype=q_dtype, requires_grad=False)
                        out = fused_attention_residual(blocks, partial, queries)
                        torch.autograd.grad(out.sum(), (blocks, partial))
                        queries_grad = torch.zeros((q_count, hidden), device=device, dtype=q_dtype, requires_grad=True)
                        out_q = fused_attention_residual(blocks, partial, queries_grad)
                        torch.autograd.grad(out_q.sum(), (blocks, partial, queries_grad))
            if m_total >= 2:
                blocks_e = torch.zeros((4, m_total - 2, hidden), device=device, dtype=block_dtype, requires_grad=True)
                extra_e = torch.zeros((4, hidden), device=device, dtype=block_dtype, requires_grad=True)
                partial_e = torch.zeros((4, hidden), device=device, dtype=torch.float32, requires_grad=True)
                for q_dtype in query_dtypes:
                    queries_e = torch.zeros((1, hidden), device=device, dtype=q_dtype, requires_grad=False)
                    out_e = fused_attention_residual(blocks_e, partial_e, queries_e, extra_block=extra_e)
                    torch.autograd.grad(out_e.sum(), (blocks_e, partial_e, extra_e))
                    queries_eg = torch.zeros((1, hidden), device=device, dtype=q_dtype, requires_grad=True)
                    out_eg = fused_attention_residual(blocks_e, partial_e, queries_eg, extra_block=extra_e)
                    torch.autograd.grad(out_eg.sum(), (blocks_e, partial_e, queries_eg, extra_e))
