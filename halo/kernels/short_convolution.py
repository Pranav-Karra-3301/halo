"""Fused Triton kernels for Inkling 2's static and dynamic K=4 causal short convolutions with scaled residual add:
runs directly on token-major ``[B, L, C]`` tensors with no transposes, fp32 input copies or 4x ``unfold`` buffers."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_INV_SQRT_5 = tl.constexpr(5.0**-0.5)
_INV_SQRT_9 = tl.constexpr(1.0 / 3.0)


@triton.jit(do_not_specialize=["n_bt", "seq_len", "n_t_tiles"])
def _static_sconv_k4_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    n_bt,
    seq_len,
    n_t_tiles,
    channels,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_bt >= n_bt:
        return
    b = pid_bt // n_t_tiles
    t_tile = pid_bt - b * n_t_tiles
    t0 = t_tile * BLOCK_T

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < channels

    # Weight layout [C, 4]: lag 0 -> w[:, 3], lag 1 -> w[:, 2], lag 2 -> w[:, 1], lag 3 -> w[:, 0].
    w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

    offs_t = t0 + tl.arange(0, BLOCK_T)
    mask_t = offs_t < seq_len
    batch_base = b * seq_len * channels

    x0 = tl.load(
        x_ptr + batch_base + offs_t[:, None] * channels + offs_c[None, :],
        mask=mask_t[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m1 = offs_t - 1
    x1 = tl.load(
        x_ptr + batch_base + t_m1[:, None] * channels + offs_c[None, :],
        mask=((t_m1 >= 0) & mask_t)[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m2 = offs_t - 2
    x2 = tl.load(
        x_ptr + batch_base + t_m2[:, None] * channels + offs_c[None, :],
        mask=((t_m2 >= 0) & mask_t)[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m3 = offs_t - 3
    x3 = tl.load(
        x_ptr + batch_base + t_m3[:, None] * channels + offs_c[None, :],
        mask=((t_m3 >= 0) & mask_t)[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)

    y = ((1.0 + w3[None, :]) * x0 + w2[None, :] * x1 + w1[None, :] * x2 + w0[None, :] * x3) * _INV_SQRT_5
    tl.store(
        y_ptr + batch_base + offs_t[:, None] * channels + offs_c[None, :], y, mask=mask_t[:, None] & mask_c[None, :]
    )


@triton.jit(do_not_specialize=["n_bt", "seq_len", "n_t_tiles"])
def _static_sconv_k4_bwd_dx_kernel(
    dy_ptr,
    w_ptr,
    dx_ptr,
    n_bt,
    seq_len,
    n_t_tiles,
    channels,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_bt >= n_bt:
        return
    b = pid_bt // n_t_tiles
    t_tile = pid_bt - b * n_t_tiles
    t0 = t_tile * BLOCK_T

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < channels

    w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

    offs_t = t0 + tl.arange(0, BLOCK_T)
    mask_t = offs_t < seq_len
    batch_base = b * seq_len * channels

    dy0 = tl.load(
        dy_ptr + batch_base + offs_t[:, None] * channels + offs_c[None, :],
        mask=mask_t[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    t_p1 = offs_t + 1
    dy1 = tl.load(
        dy_ptr + batch_base + t_p1[:, None] * channels + offs_c[None, :],
        mask=(t_p1 < seq_len)[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    t_p2 = offs_t + 2
    dy2 = tl.load(
        dy_ptr + batch_base + t_p2[:, None] * channels + offs_c[None, :],
        mask=(t_p2 < seq_len)[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)
    t_p3 = offs_t + 3
    dy3 = tl.load(
        dy_ptr + batch_base + t_p3[:, None] * channels + offs_c[None, :],
        mask=(t_p3 < seq_len)[:, None] & mask_c[None, :],
        other=0.0,
    ).to(tl.float32)

    dx = ((1.0 + w3[None, :]) * dy0 + w2[None, :] * dy1 + w1[None, :] * dy2 + w0[None, :] * dy3) * _INV_SQRT_5
    tl.store(
        dx_ptr + batch_base + offs_t[:, None] * channels + offs_c[None, :], dx, mask=mask_t[:, None] & mask_c[None, :]
    )


@triton.jit(do_not_specialize=["batch", "seq_len", "chunk_size"])
def _static_sconv_k4_bwd_dw_kernel(
    x_ptr,
    dy_ptr,
    dw_partial_ptr,
    batch,
    seq_len,
    chunk_size,
    channels,
    BLOCK_C: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < channels

    total_n = batch * seq_len
    n_start = split_id * chunk_size
    n_end = tl.minimum(n_start + chunk_size, total_n)

    a0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a3 = tl.zeros([BLOCK_C], dtype=tl.float32)

    for idx in range(n_start, n_end):
        b = idx // seq_len
        t = idx - b * seq_len
        base = b * seq_len * channels
        dy = tl.load(dy_ptr + base + t * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + base + t * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        a3 += dy * x0
        if t >= 1:
            x1 = tl.load(x_ptr + base + (t - 1) * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            a2 += dy * x1
        if t >= 2:
            x2 = tl.load(x_ptr + base + (t - 2) * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            a1 += dy * x2
        if t >= 3:
            x3 = tl.load(x_ptr + base + (t - 3) * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            a0 += dy * x3

    out_base = split_id * channels * 4
    tl.store(dw_partial_ptr + out_base + offs_c * 4 + 0, a0 * _INV_SQRT_5, mask=mask_c)
    tl.store(dw_partial_ptr + out_base + offs_c * 4 + 1, a1 * _INV_SQRT_5, mask=mask_c)
    tl.store(dw_partial_ptr + out_base + offs_c * 4 + 2, a2 * _INV_SQRT_5, mask=mask_c)
    tl.store(dw_partial_ptr + out_base + offs_c * 4 + 3, a3 * _INV_SQRT_5, mask=mask_c)


class _FusedStaticShortConvK4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        batch, seq_len, channels = x_c.shape
        y = torch.empty_like(x_c)
        if batch * seq_len > 0:
            block_t, block_c = 64, 64
            n_t_tiles = triton.cdiv(seq_len, block_t)
            n_bt = batch * n_t_tiles
            _static_sconv_k4_fwd_kernel[(n_bt, triton.cdiv(channels, block_c))](
                x_c, w_c, y, n_bt, seq_len, n_t_tiles, channels, BLOCK_T=block_t, BLOCK_C=block_c
            )
        # Skip saving ``x`` when the conv weight is frozen (LoRA).
        ctx.save_for_backward(w_c, x_c if weight.requires_grad else None)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_c, x_c = ctx.saved_tensors
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        batch, seq_len, channels = dy_c.shape
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(dy_c)
            if batch * seq_len > 0:
                block_t, block_c = 64, 64
                n_t_tiles = triton.cdiv(seq_len, block_t)
                n_bt = batch * n_t_tiles
                _static_sconv_k4_bwd_dx_kernel[(n_bt, triton.cdiv(channels, block_c))](
                    dy_c, w_c, dx, n_bt, seq_len, n_t_tiles, channels, BLOCK_T=block_t, BLOCK_C=block_c
                )
        dw = None
        if ctx.needs_input_grad[1]:
            total_n = batch * seq_len
            if total_n == 0:
                dw = torch.zeros_like(w_c)
            else:
                splits = min(64, max(1, math.ceil(total_n / 64)))
                chunk_size = math.ceil(total_n / splits)
                dw_partial = torch.empty((splits, channels, 4), device=w_c.device, dtype=torch.float32)
                _static_sconv_k4_bwd_dw_kernel[(splits, triton.cdiv(channels, 64))](
                    x_c, dy_c, dw_partial, batch, seq_len, chunk_size, channels, BLOCK_C=64
                )
                dw = dw_partial.sum(dim=0).to(w_c.dtype)
        return dx, dw


@triton.jit(do_not_specialize=["n_bt", "seq_len", "n_t_tiles"])
def _dynamic_sconv_k4_fwd_kernel(
    x_ptr,
    ws_ptr,
    wd_ptr,
    y_ptr,
    n_bt,
    seq_len,
    n_t_tiles,
    num_heads,
    head_dim,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if pid_bt >= n_bt:
        return
    b = pid_bt // n_t_tiles
    t_tile = pid_bt - b * n_t_tiles
    t0 = t_tile * BLOCK_T

    channels = num_heads * head_dim
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    c_offs = h * head_dim + offs_d

    # static_weight layout [4, C]: row == lag (0..3).
    ws0 = tl.load(ws_ptr + 0 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)
    ws1 = tl.load(ws_ptr + 1 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)
    ws2 = tl.load(ws_ptr + 2 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)
    ws3 = tl.load(ws_ptr + 3 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)

    offs_t = t0 + tl.arange(0, BLOCK_T)
    mask_t = offs_t < seq_len

    # dynamic_weights layout [B, L, H, 4]: last dim == lag (0..3).
    wd_base = ((b * seq_len + offs_t) * num_heads + h) * 4
    wd0 = tl.load(wd_ptr + wd_base + 0, mask=mask_t, other=0.0).to(tl.float32)
    wd1 = tl.load(wd_ptr + wd_base + 1, mask=mask_t, other=0.0).to(tl.float32)
    wd2 = tl.load(wd_ptr + wd_base + 2, mask=mask_t, other=0.0).to(tl.float32)
    wd3 = tl.load(wd_ptr + wd_base + 3, mask=mask_t, other=0.0).to(tl.float32)

    batch_base = b * seq_len * channels
    x0 = tl.load(
        x_ptr + batch_base + offs_t[:, None] * channels + c_offs[None, :],
        mask=mask_t[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m1 = offs_t - 1
    x1 = tl.load(
        x_ptr + batch_base + t_m1[:, None] * channels + c_offs[None, :],
        mask=((t_m1 >= 0) & mask_t)[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m2 = offs_t - 2
    x2 = tl.load(
        x_ptr + batch_base + t_m2[:, None] * channels + c_offs[None, :],
        mask=((t_m2 >= 0) & mask_t)[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m3 = offs_t - 3
    x3 = tl.load(
        x_ptr + batch_base + t_m3[:, None] * channels + c_offs[None, :],
        mask=((t_m3 >= 0) & mask_t)[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)

    acc = (
        (1.0 + ws0[None, :] + wd0[:, None]) * x0
        + (ws1[None, :] + wd1[:, None]) * x1
        + (ws2[None, :] + wd2[:, None]) * x2
        + (ws3[None, :] + wd3[:, None]) * x3
    ) * _INV_SQRT_9
    tl.store(
        y_ptr + batch_base + offs_t[:, None] * channels + c_offs[None, :], acc, mask=mask_t[:, None] & mask_d[None, :]
    )


@triton.jit(do_not_specialize=["n_bt", "seq_len", "n_t_tiles"])
def _dynamic_sconv_k4_bwd_kernel(
    x_ptr,
    ws_ptr,
    wd_ptr,
    dy_ptr,
    dx_ptr,
    dwd_ptr,
    n_bt,
    seq_len,
    n_t_tiles,
    num_heads,
    head_dim,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bt = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if pid_bt >= n_bt:
        return
    b = pid_bt // n_t_tiles
    t_tile = pid_bt - b * n_t_tiles
    t0 = t_tile * BLOCK_T

    channels = num_heads * head_dim
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    c_offs = h * head_dim + offs_d

    ws0 = tl.load(ws_ptr + 0 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)
    ws1 = tl.load(ws_ptr + 1 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)
    ws2 = tl.load(ws_ptr + 2 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)
    ws3 = tl.load(ws_ptr + 3 * channels + c_offs, mask=mask_d, other=0.0).to(tl.float32)

    offs_t = t0 + tl.arange(0, BLOCK_T)
    mask_t = offs_t < seq_len
    batch_base = b * seq_len * channels

    dy0 = tl.load(
        dy_ptr + batch_base + offs_t[:, None] * channels + c_offs[None, :],
        mask=mask_t[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_p1 = offs_t + 1
    m_p1 = t_p1 < seq_len
    dy1 = tl.load(
        dy_ptr + batch_base + t_p1[:, None] * channels + c_offs[None, :],
        mask=m_p1[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_p2 = offs_t + 2
    m_p2 = t_p2 < seq_len
    dy2 = tl.load(
        dy_ptr + batch_base + t_p2[:, None] * channels + c_offs[None, :],
        mask=m_p2[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_p3 = offs_t + 3
    m_p3 = t_p3 < seq_len
    dy3 = tl.load(
        dy_ptr + batch_base + t_p3[:, None] * channels + c_offs[None, :],
        mask=m_p3[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)

    wd0 = tl.load(wd_ptr + ((b * seq_len + offs_t) * num_heads + h) * 4 + 0, mask=mask_t, other=0.0).to(tl.float32)
    wd1 = tl.load(wd_ptr + ((b * seq_len + t_p1) * num_heads + h) * 4 + 1, mask=m_p1, other=0.0).to(tl.float32)
    wd2 = tl.load(wd_ptr + ((b * seq_len + t_p2) * num_heads + h) * 4 + 2, mask=m_p2, other=0.0).to(tl.float32)
    wd3 = tl.load(wd_ptr + ((b * seq_len + t_p3) * num_heads + h) * 4 + 3, mask=m_p3, other=0.0).to(tl.float32)

    dx = (
        (1.0 + ws0[None, :] + wd0[:, None]) * dy0
        + (ws1[None, :] + wd1[:, None]) * dy1
        + (ws2[None, :] + wd2[:, None]) * dy2
        + (ws3[None, :] + wd3[:, None]) * dy3
    ) * _INV_SQRT_9
    tl.store(
        dx_ptr + batch_base + offs_t[:, None] * channels + c_offs[None, :], dx, mask=mask_t[:, None] & mask_d[None, :]
    )

    # Reduce per-token dynamic-weight gradients over head_dim in the same launch.
    x0 = tl.load(
        x_ptr + batch_base + offs_t[:, None] * channels + c_offs[None, :],
        mask=mask_t[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m1 = offs_t - 1
    x1 = tl.load(
        x_ptr + batch_base + t_m1[:, None] * channels + c_offs[None, :],
        mask=((t_m1 >= 0) & mask_t)[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m2 = offs_t - 2
    x2 = tl.load(
        x_ptr + batch_base + t_m2[:, None] * channels + c_offs[None, :],
        mask=((t_m2 >= 0) & mask_t)[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    t_m3 = offs_t - 3
    x3 = tl.load(
        x_ptr + batch_base + t_m3[:, None] * channels + c_offs[None, :],
        mask=((t_m3 >= 0) & mask_t)[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)

    dwd_base = ((b * seq_len + offs_t) * num_heads + h) * 4
    tl.store(dwd_ptr + dwd_base + 0, tl.sum(dy0 * x0, axis=1) * _INV_SQRT_9, mask=mask_t)
    tl.store(dwd_ptr + dwd_base + 1, tl.sum(dy0 * x1, axis=1) * _INV_SQRT_9, mask=mask_t)
    tl.store(dwd_ptr + dwd_base + 2, tl.sum(dy0 * x2, axis=1) * _INV_SQRT_9, mask=mask_t)
    tl.store(dwd_ptr + dwd_base + 3, tl.sum(dy0 * x3, axis=1) * _INV_SQRT_9, mask=mask_t)


@triton.jit(do_not_specialize=["batch", "seq_len", "chunk_size"])
def _dynamic_sconv_k4_bwd_dws_kernel(
    x_ptr,
    dy_ptr,
    dws_partial_ptr,
    batch,
    seq_len,
    chunk_size,
    channels,
    BLOCK_C: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < channels

    total_n = batch * seq_len
    n_start = split_id * chunk_size
    n_end = tl.minimum(n_start + chunk_size, total_n)

    a0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    a3 = tl.zeros([BLOCK_C], dtype=tl.float32)

    for idx in range(n_start, n_end):
        b = idx // seq_len
        t = idx - b * seq_len
        base = b * seq_len * channels
        dy = tl.load(dy_ptr + base + t * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x0 = tl.load(x_ptr + base + t * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        a0 += dy * x0
        if t >= 1:
            x1 = tl.load(x_ptr + base + (t - 1) * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            a1 += dy * x1
        if t >= 2:
            x2 = tl.load(x_ptr + base + (t - 2) * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            a2 += dy * x2
        if t >= 3:
            x3 = tl.load(x_ptr + base + (t - 3) * channels + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            a3 += dy * x3

    out_base = split_id * 4 * channels
    tl.store(dws_partial_ptr + out_base + 0 * channels + offs_c, a0 * _INV_SQRT_9, mask=mask_c)
    tl.store(dws_partial_ptr + out_base + 1 * channels + offs_c, a1 * _INV_SQRT_9, mask=mask_c)
    tl.store(dws_partial_ptr + out_base + 2 * channels + offs_c, a2 * _INV_SQRT_9, mask=mask_c)
    tl.store(dws_partial_ptr + out_base + 3 * channels + offs_c, a3 * _INV_SQRT_9, mask=mask_c)


class _FusedDynamicShortConvK4(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, static_weight: torch.Tensor, dynamic_weights: torch.Tensor, num_heads: int
    ) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        ws_c = static_weight if static_weight.is_contiguous() else static_weight.contiguous()
        wd_c = dynamic_weights if dynamic_weights.is_contiguous() else dynamic_weights.contiguous()
        batch, seq_len, channels = x_c.shape
        head_dim = channels // num_heads
        y = torch.empty_like(x_c)
        if batch * seq_len > 0:
            block_t = 32
            block_d = max(16, triton.next_power_of_2(head_dim))
            n_t_tiles = triton.cdiv(seq_len, block_t)
            n_bt = batch * n_t_tiles
            _dynamic_sconv_k4_fwd_kernel[(n_bt, num_heads)](
                x_c, ws_c, wd_c, y, n_bt, seq_len, n_t_tiles, num_heads, head_dim, BLOCK_T=block_t, BLOCK_D=block_d
            )
        ctx.save_for_backward(x_c, ws_c, wd_c)
        ctx.num_heads = num_heads
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, ws_c, wd_c = ctx.saved_tensors
        num_heads = ctx.num_heads
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        batch, seq_len, channels = dy_c.shape
        head_dim = channels // num_heads
        needs_x, needs_wd = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        dx = torch.empty_like(dy_c) if needs_x else None
        dwd = torch.empty_like(wd_c) if needs_wd else None
        if (needs_x or needs_wd) and batch * seq_len > 0:
            dx_buf = dx if dx is not None else torch.empty_like(dy_c)
            dwd_buf = dwd if dwd is not None else torch.empty_like(wd_c)
            block_t = 32
            block_d = max(16, triton.next_power_of_2(head_dim))
            n_t_tiles = triton.cdiv(seq_len, block_t)
            n_bt = batch * n_t_tiles
            _dynamic_sconv_k4_bwd_kernel[(n_bt, num_heads)](
                x_c,
                ws_c,
                wd_c,
                dy_c,
                dx_buf,
                dwd_buf,
                n_bt,
                seq_len,
                n_t_tiles,
                num_heads,
                head_dim,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
            )
        dws = None
        if ctx.needs_input_grad[1]:
            total_n = batch * seq_len
            if total_n == 0:
                dws = torch.zeros_like(ws_c)
            else:
                splits = min(64, max(1, math.ceil(total_n / 64)))
                chunk_size = math.ceil(total_n / splits)
                dws_partial = torch.empty((splits, 4, channels), device=ws_c.device, dtype=torch.float32)
                _dynamic_sconv_k4_bwd_dws_kernel[(splits, triton.cdiv(channels, 64))](
                    x_c, dy_c, dws_partial, batch, seq_len, chunk_size, channels, BLOCK_C=64
                )
                dws = dws_partial.sum(dim=0).to(ws_c.dtype)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dws,
            dwd if ctx.needs_input_grad[2] else None,
            None,
        )


def fused_static_short_conv_k4(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``(causal_conv1d_k4(x, weight) + x) / sqrt(5)`` over token-major ``[B, L, C]`` with ``weight [C, 4]``."""
    return _FusedStaticShortConvK4.apply(x, weight)


def fused_dynamic_short_conv_k4(
    x: torch.Tensor, static_weight: torch.Tensor, dynamic_weights: torch.Tensor, num_heads: int
) -> torch.Tensor:
    """``(dyn_causal_conv1d_k4(x, static_weight + dynamic_weights) + x) / 3`` over ``[B, L, H*D]``."""
    return _FusedDynamicShortConvK4.apply(x, static_weight, dynamic_weights, num_heads)


def warm_short_convolution_kernels(
    device: torch.device, dtype: torch.dtype, hidden_size: int, kv_heads: int, head_dim: int
) -> None:
    """Compile static and dynamic K=4 short-convolution forward and backward kernels at load."""
    if device.type != "cuda":
        return
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        w_dtypes = (dtype,) if dtype == torch.float32 else (dtype, torch.float32)
        for channels in sorted({hidden_size, kv_heads * head_dim}):
            for w_dtype in w_dtypes:
                x = torch.zeros((1, 8, channels), device=device, dtype=dtype, requires_grad=True)
                w = torch.zeros((channels, 4), device=device, dtype=w_dtype, requires_grad=True)
                y = fused_static_short_conv_k4(x, w)
                torch.autograd.grad(y.sum(), (x, w))
        kv_dim = kv_heads * head_dim
        if head_dim <= 256:
            for w_dtype in w_dtypes:
                x = torch.zeros((1, 8, kv_dim), device=device, dtype=dtype, requires_grad=True)
                ws = torch.zeros((4, kv_dim), device=device, dtype=w_dtype, requires_grad=True)
                wd = torch.zeros((1, 8, kv_heads, 4), device=device, dtype=dtype, requires_grad=True)
                y = fused_dynamic_short_conv_k4(x, ws, wd, kv_heads)
                torch.autograd.grad(y.sum(), (x, ws, wd))
