"""Fused Triton kernels for Inkling 2's ``GatedOutputProjection``, ``MessageGate``, weighted ``RMSNorm``+cast and
mixed-precision decoder residual adds."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.attention_residual import as_2d_tokens as _as_2d

_SINGLE_PASS_MAX_HIDDEN = 4096


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_mul_fwd_kernel(x_ptr, g_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, x * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _sigmoid_mul_bwd_kernel(x_ptr, g_ptr, dy_ptr, dx_ptr, dg_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(dx_ptr + offs, dy * s, mask=mask)
    tl.store(dg_ptr + offs, dy * x * s * (1.0 - s), mask=mask)


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        g_c = gate_logits if gate_logits.is_contiguous() else gate_logits.contiguous()
        y = torch.empty_like(x_c)
        n_elem = x_c.numel()
        if n_elem > 0:
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n_elem, 1024),)](x_c, g_c, y, n_elem, BLOCK=1024)
        ctx.save_for_backward(x_c, g_c)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        n_elem = x_c.numel()
        if n_elem > 0:
            _sigmoid_mul_bwd_kernel[(triton.cdiv(n_elem, 1024),)](x_c, g_c, dy_c, dx, dg, n_elem, BLOCK=1024)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dg if ctx.needs_input_grad[1] else None,
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rms_norm_cat_fwd_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    rstd_ptr,
    n_tokens,
    hidden,
    stride_an,
    stride_bn,
    eps,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    a_base = n * stride_an
    b_base = n * stride_bn
    sq_a = 0.0
    sq_b = 0.0
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        a = tl.load(a_ptr + a_base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + b_base + offs, mask=mask, other=0.0).to(tl.float32)
        sq_a += tl.sum(a * a, axis=0)
        sq_b += tl.sum(b * b, axis=0)
    rstd_a = tl.rsqrt(sq_a / hidden + eps)
    rstd_b = tl.rsqrt(sq_b / hidden + eps)
    tl.store(rstd_ptr + n * 2 + 0, rstd_a)
    tl.store(rstd_ptr + n * 2 + 1, rstd_b)

    out_a = n * (2 * hidden)
    out_b = out_a + hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        a = tl.load(a_ptr + a_base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + b_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + out_a + offs, a * rstd_a, mask=mask)
        tl.store(out_ptr + out_b + offs, b * rstd_b, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _dual_rms_norm_cat_bwd_kernel(
    a_ptr,
    b_ptr,
    rstd_ptr,
    dy_ptr,
    da_ptr,
    db_ptr,
    n_tokens,
    hidden,
    stride_an,
    stride_bn,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    rstd_a = tl.load(rstd_ptr + n * 2 + 0)
    rstd_b = tl.load(rstd_ptr + n * 2 + 1)
    a_base = n * stride_an
    b_base = n * stride_bn
    dy_a_base = n * (2 * hidden)
    dy_b_base = dy_a_base + hidden

    dot_a = 0.0
    dot_b = 0.0
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        a = tl.load(a_ptr + a_base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + b_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_a = tl.load(dy_ptr + dy_a_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_b = tl.load(dy_ptr + dy_b_base + offs, mask=mask, other=0.0).to(tl.float32)
        dot_a += tl.sum(dy_a * a, axis=0)
        dot_b += tl.sum(dy_b * b, axis=0)

    c_a = (dot_a * rstd_a * rstd_a) / hidden
    c_b = (dot_b * rstd_b * rstd_b) / hidden

    out_base = n * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        a = tl.load(a_ptr + a_base + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + b_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_a = tl.load(dy_ptr + dy_a_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_b = tl.load(dy_ptr + dy_b_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(da_ptr + out_base + offs, rstd_a * (dy_a - c_a * a), mask=mask)
        tl.store(db_ptr + out_base + offs, rstd_b * (dy_b - c_b * b), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        prefix = a.shape[:-1]
        hidden = a.shape[-1]
        n_tokens = a.numel() // hidden
        a_2d = _as_2d(a, n_tokens, hidden)
        b_2d = _as_2d(b, n_tokens, hidden)
        out = torch.empty((n_tokens, 2 * hidden), device=a.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens, 2), device=a.device, dtype=torch.float32)
        if n_tokens > 0:
            block_h = 1024 if hidden >= 1024 else max(64, triton.next_power_of_2(hidden))
            _dual_rms_norm_cat_fwd_kernel[(n_tokens,)](
                a_2d,
                b_2d,
                out,
                rstd,
                n_tokens,
                hidden,
                a_2d.stride(0),
                b_2d.stride(0),
                float(eps),
                BLOCK_H=block_h,
                num_warps=8,
            )
        ctx.save_for_backward(a_2d, b_2d, rstd)
        ctx.prefix = prefix
        return out.view(*prefix, 2 * hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a_2d, b_2d, rstd = ctx.saved_tensors
        prefix = ctx.prefix
        n_tokens, hidden = a_2d.shape
        dy = (grad_out if grad_out.is_contiguous() else grad_out.contiguous()).view(n_tokens, 2 * hidden)
        da = torch.empty((n_tokens, hidden), device=a_2d.device, dtype=a_2d.dtype)
        db = torch.empty((n_tokens, hidden), device=b_2d.device, dtype=b_2d.dtype)
        if n_tokens > 0:
            block_h = 1024 if hidden >= 1024 else max(64, triton.next_power_of_2(hidden))
            _dual_rms_norm_cat_bwd_kernel[(n_tokens,)](
                a_2d,
                b_2d,
                rstd,
                dy,
                da,
                db,
                n_tokens,
                hidden,
                a_2d.stride(0),
                b_2d.stride(0),
                BLOCK_H=block_h,
                num_warps=8,
            )
        return (
            da.view(*prefix, hidden) if ctx.needs_input_grad[0] else None,
            db.view(*prefix, hidden) if ctx.needs_input_grad[1] else None,
            None,
            None,
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _message_mix_fwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    y_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mn,
    stride_fn,
    stride_gn,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if n >= n_tokens:
        return
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    h = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_ptr + n * stride_fn + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(g_ptr + n * stride_gn + offs, mask=mask, other=0.0).to(tl.float32))
    tl.store(y_ptr + n * hidden + offs, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _message_mix_bwd_kernel(
    h_ptr,
    m_ptr,
    f_ptr,
    g_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    df_ptr,
    dg_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mn,
    stride_fn,
    stride_gn,
    stride_dyn,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if n >= n_tokens:
        return
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    h = tl.load(h_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
    fg = tanh(tl.load(f_ptr + n * stride_fn + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tanh(tl.load(g_ptr + n * stride_gn + offs, mask=mask, other=0.0).to(tl.float32))
    dy = tl.load(dy_ptr + n * stride_dyn + offs, mask=mask, other=0.0).to(tl.float32)
    out_base = n * hidden
    tl.store(dh_ptr + out_base + offs, dy * (1.0 - fg), mask=mask)
    tl.store(dm_ptr + out_base + offs, dy * mg, mask=mask)
    tl.store(df_ptr + out_base + offs, -dy * h * (1.0 - fg * fg), mask=mask)
    tl.store(dg_ptr + out_base + offs, dy * m * (1.0 - mg * mg), mask=mask)


class _FusedMessageMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, msg_logits: torch.Tensor
    ) -> torch.Tensor:
        prefix = hidden.shape[:-1]
        hidden_dim = hidden.shape[-1]
        n_tokens = hidden.numel() // hidden_dim
        h_2d = _as_2d(hidden, n_tokens, hidden_dim)
        m_2d = _as_2d(message, n_tokens, hidden_dim)
        f_2d = _as_2d(forget_logits, n_tokens, hidden_dim)
        g_2d = _as_2d(msg_logits, n_tokens, hidden_dim)
        y = torch.empty((n_tokens, hidden_dim), device=h_2d.device, dtype=torch.float32)
        if n_tokens > 0:
            block_h = 1024 if hidden_dim >= 1024 else max(64, triton.next_power_of_2(hidden_dim))
            _message_mix_fwd_kernel[(n_tokens, triton.cdiv(hidden_dim, block_h))](
                h_2d,
                m_2d,
                f_2d,
                g_2d,
                y,
                n_tokens,
                hidden_dim,
                h_2d.stride(0),
                m_2d.stride(0),
                f_2d.stride(0),
                g_2d.stride(0),
                BLOCK_H=block_h,
                num_warps=8,
            )
        ctx.save_for_backward(h_2d, m_2d, f_2d, g_2d)
        ctx.prefix = prefix
        return y.view(*prefix, hidden_dim)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, f_2d, g_2d = ctx.saved_tensors
        prefix = ctx.prefix
        n_tokens, hidden_dim = h_2d.shape
        dy_2d = _as_2d(grad_out, n_tokens, hidden_dim)
        dh = torch.empty((n_tokens, hidden_dim), device=h_2d.device, dtype=h_2d.dtype)
        dm = torch.empty((n_tokens, hidden_dim), device=m_2d.device, dtype=m_2d.dtype)
        df = torch.empty((n_tokens, hidden_dim), device=f_2d.device, dtype=f_2d.dtype)
        dg = torch.empty((n_tokens, hidden_dim), device=g_2d.device, dtype=g_2d.dtype)
        if n_tokens > 0:
            block_h = 1024 if hidden_dim >= 1024 else max(64, triton.next_power_of_2(hidden_dim))
            _message_mix_bwd_kernel[(n_tokens, triton.cdiv(hidden_dim, block_h))](
                h_2d,
                m_2d,
                f_2d,
                g_2d,
                dy_2d,
                dh,
                dm,
                df,
                dg,
                n_tokens,
                hidden_dim,
                h_2d.stride(0),
                m_2d.stride(0),
                f_2d.stride(0),
                g_2d.stride(0),
                dy_2d.stride(0),
                BLOCK_H=block_h,
                num_warps=8,
            )
        return (
            dh.view(*prefix, hidden_dim) if ctx.needs_input_grad[0] else None,
            dm.view(*prefix, hidden_dim) if ctx.needs_input_grad[1] else None,
            df.view(*prefix, hidden_dim) if ctx.needs_input_grad[2] else None,
            dg.view(*prefix, hidden_dim) if ctx.needs_input_grad[3] else None,
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _rms_norm_cast_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_tokens,
    hidden,
    stride_xn,
    eps,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    x_base = n * stride_xn
    sq = 0.0
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        sq += tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(sq / hidden + eps)
    tl.store(rstd_ptr + n, rstd)

    y_base = n * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + y_base + offs, x * rstd * w, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _rms_norm_cast_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    n_tokens,
    hidden,
    stride_xn,
    stride_dyn,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    rstd = tl.load(rstd_ptr + n)
    x_base = n * stride_xn
    dy_base = n * stride_dyn
    dot = 0.0
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
        dot += tl.sum(dy * w * x, axis=0)
    c = (dot * rstd * rstd) / hidden

    dx_base = n * hidden
    for h0 in range(0, hidden, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        x = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + dx_base + offs, rstd * (dy * w - c * x), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "chunk_size"])
def _rms_norm_cast_bwd_dw_kernel(
    x_ptr,
    rstd_ptr,
    dy_ptr,
    dw_partial_ptr,
    n_tokens,
    chunk_size,
    hidden,
    stride_xn,
    stride_dyn,
    BLOCK_H: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden

    n_start = split_id * chunk_size
    n_end = tl.minimum(n_start + chunk_size, n_tokens)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for n in range(n_start, n_end):
        rstd = tl.load(rstd_ptr + n)
        x = tl.load(x_ptr + n * stride_xn + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + n * stride_dyn + offs, mask=mask, other=0.0).to(tl.float32)
        acc += dy * x * rstd
    tl.store(dw_partial_ptr + split_id * hidden + offs, acc, mask=mask)


class _FusedRMSNormCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        prefix = x.shape[:-1]
        hidden = x.shape[-1]
        n_tokens = x.numel() // hidden
        x_2d = _as_2d(x, n_tokens, hidden)
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        y = torch.empty((n_tokens, hidden), device=x_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens,), device=x_2d.device, dtype=torch.float32)
        if n_tokens > 0:
            block_h = 1024 if hidden >= 1024 else max(64, triton.next_power_of_2(hidden))
            _rms_norm_cast_fwd_kernel[(n_tokens,)](
                x_2d, w_c, y, rstd, n_tokens, hidden, x_2d.stride(0), float(eps), BLOCK_H=block_h, num_warps=8
            )
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.prefix = prefix
        return y.view(*prefix, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, w_c, rstd = ctx.saved_tensors
        prefix = ctx.prefix
        n_tokens, hidden = x_2d.shape
        dy_2d = _as_2d(grad_out, n_tokens, hidden)
        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty((n_tokens, hidden), device=x_2d.device, dtype=x_2d.dtype)
            if n_tokens > 0:
                block_h = 1024 if hidden >= 1024 else max(64, triton.next_power_of_2(hidden))
                _rms_norm_cast_bwd_dx_kernel[(n_tokens,)](
                    x_2d,
                    w_c,
                    rstd,
                    dy_2d,
                    dx_2d,
                    n_tokens,
                    hidden,
                    x_2d.stride(0),
                    dy_2d.stride(0),
                    BLOCK_H=block_h,
                    num_warps=8,
                )
            dx = dx_2d.view(*prefix, hidden)
        dw = None
        if ctx.needs_input_grad[1]:
            if n_tokens == 0:
                dw = torch.zeros_like(w_c)
            else:
                splits = min(64, max(1, math.ceil(n_tokens / 64)))
                chunk_size = math.ceil(n_tokens / splits)
                dw_partial = torch.empty((splits, hidden), device=w_c.device, dtype=torch.float32)
                block_h = 256
                _rms_norm_cast_bwd_dw_kernel[(splits, triton.cdiv(hidden, block_h))](
                    x_2d,
                    rstd,
                    dy_2d,
                    dw_partial,
                    n_tokens,
                    chunk_size,
                    hidden,
                    x_2d.stride(0),
                    dy_2d.stride(0),
                    BLOCK_H=block_h,
                )
                dw = dw_partial.sum(dim=0).to(w_c.dtype)
        return dx, dw, None, None


@triton.jit(do_not_specialize=["n_elem"])
def _add_cast_fwd_kernel(a_ptr, b_ptr, y_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + offs, a + b, mask=mask)


@triton.jit(do_not_specialize=["n_elem"])
def _add_cast_bwd_dual_kernel(dy_ptr, da_ptr, db_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(da_ptr + offs, dy, mask=mask)
    tl.store(db_ptr + offs, dy, mask=mask)


class _FusedAddCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        a_c = a if a.is_contiguous() else a.contiguous()
        b_c = b if b.is_contiguous() else b.contiguous()
        y = torch.empty(a_c.shape, device=a_c.device, dtype=out_dtype)
        n_elem = a_c.numel()
        if n_elem > 0:
            _add_cast_fwd_kernel[(triton.cdiv(n_elem, 1024),)](a_c, b_c, y, n_elem, BLOCK=1024)
        ctx.a_dtype = a_c.dtype
        ctx.b_dtype = b_c.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        n_elem = dy_c.numel()
        if needs_a and needs_b:
            if dy_c.dtype == ctx.a_dtype and dy_c.dtype != ctx.b_dtype:
                return dy_c, dy_c.to(ctx.b_dtype), None
            if dy_c.dtype == ctx.b_dtype and dy_c.dtype != ctx.a_dtype:
                return dy_c.to(ctx.a_dtype), dy_c, None
            da = torch.empty(dy_c.shape, device=dy_c.device, dtype=ctx.a_dtype)
            db = torch.empty(dy_c.shape, device=dy_c.device, dtype=ctx.b_dtype)
            if n_elem > 0:
                _add_cast_bwd_dual_kernel[(triton.cdiv(n_elem, 1024),)](dy_c, da, db, n_elem, BLOCK=1024)
            return da, db, None
        return (
            dy_c.to(ctx.a_dtype) if needs_a else None,
            dy_c.to(ctx.b_dtype) if needs_b else None,
            None,
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _message_mix_rms_norm_cast_fwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mn,
    stride_fgn,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused ``rms_norm((1 - tanh(f)) * h + tanh(g) * m) * w`` cast to ``y_ptr.dtype`` over packed ``fg [N, 2H]``."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    h_base = n * stride_hn
    m_base = n * stride_mn
    f_base = n * stride_fgn
    g_base = f_base + hidden
    y_base = n * hidden

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        fg_t = tanh(tl.load(fg_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        y = (1.0 - fg_t) * h
        m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
        mg_t = tanh(tl.load(fg_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        y = y + mg_t * m
        rstd = tl.rsqrt(tl.sum(y * y, axis=0) / hidden + eps)
        tl.store(rstd_ptr + n, rstd)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + y_base + offs, y * rstd * w, mask=mask)
    else:
        sq = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
            fg_t = tanh(tl.load(fg_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            mg_t = tanh(tl.load(fg_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            y = (1.0 - fg_t) * h + mg_t * m
            sq += tl.sum(y * y, axis=0)
        rstd = tl.rsqrt(sq / hidden + eps)
        tl.store(rstd_ptr + n, rstd)
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
            fg_t = tanh(tl.load(fg_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            mg_t = tanh(tl.load(fg_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = (1.0 - fg_t) * h + mg_t * m
            tl.store(y_ptr + y_base + offs, y * rstd * w, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _message_mix_rms_norm_cast_bwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dh_ptr,
    dm_ptr,
    dfg_ptr,
    ymix_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mn,
    stride_fgn,
    stride_dyn,
    SINGLE_PASS: tl.constexpr,
    WRITE_YMIX: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    rstd = tl.load(rstd_ptr + n)
    h_base = n * stride_hn
    m_base = n * stride_mn
    f_base = n * stride_fgn
    g_base = f_base + hidden
    dy_base = n * stride_dyn
    out_base = n * hidden
    df_base = n * (2 * hidden)
    dg_base = df_base + hidden

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
        fg_t = tanh(tl.load(fg_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        mg_t = tanh(tl.load(fg_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
        y = (1.0 - fg_t) * h + mg_t * m
        if WRITE_YMIX:
            tl.store(ymix_ptr + out_base + offs, y, mask=mask)
        dy_w = dy * w
        c = (tl.sum(dy_w * y, axis=0) * rstd * rstd) / hidden
        dy_mix = rstd * (dy_w - c * y)
        tl.store(dh_ptr + out_base + offs, dy_mix * (1.0 - fg_t), mask=mask)
        tl.store(dm_ptr + out_base + offs, dy_mix * mg_t, mask=mask)
        tl.store(dfg_ptr + df_base + offs, -dy_mix * h * (1.0 - fg_t * fg_t), mask=mask)
        tl.store(dfg_ptr + dg_base + offs, dy_mix * m * (1.0 - mg_t * mg_t), mask=mask)
    else:
        dot = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
            fg_t = tanh(tl.load(fg_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            mg_t = tanh(tl.load(fg_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (1.0 - fg_t) * h + mg_t * m
            if WRITE_YMIX:
                tl.store(ymix_ptr + out_base + offs, y, mask=mask)
            dot += tl.sum(dy * w * y, axis=0)
        c = (dot * rstd * rstd) / hidden
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            m = tl.load(m_ptr + m_base + offs, mask=mask, other=0.0).to(tl.float32)
            fg_t = tanh(tl.load(fg_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            mg_t = tanh(tl.load(fg_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            y = (1.0 - fg_t) * h + mg_t * m
            dy_mix = rstd * (dy * w - c * y)
            tl.store(dh_ptr + out_base + offs, dy_mix * (1.0 - fg_t), mask=mask)
            tl.store(dm_ptr + out_base + offs, dy_mix * mg_t, mask=mask)
            tl.store(dfg_ptr + df_base + offs, -dy_mix * h * (1.0 - fg_t * fg_t), mask=mask)
            tl.store(dfg_ptr + dg_base + offs, dy_mix * m * (1.0 - mg_t * mg_t), mask=mask)


class _FusedMessageGateNormCast(torch.autograd.Function):
    """Fuses packed ``(forget_gate_proj, message_gate_proj)`` + message mix + weighted RMSNorm + cast, recomputing
    the ``[N, 2H]`` gate logits from compact rank-``r`` ``z`` in backward so neither ``fg`` nor fp32 ``mixed`` is
    saved."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        m: torch.Tensor,
        z: torch.Tensor,
        w_fm: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        prefix = h.shape[:-1]
        hidden = h.shape[-1]
        n_tokens = h.numel() // hidden
        h_2d = _as_2d(h, n_tokens, hidden)
        m_2d = _as_2d(m, n_tokens, hidden)
        z_2d = _as_2d(z, n_tokens, z.shape[-1])
        nw_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()

        ac_enabled = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else w_fm.dtype
        with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
            fg = F.linear(z_2d.to(w_fm.dtype), w_fm)

        y = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens,), device=h_2d.device, dtype=torch.float32)
        if n_tokens > 0:
            single_pass = hidden <= _SINGLE_PASS_MAX_HIDDEN
            block_h = max(64, triton.next_power_of_2(hidden)) if single_pass else 512
            _message_mix_rms_norm_cast_fwd_kernel[(n_tokens,)](
                h_2d,
                m_2d,
                fg,
                nw_c,
                y,
                rstd,
                n_tokens,
                hidden,
                h_2d.stride(0),
                m_2d.stride(0),
                fg.stride(0),
                float(eps),
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=8 if single_pass and block_h >= 1024 else 4,
            )
        fg_dtype = fg.dtype
        del fg

        ctx.save_for_backward(h_2d, m_2d, z_2d, w_fm, nw_c, rstd)
        ctx.meta = (prefix, ac_enabled, ac_dtype, fg_dtype)
        return y.view(*prefix, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h_2d, m_2d, z_2d, w_fm, nw_c, rstd = ctx.saved_tensors
        prefix, ac_enabled, ac_dtype, fg_dtype = ctx.meta
        n_tokens, hidden = h_2d.shape
        dy_2d = _as_2d(grad_out, n_tokens, hidden)

        need_h, need_m, need_z, need_wfm, need_nw = ctx.needs_input_grad[:5]
        dh = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=h_2d.dtype)
        dm = torch.empty((n_tokens, hidden), device=m_2d.device, dtype=m_2d.dtype)
        dfg = torch.empty((n_tokens, 2 * hidden), device=h_2d.device, dtype=fg_dtype)
        ymix = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=torch.float32) if need_nw else dh

        if n_tokens > 0:
            with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
                fg = F.linear(z_2d.to(w_fm.dtype), w_fm)
            single_pass = hidden <= _SINGLE_PASS_MAX_HIDDEN
            block_h = max(64, triton.next_power_of_2(hidden)) if single_pass else 512
            _message_mix_rms_norm_cast_bwd_kernel[(n_tokens,)](
                h_2d,
                m_2d,
                fg,
                nw_c,
                rstd,
                dy_2d,
                dh,
                dm,
                dfg,
                ymix,
                n_tokens,
                hidden,
                h_2d.stride(0),
                m_2d.stride(0),
                fg.stride(0),
                dy_2d.stride(0),
                SINGLE_PASS=single_pass,
                WRITE_YMIX=need_nw,
                BLOCK_H=block_h,
                num_warps=8 if single_pass and block_h >= 1024 else 4,
            )
            del fg

        dz = None
        dw_fm = None
        if need_z or need_wfm:
            with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
                if need_z:
                    dz_2d = torch.mm(dfg, w_fm.to(dfg.dtype))
                    dz = dz_2d.to(z_2d.dtype).view(*prefix, z_2d.shape[-1])
                if need_wfm:
                    dw_fm = torch.mm(dfg.t(), z_2d.to(dfg.dtype)).to(w_fm.dtype)
        del dfg

        dnw = None
        if need_nw:
            if n_tokens == 0:
                dnw = torch.zeros_like(nw_c)
            else:
                splits = min(64, max(1, math.ceil(n_tokens / 64)))
                chunk_size = math.ceil(n_tokens / splits)
                dw_partial = torch.empty((splits, hidden), device=nw_c.device, dtype=torch.float32)
                _rms_norm_cast_bwd_dw_kernel[(splits, triton.cdiv(hidden, 256))](
                    ymix,
                    rstd,
                    dy_2d,
                    dw_partial,
                    n_tokens,
                    chunk_size,
                    hidden,
                    ymix.stride(0),
                    dy_2d.stride(0),
                    BLOCK_H=256,
                )
                dnw = dw_partial.sum(dim=0).to(nw_c.dtype)

        return (
            dh.view(*prefix, hidden) if need_h else None,
            dm.view(*prefix, hidden) if need_m else None,
            dz,
            dw_fm,
            dnw,
            None,
            None,
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _triple_dual_rms_norm_cat_fwd_kernel(
    h_ptr,
    mq_ptr,
    mk_ptr,
    mv_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    rstd_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mq,
    stride_mk,
    stride_mv,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Share one RMSNorm pass over ``h`` across the Q/K/V message gates of a sliding looped layer."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    h_base = n * stride_hn
    mq_base = n * stride_mq
    mk_base = n * stride_mk
    mv_base = n * stride_mv
    out_base = n * (2 * hidden)

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_h = tl.rsqrt(tl.sum(h * h, axis=0) / hidden + eps)
        nh = h * rstd_h
        tl.store(out_q_ptr + out_base + offs, nh, mask=mask)
        tl.store(out_k_ptr + out_base + offs, nh, mask=mask)
        tl.store(out_v_ptr + out_base + offs, nh, mask=mask)

        mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_q = tl.rsqrt(tl.sum(mq * mq, axis=0) / hidden + eps)
        tl.store(out_q_ptr + out_base + hidden + offs, mq * rstd_q, mask=mask)

        mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_k = tl.rsqrt(tl.sum(mk * mk, axis=0) / hidden + eps)
        tl.store(out_k_ptr + out_base + hidden + offs, mk * rstd_k, mask=mask)

        mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd_v = tl.rsqrt(tl.sum(mv * mv, axis=0) / hidden + eps)
        tl.store(out_v_ptr + out_base + hidden + offs, mv * rstd_v, mask=mask)

        tl.store(rstd_ptr + n * 4 + 0, rstd_h)
        tl.store(rstd_ptr + n * 4 + 1, rstd_q)
        tl.store(rstd_ptr + n * 4 + 2, rstd_k)
        tl.store(rstd_ptr + n * 4 + 3, rstd_v)
    else:
        sq_h = 0.0
        sq_q = 0.0
        sq_k = 0.0
        sq_v = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            sq_h += tl.sum(h * h, axis=0)
            sq_q += tl.sum(mq * mq, axis=0)
            sq_k += tl.sum(mk * mk, axis=0)
            sq_v += tl.sum(mv * mv, axis=0)
        rstd_h = tl.rsqrt(sq_h / hidden + eps)
        rstd_q = tl.rsqrt(sq_q / hidden + eps)
        rstd_k = tl.rsqrt(sq_k / hidden + eps)
        rstd_v = tl.rsqrt(sq_v / hidden + eps)
        tl.store(rstd_ptr + n * 4 + 0, rstd_h)
        tl.store(rstd_ptr + n * 4 + 1, rstd_q)
        tl.store(rstd_ptr + n * 4 + 2, rstd_k)
        tl.store(rstd_ptr + n * 4 + 3, rstd_v)
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            nh = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_h
            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_q
            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_k
            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32) * rstd_v
            tl.store(out_q_ptr + out_base + offs, nh, mask=mask)
            tl.store(out_k_ptr + out_base + offs, nh, mask=mask)
            tl.store(out_v_ptr + out_base + offs, nh, mask=mask)
            tl.store(out_q_ptr + out_base + hidden + offs, mq, mask=mask)
            tl.store(out_k_ptr + out_base + hidden + offs, mk, mask=mask)
            tl.store(out_v_ptr + out_base + hidden + offs, mv, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _triple_dual_rms_norm_cat_bwd_kernel(
    h_ptr,
    mq_ptr,
    mk_ptr,
    mv_ptr,
    rstd_ptr,
    dy_q_ptr,
    dy_k_ptr,
    dy_v_ptr,
    dh_ptr,
    dmq_ptr,
    dmk_ptr,
    dmv_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mq,
    stride_mk,
    stride_mv,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    rstd_h = tl.load(rstd_ptr + n * 4 + 0)
    rstd_q = tl.load(rstd_ptr + n * 4 + 1)
    rstd_k = tl.load(rstd_ptr + n * 4 + 2)
    rstd_v = tl.load(rstd_ptr + n * 4 + 3)
    h_base = n * stride_hn
    mq_base = n * stride_mq
    mk_base = n * stride_mk
    mv_base = n * stride_mv
    dy_base = n * (2 * hidden)
    out_base = n * hidden

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_h = (
            tl.load(dy_q_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            + tl.load(dy_k_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            + tl.load(dy_v_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
        )
        c_h = (tl.sum(dy_h * h, axis=0) * rstd_h * rstd_h) / hidden
        tl.store(dh_ptr + out_base + offs, rstd_h * (dy_h - c_h * h), mask=mask)

        mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_mq = tl.load(dy_q_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
        c_q = (tl.sum(dy_mq * mq, axis=0) * rstd_q * rstd_q) / hidden
        tl.store(dmq_ptr + out_base + offs, rstd_q * (dy_mq - c_q * mq), mask=mask)

        mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_mk = tl.load(dy_k_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
        c_k = (tl.sum(dy_mk * mk, axis=0) * rstd_k * rstd_k) / hidden
        tl.store(dmk_ptr + out_base + offs, rstd_k * (dy_mk - c_k * mk), mask=mask)

        mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
        dy_mv = tl.load(dy_v_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
        c_v = (tl.sum(dy_mv * mv, axis=0) * rstd_v * rstd_v) / hidden
        tl.store(dmv_ptr + out_base + offs, rstd_v * (dy_mv - c_v * mv), mask=mask)
    else:
        dot_h = 0.0
        dot_q = 0.0
        dot_k = 0.0
        dot_v = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy_h = (
                tl.load(dy_q_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                + tl.load(dy_k_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                + tl.load(dy_v_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            )
            dot_h += tl.sum(dy_h * h, axis=0)
            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            dot_q += tl.sum(
                tl.load(dy_q_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32) * mq, axis=0
            )
            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            dot_k += tl.sum(
                tl.load(dy_k_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32) * mk, axis=0
            )
            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            dot_v += tl.sum(
                tl.load(dy_v_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32) * mv, axis=0
            )
        c_h = (dot_h * rstd_h * rstd_h) / hidden
        c_q = (dot_q * rstd_q * rstd_q) / hidden
        c_k = (dot_k * rstd_k * rstd_k) / hidden
        c_v = (dot_v * rstd_v * rstd_v) / hidden
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy_h = (
                tl.load(dy_q_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                + tl.load(dy_k_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
                + tl.load(dy_v_ptr + dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            )
            tl.store(dh_ptr + out_base + offs, rstd_h * (dy_h - c_h * h), mask=mask)
            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy_mq = tl.load(dy_q_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dmq_ptr + out_base + offs, rstd_q * (dy_mq - c_q * mq), mask=mask)
            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy_mk = tl.load(dy_k_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dmk_ptr + out_base + offs, rstd_k * (dy_mk - c_k * mk), mask=mask)
            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy_mv = tl.load(dy_v_ptr + dy_base + hidden + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dmv_ptr + out_base + offs, rstd_v * (dy_mv - c_v * mv), mask=mask)


class _FusedTripleDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        mq: torch.Tensor,
        mk: torch.Tensor,
        mv: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix = h.shape[:-1]
        hidden = h.shape[-1]
        n_tokens = h.numel() // hidden
        h_2d = _as_2d(h, n_tokens, hidden)
        mq_2d = _as_2d(mq, n_tokens, hidden)
        mk_2d = _as_2d(mk, n_tokens, hidden)
        mv_2d = _as_2d(mv, n_tokens, hidden)
        out_q = torch.empty((n_tokens, 2 * hidden), device=h.device, dtype=out_dtype)
        out_k = torch.empty((n_tokens, 2 * hidden), device=h.device, dtype=out_dtype)
        out_v = torch.empty((n_tokens, 2 * hidden), device=h.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens, 4), device=h.device, dtype=torch.float32)
        if n_tokens > 0:
            single_pass = hidden <= _SINGLE_PASS_MAX_HIDDEN
            block_h = max(64, triton.next_power_of_2(hidden)) if single_pass else 512
            _triple_dual_rms_norm_cat_fwd_kernel[(n_tokens,)](
                h_2d,
                mq_2d,
                mk_2d,
                mv_2d,
                out_q,
                out_k,
                out_v,
                rstd,
                n_tokens,
                hidden,
                h_2d.stride(0),
                mq_2d.stride(0),
                mk_2d.stride(0),
                mv_2d.stride(0),
                float(eps),
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=8 if single_pass and block_h >= 1024 else 4,
            )
        ctx.save_for_backward(h_2d, mq_2d, mk_2d, mv_2d, rstd)
        ctx.prefix = prefix
        return out_q.view(*prefix, 2 * hidden), out_k.view(*prefix, 2 * hidden), out_v.view(*prefix, 2 * hidden)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor):
        h_2d, mq_2d, mk_2d, mv_2d, rstd = ctx.saved_tensors
        prefix = ctx.prefix
        n_tokens, hidden = h_2d.shape
        dy_q = (grad_q if grad_q.is_contiguous() else grad_q.contiguous()).view(n_tokens, 2 * hidden)
        dy_k = (grad_k if grad_k.is_contiguous() else grad_k.contiguous()).view(n_tokens, 2 * hidden)
        dy_v = (grad_v if grad_v.is_contiguous() else grad_v.contiguous()).view(n_tokens, 2 * hidden)
        dh = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=h_2d.dtype)
        dmq = torch.empty((n_tokens, hidden), device=mq_2d.device, dtype=mq_2d.dtype)
        dmk = torch.empty((n_tokens, hidden), device=mk_2d.device, dtype=mk_2d.dtype)
        dmv = torch.empty((n_tokens, hidden), device=mv_2d.device, dtype=mv_2d.dtype)
        if n_tokens > 0:
            single_pass = hidden <= _SINGLE_PASS_MAX_HIDDEN
            block_h = max(64, triton.next_power_of_2(hidden)) if single_pass else 512
            _triple_dual_rms_norm_cat_bwd_kernel[(n_tokens,)](
                h_2d,
                mq_2d,
                mk_2d,
                mv_2d,
                rstd,
                dy_q,
                dy_k,
                dy_v,
                dh,
                dmq,
                dmk,
                dmv,
                n_tokens,
                hidden,
                h_2d.stride(0),
                mq_2d.stride(0),
                mk_2d.stride(0),
                mv_2d.stride(0),
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=8 if single_pass and block_h >= 1024 else 4,
            )
        return (
            dh.view(*prefix, hidden) if ctx.needs_input_grad[0] else None,
            dmq.view(*prefix, hidden) if ctx.needs_input_grad[1] else None,
            dmk.view(*prefix, hidden) if ctx.needs_input_grad[2] else None,
            dmv.view(*prefix, hidden) if ctx.needs_input_grad[3] else None,
            None,
            None,
        )


@triton.jit(do_not_specialize=["n_tokens"])
def _triple_message_mix_rms_norm_cast_fwd_kernel(
    h_ptr,
    mq_ptr,
    mk_ptr,
    mv_ptr,
    fg_q_ptr,
    fg_k_ptr,
    fg_v_ptr,
    w_ptr,
    out_q_ptr,
    out_k_ptr,
    out_v_ptr,
    rstd_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mq,
    stride_mk,
    stride_mv,
    stride_fg,
    eps,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fused Q/K/V message-mix + shared weighted RMSNorm + cast reading ``h`` and ``w`` once per tile."""
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    h_base = n * stride_hn
    mq_base = n * stride_mq
    mk_base = n * stride_mk
    mv_base = n * stride_mv
    f_base = n * stride_fg
    g_base = f_base + hidden
    y_base = n * hidden

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
        fq = tanh(tl.load(fg_q_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        gq = tanh(tl.load(fg_q_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        yq = (1.0 - fq) * h + gq * mq
        rstd_q = tl.rsqrt(tl.sum(yq * yq, axis=0) / hidden + eps)
        tl.store(rstd_ptr + n * 3 + 0, rstd_q)
        tl.store(out_q_ptr + y_base + offs, yq * rstd_q * w, mask=mask)

        mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
        fk = tanh(tl.load(fg_k_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        gk = tanh(tl.load(fg_k_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        yk = (1.0 - fk) * h + gk * mk
        rstd_k = tl.rsqrt(tl.sum(yk * yk, axis=0) / hidden + eps)
        tl.store(rstd_ptr + n * 3 + 1, rstd_k)
        tl.store(out_k_ptr + y_base + offs, yk * rstd_k * w, mask=mask)

        mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
        fv = tanh(tl.load(fg_v_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        gv = tanh(tl.load(fg_v_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        yv = (1.0 - fv) * h + gv * mv
        rstd_v = tl.rsqrt(tl.sum(yv * yv, axis=0) / hidden + eps)
        tl.store(rstd_ptr + n * 3 + 2, rstd_v)
        tl.store(out_v_ptr + y_base + offs, yv * rstd_v * w, mask=mask)
    else:
        sq_q = 0.0
        sq_k = 0.0
        sq_v = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)

            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            fq = tanh(tl.load(fg_q_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gq = tanh(tl.load(fg_q_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            yq = (1.0 - fq) * h + gq * mq
            sq_q += tl.sum(yq * yq, axis=0)

            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            fk = tanh(tl.load(fg_k_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gk = tanh(tl.load(fg_k_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            yk = (1.0 - fk) * h + gk * mk
            sq_k += tl.sum(yk * yk, axis=0)

            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            fv = tanh(tl.load(fg_v_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gv = tanh(tl.load(fg_v_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            yv = (1.0 - fv) * h + gv * mv
            sq_v += tl.sum(yv * yv, axis=0)

        rstd_q = tl.rsqrt(sq_q / hidden + eps)
        rstd_k = tl.rsqrt(sq_k / hidden + eps)
        rstd_v = tl.rsqrt(sq_v / hidden + eps)
        tl.store(rstd_ptr + n * 3 + 0, rstd_q)
        tl.store(rstd_ptr + n * 3 + 1, rstd_k)
        tl.store(rstd_ptr + n * 3 + 2, rstd_v)

        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            fq = tanh(tl.load(fg_q_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gq = tanh(tl.load(fg_q_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            tl.store(out_q_ptr + y_base + offs, ((1.0 - fq) * h + gq * mq) * rstd_q * w, mask=mask)

            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            fk = tanh(tl.load(fg_k_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gk = tanh(tl.load(fg_k_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            tl.store(out_k_ptr + y_base + offs, ((1.0 - fk) * h + gk * mk) * rstd_k * w, mask=mask)

            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            fv = tanh(tl.load(fg_v_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gv = tanh(tl.load(fg_v_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            tl.store(out_v_ptr + y_base + offs, ((1.0 - fv) * h + gv * mv) * rstd_v * w, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _triple_message_mix_rms_norm_cast_bwd_kernel(
    h_ptr,
    mq_ptr,
    mk_ptr,
    mv_ptr,
    fg_q_ptr,
    fg_k_ptr,
    fg_v_ptr,
    w_ptr,
    rstd_ptr,
    dy_q_ptr,
    dy_k_ptr,
    dy_v_ptr,
    dh_ptr,
    dmq_ptr,
    dmk_ptr,
    dmv_ptr,
    dfg_q_ptr,
    dfg_k_ptr,
    dfg_v_ptr,
    n_tokens,
    hidden,
    stride_hn,
    stride_mq,
    stride_mk,
    stride_mv,
    stride_fg,
    stride_dyq,
    stride_dyk,
    stride_dyv,
    SINGLE_PASS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    if n >= n_tokens:
        return
    h_base = n * stride_hn
    mq_base = n * stride_mq
    mk_base = n * stride_mk
    mv_base = n * stride_mv
    f_base = n * stride_fg
    g_base = f_base + hidden
    dyq_base = n * stride_dyq
    dyk_base = n * stride_dyk
    dyv_base = n * stride_dyv
    out_base = n * hidden
    df_base = n * (2 * hidden)
    dg_base = df_base + hidden
    rstd_q = tl.load(rstd_ptr + n * 3 + 0)
    rstd_k = tl.load(rstd_ptr + n * 3 + 1)
    rstd_v = tl.load(rstd_ptr + n * 3 + 2)

    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < hidden
        h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
        fq = tanh(tl.load(fg_q_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        gq = tanh(tl.load(fg_q_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        dyq_w = tl.load(dy_q_ptr + dyq_base + offs, mask=mask, other=0.0).to(tl.float32) * w
        yq = (1.0 - fq) * h + gq * mq
        dy_mix_q = rstd_q * (dyq_w - ((tl.sum(dyq_w * yq, axis=0) * rstd_q * rstd_q) / hidden) * yq)
        dh_acc = dy_mix_q * (1.0 - fq)
        tl.store(dmq_ptr + out_base + offs, dy_mix_q * gq, mask=mask)
        tl.store(dfg_q_ptr + df_base + offs, -dy_mix_q * h * (1.0 - fq * fq), mask=mask)
        tl.store(dfg_q_ptr + dg_base + offs, dy_mix_q * mq * (1.0 - gq * gq), mask=mask)

        mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
        fk = tanh(tl.load(fg_k_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        gk = tanh(tl.load(fg_k_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        dyk_w = tl.load(dy_k_ptr + dyk_base + offs, mask=mask, other=0.0).to(tl.float32) * w
        yk = (1.0 - fk) * h + gk * mk
        dy_mix_k = rstd_k * (dyk_w - ((tl.sum(dyk_w * yk, axis=0) * rstd_k * rstd_k) / hidden) * yk)
        dh_acc = dh_acc + dy_mix_k * (1.0 - fk)
        tl.store(dmk_ptr + out_base + offs, dy_mix_k * gk, mask=mask)
        tl.store(dfg_k_ptr + df_base + offs, -dy_mix_k * h * (1.0 - fk * fk), mask=mask)
        tl.store(dfg_k_ptr + dg_base + offs, dy_mix_k * mk * (1.0 - gk * gk), mask=mask)

        mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
        fv = tanh(tl.load(fg_v_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
        gv = tanh(tl.load(fg_v_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
        dyv_w = tl.load(dy_v_ptr + dyv_base + offs, mask=mask, other=0.0).to(tl.float32) * w
        yv = (1.0 - fv) * h + gv * mv
        dy_mix_v = rstd_v * (dyv_w - ((tl.sum(dyv_w * yv, axis=0) * rstd_v * rstd_v) / hidden) * yv)
        dh_acc = dh_acc + dy_mix_v * (1.0 - fv)
        tl.store(dmv_ptr + out_base + offs, dy_mix_v * gv, mask=mask)
        tl.store(dfg_v_ptr + df_base + offs, -dy_mix_v * h * (1.0 - fv * fv), mask=mask)
        tl.store(dfg_v_ptr + dg_base + offs, dy_mix_v * mv * (1.0 - gv * gv), mask=mask)

        tl.store(dh_ptr + out_base + offs, dh_acc, mask=mask)
    else:
        dot_q = 0.0
        dot_k = 0.0
        dot_v = 0.0
        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            fq = tanh(tl.load(fg_q_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gq = tanh(tl.load(fg_q_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            dyq_w = tl.load(dy_q_ptr + dyq_base + offs, mask=mask, other=0.0).to(tl.float32) * w
            dot_q += tl.sum(dyq_w * ((1.0 - fq) * h + gq * mq), axis=0)

            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            fk = tanh(tl.load(fg_k_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gk = tanh(tl.load(fg_k_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            dyk_w = tl.load(dy_k_ptr + dyk_base + offs, mask=mask, other=0.0).to(tl.float32) * w
            dot_k += tl.sum(dyk_w * ((1.0 - fk) * h + gk * mk), axis=0)

            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            fv = tanh(tl.load(fg_v_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gv = tanh(tl.load(fg_v_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            dyv_w = tl.load(dy_v_ptr + dyv_base + offs, mask=mask, other=0.0).to(tl.float32) * w
            dot_v += tl.sum(dyv_w * ((1.0 - fv) * h + gv * mv), axis=0)

        c_q = (dot_q * rstd_q * rstd_q) / hidden
        c_k = (dot_k * rstd_k * rstd_k) / hidden
        c_v = (dot_v * rstd_v * rstd_v) / hidden

        for h0 in range(0, hidden, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < hidden
            h = tl.load(h_ptr + h_base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            mq = tl.load(mq_ptr + mq_base + offs, mask=mask, other=0.0).to(tl.float32)
            fq = tanh(tl.load(fg_q_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gq = tanh(tl.load(fg_q_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            dyq_w = tl.load(dy_q_ptr + dyq_base + offs, mask=mask, other=0.0).to(tl.float32) * w
            yq = (1.0 - fq) * h + gq * mq
            dy_mix_q = rstd_q * (dyq_w - c_q * yq)
            dh_acc = dy_mix_q * (1.0 - fq)
            tl.store(dmq_ptr + out_base + offs, dy_mix_q * gq, mask=mask)
            tl.store(dfg_q_ptr + df_base + offs, -dy_mix_q * h * (1.0 - fq * fq), mask=mask)
            tl.store(dfg_q_ptr + dg_base + offs, dy_mix_q * mq * (1.0 - gq * gq), mask=mask)

            mk = tl.load(mk_ptr + mk_base + offs, mask=mask, other=0.0).to(tl.float32)
            fk = tanh(tl.load(fg_k_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gk = tanh(tl.load(fg_k_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            dyk_w = tl.load(dy_k_ptr + dyk_base + offs, mask=mask, other=0.0).to(tl.float32) * w
            yk = (1.0 - fk) * h + gk * mk
            dy_mix_k = rstd_k * (dyk_w - c_k * yk)
            dh_acc = dh_acc + dy_mix_k * (1.0 - fk)
            tl.store(dmk_ptr + out_base + offs, dy_mix_k * gk, mask=mask)
            tl.store(dfg_k_ptr + df_base + offs, -dy_mix_k * h * (1.0 - fk * fk), mask=mask)
            tl.store(dfg_k_ptr + dg_base + offs, dy_mix_k * mk * (1.0 - gk * gk), mask=mask)

            mv = tl.load(mv_ptr + mv_base + offs, mask=mask, other=0.0).to(tl.float32)
            fv = tanh(tl.load(fg_v_ptr + f_base + offs, mask=mask, other=0.0).to(tl.float32))
            gv = tanh(tl.load(fg_v_ptr + g_base + offs, mask=mask, other=0.0).to(tl.float32))
            dyv_w = tl.load(dy_v_ptr + dyv_base + offs, mask=mask, other=0.0).to(tl.float32) * w
            yv = (1.0 - fv) * h + gv * mv
            dy_mix_v = rstd_v * (dyv_w - c_v * yv)
            dh_acc = dh_acc + dy_mix_v * (1.0 - fv)
            tl.store(dmv_ptr + out_base + offs, dy_mix_v * gv, mask=mask)
            tl.store(dfg_v_ptr + df_base + offs, -dy_mix_v * h * (1.0 - fv * fv), mask=mask)
            tl.store(dfg_v_ptr + dg_base + offs, dy_mix_v * mv * (1.0 - gv * gv), mask=mask)

            tl.store(dh_ptr + out_base + offs, dh_acc, mask=mask)


def _triple_gate_register_cap(hidden: torch.Tensor, block_h: int) -> int | None:
    # On SM100, one 256-thread block with 204 registers/thread leaves too little room
    # for a second CTA. A 128-register cap allows two resident blocks on wide QKV mixes.
    if block_h >= 2048 and torch.cuda.get_device_capability(hidden.device) == (10, 0):
        return 128
    return None


class _FusedTripleMessageGateNormCast(torch.autograd.Function):
    """Fuses all three Q/K/V message gates + shared frozen ``input_layernorm`` + cast on sliding looped layers,
    recomputing ``fg_{q,k,v}`` from compact ``z_{q,k,v}`` in backward and fusing ``dh = dh_q + dh_k + dh_v``."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        mq: torch.Tensor,
        mk: torch.Tensor,
        mv: torch.Tensor,
        zq: torch.Tensor,
        zk: torch.Tensor,
        zv: torch.Tensor,
        w_q: torch.Tensor,
        w_k: torch.Tensor,
        w_v: torch.Tensor,
        norm_w: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix = h.shape[:-1]
        hidden = h.shape[-1]
        n_tokens = h.numel() // hidden
        h_2d = _as_2d(h, n_tokens, hidden)
        mq_2d = _as_2d(mq, n_tokens, hidden)
        mk_2d = _as_2d(mk, n_tokens, hidden)
        mv_2d = _as_2d(mv, n_tokens, hidden)
        zq_2d = _as_2d(zq, n_tokens, zq.shape[-1])
        zk_2d = _as_2d(zk, n_tokens, zk.shape[-1])
        zv_2d = _as_2d(zv, n_tokens, zv.shape[-1])
        nw_c = norm_w if norm_w.is_contiguous() else norm_w.contiguous()

        ac_enabled = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else w_q.dtype
        with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
            fg_q = F.linear(zq_2d.to(w_q.dtype), w_q)
            fg_k = F.linear(zk_2d.to(w_k.dtype), w_k)
            fg_v = F.linear(zv_2d.to(w_v.dtype), w_v)

        out_q = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=out_dtype)
        out_k = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=out_dtype)
        out_v = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=out_dtype)
        rstd = torch.empty((n_tokens, 3), device=h_2d.device, dtype=torch.float32)
        if n_tokens > 0:
            single_pass = hidden <= _SINGLE_PASS_MAX_HIDDEN
            block_h = max(64, triton.next_power_of_2(hidden)) if single_pass else 512
            _triple_message_mix_rms_norm_cast_fwd_kernel[(n_tokens,)](
                h_2d,
                mq_2d,
                mk_2d,
                mv_2d,
                fg_q,
                fg_k,
                fg_v,
                nw_c,
                out_q,
                out_k,
                out_v,
                rstd,
                n_tokens,
                hidden,
                h_2d.stride(0),
                mq_2d.stride(0),
                mk_2d.stride(0),
                mv_2d.stride(0),
                fg_q.stride(0),
                float(eps),
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=8 if single_pass and block_h >= 1024 else 4,
                maxnreg=_triple_gate_register_cap(h_2d, block_h),
            )
        fg_dtype = fg_q.dtype
        del fg_q, fg_k, fg_v

        ctx.save_for_backward(h_2d, mq_2d, mk_2d, mv_2d, zq_2d, zk_2d, zv_2d, w_q, w_k, w_v, nw_c, rstd)
        ctx.meta = (prefix, ac_enabled, ac_dtype, fg_dtype)
        return out_q.view(*prefix, hidden), out_k.view(*prefix, hidden), out_v.view(*prefix, hidden)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor, grad_v: torch.Tensor):
        h_2d, mq_2d, mk_2d, mv_2d, zq_2d, zk_2d, zv_2d, w_q, w_k, w_v, nw_c, rstd = ctx.saved_tensors
        prefix, ac_enabled, ac_dtype, fg_dtype = ctx.meta
        n_tokens, hidden = h_2d.shape
        dy_q = _as_2d(grad_q, n_tokens, hidden)
        dy_k = _as_2d(grad_k, n_tokens, hidden)
        dy_v = _as_2d(grad_v, n_tokens, hidden)

        dh = torch.empty((n_tokens, hidden), device=h_2d.device, dtype=h_2d.dtype)
        dmq = torch.empty((n_tokens, hidden), device=mq_2d.device, dtype=mq_2d.dtype)
        dmk = torch.empty((n_tokens, hidden), device=mk_2d.device, dtype=mk_2d.dtype)
        dmv = torch.empty((n_tokens, hidden), device=mv_2d.device, dtype=mv_2d.dtype)
        dfg_q = torch.empty((n_tokens, 2 * hidden), device=h_2d.device, dtype=fg_dtype)
        dfg_k = torch.empty((n_tokens, 2 * hidden), device=h_2d.device, dtype=fg_dtype)
        dfg_v = torch.empty((n_tokens, 2 * hidden), device=h_2d.device, dtype=fg_dtype)

        if n_tokens > 0:
            with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
                fg_q = F.linear(zq_2d.to(w_q.dtype), w_q)
                fg_k = F.linear(zk_2d.to(w_k.dtype), w_k)
                fg_v = F.linear(zv_2d.to(w_v.dtype), w_v)
            single_pass = hidden <= _SINGLE_PASS_MAX_HIDDEN
            block_h = max(64, triton.next_power_of_2(hidden)) if single_pass else 512
            _triple_message_mix_rms_norm_cast_bwd_kernel[(n_tokens,)](
                h_2d,
                mq_2d,
                mk_2d,
                mv_2d,
                fg_q,
                fg_k,
                fg_v,
                nw_c,
                rstd,
                dy_q,
                dy_k,
                dy_v,
                dh,
                dmq,
                dmk,
                dmv,
                dfg_q,
                dfg_k,
                dfg_v,
                n_tokens,
                hidden,
                h_2d.stride(0),
                mq_2d.stride(0),
                mk_2d.stride(0),
                mv_2d.stride(0),
                fg_q.stride(0),
                dy_q.stride(0),
                dy_k.stride(0),
                dy_v.stride(0),
                SINGLE_PASS=single_pass,
                BLOCK_H=block_h,
                num_warps=8 if single_pass and block_h >= 1024 else 4,
                maxnreg=_triple_gate_register_cap(h_2d, block_h),
            )
            del fg_q, fg_k, fg_v

        dz_q = dz_k = dz_v = None
        with torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype):
            if ctx.needs_input_grad[4]:
                dz_q = torch.mm(dfg_q, w_q.to(dfg_q.dtype)).to(zq_2d.dtype).view(*prefix, zq_2d.shape[-1])
            if ctx.needs_input_grad[5]:
                dz_k = torch.mm(dfg_k, w_k.to(dfg_k.dtype)).to(zk_2d.dtype).view(*prefix, zk_2d.shape[-1])
            if ctx.needs_input_grad[6]:
                dz_v = torch.mm(dfg_v, w_v.to(dfg_v.dtype)).to(zv_2d.dtype).view(*prefix, zv_2d.shape[-1])
        del dfg_q, dfg_k, dfg_v

        return (
            dh.view(*prefix, hidden) if ctx.needs_input_grad[0] else None,
            dmq.view(*prefix, hidden) if ctx.needs_input_grad[1] else None,
            dmk.view(*prefix, hidden) if ctx.needs_input_grad[2] else None,
            dmv.view(*prefix, hidden) if ctx.needs_input_grad[3] else None,
            dz_q,
            dz_k,
            dz_v,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_message_gate_norm_cast(
    hidden: torch.Tensor,
    message: torch.Tensor,
    gate_hidden: torch.Tensor,
    packed_fm_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused packed ``(forget, message)`` projection + tanh-mix + weighted RMSNorm + cast, without saving ``fg`` or
    fp32 ``mixed``."""
    if hidden.is_cuda:
        return _FusedMessageGateNormCast.apply(
            hidden, message, gate_hidden, packed_fm_weight, norm_weight, float(eps), out_dtype
        )
    fg = F.linear(gate_hidden.to(packed_fm_weight.dtype), packed_fm_weight)
    h_dim = hidden.shape[-1]
    mixed = fused_message_mix(hidden, message, fg[..., :h_dim], fg[..., h_dim:])
    return fused_rms_norm_cast(mixed, norm_weight, eps, out_dtype)


def fused_triple_dual_rms_norm_cat(
    hidden: torch.Tensor,
    q_message: torch.Tensor,
    k_message: torch.Tensor,
    v_message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 3-way dual RMSNorm+cat sharing one pass over ``hidden``."""
    if hidden.is_cuda:
        return _FusedTripleDualRMSNormCat.apply(hidden, q_message, k_message, v_message, float(eps), out_dtype)
    return (
        fused_dual_rms_norm_cat(hidden, q_message, eps, out_dtype),
        fused_dual_rms_norm_cat(hidden, k_message, eps, out_dtype),
        fused_dual_rms_norm_cat(hidden, v_message, eps, out_dtype),
    )


def fused_triple_message_gate_norm_cast(
    hidden: torch.Tensor,
    q_message: torch.Tensor,
    k_message: torch.Tensor,
    v_message: torch.Tensor,
    z_q: torch.Tensor,
    z_k: torch.Tensor,
    z_v: torch.Tensor,
    w_fm_q: torch.Tensor,
    w_fm_k: torch.Tensor,
    w_fm_v: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 3-way Q/K/V message-mix + shared frozen weighted RMSNorm + cast."""
    if (
        hidden.is_cuda
        and not norm_weight.requires_grad
        and not (w_fm_q.requires_grad or w_fm_k.requires_grad or w_fm_v.requires_grad)
        and w_fm_q.dtype == w_fm_k.dtype == w_fm_v.dtype
    ):
        return _FusedTripleMessageGateNormCast.apply(
            hidden,
            q_message,
            k_message,
            v_message,
            z_q,
            z_k,
            z_v,
            w_fm_q,
            w_fm_k,
            w_fm_v,
            norm_weight,
            float(eps),
            out_dtype,
        )
    return (
        fused_message_gate_norm_cast(hidden, q_message, z_q, w_fm_q, norm_weight, eps, out_dtype),
        fused_message_gate_norm_cast(hidden, k_message, z_k, w_fm_k, norm_weight, eps, out_dtype),
        fused_message_gate_norm_cast(hidden, v_message, z_v, w_fm_v, norm_weight, eps, out_dtype),
    )


def fused_sigmoid_mul(x: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``(x.float() * sigmoid(gate_logits.float())).to(x.dtype)`` in one Triton kernel."""
    if x.is_cuda and x.shape == gate_logits.shape:
        return _FusedSigmoidMul.apply(x, gate_logits)
    return (x.float() * torch.sigmoid(gate_logits.float())).to(x.dtype)


def fused_dual_rms_norm_cat(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``cat([rms_norm(hidden), rms_norm(message)], dim=-1).to(out_dtype)`` in one Triton kernel."""
    if hidden.is_cuda:
        return _FusedDualRMSNormCat.apply(hidden, message, float(eps), out_dtype)
    h, m = hidden.float(), message.float()
    nh = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps)
    nm = m * torch.rsqrt(m.square().mean(-1, keepdim=True) + eps)
    return torch.cat([nh, nm], dim=-1).to(out_dtype)


def fused_message_mix(
    hidden: torch.Tensor, message: torch.Tensor, forget_logits: torch.Tensor, msg_logits: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden + tanh(msg_logits) * message`` in fp32 in one Triton kernel."""
    if hidden.is_cuda:
        return _FusedMessageMix.apply(hidden, message, forget_logits, msg_logits)
    return (1.0 - torch.tanh(forget_logits.float())) * hidden.float() + torch.tanh(
        msg_logits.float()
    ) * message.float()


def fused_rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``(weight.float() * x.float() * rsqrt(mean(x^2) + eps)).to(out_dtype)`` in one Triton kernel."""
    if x.is_cuda:
        return _FusedRMSNormCast.apply(x, weight, float(eps), out_dtype)
    xf = x.float()
    return (weight.float() * xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(out_dtype)


def fused_add_cast(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """``(a.float() + b.float()).to(out_dtype)`` in one Triton kernel."""
    if a.is_cuda and a.shape == b.shape:
        return _FusedAddCast.apply(a, b, out_dtype)
    return (a.float() + b.float()).to(out_dtype)


def warm_inkling2_gate_kernels(device: torch.device, dtype: torch.dtype, hidden_size: int) -> None:
    """Compile gate, weighted RMSNorm+cast and residual-add forward/backward kernels at load."""
    if device.type != "cuda":
        return
    dtypes = (dtype,) if dtype == torch.float32 else (dtype, torch.float32)
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        x = torch.zeros((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        g = torch.zeros((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        y = fused_sigmoid_mul(x, g)
        torch.autograd.grad(y.sum(), (x, g))

        for h_dtype in dtypes:
            h = torch.zeros((4, hidden_size), device=device, dtype=h_dtype, requires_grad=True)
            m = torch.zeros((4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            c = fused_dual_rms_norm_cat(h, m, 1e-6, dtype)
            torch.autograd.grad(c.sum(), (h, m))
            for g_dtype in dtypes:
                fl = torch.zeros((4, hidden_size), device=device, dtype=g_dtype, requires_grad=True)
                ml = torch.zeros((4, hidden_size), device=device, dtype=g_dtype, requires_grad=True)
                out = fused_message_mix(h, m, fl, ml)
                torch.autograd.grad(out.sum(), (h, m, fl, ml))

        for x_dtype in dtypes:
            for w_dtype in dtypes:
                for w_grad in (False, True):
                    rx = torch.zeros((4, hidden_size), device=device, dtype=x_dtype, requires_grad=True)
                    rw = torch.ones((hidden_size,), device=device, dtype=w_dtype, requires_grad=w_grad)
                    ry = fused_rms_norm_cast(rx, rw, 1e-6, dtype)
                    torch.autograd.grad(ry.sum(), (rx, rw) if w_grad else (rx,))

        a_bf = torch.zeros((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        b_bf = torch.zeros((4, hidden_size), device=device, dtype=dtype, requires_grad=True)
        s_fp = fused_add_cast(a_bf, b_bf, torch.float32)
        torch.autograd.grad(s_fp.sum(), (a_bf, b_bf))
        a_fp = torch.zeros((4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
        s_bf = fused_add_cast(a_fp, b_bf, dtype)
        torch.autograd.grad(s_bf.sum(), (a_fp, b_bf))

        z_dim = 64
        for h_dtype in dtypes:
            h = torch.zeros((4, hidden_size), device=device, dtype=h_dtype, requires_grad=True)
            m0 = torch.zeros((4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            m1 = torch.zeros((4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            m2 = torch.zeros((4, hidden_size), device=device, dtype=torch.float32, requires_grad=True)
            cq, ck, cv = fused_triple_dual_rms_norm_cat(h, m0, m1, m2, 1e-6, dtype)
            torch.autograd.grad((cq + ck + cv).sum(), (h, m0, m1, m2))
            for g_dtype in dtypes:
                w_fm = torch.zeros((2 * hidden_size, z_dim), device=device, dtype=g_dtype)
                for w_dtype in dtypes:
                    nw = torch.ones((hidden_size,), device=device, dtype=w_dtype)
                    zq = torch.zeros((4, z_dim), device=device, dtype=dtype, requires_grad=True)
                    zk = torch.zeros((4, z_dim), device=device, dtype=dtype, requires_grad=True)
                    zv = torch.zeros((4, z_dim), device=device, dtype=dtype, requires_grad=True)
                    y1 = fused_message_gate_norm_cast(h, m0, zq, w_fm, nw, 1e-6, dtype)
                    torch.autograd.grad(y1.sum(), (h, m0, zq))
                    oq, ok, ov = fused_triple_message_gate_norm_cast(
                        h, m0, m1, m2, zq, zk, zv, w_fm, w_fm, w_fm, nw, 1e-6, dtype
                    )
                    torch.autograd.grad((oq + ok + ov).sum(), (h, m0, m1, m2, zq, zk, zv))
