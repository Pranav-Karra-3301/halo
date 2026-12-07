"""Fused Triton kernels for Inkling 2's ``GatedOutputProjection``, ``MessageGate``, weighted ``RMSNorm``+cast and
mixed-precision decoder residual adds."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh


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


def _as_2d(tensor: torch.Tensor, n_tokens: int, hidden: int) -> torch.Tensor:
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    try:
        return tensor.view(n_tokens, hidden)
    except RuntimeError:
        return tensor.contiguous().view(n_tokens, hidden)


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
