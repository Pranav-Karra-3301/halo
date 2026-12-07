"""Fused Triton kernels for Muse Glimmer text decoder layers: centered RMSNorm, post-norm + residual add (+ pre-norm)
splices, QK-RMSNorm + scale + RoPE/NoPE in physical ``[B, S, H, D]`` layout, and the attention sigmoid gate."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

_MUSE_GLIMMER_KERNELS_ENABLED = env_flag("HALO_MUSE_GLIMMER_KERNELS", True)

# Single-CTA row-resident RMSNorm covers hidden sizes up to 8192 (Muse Glimmer 30B uses 6656).
MAX_CENTERED_RMS_DIM = 8192


def muse_glimmer_kernels_enabled() -> bool:
    return _MUSE_GLIMMER_KERNELS_ENABLED


def _norm_warps(block_d: int) -> int:
    if block_d >= 4096:
        return 8
    if block_d >= 1024:
        return 4
    return 2


def _dw_partial_ctas(n_rows: int) -> int:
    return min(n_rows, 128)


# --- Centered RMSNorm ------------------------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _centered_rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_x,
    stride_y,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) * (1.0 / dim)
    rstd = tl.math.rsqrt(mean_sq + eps)
    y = x * rstd * (1.0 + w)
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _centered_rms_norm_bwd_dx_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_x,
    stride_dy,
    stride_dx,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    m = dy * (1.0 + w)
    dot = tl.sum(m * x, axis=0) * (1.0 / dim)
    dx = rstd * (m - x * (rstd * rstd * dot))
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _centered_rms_norm_bwd_dxdw_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dw_partial_ptr,
    n_rows,
    rows_per_cta,
    dim: tl.constexpr,
    stride_x,
    stride_dy,
    stride_dx,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 + w
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        dw_acc += dy * x * rstd
        m = dy * scale
        dot = tl.sum(m * x, axis=0) * (1.0 / dim)
        dx = rstd * (m - x * (rstd * rstd * dot))
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    tl.store(dw_partial_ptr + pid * dim + cols, dw_acc, mask=mask)


class _CenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        dim = orig_shape[-1]
        x2d = x.contiguous().view(-1, dim)
        n_rows = x2d.shape[0]
        y2d = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _centered_rms_norm_fwd_kernel[(n_rows,)](
                x2d,
                weight,
                y2d,
                rstd,
                n_rows,
                dim,
                x2d.stride(0),
                y2d.stride(0),
                float(eps),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return y2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        n_rows, dim = x2d.shape
        dy2d = dy.contiguous().view(n_rows, dim)
        dx2d = torch.empty_like(x2d)
        dw = None
        block_d = triton.next_power_of_2(dim)
        if n_rows == 0:
            if ctx.needs_input_grad[1]:
                dw = torch.zeros_like(weight)
            return dx2d.view(ctx.orig_shape), dw, None

        if ctx.needs_input_grad[1]:
            num_ctas = _dw_partial_ctas(n_rows)
            rows_per_cta = (n_rows + num_ctas - 1) // num_ctas
            dw_partial = torch.empty((num_ctas, dim), device=x2d.device, dtype=torch.float32)
            _centered_rms_norm_bwd_dxdw_kernel[(num_ctas,)](
                x2d,
                weight,
                rstd,
                dy2d,
                dx2d,
                dw_partial,
                n_rows,
                rows_per_cta,
                dim,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
            dw = dw_partial.sum(dim=0).to(weight.dtype)
        else:
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                weight,
                rstd,
                dy2d,
                dx2d,
                n_rows,
                dim,
                x2d.stride(0),
                dy2d.stride(0),
                dx2d.stride(0),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        return dx2d.view(ctx.orig_shape), dw, None


def centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _CenteredRMSNormFn.apply(x, weight, eps)


# --- Fused Post-Norm + Residual Add ----------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _post_norm_add_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_x,
    stride_res,
    stride_out,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) * (1.0 / dim)
    rstd = tl.math.rsqrt(mean_sq + eps)
    # Match eager rounding: norm casts to x's dtype before adding to residual.
    normed = (x * rstd * (1.0 + w)).to(out_ptr.dtype.element_ty)
    out = (res.to(tl.float32) + normed.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)
    tl.store(rstd_ptr + row, rstd)


class _CenteredRMSNormResidualAddFn(torch.autograd.Function):
    """Fuses ``residual + centered_rms_norm(x, weight, eps)``. Backward reuses the centered RMSNorm backward kernel
    for ``dx`` and forwards ``dout`` directly as ``d_residual``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        dim = orig_shape[-1]
        x2d = x.contiguous().view(-1, dim)
        res2d = residual.contiguous().view(-1, dim)
        n_rows = x2d.shape[0]
        out2d = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _post_norm_add_fwd_kernel[(n_rows,)](
                x2d,
                res2d,
                weight,
                out2d,
                rstd,
                n_rows,
                dim,
                x2d.stride(0),
                res2d.stride(0),
                out2d.stride(0),
                float(eps),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        ctx.save_for_backward(x2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x2d, weight, rstd = ctx.saved_tensors
        n_rows, dim = x2d.shape
        dout2d = dout.contiguous().view(n_rows, dim)
        dx2d = torch.empty_like(x2d)
        dw = None
        block_d = triton.next_power_of_2(dim)
        if n_rows == 0:
            if ctx.needs_input_grad[2]:
                dw = torch.zeros_like(weight)
            return dx2d.view(ctx.orig_shape), dout if ctx.needs_input_grad[1] else None, dw, None

        if ctx.needs_input_grad[2]:
            num_ctas = _dw_partial_ctas(n_rows)
            rows_per_cta = (n_rows + num_ctas - 1) // num_ctas
            dw_partial = torch.empty((num_ctas, dim), device=x2d.device, dtype=torch.float32)
            _centered_rms_norm_bwd_dxdw_kernel[(num_ctas,)](
                x2d,
                weight,
                rstd,
                dout2d,
                dx2d,
                dw_partial,
                n_rows,
                rows_per_cta,
                dim,
                x2d.stride(0),
                dout2d.stride(0),
                dx2d.stride(0),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
            dw = dw_partial.sum(dim=0).to(weight.dtype)
        else:
            _centered_rms_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                weight,
                rstd,
                dout2d,
                dx2d,
                n_rows,
                dim,
                x2d.stride(0),
                dout2d.stride(0),
                dx2d.stride(0),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        dres = dout if ctx.needs_input_grad[1] else None
        return dx2d.view(ctx.orig_shape), dres, dw, None


def centered_rms_norm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return _CenteredRMSNormResidualAddFn.apply(x, residual, weight, eps)


# --- Fused Post-Norm + Residual Add + Pre-Norm -----------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps_post", "eps_pre"])
def _post_norm_add_pre_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_post_ptr,
    w_pre_ptr,
    h_out_ptr,
    norm_out_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_x,
    stride_res,
    stride_h,
    stride_norm,
    eps_post,
    eps_pre,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    rstd_post = tl.math.rsqrt(tl.sum(x * x, axis=0) * (1.0 / dim) + eps_post)
    norm_post = (x * rstd_post * (1.0 + w_post)).to(h_out_ptr.dtype.element_ty)
    h = (res.to(tl.float32) + norm_post.to(tl.float32)).to(h_out_ptr.dtype.element_ty)
    tl.store(h_out_ptr + row * stride_h + cols, h, mask=mask)
    tl.store(rstd_post_ptr + row, rstd_post)

    h_f32 = h.to(tl.float32)
    rstd_pre = tl.math.rsqrt(tl.sum(h_f32 * h_f32, axis=0) * (1.0 / dim) + eps_pre)
    norm_pre = (h_f32 * rstd_pre * (1.0 + w_pre)).to(norm_out_ptr.dtype.element_ty)
    tl.store(norm_out_ptr + row * stride_norm + cols, norm_pre, mask=mask)
    tl.store(rstd_pre_ptr + row, rstd_pre)


@triton.jit(do_not_specialize=["n_rows"])
def _post_norm_add_pre_norm_bwd_dx_kernel(
    x_ptr,
    h_ptr,
    w_post_ptr,
    w_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dh_res_ptr,
    dnorm_pre_ptr,
    dx_ptr,
    dres_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_x,
    stride_h,
    stride_dh,
    stride_dnorm,
    stride_dx,
    stride_dres,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dnorm = tl.load(dnorm_pre_ptr + row * stride_dnorm + cols, mask=mask, other=0.0).to(tl.float32)
    dh_res = tl.load(dh_res_ptr + row * stride_dh + cols, mask=mask, other=0.0)
    rstd_pre = tl.load(rstd_pre_ptr + row)

    m_pre = dnorm * (1.0 + w_pre)
    dot_pre = tl.sum(m_pre * h, axis=0) * (1.0 / dim)
    dh_from_pre = (rstd_pre * (m_pre - h * (rstd_pre * rstd_pre * dot_pre))).to(dres_ptr.dtype.element_ty)
    dh_total = (dh_res.to(tl.float32) + dh_from_pre.to(tl.float32)).to(dres_ptr.dtype.element_ty)
    tl.store(dres_ptr + row * stride_dres + cols, dh_total, mask=mask)

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_post = tl.load(rstd_post_ptr + row)

    m_post = dh_total.to(tl.float32) * (1.0 + w_post)
    dot_post = tl.sum(m_post * x, axis=0) * (1.0 / dim)
    dx = rstd_post * (m_post - x * (rstd_post * rstd_post * dot_post))
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _post_norm_add_pre_norm_bwd_dxdw_kernel(
    x_ptr,
    h_ptr,
    w_post_ptr,
    w_pre_ptr,
    rstd_post_ptr,
    rstd_pre_ptr,
    dh_res_ptr,
    dnorm_pre_ptr,
    dx_ptr,
    dres_ptr,
    dw_post_partial_ptr,
    dw_pre_partial_ptr,
    n_rows,
    rows_per_cta,
    dim: tl.constexpr,
    stride_x,
    stride_h,
    stride_dh,
    stride_dnorm,
    stride_dx,
    stride_dres,
    COMPUTE_DW_POST: tl.constexpr,
    COMPUTE_DW_PRE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    w_post = tl.load(w_post_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w_pre = tl.load(w_pre_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale_post = 1.0 + w_post
    scale_pre = 1.0 + w_pre
    dw_post_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw_pre_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for row in range(row_start, row_end):
        h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
        dnorm = tl.load(dnorm_pre_ptr + row * stride_dnorm + cols, mask=mask, other=0.0).to(tl.float32)
        dh_res = tl.load(dh_res_ptr + row * stride_dh + cols, mask=mask, other=0.0)
        rstd_pre = tl.load(rstd_pre_ptr + row)

        if COMPUTE_DW_PRE:
            dw_pre_acc += dnorm * h * rstd_pre
        m_pre = dnorm * scale_pre
        dot_pre = tl.sum(m_pre * h, axis=0) * (1.0 / dim)
        dh_from_pre = (rstd_pre * (m_pre - h * (rstd_pre * rstd_pre * dot_pre))).to(dres_ptr.dtype.element_ty)
        dh_total = (dh_res.to(tl.float32) + dh_from_pre.to(tl.float32)).to(dres_ptr.dtype.element_ty)
        tl.store(dres_ptr + row * stride_dres + cols, dh_total, mask=mask)

        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd_post = tl.load(rstd_post_ptr + row)
        dh_total_f32 = dh_total.to(tl.float32)
        if COMPUTE_DW_POST:
            dw_post_acc += dh_total_f32 * x * rstd_post
        m_post = dh_total_f32 * scale_post
        dot_post = tl.sum(m_post * x, axis=0) * (1.0 / dim)
        dx = rstd_post * (m_post - x * (rstd_post * rstd_post * dot_post))
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    if COMPUTE_DW_POST:
        tl.store(dw_post_partial_ptr + pid * dim + cols, dw_post_acc, mask=mask)
    if COMPUTE_DW_PRE:
        tl.store(dw_pre_partial_ptr + pid * dim + cols, dw_pre_acc, mask=mask)


class _CenteredRMSNormResidualAddNormFn(torch.autograd.Function):
    """Fuses ``h = residual + centered_rms_norm(x, w_post, eps_post)`` followed by
    ``norm_h = centered_rms_norm(h, w_pre, eps_pre)`` returning ``(h, norm_h)``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        eps_post: float,
        w_pre: torch.Tensor,
        eps_pre: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        dim = orig_shape[-1]
        x2d = x.contiguous().view(-1, dim)
        res2d = residual.contiguous().view(-1, dim)
        n_rows = x2d.shape[0]
        h2d = torch.empty_like(x2d)
        norm2d = torch.empty_like(x2d)
        rstd_post = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstd_pre = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _post_norm_add_pre_norm_fwd_kernel[(n_rows,)](
                x2d,
                res2d,
                w_post,
                w_pre,
                h2d,
                norm2d,
                rstd_post,
                rstd_pre,
                n_rows,
                dim,
                x2d.stride(0),
                res2d.stride(0),
                h2d.stride(0),
                norm2d.stride(0),
                float(eps_post),
                float(eps_pre),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        ctx.save_for_backward(x2d, h2d, w_post, w_pre, rstd_post, rstd_pre)
        ctx.orig_shape = orig_shape
        return h2d.view(orig_shape), norm2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dh_res: torch.Tensor, dnorm_pre: torch.Tensor):
        x2d, h2d, w_post, w_pre, rstd_post, rstd_pre = ctx.saved_tensors
        n_rows, dim = x2d.shape
        dh2d = dh_res.contiguous().view(n_rows, dim)
        dnorm2d = dnorm_pre.contiguous().view(n_rows, dim)
        dx2d = torch.empty_like(x2d)
        dres2d = torch.empty_like(x2d)
        need_dw_post = ctx.needs_input_grad[2]
        need_dw_pre = ctx.needs_input_grad[4]
        dw_post = None
        dw_pre = None
        block_d = triton.next_power_of_2(dim)

        if n_rows == 0:
            if need_dw_post:
                dw_post = torch.zeros_like(w_post)
            if need_dw_pre:
                dw_pre = torch.zeros_like(w_pre)
            return dx2d.view(ctx.orig_shape), dres2d.view(ctx.orig_shape), dw_post, None, dw_pre, None

        if need_dw_post or need_dw_pre:
            num_ctas = _dw_partial_ctas(n_rows)
            rows_per_cta = (n_rows + num_ctas - 1) // num_ctas
            dw_post_partial = (
                torch.empty((num_ctas, dim), device=x2d.device, dtype=torch.float32) if need_dw_post else rstd_post
            )
            dw_pre_partial = (
                torch.empty((num_ctas, dim), device=x2d.device, dtype=torch.float32) if need_dw_pre else rstd_pre
            )
            _post_norm_add_pre_norm_bwd_dxdw_kernel[(num_ctas,)](
                x2d,
                h2d,
                w_post,
                w_pre,
                rstd_post,
                rstd_pre,
                dh2d,
                dnorm2d,
                dx2d,
                dres2d,
                dw_post_partial,
                dw_pre_partial,
                n_rows,
                rows_per_cta,
                dim,
                x2d.stride(0),
                h2d.stride(0),
                dh2d.stride(0),
                dnorm2d.stride(0),
                dx2d.stride(0),
                dres2d.stride(0),
                COMPUTE_DW_POST=need_dw_post,
                COMPUTE_DW_PRE=need_dw_pre,
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
            if need_dw_post:
                dw_post = dw_post_partial.sum(dim=0).to(w_post.dtype)
            if need_dw_pre:
                dw_pre = dw_pre_partial.sum(dim=0).to(w_pre.dtype)
        else:
            _post_norm_add_pre_norm_bwd_dx_kernel[(n_rows,)](
                x2d,
                h2d,
                w_post,
                w_pre,
                rstd_post,
                rstd_pre,
                dh2d,
                dnorm2d,
                dx2d,
                dres2d,
                n_rows,
                dim,
                x2d.stride(0),
                h2d.stride(0),
                dh2d.stride(0),
                dnorm2d.stride(0),
                dx2d.stride(0),
                dres2d.stride(0),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        return dx2d.view(ctx.orig_shape), dres2d.view(ctx.orig_shape), dw_post, None, dw_pre, None


def centered_rms_norm_residual_add_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _CenteredRMSNormResidualAddNormFn.apply(x, residual, w_post, eps_post, w_pre, eps_pre)


# --- Fused QK-RMSNorm + qk_scale_factor + RoPE/NoPE ------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "eps", "qk_scale"])
def _qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    n_tokens,
    seq_len,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_q_tok,
    stride_k_tok,
    stride_cos_tok,
    stride_sin_tok,
    eps,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    COS_BROADCAST_BATCH: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Fused QK unweighted RMSNorm + Q scale + optional RoPE over physical ``[B*S, H, D]`` layout."""
    tok0 = tl.program_id(0).to(tl.int64) * ROWS
    head_idx = tl.program_id(1)
    is_q = head_idx < n_q_heads
    local_head = head_idx if is_q else (head_idx - n_q_heads)
    in_ptr = q_ptr if is_q else k_ptr
    out_ptr = q_out_ptr if is_q else k_out_ptr
    rstd_ptr = rstd_q_ptr if is_q else rstd_k_ptr
    stride_tok = stride_q_tok if is_q else stride_k_tok
    n_heads = n_q_heads if is_q else n_kv_heads
    scale = qk_scale if is_q else 1.0

    half_offs = tl.arange(0, HALF_DIM)
    out_stride_tok = n_heads * HEAD_DIM
    for r in tl.static_range(ROWS):
        tok = tok0 + r
        if tok < n_tokens:
            base = tok * stride_tok + local_head * HEAD_DIM
            out_base = tok * out_stride_tok + local_head * HEAD_DIM
            x0 = tl.load(in_ptr + base + half_offs).to(tl.float32)
            x1 = tl.load(in_ptr + base + HALF_DIM + half_offs).to(tl.float32)

            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) * (1.0 / HEAD_DIM)
            rstd = tl.math.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + tok * n_heads + local_head, rstd)

            out_ty = out_ptr.dtype.element_ty
            # Match stock bf16 rounding boundaries in registers: norm -> cast -> scale -> cast -> RoPE in run dtype.
            n0 = (x0 * rstd).to(out_ty).to(tl.float32)
            n1 = (x1 * rstd).to(out_ty).to(tl.float32)
            if is_q:
                s0 = (n0 * scale).to(out_ty).to(tl.float32)
                s1 = (n1 * scale).to(out_ty).to(tl.float32)
            else:
                s0 = n0
                s1 = n1
            if HAS_ROPE:
                cos_tok = (tok % seq_len) if COS_BROADCAST_BATCH else tok
                c0 = tl.load(cos_ptr + cos_tok * stride_cos_tok + half_offs).to(tl.float32)
                c1 = tl.load(cos_ptr + cos_tok * stride_cos_tok + HALF_DIM + half_offs).to(tl.float32)
                sn0 = tl.load(sin_ptr + cos_tok * stride_sin_tok + half_offs).to(tl.float32)
                sn1 = tl.load(sin_ptr + cos_tok * stride_sin_tok + HALF_DIM + half_offs).to(tl.float32)
                y0 = ((s0 * c0).to(out_ty).to(tl.float32) - (s1 * sn0).to(out_ty).to(tl.float32)).to(out_ty)
                y1 = ((s1 * c1).to(out_ty).to(tl.float32) + (s0 * sn1).to(out_ty).to(tl.float32)).to(out_ty)
            else:
                y0 = s0.to(out_ty)
                y1 = s1.to(out_ty)
            tl.store(out_ptr + out_base + half_offs, y0)
            tl.store(out_ptr + out_base + HALF_DIM + half_offs, y1)


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "qk_scale"])
def _qk_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_in_ptr,
    dk_in_ptr,
    n_tokens,
    seq_len,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_q_tok,
    stride_k_tok,
    stride_dq_out_tok,
    stride_dq_out_head,
    stride_dk_out_tok,
    stride_dk_out_head,
    stride_cos_tok,
    stride_sin_tok,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    COS_BROADCAST_BATCH: tl.constexpr,
    ROWS: tl.constexpr,
):
    tok0 = tl.program_id(0).to(tl.int64) * ROWS
    head_idx = tl.program_id(1)
    is_q = head_idx < n_q_heads
    local_head = head_idx if is_q else (head_idx - n_q_heads)
    in_ptr = q_ptr if is_q else k_ptr
    rstd_ptr = rstd_q_ptr if is_q else rstd_k_ptr
    dy_ptr = dq_out_ptr if is_q else dk_out_ptr
    dx_ptr = dq_in_ptr if is_q else dk_in_ptr
    stride_in_tok = stride_q_tok if is_q else stride_k_tok
    stride_dy_tok = stride_dq_out_tok if is_q else stride_dk_out_tok
    stride_dy_head = stride_dq_out_head if is_q else stride_dk_out_head
    n_heads = n_q_heads if is_q else n_kv_heads
    scale = qk_scale if is_q else 1.0

    half_offs = tl.arange(0, HALF_DIM)
    dx_stride_tok = n_heads * HEAD_DIM
    for r in tl.static_range(ROWS):
        tok = tok0 + r
        if tok < n_tokens:
            in_base = tok * stride_in_tok + local_head * HEAD_DIM
            dx_base = tok * dx_stride_tok + local_head * HEAD_DIM
            dy_base = tok * stride_dy_tok + local_head * stride_dy_head
            x0 = tl.load(in_ptr + in_base + half_offs).to(tl.float32)
            x1 = tl.load(in_ptr + in_base + HALF_DIM + half_offs).to(tl.float32)
            dy0 = tl.load(dy_ptr + dy_base + half_offs).to(tl.float32)
            dy1 = tl.load(dy_ptr + dy_base + HALF_DIM + half_offs).to(tl.float32)
            rstd = tl.load(rstd_ptr + tok * n_heads + local_head)

            if HAS_ROPE:
                cos_tok = (tok % seq_len) if COS_BROADCAST_BATCH else tok
                c0 = tl.load(cos_ptr + cos_tok * stride_cos_tok + half_offs).to(tl.float32)
                c1 = tl.load(cos_ptr + cos_tok * stride_cos_tok + HALF_DIM + half_offs).to(tl.float32)
                sn0 = tl.load(sin_ptr + cos_tok * stride_sin_tok + half_offs).to(tl.float32)
                sn1 = tl.load(sin_ptr + cos_tok * stride_sin_tok + HALF_DIM + half_offs).to(tl.float32)
                ds0 = dy0 * c0 + dy1 * sn1
                ds1 = dy1 * c1 - dy0 * sn0
            else:
                ds0 = dy0
                ds1 = dy1

            dn0 = ds0 * scale
            dn1 = ds1 * scale
            dot = (tl.sum(dn0 * x0, axis=0) + tl.sum(dn1 * x1, axis=0)) * (1.0 / HEAD_DIM)
            coeff = rstd * rstd * dot
            dx0 = rstd * (dn0 - x0 * coeff)
            dx1 = rstd * (dn1 - x1 * coeff)
            tl.store(dx_ptr + dx_base + half_offs, dx0.to(dx_ptr.dtype.element_ty))
            tl.store(dx_ptr + dx_base + HALF_DIM + half_offs, dx1.to(dx_ptr.dtype.element_ty))


def _as_row_strided_2d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[B, S, W]`` as ``[B*S, W]`` with unit inner stride and uniform row stride without copying packed slices."""
    bsz, seq_len, width = tensor.shape
    if tensor.stride(-1) == 1 and (bsz <= 1 or tensor.stride(0) == seq_len * tensor.stride(1)):
        return tensor.as_strided((bsz * seq_len, width), (tensor.stride(1), 1))
    return tensor.contiguous().view(bsz * seq_len, width)


def _ensure_bshd_grad(grad_bhsd: torch.Tensor) -> torch.Tensor:
    """Turn ``[B, H, S, D]`` grad into ``[B*S, H, D]`` without copying when it is already a ``transpose(1, 2)`` view of
    a contiguous ``[B, S, H, D]`` FlashAttention output."""
    grad_bshd = grad_bhsd.transpose(1, 2)
    bsz, seq, heads, dim = grad_bshd.shape
    if grad_bshd.stride(-1) != 1 or (bsz > 1 and grad_bshd.stride(0) != seq * grad_bshd.stride(1)):
        grad_bshd = grad_bshd.contiguous()
    return grad_bshd.reshape(bsz * seq, heads, dim)


class _FusedQKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        head_dim: int,
        eps: float,
        qk_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, q_width = q_raw.shape
        k_width = k_raw.shape[-1]
        n_q_heads = q_width // head_dim
        n_kv_heads = k_width // head_dim
        n_tokens = bsz * seq_len

        q2d = _as_row_strided_2d(q_raw)
        k2d = _as_row_strided_2d(k_raw)
        q_out = torch.empty((bsz, seq_len, n_q_heads, head_dim), device=q_raw.device, dtype=q_raw.dtype)
        k_out = torch.empty((bsz, seq_len, n_kv_heads, head_dim), device=k_raw.device, dtype=k_raw.dtype)
        rstd_q = torch.empty((n_tokens, n_q_heads), device=q_raw.device, dtype=torch.float32)
        rstd_k = torch.empty((n_tokens, n_kv_heads), device=k_raw.device, dtype=torch.float32)

        has_rope = cos is not None and sin is not None
        if has_rope:
            cos_c = cos.contiguous()
            sin_c = sin.contiguous()
            cos_broadcast = cos_c.shape[0] == 1 and bsz > 1
            cos2d = cos_c.view(-1, head_dim)
            sin2d = sin_c.view(-1, head_dim)
            stride_cos = cos2d.stride(0)
            stride_sin = sin2d.stride(0)
        else:
            cos2d = q2d
            sin2d = q2d
            cos_broadcast = False
            stride_cos = 0
            stride_sin = 0

        rows = 4
        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, rows), n_q_heads + n_kv_heads)
            _qk_norm_rope_fwd_kernel[grid](
                q2d,
                k2d,
                cos2d,
                sin2d,
                q_out,
                k_out,
                rstd_q,
                rstd_k,
                n_tokens,
                seq_len,
                n_q_heads,
                n_kv_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=head_dim // 2,
                stride_q_tok=q2d.stride(0),
                stride_k_tok=k2d.stride(0),
                stride_cos_tok=stride_cos,
                stride_sin_tok=stride_sin,
                eps=float(eps),
                qk_scale=float(qk_scale),
                HAS_ROPE=has_rope,
                COS_BROADCAST_BATCH=cos_broadcast,
                ROWS=rows,
                num_warps=2,
            )

        ctx.save_for_backward(q2d, k2d, rstd_q, rstd_k, cos2d if has_rope else None, sin2d if has_rope else None)
        ctx.meta = (bsz, seq_len, n_q_heads, n_kv_heads, head_dim, float(qk_scale), has_rope, cos_broadcast)
        # Return [B, H, S, D] views backed by contiguous [B, S, H, D] storage so FA4's transpose(1, 2) is zero-copy.
        return q_out.transpose(1, 2), k_out.transpose(1, 2)

    @staticmethod
    def backward(ctx, dq_bhsd: torch.Tensor, dk_bhsd: torch.Tensor):
        q2d, k2d, rstd_q, rstd_k, cos2d, sin2d = ctx.saved_tensors
        bsz, seq_len, n_q_heads, n_kv_heads, head_dim, qk_scale, has_rope, cos_broadcast = ctx.meta
        n_tokens = bsz * seq_len

        dq_out = _ensure_bshd_grad(dq_bhsd)
        dk_out = _ensure_bshd_grad(dk_bhsd)
        dq_in = torch.empty((n_tokens, n_q_heads * head_dim), device=q2d.device, dtype=q2d.dtype)
        dk_in = torch.empty((n_tokens, n_kv_heads * head_dim), device=k2d.device, dtype=k2d.dtype)

        rows = 4
        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, rows), n_q_heads + n_kv_heads)
            _qk_norm_rope_bwd_kernel[grid](
                q2d,
                k2d,
                cos2d if has_rope else q2d,
                sin2d if has_rope else q2d,
                rstd_q,
                rstd_k,
                dq_out,
                dk_out,
                dq_in,
                dk_in,
                n_tokens,
                seq_len,
                n_q_heads,
                n_kv_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=head_dim // 2,
                stride_q_tok=q2d.stride(0),
                stride_k_tok=k2d.stride(0),
                stride_dq_out_tok=dq_out.stride(0),
                stride_dq_out_head=dq_out.stride(1),
                stride_dk_out_tok=dk_out.stride(0),
                stride_dk_out_head=dk_out.stride(1),
                stride_cos_tok=cos2d.stride(0) if has_rope else 0,
                stride_sin_tok=sin2d.stride(0) if has_rope else 0,
                qk_scale=qk_scale,
                HAS_ROPE=has_rope,
                COS_BROADCAST_BATCH=cos_broadcast,
                ROWS=rows,
                num_warps=2,
            )

        return (
            dq_in.view(bsz, seq_len, n_q_heads * head_dim),
            dk_in.view(bsz, seq_len, n_kv_heads * head_dim),
            None,
            None,
            None,
            None,
            None,
        )


def fused_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
    head_dim: int,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    return _FusedQKNormRoPEFn.apply(q_raw, k_raw, cos, sin, head_dim, eps, qk_scale)


# --- Fused Attention Output Gate: x * sigmoid(gate) ------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_elements"])
def _mul_sigmoid_fwd_kernel(x_ptr, gate_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    g = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    out = x * tl.sigmoid(g)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _mul_sigmoid_bwd_kernel(x_ptr, gate_ptr, dout_ptr, dx_ptr, dgate_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    g = tl.load(gate_ptr + offsets, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + offsets, mask=mask).to(tl.float32)
    s = tl.sigmoid(g)
    dx = dout * s
    dgate = dout * x * s * (1.0 - s)
    tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_ptr + offsets, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mul_sigmoid_2d_fwd_kernel(
    x_ptr,
    gate_ptr,
    out_ptr,
    n_rows,
    width: tl.constexpr,
    stride_x,
    stride_g,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        out = x * tl.sigmoid(g)
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _mul_sigmoid_2d_bwd_kernel(
    x_ptr,
    gate_ptr,
    dout_ptr,
    dx_ptr,
    dgate_ptr,
    n_rows,
    width: tl.constexpr,
    stride_x,
    stride_g,
    stride_dout,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + row * stride_g + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * stride_dout + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(g)
        dx = dout * s
        dgate = dout * x * s * (1.0 - s)
        tl.store(dx_ptr + row * width + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dgate_ptr + row * width + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)


class _FusedMulSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        if x.is_contiguous() and gate.is_contiguous():
            x_flat = x.view(-1)
            g_flat = gate.view(-1)
            n_elements = x_flat.numel()
            out = torch.empty_like(x_flat)
            if n_elements > 0:
                block = 1024
                _mul_sigmoid_fwd_kernel[(triton.cdiv(n_elements, block),)](
                    x_flat, g_flat, out, n_elements, BLOCK_SIZE=block, num_warps=4
                )
            ctx.save_for_backward(x_flat, g_flat)
            ctx.meta = (orig_shape, True)
            return out.view(orig_shape)

        x2d = _as_row_strided_2d(x) if x.ndim == 3 else x.contiguous().view(-1, orig_shape[-1])
        g2d = _as_row_strided_2d(gate) if gate.ndim == 3 else gate.contiguous().view(-1, orig_shape[-1])
        n_rows, width = x2d.shape
        out2d = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        if n_rows > 0:
            block_m, rows = 512, 8
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
            _mul_sigmoid_2d_fwd_kernel[grid](
                x2d,
                g2d,
                out2d,
                n_rows,
                width,
                x2d.stride(0),
                g2d.stride(0),
                BLOCK_M=block_m,
                ROWS=rows,
                num_warps=4,
            )
        ctx.save_for_backward(x2d, g2d)
        ctx.meta = (orig_shape, False)
        return out2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        saved_x, saved_g = ctx.saved_tensors
        orig_shape, is_flat = ctx.meta
        if is_flat:
            dout_flat = dout.contiguous().view(-1)
            n_elements = saved_x.numel()
            dx = torch.empty_like(saved_x)
            dgate = torch.empty_like(saved_g)
            if n_elements > 0:
                block = 1024
                _mul_sigmoid_bwd_kernel[(triton.cdiv(n_elements, block),)](
                    saved_x, saved_g, dout_flat, dx, dgate, n_elements, BLOCK_SIZE=block, num_warps=4
                )
            return dx.view(orig_shape), dgate.view(orig_shape)

        n_rows, width = saved_x.shape
        dout2d = dout.contiguous().view(n_rows, width)
        dx2d = torch.empty((n_rows, width), device=saved_x.device, dtype=saved_x.dtype)
        dgate2d = torch.empty((n_rows, width), device=saved_g.device, dtype=saved_g.dtype)
        if n_rows > 0:
            block_m, rows = 512, 8
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
            _mul_sigmoid_2d_bwd_kernel[grid](
                saved_x,
                saved_g,
                dout2d,
                dx2d,
                dgate2d,
                n_rows,
                width,
                saved_x.stride(0),
                saved_g.stride(0),
                dout2d.stride(0),
                BLOCK_M=block_m,
                ROWS=rows,
                num_warps=4,
            )
        return dx2d.view(orig_shape), dgate2d.view(orig_shape)


def fused_mul_sigmoid(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return _FusedMulSigmoidFn.apply(x, gate)


class _SplitPackedQkvgFn(torch.autograd.Function):
    """Unpacks ``[B, S, dq+dk+dv+dg]`` with zero-copy row-strided views for ``q``, ``k``, ``gate`` and contiguous
    ``v`` for FA4; backward packs ``(dq, dk, dv, dg)`` in one ``torch.cat`` so the base dgrad stays one GEMM."""

    @staticmethod
    def forward(
        ctx, qkvg: torch.Tensor, dq: int, dk: int, dv: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx.meta = (qkvg.shape[:-1], (dq, dk, dv, qkvg.shape[-1] - dq - dk - dv), qkvg.device, qkvg.dtype)
        q = qkvg[..., :dq]
        k = qkvg[..., dq : dq + dk]
        v = qkvg[..., dq + dk : dq + dk + dv].contiguous()
        gate = qkvg[..., dq + dk + dv :]
        return q, k, v, gate

    @staticmethod
    def backward(ctx, dq_t: torch.Tensor | None, dk_t: torch.Tensor | None, dv_t: torch.Tensor | None, dg_t: torch.Tensor | None):
        lead, widths, device, dtype = ctx.meta
        grads = [
            g if g is not None else torch.zeros((*lead, w), device=device, dtype=dtype)
            for g, w in zip((dq_t, dk_t, dv_t, dg_t), widths, strict=True)
        ]
        return torch.cat(grads, dim=-1), None, None, None


def split_packed_qkvg(
    qkvg: torch.Tensor, dq: int, dk: int, dv: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _SplitPackedQkvgFn.apply(qkvg, dq, dk, dv)
