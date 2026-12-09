"""Fused Triton kernels for Qwen3 dense decoder layers: standard RMSNorm, fused residual-add + RMSNorm, and
single-launch packed QKV split + weighted QK-RMSNorm + RoPE + contiguous V-extract in physical ``[B, S, H, D]`` layout."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.lora_linear import as_row_strided_2d

_QWEN3_KERNELS_ENABLED = env_flag("HALO_QWEN3_KERNELS", True)

# Single-CTA row-resident RMSNorm covers hidden sizes up to 8192 (Qwen3-4B uses 2560, Qwen3-32B uses 5120).
MAX_QWEN3_RMS_DIM = 8192


def qwen3_kernels_enabled() -> bool:
    return _QWEN3_KERNELS_ENABLED


def _norm_warps(block_d: int) -> int:
    if block_d >= 4096:
        return 8
    if block_d >= 1024:
        return 4
    return 2


def _dw_partial_ctas(n_rows: int) -> int:
    return min(n_rows, 128)


def _ensure_bshd_grad(grad_bhsd: torch.Tensor) -> torch.Tensor:
    """Turn ``[B, H, S, D]`` grad into ``[B*S, H, D]`` without copying when it is already a ``transpose(1, 2)`` view of
    a contiguous ``[B, S, H, D]`` FlashAttention output."""
    grad_bshd = grad_bhsd.transpose(1, 2)
    bsz, seq, heads, dim = grad_bshd.shape
    if grad_bshd.stride(-1) != 1 or (bsz > 1 and grad_bshd.stride(0) != seq * grad_bshd.stride(1)):
        grad_bshd = grad_bshd.contiguous()
    return grad_bshd.reshape(bsz * seq, heads, dim)


# --- Standard Qwen3 RMSNorm ------------------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _qwen3_rms_norm_fwd_kernel(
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
    # Match stock Qwen3RMSNorm: self.weight * (x_fp32 * rstd).to(input_dtype)
    out_ty = y_ptr.dtype.element_ty
    normed = (x * rstd).to(out_ty).to(tl.float32)
    y = (normed * w).to(out_ty)
    tl.store(y_ptr + row * stride_y + cols, y, mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _qwen3_rms_norm_bwd_dx_kernel(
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

    m = dy * w
    dot = tl.sum(m * x, axis=0) * (1.0 / dim)
    dx = rstd * (m - x * (rstd * rstd * dot))
    tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _qwen3_rms_norm_bwd_dxdw_kernel(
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
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for row in range(row_start, row_end):
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        dw_acc += dy * x * rstd
        m = dy * w
        dot = tl.sum(m * x, axis=0) * (1.0 / dim)
        dx = rstd * (m - x * (rstd * rstd * dot))
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    tl.store(dw_partial_ptr + pid * dim + cols, dw_acc, mask=mask)


class _Qwen3RMSNormFn(torch.autograd.Function):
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
            _qwen3_rms_norm_fwd_kernel[(n_rows,)](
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
            _qwen3_rms_norm_bwd_dxdw_kernel[(num_ctas,)](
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
            _qwen3_rms_norm_bwd_dx_kernel[(n_rows,)](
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


def qwen3_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _Qwen3RMSNormFn.apply(x, weight, eps)


# --- Fused Residual Add + RMSNorm ------------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _residual_add_rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    h_out_ptr,
    norm_out_ptr,
    rstd_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_x,
    stride_res,
    stride_h,
    stride_norm,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    out_ty = h_out_ptr.dtype.element_ty
    h = (res + x).to(out_ty)
    tl.store(h_out_ptr + row * stride_h + cols, h, mask=mask)

    h_f32 = h.to(tl.float32)
    rstd = tl.math.rsqrt(tl.sum(h_f32 * h_f32, axis=0) * (1.0 / dim) + eps)
    normed = (h_f32 * rstd).to(out_ty).to(tl.float32)
    tl.store(norm_out_ptr + row * stride_norm + cols, (normed * w).to(out_ty), mask=mask)
    tl.store(rstd_ptr + row, rstd)


@triton.jit(do_not_specialize=["n_rows"])
def _residual_add_rms_norm_bwd_dx_kernel(
    h_ptr,
    w_ptr,
    rstd_ptr,
    dh_res_ptr,
    dnorm_ptr,
    dout_ptr,
    n_rows,
    dim: tl.constexpr,
    stride_h,
    stride_dh,
    stride_dnorm,
    stride_dout,
    HAS_DH_RES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dnorm = tl.load(dnorm_ptr + row * stride_dnorm + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)

    m = dnorm * w
    dot = tl.sum(m * h, axis=0) * (1.0 / dim)
    out_ty = dout_ptr.dtype.element_ty
    dh_from_norm = (rstd * (m - h * (rstd * rstd * dot))).to(out_ty)
    if HAS_DH_RES:
        dh_res = tl.load(dh_res_ptr + row * stride_dh + cols, mask=mask, other=0.0)
        dh_total = (dh_res.to(tl.float32) + dh_from_norm.to(tl.float32)).to(out_ty)
    else:
        dh_total = dh_from_norm
    tl.store(dout_ptr + row * stride_dout + cols, dh_total, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "rows_per_cta"])
def _residual_add_rms_norm_bwd_dxdw_kernel(
    h_ptr,
    w_ptr,
    rstd_ptr,
    dh_res_ptr,
    dnorm_ptr,
    dout_ptr,
    dw_partial_ptr,
    n_rows,
    rows_per_cta,
    dim: tl.constexpr,
    stride_h,
    stride_dh,
    stride_dnorm,
    stride_dout,
    HAS_DH_RES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_start = pid * rows_per_cta
    row_end = tl.minimum(row_start + rows_per_cta, n_rows)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < dim

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    out_ty = dout_ptr.dtype.element_ty

    for row in range(row_start, row_end):
        h = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
        dnorm = tl.load(dnorm_ptr + row * stride_dnorm + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        dw_acc += dnorm * h * rstd
        m = dnorm * w
        dot = tl.sum(m * h, axis=0) * (1.0 / dim)
        dh_from_norm = (rstd * (m - h * (rstd * rstd * dot))).to(out_ty)
        if HAS_DH_RES:
            dh_res = tl.load(dh_res_ptr + row * stride_dh + cols, mask=mask, other=0.0)
            dh_total = (dh_res.to(tl.float32) + dh_from_norm.to(tl.float32)).to(out_ty)
        else:
            dh_total = dh_from_norm
        tl.store(dout_ptr + row * stride_dout + cols, dh_total, mask=mask)

    tl.store(dw_partial_ptr + pid * dim + cols, dw_acc, mask=mask)


class _Qwen3ResidualAddRMSNormFn(torch.autograd.Function):
    """Fuses ``h = residual + x`` and ``norm_h = qwen3_rms_norm(h, weight, eps)`` in one kernel per direction."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        dim = orig_shape[-1]
        x2d = x.contiguous().view(-1, dim)
        res2d = residual.contiguous().view(-1, dim)
        n_rows = x2d.shape[0]
        h2d = torch.empty_like(x2d)
        norm2d = torch.empty_like(x2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_d = triton.next_power_of_2(dim)
        if n_rows > 0:
            _residual_add_rms_norm_fwd_kernel[(n_rows,)](
                x2d,
                res2d,
                weight,
                h2d,
                norm2d,
                rstd,
                n_rows,
                dim,
                x2d.stride(0),
                res2d.stride(0),
                h2d.stride(0),
                norm2d.stride(0),
                float(eps),
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
        ctx.save_for_backward(h2d, weight, rstd)
        ctx.orig_shape = orig_shape
        return h2d.view(orig_shape), norm2d.view(orig_shape)

    @staticmethod
    def backward(ctx, dh_res: torch.Tensor | None, dnorm: torch.Tensor | None):
        h2d, weight, rstd = ctx.saved_tensors
        n_rows, dim = h2d.shape
        need_dx = ctx.needs_input_grad[0]
        need_dres = ctx.needs_input_grad[1]
        need_dw = ctx.needs_input_grad[2]

        if n_rows == 0 or (dnorm is None and dh_res is None):
            zero = torch.zeros(ctx.orig_shape, device=h2d.device, dtype=h2d.dtype)
            return (
                zero if need_dx else None,
                zero if need_dres else None,
                torch.zeros_like(weight) if need_dw else None,
                None,
            )

        if dnorm is None:
            dh_out = dh_res.contiguous()
            return (
                dh_out if need_dx else None,
                dh_out if need_dres else None,
                torch.zeros_like(weight) if need_dw else None,
                None,
            )

        has_dh_res = dh_res is not None
        dh2d = dh_res.contiguous().view(n_rows, dim) if has_dh_res else h2d
        dnorm2d = dnorm.contiguous().view(n_rows, dim)
        dout2d = torch.empty_like(h2d)
        dw = None
        block_d = triton.next_power_of_2(dim)

        if need_dw:
            num_ctas = _dw_partial_ctas(n_rows)
            rows_per_cta = (n_rows + num_ctas - 1) // num_ctas
            dw_partial = torch.empty((num_ctas, dim), device=h2d.device, dtype=torch.float32)
            _residual_add_rms_norm_bwd_dxdw_kernel[(num_ctas,)](
                h2d,
                weight,
                rstd,
                dh2d,
                dnorm2d,
                dout2d,
                dw_partial,
                n_rows,
                rows_per_cta,
                dim,
                h2d.stride(0),
                dh2d.stride(0),
                dnorm2d.stride(0),
                dout2d.stride(0),
                HAS_DH_RES=has_dh_res,
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )
            dw = dw_partial.sum(dim=0).to(weight.dtype)
        else:
            _residual_add_rms_norm_bwd_dx_kernel[(n_rows,)](
                h2d,
                weight,
                rstd,
                dh2d,
                dnorm2d,
                dout2d,
                n_rows,
                dim,
                h2d.stride(0),
                dh2d.stride(0),
                dnorm2d.stride(0),
                dout2d.stride(0),
                HAS_DH_RES=has_dh_res,
                BLOCK_D=block_d,
                num_warps=_norm_warps(block_d),
            )

        dout = dout2d.view(ctx.orig_shape)
        return (dout if need_dx else None, dout if need_dres else None, dw, None)


def qwen3_residual_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return _Qwen3ResidualAddRMSNormFn.apply(x, residual, weight, eps)


# --- Fused Packed QKV Split + Weighted QK-RMSNorm + RoPE + V-Extract -------------------------------------------------


@triton.jit
def _norm_rope_fwd_rows(
    in_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    rstd_ptr,
    qk_raw_ptr,
    tok0,
    n_tokens,
    seq_len,
    src_col,
    local_head,
    n_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_in_tok,
    stride_qk_raw_tok,
    stride_cos_tok,
    stride_sin_tok,
    eps,
    COS_BROADCAST_BATCH: tl.constexpr,
    WRITE_QK_RAW: tl.constexpr,
    ROWS: tl.constexpr,
):
    half_offs = tl.arange(0, HALF_DIM)
    w0 = tl.load(w_ptr + half_offs).to(tl.float32)
    w1 = tl.load(w_ptr + HALF_DIM + half_offs).to(tl.float32)
    out_ty = out_ptr.dtype.element_ty
    out_stride_tok = n_heads * HEAD_DIM

    for r in tl.static_range(ROWS):
        tok = tok0 + r
        if tok < n_tokens:
            in_base = tok * stride_in_tok + src_col
            out_base = tok * out_stride_tok + local_head * HEAD_DIM
            x0_raw = tl.load(in_ptr + in_base + half_offs)
            x1_raw = tl.load(in_ptr + in_base + HALF_DIM + half_offs)
            if WRITE_QK_RAW:
                raw_base = tok * stride_qk_raw_tok + src_col
                tl.store(qk_raw_ptr + raw_base + half_offs, x0_raw)
                tl.store(qk_raw_ptr + raw_base + HALF_DIM + half_offs, x1_raw)
            x0 = x0_raw.to(tl.float32)
            x1 = x1_raw.to(tl.float32)

            mean_sq = (tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)) * (1.0 / HEAD_DIM)
            rstd = tl.math.rsqrt(mean_sq + eps)
            tl.store(rstd_ptr + tok * n_heads + local_head, rstd)

            # Match stock Qwen3RMSNorm + RoPE bf16 rounding boundaries.
            n0 = ((x0 * rstd).to(out_ty).to(tl.float32) * w0).to(out_ty).to(tl.float32)
            n1 = ((x1 * rstd).to(out_ty).to(tl.float32) * w1).to(out_ty).to(tl.float32)

            cos_tok = (tok % seq_len) if COS_BROADCAST_BATCH else tok
            c0 = tl.load(cos_ptr + cos_tok * stride_cos_tok + half_offs).to(tl.float32)
            c1 = tl.load(cos_ptr + cos_tok * stride_cos_tok + HALF_DIM + half_offs).to(tl.float32)
            sn0 = tl.load(sin_ptr + cos_tok * stride_sin_tok + half_offs).to(tl.float32)
            sn1 = tl.load(sin_ptr + cos_tok * stride_sin_tok + HALF_DIM + half_offs).to(tl.float32)
            y0 = ((n0 * c0).to(out_ty).to(tl.float32) - (n1 * sn0).to(out_ty).to(tl.float32)).to(out_ty)
            y1 = ((n1 * c1).to(out_ty).to(tl.float32) + (n0 * sn1).to(out_ty).to(tl.float32)).to(out_ty)

            tl.store(out_ptr + out_base + half_offs, y0)
            tl.store(out_ptr + out_base + HALF_DIM + half_offs, y1)


@triton.jit
def _norm_rope_bwd_rows(
    in_ptr,
    w_ptr,
    cos_ptr,
    sin_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    dw_ptr,
    tok0,
    n_tokens,
    seq_len,
    src_col,
    dst_col,
    local_head,
    n_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_in_tok,
    stride_dx_tok,
    stride_dy_tok,
    stride_dy_head,
    stride_cos_tok,
    stride_sin_tok,
    COS_BROADCAST_BATCH: tl.constexpr,
    COMPUTE_DW: tl.constexpr,
    ROWS: tl.constexpr,
):
    half_offs = tl.arange(0, HALF_DIM)
    w0 = tl.load(w_ptr + half_offs).to(tl.float32)
    w1 = tl.load(w_ptr + HALF_DIM + half_offs).to(tl.float32)
    dw0_acc = tl.zeros((HALF_DIM,), dtype=tl.float32)
    dw1_acc = tl.zeros((HALF_DIM,), dtype=tl.float32)

    for r in tl.static_range(ROWS):
        tok = tok0 + r
        if tok < n_tokens:
            in_base = tok * stride_in_tok + src_col
            dst_base = tok * stride_dx_tok + dst_col
            dy_base = tok * stride_dy_tok + local_head * stride_dy_head

            x0 = tl.load(in_ptr + in_base + half_offs).to(tl.float32)
            x1 = tl.load(in_ptr + in_base + HALF_DIM + half_offs).to(tl.float32)
            dy0 = tl.load(dy_ptr + dy_base + half_offs).to(tl.float32)
            dy1 = tl.load(dy_ptr + dy_base + HALF_DIM + half_offs).to(tl.float32)
            rstd = tl.load(rstd_ptr + tok * n_heads + local_head)

            cos_tok = (tok % seq_len) if COS_BROADCAST_BATCH else tok
            c0 = tl.load(cos_ptr + cos_tok * stride_cos_tok + half_offs).to(tl.float32)
            c1 = tl.load(cos_ptr + cos_tok * stride_cos_tok + HALF_DIM + half_offs).to(tl.float32)
            sn0 = tl.load(sin_ptr + cos_tok * stride_sin_tok + half_offs).to(tl.float32)
            sn1 = tl.load(sin_ptr + cos_tok * stride_sin_tok + HALF_DIM + half_offs).to(tl.float32)

            dn0 = dy0 * c0 + dy1 * sn1
            dn1 = dy1 * c1 - dy0 * sn0

            if COMPUTE_DW:
                dw0_acc += dn0 * x0 * rstd
                dw1_acc += dn1 * x1 * rstd

            m0 = dn0 * w0
            m1 = dn1 * w1
            dot = (tl.sum(m0 * x0, axis=0) + tl.sum(m1 * x1, axis=0)) * (1.0 / HEAD_DIM)
            coeff = rstd * rstd * dot
            dx0 = rstd * (m0 - x0 * coeff)
            dx1 = rstd * (m1 - x1 * coeff)
            tl.store(dx_ptr + dst_base + half_offs, dx0.to(dx_ptr.dtype.element_ty))
            tl.store(dx_ptr + dst_base + HALF_DIM + half_offs, dx1.to(dx_ptr.dtype.element_ty))

    if COMPUTE_DW:
        tl.atomic_add(dw_ptr + half_offs, dw0_acc)
        tl.atomic_add(dw_ptr + HALF_DIM + half_offs, dw1_acc)


def _deterministic_norm_rope_dw(
    x_raw: torch.Tensor,
    dy_bshd: torch.Tensor,
    rstd: torch.Tensor,
    cos2d: torch.Tensor,
    sin2d: torch.Tensor,
    seq_len: int,
    cos_broadcast: bool,
    n_heads: int,
    head_dim: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Deterministic fp32 weight-gradient reduction for Q/K RMSNorm+RoPE (avoids non-deterministic ``tl.atomic_add``)."""
    n_tokens = dy_bshd.shape[0]
    half = head_dim // 2
    x = x_raw.reshape(n_tokens, n_heads, head_dim).float()
    dy = dy_bshd.float()
    if cos_broadcast:
        bsz = n_tokens // seq_len
        c = (
            cos2d.float()
            .view(1, seq_len, 1, head_dim)
            .expand(bsz, seq_len, n_heads, head_dim)
            .reshape(n_tokens, n_heads, head_dim)
        )
        s = (
            sin2d.float()
            .view(1, seq_len, 1, head_dim)
            .expand(bsz, seq_len, n_heads, head_dim)
            .reshape(n_tokens, n_heads, head_dim)
        )
    else:
        c = cos2d.float().view(n_tokens, 1, head_dim)
        s = sin2d.float().view(n_tokens, 1, head_dim)
    dn0 = dy[..., :half] * c[..., :half] + dy[..., half:] * s[..., half:]
    dn1 = dy[..., half:] * c[..., half:] - dy[..., :half] * s[..., :half]
    dn = torch.cat((dn0, dn1), dim=-1)
    return (dn * x * rstd.unsqueeze(-1)).sum(dim=(0, 1)).to(out_dtype)


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "eps"])
def _packed_qkv_norm_rope_fwd_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    qk_raw_ptr,
    n_tokens,
    seq_len,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_qkv_tok,
    stride_qk_raw_tok,
    stride_cos_tok,
    stride_sin_tok,
    eps,
    COS_BROADCAST_BATCH: tl.constexpr,
    WRITE_QK_RAW: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single launch over ``(n_tokens // ROWS, n_q_heads + 2 * n_kv_heads)``: weighted QK-RMSNorm + RoPE for Q and K
    plus contiguous V-extract directly from packed ``qkv [B*S, dq+dk+dv]`` into physical ``[B, S, H, D]`` tensors,
    optionally compacting ``qk_raw [B*S, dq+dk]`` so the unused V slice is not retained for backward."""
    tok0 = tl.program_id(0).to(tl.int64) * ROWS
    head_idx = tl.program_id(1)
    dq: tl.constexpr = n_q_heads * HEAD_DIM
    dk: tl.constexpr = n_kv_heads * HEAD_DIM

    if head_idx < n_q_heads:
        _norm_rope_fwd_rows(
            qkv_ptr,
            qw_ptr,
            cos_ptr,
            sin_ptr,
            q_out_ptr,
            rstd_q_ptr,
            qk_raw_ptr,
            tok0,
            n_tokens,
            seq_len,
            head_idx * HEAD_DIM,
            head_idx,
            n_q_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_qkv_tok,
            stride_qk_raw_tok,
            stride_cos_tok,
            stride_sin_tok,
            eps,
            COS_BROADCAST_BATCH,
            WRITE_QK_RAW,
            ROWS,
        )
    elif head_idx < n_q_heads + n_kv_heads:
        local_head = head_idx - n_q_heads
        _norm_rope_fwd_rows(
            qkv_ptr,
            kw_ptr,
            cos_ptr,
            sin_ptr,
            k_out_ptr,
            rstd_k_ptr,
            qk_raw_ptr,
            tok0,
            n_tokens,
            seq_len,
            dq + local_head * HEAD_DIM,
            local_head,
            n_kv_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_qkv_tok,
            stride_qk_raw_tok,
            stride_cos_tok,
            stride_sin_tok,
            eps,
            COS_BROADCAST_BATCH,
            WRITE_QK_RAW,
            ROWS,
        )
    else:
        half_offs = tl.arange(0, HALF_DIM)
        local_head = head_idx - n_q_heads - n_kv_heads
        src_col = dq + dk + local_head * HEAD_DIM
        out_stride_tok = n_kv_heads * HEAD_DIM
        for r in tl.static_range(ROWS):
            tok = tok0 + r
            if tok < n_tokens:
                in_base = tok * stride_qkv_tok + src_col
                out_base = tok * out_stride_tok + local_head * HEAD_DIM
                v0 = tl.load(qkv_ptr + in_base + half_offs)
                v1 = tl.load(qkv_ptr + in_base + HALF_DIM + half_offs)
                tl.store(v_out_ptr + out_base + half_offs, v0)
                tl.store(v_out_ptr + out_base + HALF_DIM + half_offs, v1)


@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _packed_qkv_norm_rope_bwd_kernel(
    qkv_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dv_out_ptr,
    dqkv_ptr,
    dw_q_ptr,
    dw_k_ptr,
    n_tokens,
    seq_len,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    stride_qkv_tok,
    stride_dqkv_tok,
    stride_dq_out_tok,
    stride_dq_out_head,
    stride_dk_out_tok,
    stride_dk_out_head,
    stride_dv_out_tok,
    stride_dv_out_head,
    stride_cos_tok,
    stride_sin_tok,
    COS_BROADCAST_BATCH: tl.constexpr,
    COMPUTE_DW_Q: tl.constexpr,
    COMPUTE_DW_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single launch backward writing ``(dq_in, dk_in, dv_in)`` directly into packed ``dqkv [B*S, dq+dk+dv]``."""
    tok0 = tl.program_id(0).to(tl.int64) * ROWS
    head_idx = tl.program_id(1)
    dq: tl.constexpr = n_q_heads * HEAD_DIM
    dk: tl.constexpr = n_kv_heads * HEAD_DIM

    if head_idx < n_q_heads:
        col_off = head_idx * HEAD_DIM
        _norm_rope_bwd_rows(
            qkv_ptr,
            qw_ptr,
            cos_ptr,
            sin_ptr,
            rstd_q_ptr,
            dq_out_ptr,
            dqkv_ptr,
            dw_q_ptr,
            tok0,
            n_tokens,
            seq_len,
            col_off,
            col_off,
            head_idx,
            n_q_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_qkv_tok,
            stride_dqkv_tok,
            stride_dq_out_tok,
            stride_dq_out_head,
            stride_cos_tok,
            stride_sin_tok,
            COS_BROADCAST_BATCH,
            COMPUTE_DW_Q,
            ROWS,
        )
    elif head_idx < n_q_heads + n_kv_heads:
        local_head = head_idx - n_q_heads
        col_off = dq + local_head * HEAD_DIM
        _norm_rope_bwd_rows(
            qkv_ptr,
            kw_ptr,
            cos_ptr,
            sin_ptr,
            rstd_k_ptr,
            dk_out_ptr,
            dqkv_ptr,
            dw_k_ptr,
            tok0,
            n_tokens,
            seq_len,
            col_off,
            col_off,
            local_head,
            n_kv_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_qkv_tok,
            stride_dqkv_tok,
            stride_dk_out_tok,
            stride_dk_out_head,
            stride_cos_tok,
            stride_sin_tok,
            COS_BROADCAST_BATCH,
            COMPUTE_DW_K,
            ROWS,
        )
    else:
        half_offs = tl.arange(0, HALF_DIM)
        local_head = head_idx - n_q_heads - n_kv_heads
        col_off = dq + dk + local_head * HEAD_DIM
        for r in tl.static_range(ROWS):
            tok = tok0 + r
            if tok < n_tokens:
                dv_base = tok * stride_dv_out_tok + local_head * stride_dv_out_head
                dst_base = tok * stride_dqkv_tok + col_off
                v0 = tl.load(dv_out_ptr + dv_base + half_offs)
                v1 = tl.load(dv_out_ptr + dv_base + HALF_DIM + half_offs)
                tl.store(dqkv_ptr + dst_base + half_offs, v0)
                tl.store(dqkv_ptr + dst_base + HALF_DIM + half_offs, v1)


class _FusedPackedQKVNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        qkv: torch.Tensor,
        dq: int,
        dk: int,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, total_w = qkv.shape
        dv = total_w - dq - dk
        n_q_heads = dq // head_dim
        n_kv_heads = dk // head_dim
        if dv != dk:
            raise ValueError(f"Expected dk == dv for packed Qwen3 QKV, got dk={dk}, dv={dv}")
        n_tokens = bsz * seq_len

        qkv2d = as_row_strided_2d(qkv)
        q_out = torch.empty((bsz, seq_len, n_q_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
        k_out = torch.empty((bsz, seq_len, n_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
        v_out = torch.empty((bsz, seq_len, n_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype)
        rstd_q = torch.empty((n_tokens, n_q_heads), device=qkv.device, dtype=torch.float32)
        rstd_k = torch.empty((n_tokens, n_kv_heads), device=qkv.device, dtype=torch.float32)

        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        cos_broadcast = cos_c.shape[0] == 1 and bsz > 1
        cos2d = cos_c.view(-1, head_dim)
        sin2d = sin_c.view(-1, head_dim)

        # Function.forward executes under no_grad; check tensor requires_grad directly (False under outer no_grad).
        save_qk = bool(qkv.requires_grad or q_weight.requires_grad or k_weight.requires_grad)
        qk_raw = torch.empty((n_tokens, dq + dk), device=qkv.device, dtype=qkv.dtype) if save_qk else qkv2d

        rows = 16
        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, rows), n_q_heads + 2 * n_kv_heads)
            _packed_qkv_norm_rope_fwd_kernel[grid](
                qkv2d,
                q_weight,
                k_weight,
                cos2d,
                sin2d,
                q_out,
                k_out,
                v_out,
                rstd_q,
                rstd_k,
                qk_raw,
                n_tokens,
                seq_len,
                n_q_heads,
                n_kv_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=head_dim // 2,
                stride_qkv_tok=qkv2d.stride(0),
                stride_qk_raw_tok=qk_raw.stride(0),
                stride_cos_tok=cos2d.stride(0),
                stride_sin_tok=sin2d.stride(0),
                eps=float(eps),
                COS_BROADCAST_BATCH=cos_broadcast,
                WRITE_QK_RAW=save_qk,
                ROWS=rows,
                num_warps=2,
            )

        ctx.save_for_backward(qk_raw if save_qk else None, q_weight, k_weight, rstd_q, rstd_k, cos2d, sin2d)
        ctx.meta = (bsz, seq_len, n_q_heads, n_kv_heads, head_dim, cos_broadcast)
        # Return [B, H, S, D] views backed by contiguous [B, S, H, D] storage so FA4's transpose(1, 2) is zero-copy.
        return q_out.transpose(1, 2), k_out.transpose(1, 2), v_out.transpose(1, 2)

    @staticmethod
    def backward(ctx, dq_bhsd: torch.Tensor, dk_bhsd: torch.Tensor, dv_bhsd: torch.Tensor):
        qk_raw, q_weight, k_weight, rstd_q, rstd_k, cos2d, sin2d = ctx.saved_tensors
        bsz, seq_len, n_q_heads, n_kv_heads, head_dim, cos_broadcast = ctx.meta
        n_tokens = bsz * seq_len
        dq = n_q_heads * head_dim
        dk = n_kv_heads * head_dim
        total_w = dq + 2 * dk

        dq_out = _ensure_bshd_grad(dq_bhsd)
        dk_out = _ensure_bshd_grad(dk_bhsd)
        dv_out = _ensure_bshd_grad(dv_bhsd)
        dqkv = torch.empty((n_tokens, total_w), device=qk_raw.device, dtype=qk_raw.dtype)

        need_dw_q = ctx.needs_input_grad[3]
        need_dw_k = ctx.needs_input_grad[4]
        det = torch.are_deterministic_algorithms_enabled()
        atomic_dw_q = need_dw_q and not det
        atomic_dw_k = need_dw_k and not det
        dw_q_f32 = torch.zeros((head_dim,), device=qk_raw.device, dtype=torch.float32) if atomic_dw_q else rstd_q
        dw_k_f32 = torch.zeros((head_dim,), device=qk_raw.device, dtype=torch.float32) if atomic_dw_k else rstd_k

        rows = 16
        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, rows), n_q_heads + 2 * n_kv_heads)
            _packed_qkv_norm_rope_bwd_kernel[grid](
                qk_raw,
                q_weight,
                k_weight,
                cos2d,
                sin2d,
                rstd_q,
                rstd_k,
                dq_out,
                dk_out,
                dv_out,
                dqkv,
                dw_q_f32,
                dw_k_f32,
                n_tokens,
                seq_len,
                n_q_heads,
                n_kv_heads,
                HEAD_DIM=head_dim,
                HALF_DIM=head_dim // 2,
                stride_qkv_tok=qk_raw.stride(0),
                stride_dqkv_tok=dqkv.stride(0),
                stride_dq_out_tok=dq_out.stride(0),
                stride_dq_out_head=dq_out.stride(1),
                stride_dk_out_tok=dk_out.stride(0),
                stride_dk_out_head=dk_out.stride(1),
                stride_dv_out_tok=dv_out.stride(0),
                stride_dv_out_head=dv_out.stride(1),
                stride_cos_tok=cos2d.stride(0),
                stride_sin_tok=sin2d.stride(0),
                COS_BROADCAST_BATCH=cos_broadcast,
                COMPUTE_DW_Q=atomic_dw_q,
                COMPUTE_DW_K=atomic_dw_k,
                ROWS=rows,
                num_warps=2,
            )

        if need_dw_q:
            dw_q = (
                _deterministic_norm_rope_dw(
                    qk_raw[:, :dq],
                    dq_out,
                    rstd_q,
                    cos2d,
                    sin2d,
                    seq_len,
                    cos_broadcast,
                    n_q_heads,
                    head_dim,
                    q_weight.dtype,
                )
                if det and n_tokens > 0
                else (torch.zeros_like(q_weight) if n_tokens == 0 else dw_q_f32.to(q_weight.dtype))
            )
        else:
            dw_q = None
        if need_dw_k:
            dw_k = (
                _deterministic_norm_rope_dw(
                    qk_raw[:, dq : dq + dk],
                    dk_out,
                    rstd_k,
                    cos2d,
                    sin2d,
                    seq_len,
                    cos_broadcast,
                    n_kv_heads,
                    head_dim,
                    k_weight.dtype,
                )
                if det and n_tokens > 0
                else (torch.zeros_like(k_weight) if n_tokens == 0 else dw_k_f32.to(k_weight.dtype))
            )
        else:
            dw_k = None
        return dqkv.view(bsz, seq_len, total_w), None, None, dw_q, dw_k, None, None, None, None


def fused_qwen3_packed_qkv_norm_rope(
    qkv: torch.Tensor,
    dq: int,
    dk: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cos, sin = position_embeddings
    return _FusedPackedQKVNormRoPEFn.apply(qkv, dq, dk, q_weight, k_weight, cos, sin, head_dim, eps)


# --- Unpacked Weighted QK-RMSNorm + RoPE (for non-packed attention / full fine-tune) ---------------------------------


@triton.jit(do_not_specialize=["n_tokens", "seq_len", "eps"])
def _qwen3_qk_norm_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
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
    COS_BROADCAST_BATCH: tl.constexpr,
    ROWS: tl.constexpr,
):
    tok0 = tl.program_id(0).to(tl.int64) * ROWS
    head_idx = tl.program_id(1)
    if head_idx < n_q_heads:
        _norm_rope_fwd_rows(
            q_ptr,
            qw_ptr,
            cos_ptr,
            sin_ptr,
            q_out_ptr,
            rstd_q_ptr,
            q_ptr,
            tok0,
            n_tokens,
            seq_len,
            head_idx * HEAD_DIM,
            head_idx,
            n_q_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_q_tok,
            stride_q_tok,
            stride_cos_tok,
            stride_sin_tok,
            eps,
            COS_BROADCAST_BATCH,
            False,
            ROWS,
        )
    else:
        local_head = head_idx - n_q_heads
        _norm_rope_fwd_rows(
            k_ptr,
            kw_ptr,
            cos_ptr,
            sin_ptr,
            k_out_ptr,
            rstd_k_ptr,
            k_ptr,
            tok0,
            n_tokens,
            seq_len,
            local_head * HEAD_DIM,
            local_head,
            n_kv_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_k_tok,
            stride_k_tok,
            stride_cos_tok,
            stride_sin_tok,
            eps,
            COS_BROADCAST_BATCH,
            False,
            ROWS,
        )


@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _qwen3_qk_norm_rope_bwd_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dq_out_ptr,
    dk_out_ptr,
    dq_in_ptr,
    dk_in_ptr,
    dw_q_ptr,
    dw_k_ptr,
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
    COS_BROADCAST_BATCH: tl.constexpr,
    COMPUTE_DW_Q: tl.constexpr,
    COMPUTE_DW_K: tl.constexpr,
    ROWS: tl.constexpr,
):
    tok0 = tl.program_id(0).to(tl.int64) * ROWS
    head_idx = tl.program_id(1)
    if head_idx < n_q_heads:
        col_off = head_idx * HEAD_DIM
        _norm_rope_bwd_rows(
            q_ptr,
            qw_ptr,
            cos_ptr,
            sin_ptr,
            rstd_q_ptr,
            dq_out_ptr,
            dq_in_ptr,
            dw_q_ptr,
            tok0,
            n_tokens,
            seq_len,
            col_off,
            col_off,
            head_idx,
            n_q_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_q_tok,
            n_q_heads * HEAD_DIM,
            stride_dq_out_tok,
            stride_dq_out_head,
            stride_cos_tok,
            stride_sin_tok,
            COS_BROADCAST_BATCH,
            COMPUTE_DW_Q,
            ROWS,
        )
    else:
        local_head = head_idx - n_q_heads
        col_off = local_head * HEAD_DIM
        _norm_rope_bwd_rows(
            k_ptr,
            kw_ptr,
            cos_ptr,
            sin_ptr,
            rstd_k_ptr,
            dk_out_ptr,
            dk_in_ptr,
            dw_k_ptr,
            tok0,
            n_tokens,
            seq_len,
            col_off,
            col_off,
            local_head,
            n_kv_heads,
            HEAD_DIM,
            HALF_DIM,
            stride_k_tok,
            n_kv_heads * HEAD_DIM,
            stride_dk_out_tok,
            stride_dk_out_head,
            stride_cos_tok,
            stride_sin_tok,
            COS_BROADCAST_BATCH,
            COMPUTE_DW_K,
            ROWS,
        )


class _FusedQwen3QKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_raw: torch.Tensor,
        k_raw: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, q_width = q_raw.shape
        k_width = k_raw.shape[-1]
        n_q_heads = q_width // head_dim
        n_kv_heads = k_width // head_dim
        n_tokens = bsz * seq_len

        q2d = as_row_strided_2d(q_raw)
        k2d = as_row_strided_2d(k_raw)
        q_out = torch.empty((bsz, seq_len, n_q_heads, head_dim), device=q_raw.device, dtype=q_raw.dtype)
        k_out = torch.empty((bsz, seq_len, n_kv_heads, head_dim), device=k_raw.device, dtype=k_raw.dtype)
        rstd_q = torch.empty((n_tokens, n_q_heads), device=q_raw.device, dtype=torch.float32)
        rstd_k = torch.empty((n_tokens, n_kv_heads), device=k_raw.device, dtype=torch.float32)

        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        cos_broadcast = cos_c.shape[0] == 1 and bsz > 1
        cos2d = cos_c.view(-1, head_dim)
        sin2d = sin_c.view(-1, head_dim)

        rows = 16
        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, rows), n_q_heads + n_kv_heads)
            _qwen3_qk_norm_rope_fwd_kernel[grid](
                q2d,
                k2d,
                q_weight,
                k_weight,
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
                stride_cos_tok=cos2d.stride(0),
                stride_sin_tok=sin2d.stride(0),
                eps=float(eps),
                COS_BROADCAST_BATCH=cos_broadcast,
                ROWS=rows,
                num_warps=2,
            )

        ctx.save_for_backward(q2d, k2d, q_weight, k_weight, rstd_q, rstd_k, cos2d, sin2d)
        ctx.meta = (bsz, seq_len, n_q_heads, n_kv_heads, head_dim, cos_broadcast)
        return q_out.transpose(1, 2), k_out.transpose(1, 2)

    @staticmethod
    def backward(ctx, dq_bhsd: torch.Tensor, dk_bhsd: torch.Tensor):
        q2d, k2d, q_weight, k_weight, rstd_q, rstd_k, cos2d, sin2d = ctx.saved_tensors
        bsz, seq_len, n_q_heads, n_kv_heads, head_dim, cos_broadcast = ctx.meta
        n_tokens = bsz * seq_len

        dq_out = _ensure_bshd_grad(dq_bhsd)
        dk_out = _ensure_bshd_grad(dk_bhsd)
        dq_in = torch.empty((n_tokens, n_q_heads * head_dim), device=q2d.device, dtype=q2d.dtype)
        dk_in = torch.empty((n_tokens, n_kv_heads * head_dim), device=k2d.device, dtype=k2d.dtype)

        need_dw_q = ctx.needs_input_grad[2]
        need_dw_k = ctx.needs_input_grad[3]
        det = torch.are_deterministic_algorithms_enabled()
        atomic_dw_q = need_dw_q and not det
        atomic_dw_k = need_dw_k and not det
        dw_q_f32 = torch.zeros((head_dim,), device=q2d.device, dtype=torch.float32) if atomic_dw_q else rstd_q
        dw_k_f32 = torch.zeros((head_dim,), device=k2d.device, dtype=torch.float32) if atomic_dw_k else rstd_k

        rows = 16
        if n_tokens > 0:
            grid = (triton.cdiv(n_tokens, rows), n_q_heads + n_kv_heads)
            _qwen3_qk_norm_rope_bwd_kernel[grid](
                q2d,
                k2d,
                q_weight,
                k_weight,
                cos2d,
                sin2d,
                rstd_q,
                rstd_k,
                dq_out,
                dk_out,
                dq_in,
                dk_in,
                dw_q_f32,
                dw_k_f32,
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
                stride_cos_tok=cos2d.stride(0),
                stride_sin_tok=sin2d.stride(0),
                COS_BROADCAST_BATCH=cos_broadcast,
                COMPUTE_DW_Q=atomic_dw_q,
                COMPUTE_DW_K=atomic_dw_k,
                ROWS=rows,
                num_warps=2,
            )

        if need_dw_q:
            dw_q = (
                _deterministic_norm_rope_dw(
                    q2d, dq_out, rstd_q, cos2d, sin2d, seq_len, cos_broadcast, n_q_heads, head_dim, q_weight.dtype
                )
                if det and n_tokens > 0
                else (torch.zeros_like(q_weight) if n_tokens == 0 else dw_q_f32.to(q_weight.dtype))
            )
        else:
            dw_q = None
        if need_dw_k:
            dw_k = (
                _deterministic_norm_rope_dw(
                    k2d, dk_out, rstd_k, cos2d, sin2d, seq_len, cos_broadcast, n_kv_heads, head_dim, k_weight.dtype
                )
                if det and n_tokens > 0
                else (torch.zeros_like(k_weight) if n_tokens == 0 else dw_k_f32.to(k_weight.dtype))
            )
        else:
            dw_k = None
        return (
            dq_in.view(bsz, seq_len, n_q_heads * head_dim),
            dk_in.view(bsz, seq_len, n_kv_heads * head_dim),
            dw_q,
            dw_k,
            None,
            None,
            None,
            None,
        )


def fused_qwen3_qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = position_embeddings
    return _FusedQwen3QKNormRoPEFn.apply(q_raw, k_raw, q_weight, k_weight, cos, sin, head_dim, eps)
