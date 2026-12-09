"""Fused vectorized Triton kernels for Inkling 2's ``L2Clip``, ``ScaledL2Clip``, ``LogScaledL2Clip`` and value
``UnweightedRMSNorm`` over ``[B, L, H, D]``, optionally fusing the ``[B, H, L, D]`` attention layout transpose."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_CLIP_EPS = tl.constexpr(1e-6)


def _time_block(block_d: int) -> int:
    if block_d >= 128:
        return 32
    return 64


def _as_bt_strided_4d(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Keep row-strided ``[B, L, H, D]`` views (e.g. slices of packed QKVR projections) without copying."""
    batch, seq_len, num_heads, head_dim = x.shape
    if (
        (head_dim <= 1 or x.stride(3) == 1)
        and (num_heads <= 1 or x.stride(2) == head_dim)
        and (batch <= 1 or x.stride(0) == seq_len * x.stride(1))
    ):
        return x, x.stride(1)
    x_c = x.contiguous()
    return x_c, num_heads * head_dim


@triton.jit(do_not_specialize=["seq_len", "x_stride_bt", "tau_stride_b"])
def _l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    y_ptr,
    seq_len,
    num_heads,
    head_dim,
    x_stride_bt,
    tau_stride_b,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh - b * num_heads

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_t[:, None] & mask_d[None, :]

    bt = b * seq_len + offs_t
    x = tl.load(x_ptr + bt[:, None] * x_stride_bt + h * head_dim + offs_d[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v = x * sc[None, :]
    else:
        v = x

    norm = tl.sqrt(tl.sum(v * v, axis=1))
    factor = tl.minimum(threshold / (norm + _CLIP_EPS), 1.0)
    clipped = v * factor[:, None]

    if HAS_TAU:
        # Reproduce Inkling2LogScaledL2Clip's cast to input_dtype before multiplying by fp32 tau.
        clipped = clipped.to(y_ptr.dtype.element_ty).to(tl.float32)
        tau = tl.load(tau_ptr + b * tau_stride_b + offs_t, mask=mask_t, other=1.0).to(tl.float32)
        out = clipped * tau[:, None]
    else:
        out = clipped

    if TRANSPOSE_OUT:
        tl.store(y_ptr + (pid_bh * seq_len + offs_t[:, None]) * head_dim + offs_d[None, :], out, mask=mask)
    else:
        tl.store(y_ptr + (bt[:, None] * num_heads + h) * head_dim + offs_d[None, :], out, mask=mask)


@triton.jit(do_not_specialize=["seq_len", "x_stride_bt", "tau_stride_b"])
def _l2_clip_bwd_dx_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    dy_ptr,
    dx_ptr,
    dv_ptr,
    seq_len,
    num_heads,
    head_dim,
    x_stride_bt,
    tau_stride_b,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr,
    SAVE_DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh - b * num_heads

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_t[:, None] & mask_d[None, :]

    bt = b * seq_len + offs_t
    x = tl.load(x_ptr + bt[:, None] * x_stride_bt + h * head_dim + offs_d[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    blhd_off = (bt[:, None] * num_heads + h) * head_dim + offs_d[None, :]
    if TRANSPOSE_OUT:
        dy = tl.load(dy_ptr + (pid_bh * seq_len + offs_t[:, None]) * head_dim + offs_d[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        dy = tl.load(dy_ptr + blhd_off, mask=mask, other=0.0).to(tl.float32)

    if HAS_TAU:
        tau = tl.load(tau_ptr + b * tau_stride_b + offs_t, mask=mask_t, other=1.0).to(tl.float32)
        dy = (dy * tau[:, None]).to(dy_ptr.dtype.element_ty).to(tl.float32)

    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * head_dim + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v = x * sc[None, :]
    else:
        v = x

    norm = tl.sqrt(tl.sum(v * v, axis=1))
    denom = norm + _CLIP_EPS
    factor = threshold / denom
    dot = tl.sum(dy * v, axis=1)
    safe_norm = tl.where(norm > 0.0, norm, 1.0)
    coeff = tl.where(norm > 0.0, (factor / (denom * safe_norm)) * dot, 0.0)
    dv_clipped = factor[:, None] * dy - coeff[:, None] * v
    dv = tl.where((threshold <= denom)[:, None], dv_clipped, dy)

    if SAVE_DV:
        tl.store(dv_ptr + blhd_off, dv, mask=mask)
    if HAS_SCALE:
        tl.store(dx_ptr + blhd_off, dv * sc[None, :], mask=mask)
    else:
        tl.store(dx_ptr + blhd_off, dv, mask=mask)


@triton.jit(do_not_specialize=["n_bt", "chunk_size", "x_stride_bt"])
def _l2_clip_bwd_dscale_kernel(
    x_ptr,
    dv_ptr,
    dscale_partial_ptr,
    n_bt,
    chunk_size,
    num_heads,
    head_dim,
    x_stride_bt,
    BLOCK_D: tl.constexpr,
):
    split_id = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim

    bt_start = split_id * chunk_size
    bt_end = tl.minimum(bt_start + chunk_size, n_bt)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for bt in range(bt_start, bt_end):
        x_off = bt * x_stride_bt + h * head_dim
        dv_off = (bt * num_heads + h) * head_dim
        x = tl.load(x_ptr + x_off + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        dv = tl.load(dv_ptr + dv_off + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc += dv * x
    tl.store(dscale_partial_ptr + (split_id * num_heads + h) * head_dim + offs_d, acc, mask=mask_d)


class _FusedL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        tau: torch.Tensor | None,
        threshold: float,
        transpose_out: bool,
    ) -> torch.Tensor:
        x_c, x_stride_bt = _as_bt_strided_4d(x)
        batch, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch * seq_len * num_heads
        out_shape = (batch, num_heads, seq_len, head_dim) if transpose_out else x_c.shape
        y = torch.empty(out_shape, device=x_c.device, dtype=x_c.dtype)
        has_scale = scale is not None
        has_tau = tau is not None
        sc_c = scale.contiguous() if has_scale and not scale.is_contiguous() else scale
        tau_c = tau.contiguous() if has_tau and not tau.is_contiguous() else tau
        tau_stride_b = (0 if tau_c.shape[0] == 1 else tau_c.stride(0)) if has_tau else 0

        if n_rows > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            block_t = _time_block(block_d)
            _l2_clip_fwd_kernel[(triton.cdiv(seq_len, block_t), batch * num_heads)](
                x_c,
                sc_c if has_scale else x_c,
                tau_c if has_tau else x_c,
                y,
                seq_len,
                num_heads,
                head_dim,
                x_stride_bt,
                tau_stride_b,
                float(threshold),
                HAS_SCALE=has_scale,
                HAS_TAU=has_tau,
                TRANSPOSE_OUT=transpose_out,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(x_c, sc_c, tau_c)
        ctx.threshold = float(threshold)
        ctx.x_stride_bt = x_stride_bt
        ctx.tau_stride_b = tau_stride_b
        ctx.transpose_out = transpose_out
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, sc_c, tau_c = ctx.saved_tensors
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        batch, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch * seq_len * num_heads
        has_scale = sc_c is not None
        has_tau = tau_c is not None
        needs_scale = has_scale and ctx.needs_input_grad[1]

        dx = torch.empty(x_c.shape, device=x_c.device, dtype=x_c.dtype)
        dv = (
            torch.empty((batch, seq_len, num_heads, head_dim), device=x_c.device, dtype=torch.float32)
            if needs_scale
            else dx
        )

        if n_rows > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            block_t = _time_block(block_d)
            _l2_clip_bwd_dx_kernel[(triton.cdiv(seq_len, block_t), batch * num_heads)](
                x_c,
                sc_c if has_scale else x_c,
                tau_c if has_tau else x_c,
                dy_c,
                dx,
                dv,
                seq_len,
                num_heads,
                head_dim,
                ctx.x_stride_bt,
                ctx.tau_stride_b,
                ctx.threshold,
                HAS_SCALE=has_scale,
                HAS_TAU=has_tau,
                TRANSPOSE_OUT=ctx.transpose_out,
                SAVE_DV=needs_scale,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )

        dscale = None
        if needs_scale:
            n_bt = batch * seq_len
            if n_bt == 0:
                dscale = torch.zeros_like(sc_c)
            else:
                block_d = max(16, triton.next_power_of_2(head_dim))
                splits = min(64, max(1, math.ceil(n_bt / 64)))
                chunk_size = math.ceil(n_bt / splits)
                dscale_partial = torch.empty((splits, num_heads, head_dim), device=sc_c.device, dtype=torch.float32)
                _l2_clip_bwd_dscale_kernel[(splits, num_heads)](
                    x_c, dv, dscale_partial, n_bt, chunk_size, num_heads, head_dim, ctx.x_stride_bt, BLOCK_D=block_d
                )
                dscale = dscale_partial.sum(dim=0).to(sc_c.dtype)

        return dx if ctx.needs_input_grad[0] else None, dscale, None, None, None


@triton.jit(do_not_specialize=["seq_len"])
def _unweighted_rms_norm_bhld_fwd_kernel(
    x_ptr,
    y_ptr,
    rstd_ptr,
    seq_len,
    num_heads,
    head_dim,
    eps,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh - b * num_heads

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_t[:, None] & mask_d[None, :]

    bt = b * seq_len + offs_t
    x = tl.load(x_ptr + (bt[:, None] * num_heads + h) * head_dim + offs_d[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
    bh_t = pid_bh * seq_len + offs_t
    tl.store(rstd_ptr + bh_t, rstd, mask=mask_t)
    tl.store(y_ptr + bh_t[:, None] * head_dim + offs_d[None, :], x * rstd[:, None], mask=mask)


@triton.jit(do_not_specialize=["seq_len"])
def _unweighted_rms_norm_bhld_bwd_kernel(
    x_ptr,
    rstd_ptr,
    dy_ptr,
    dx_ptr,
    seq_len,
    num_heads,
    head_dim,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    pid_bh = tl.program_id(1).to(tl.int64)
    b = pid_bh // num_heads
    h = pid_bh - b * num_heads

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_t[:, None] & mask_d[None, :]

    bt = b * seq_len + offs_t
    blhd_off = (bt[:, None] * num_heads + h) * head_dim + offs_d[None, :]
    x = tl.load(x_ptr + blhd_off, mask=mask, other=0.0).to(tl.float32)
    bh_t = pid_bh * seq_len + offs_t
    rstd = tl.load(rstd_ptr + bh_t, mask=mask_t, other=0.0)
    dy = tl.load(dy_ptr + bh_t[:, None] * head_dim + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)

    dot = tl.sum(dy * x, axis=1)
    c = (dot * rstd * rstd) / head_dim
    dx = rstd[:, None] * (dy - c[:, None] * x)
    tl.store(dx_ptr + blhd_off, dx, mask=mask)


class _FusedUnweightedRMSNormBHLD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float) -> torch.Tensor:
        x_c = x if x.is_contiguous() else x.contiguous()
        batch, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch * seq_len * num_heads
        y = torch.empty((batch, num_heads, seq_len, head_dim), device=x_c.device, dtype=x_c.dtype)
        rstd = torch.empty((batch, num_heads, seq_len), device=x_c.device, dtype=torch.float32)
        if n_rows > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            block_t = _time_block(block_d)
            _unweighted_rms_norm_bhld_fwd_kernel[(triton.cdiv(seq_len, block_t), batch * num_heads)](
                x_c,
                y,
                rstd,
                seq_len,
                num_heads,
                head_dim,
                float(eps),
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(x_c, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, rstd = ctx.saved_tensors
        dy_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        batch, seq_len, num_heads, head_dim = x_c.shape
        n_rows = batch * seq_len * num_heads
        dx = torch.empty_like(x_c)
        if n_rows > 0:
            block_d = max(16, triton.next_power_of_2(head_dim))
            block_t = _time_block(block_d)
            _unweighted_rms_norm_bhld_bwd_kernel[(triton.cdiv(seq_len, block_t), batch * num_heads)](
                x_c,
                rstd,
                dy_c,
                dx,
                seq_len,
                num_heads,
                head_dim,
                BLOCK_T=block_t,
                BLOCK_D=block_d,
                num_warps=4,
            )
        return dx if ctx.needs_input_grad[0] else None, None


def fused_l2_clip(
    x: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    tau: torch.Tensor | None = None,
    transpose_out: bool = False,
) -> torch.Tensor:
    """Fused L2 norm clip (with optional learned ``scale [H, D]``, positional ``tau [B_or_1, L]``, and
    ``[B, L, H, D] -> [B, H, L, D]`` output transpose)."""
    return _FusedL2Clip.apply(x, scale, tau, threshold, transpose_out)


def fused_unweighted_rms_norm_bhld(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused unweighted RMSNorm over ``[B, L, H, D]`` emitting contiguous ``[B, H, L, D]``."""
    return _FusedUnweightedRMSNormBHLD.apply(x, float(eps))


def warm_l2_clip_kernels(
    device: torch.device, dtype: torch.dtype, head_dim: int, d_rel: int, num_heads: int, kv_heads: int
) -> None:
    """Compile L2Clip, ScaledL2Clip, LogScaledL2Clip and value RMSNorm+transpose kernels at load."""
    if device.type != "cuda":
        return
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        if head_dim <= 256:
            for tr in (False, True):
                x = torch.zeros((1, 4, kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
                y = fused_l2_clip(x, 10.0, transpose_out=tr)
                torch.autograd.grad(y.sum(), (x,))
            xv = torch.zeros((1, 4, kv_heads, head_dim), device=device, dtype=dtype, requires_grad=True)
            yv = fused_unweighted_rms_norm_bhld(xv, 1e-6)
            torch.autograd.grad(yv.sum(), (xv,))
        sc_dtypes = (dtype,) if dtype == torch.float32 else (dtype, torch.float32)
        for dim, transpose_opts in ((head_dim, (False, True)), (d_rel, (False, True))):
            if dim > 256:
                continue
            tau = torch.ones((1, 4), device=device, dtype=torch.float32)
            for tr in transpose_opts:
                for sc_dtype in sc_dtypes:
                    for use_tau in (False, True):
                        for sc_grad in (False, True):
                            x = torch.zeros((1, 4, num_heads, dim), device=device, dtype=dtype, requires_grad=True)
                            sc = torch.ones((num_heads, dim), device=device, dtype=sc_dtype, requires_grad=sc_grad)
                            y = fused_l2_clip(x, 10.0, scale=sc, tau=tau if use_tau else None, transpose_out=tr)
                            inputs = (x, sc) if sc_grad else (x,)
                            torch.autograd.grad(y.sum(), inputs)
