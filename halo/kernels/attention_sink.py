"""Fused 2D-tiled attention-sink scaling, Near+Far online-softmax combine, and ``[B, H, Q, D] -> [B, Q, H, D]``
transpose for Inkling 2's relative attention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_Q = 16


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_q_tiles",
        "heads",
        "stride_ob",
        "stride_oh",
        "stride_oq",
        "stride_lb",
        "stride_lh",
        "stride_lq",
        "stride_sb",
        "stride_sh",
        "stride_sq",
    ]
)
def _attention_sink_transpose_fwd_kernel(
    out_ptr,
    lse_ptr,
    sinks_ptr,
    y_ptr,
    seq_len,
    n_q_tiles,
    heads,
    head_dim,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_sb,
    stride_sh,
    stride_sq,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_bh = pid // n_q_tiles
    pid_q = pid - pid_bh * n_q_tiles
    b = pid_bh // heads
    h = pid_bh - b * heads

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_q[:, None] & mask_d[None, :]

    lse = tl.load(lse_ptr + b * stride_lb + h * stride_lh + offs_q * stride_lq, mask=mask_q, other=float("-inf")).to(
        tl.float32
    )
    sink = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + offs_q * stride_sq, mask=mask_q, other=0.0).to(
        tl.float32
    )
    share = tl.where(lse == float("-inf"), 0.0, tl.sigmoid(lse - sink))

    out_base = b * stride_ob + h * stride_oh + offs_q[:, None] * stride_oq + offs_d[None, :]
    y_base = ((b * seq_len + offs_q[:, None]) * heads + h) * head_dim + offs_d[None, :]
    x = tl.load(out_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + y_base, x * share[:, None], mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_q_tiles",
        "heads",
        "stride_dyb",
        "stride_dyq",
        "stride_dyh",
        "stride_ob",
        "stride_oh",
        "stride_oq",
        "stride_lb",
        "stride_lh",
        "stride_lq",
        "stride_sb",
        "stride_sh",
        "stride_sq",
    ]
)
def _attention_sink_transpose_bwd_kernel(
    dy_ptr,
    out_ptr,
    lse_ptr,
    sinks_ptr,
    dout_ptr,
    dlse_ptr,
    dsinks_ptr,
    seq_len,
    n_q_tiles,
    heads,
    head_dim,
    stride_dyb,
    stride_dyq,
    stride_dyh,
    stride_ob,
    stride_oh,
    stride_oq,
    stride_lb,
    stride_lh,
    stride_lq,
    stride_sb,
    stride_sh,
    stride_sq,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_bh = pid // n_q_tiles
    pid_q = pid - pid_bh * n_q_tiles
    b = pid_bh // heads
    h = pid_bh - b * heads

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_q[:, None] & mask_d[None, :]

    lse = tl.load(lse_ptr + b * stride_lb + h * stride_lh + offs_q * stride_lq, mask=mask_q, other=float("-inf")).to(
        tl.float32
    )
    sink = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + offs_q * stride_sq, mask=mask_q, other=0.0).to(
        tl.float32
    )
    share = tl.where(lse == float("-inf"), 0.0, tl.sigmoid(lse - sink))

    dy_base = b * stride_dyb + offs_q[:, None] * stride_dyq + h * stride_dyh + offs_d[None, :]
    out_base = b * stride_ob + h * stride_oh + offs_q[:, None] * stride_oq + offs_d[None, :]
    dout_base = ((b * heads + h) * seq_len + offs_q[:, None]) * head_dim + offs_d[None, :]

    x = tl.load(out_ptr + out_base, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(dy_ptr + dy_base, mask=mask, other=0.0).to(tl.float32)
    tl.store(dout_ptr + dout_base, g * share[:, None], mask=mask)

    dot = tl.sum(tl.where(mask, g * x, 0.0), axis=1)
    dlse = share * (1.0 - share) * dot
    scalar_idx = (b * heads + h) * seq_len + offs_q
    tl.store(dlse_ptr + scalar_idx, dlse, mask=mask_q)
    tl.store(dsinks_ptr + scalar_idx, -dlse, mask=mask_q)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_q_tiles",
        "far_offset",
        "heads",
        "stride_onb",
        "stride_onh",
        "stride_onq",
        "stride_lnb",
        "stride_lnh",
        "stride_lnq",
        "stride_ofb",
        "stride_ofq",
        "stride_ofh",
        "stride_lfb",
        "stride_lfh",
        "stride_lfq",
        "stride_sb",
        "stride_sh",
        "stride_sq",
    ]
)
def _combine_near_far_sinks_fwd_kernel(
    on_ptr,
    ln_ptr,
    of_ptr,
    lf_ptr,
    sinks_ptr,
    y_ptr,
    seq_len,
    n_q_tiles,
    far_offset,
    heads,
    head_dim,
    stride_onb,
    stride_onh,
    stride_onq,
    stride_lnb,
    stride_lnh,
    stride_lnq,
    stride_ofb,
    stride_ofq,
    stride_ofh,
    stride_lfb,
    stride_lfh,
    stride_lfq,
    stride_sb,
    stride_sh,
    stride_sq,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_bh = pid // n_q_tiles
    pid_q = pid - pid_bh * n_q_tiles
    b = pid_bh // heads
    h = pid_bh - b * heads

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_q[:, None] & mask_d[None, :]

    ln = tl.load(ln_ptr + b * stride_lnb + h * stride_lnh + offs_q * stride_lnq, mask=mask_q, other=float("-inf")).to(
        tl.float32
    )
    q_far = offs_q - far_offset
    has_far = mask_q & (offs_q >= far_offset)
    lf = tl.load(
        lf_ptr + b * stride_lfb + h * stride_lfh + tl.where(has_far, q_far, 0) * stride_lfq,
        mask=has_far,
        other=float("-inf"),
    ).to(tl.float32)
    sink = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + offs_q * stride_sq, mask=mask_q, other=0.0).to(
        tl.float32
    )

    m = tl.maximum(tl.maximum(ln, lf), sink)
    en = tl.where(ln == float("-inf"), 0.0, tl.exp(ln - m))
    ef = tl.where(lf == float("-inf"), 0.0, tl.exp(lf - m))
    es = tl.where(m == float("-inf"), 0.0, tl.exp(sink - m))
    inv_z = tl.where((en + ef + es) > 0.0, 1.0 / (en + ef + es), 0.0)
    wn = en * inv_z
    wf = ef * inv_z

    xn = tl.load(
        on_ptr + b * stride_onb + h * stride_onh + offs_q[:, None] * stride_onq + offs_d[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xf = tl.load(
        of_ptr + b * stride_ofb + tl.where(has_far, q_far, 0)[:, None] * stride_ofq + h * stride_ofh + offs_d[None, :],
        mask=has_far[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)

    y_base = ((b * seq_len + offs_q[:, None]) * heads + h) * head_dim + offs_d[None, :]
    tl.store(y_ptr + y_base, wn[:, None] * xn + wf[:, None] * xf, mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "n_q_tiles",
        "far_offset",
        "heads",
        "stride_dyb",
        "stride_dyq",
        "stride_dyh",
        "stride_onb",
        "stride_onh",
        "stride_onq",
        "stride_lnb",
        "stride_lnh",
        "stride_lnq",
        "stride_ofb",
        "stride_ofq",
        "stride_ofh",
        "stride_lfb",
        "stride_lfh",
        "stride_lfq",
        "stride_sb",
        "stride_sh",
        "stride_sq",
    ]
)
def _combine_near_far_sinks_bwd_kernel(
    dy_ptr,
    on_ptr,
    ln_ptr,
    of_ptr,
    lf_ptr,
    sinks_ptr,
    don_ptr,
    dln_ptr,
    dof_ptr,
    dlf_ptr,
    dsinks_ptr,
    seq_len,
    n_q_tiles,
    far_offset,
    heads,
    head_dim,
    stride_dyb,
    stride_dyq,
    stride_dyh,
    stride_onb,
    stride_onh,
    stride_onq,
    stride_lnb,
    stride_lnh,
    stride_lnq,
    stride_ofb,
    stride_ofq,
    stride_ofh,
    stride_lfb,
    stride_lfh,
    stride_lfq,
    stride_sb,
    stride_sh,
    stride_sq,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pid_bh = pid // n_q_tiles
    pid_q = pid - pid_bh * n_q_tiles
    b = pid_bh // heads
    h = pid_bh - b * heads
    far_len = seq_len - far_offset

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_q = offs_q < seq_len
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim
    mask = mask_q[:, None] & mask_d[None, :]

    ln = tl.load(ln_ptr + b * stride_lnb + h * stride_lnh + offs_q * stride_lnq, mask=mask_q, other=float("-inf")).to(
        tl.float32
    )
    q_far = offs_q - far_offset
    has_far = mask_q & (offs_q >= far_offset)
    lf = tl.load(
        lf_ptr + b * stride_lfb + h * stride_lfh + tl.where(has_far, q_far, 0) * stride_lfq,
        mask=has_far,
        other=float("-inf"),
    ).to(tl.float32)
    sink = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + offs_q * stride_sq, mask=mask_q, other=0.0).to(
        tl.float32
    )

    m = tl.maximum(tl.maximum(ln, lf), sink)
    en = tl.where(ln == float("-inf"), 0.0, tl.exp(ln - m))
    ef = tl.where(lf == float("-inf"), 0.0, tl.exp(lf - m))
    es = tl.where(m == float("-inf"), 0.0, tl.exp(sink - m))
    inv_z = tl.where((en + ef + es) > 0.0, 1.0 / (en + ef + es), 0.0)
    wn = en * inv_z
    wf = ef * inv_z
    ws = es * inv_z

    g = tl.load(
        dy_ptr + b * stride_dyb + offs_q[:, None] * stride_dyq + h * stride_dyh + offs_d[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xn = tl.load(
        on_ptr + b * stride_onb + h * stride_onh + offs_q[:, None] * stride_onq + offs_d[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    xf = tl.load(
        of_ptr + b * stride_ofb + tl.where(has_far, q_far, 0)[:, None] * stride_ofq + h * stride_ofh + offs_d[None, :],
        mask=has_far[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)

    don_base = ((b * heads + h) * seq_len + offs_q[:, None]) * head_dim + offs_d[None, :]
    tl.store(don_ptr + don_base, g * wn[:, None], mask=mask)

    dof_base = ((b * far_len + tl.where(has_far, q_far, 0)[:, None]) * heads + h) * head_dim + offs_d[None, :]
    tl.store(dof_ptr + dof_base, g * wf[:, None], mask=has_far[:, None] & mask_d[None, :])

    gn = tl.sum(tl.where(mask, g * xn, 0.0), axis=1)
    gf = tl.sum(tl.where(has_far[:, None] & mask_d[None, :], g * xf, 0.0), axis=1)
    gtot = wn * gn + wf * gf

    scalar_idx = (b * heads + h) * seq_len + offs_q
    tl.store(dln_ptr + scalar_idx, wn * (gn - gtot), mask=mask_q)
    tl.store(dsinks_ptr + scalar_idx, -ws * gtot, mask=mask_q)

    far_scalar_idx = (b * heads + h) * far_len + tl.where(has_far, q_far, 0)
    tl.store(dlf_ptr + far_scalar_idx, wf * (gf - gtot), mask=has_far)


def _sink_block_d(head_dim: int) -> int:
    return min(256, max(16, triton.next_power_of_2(head_dim)))


class _FusedAttentionSinkTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        if out.stride(-1) != 1:
            out = out.contiguous()
        batch, heads, seq_len, head_dim = out.shape
        y = torch.empty((batch, seq_len, heads, head_dim), device=out.device, dtype=out.dtype)
        if batch * seq_len > 0:
            block_d = _sink_block_d(head_dim)
            n_q_tiles = triton.cdiv(seq_len, _BLOCK_Q)
            _attention_sink_transpose_fwd_kernel[(batch * heads * n_q_tiles,)](
                out,
                lse,
                sinks,
                y,
                seq_len,
                n_q_tiles,
                heads,
                head_dim,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                sinks.stride(0),
                sinks.stride(1),
                sinks.stride(2),
                BLOCK_Q=_BLOCK_Q,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(out, lse, sinks)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        out, lse, sinks = ctx.saved_tensors
        if grad_y.stride(-1) != 1:
            grad_y = grad_y.contiguous()
        batch, heads, seq_len, head_dim = out.shape
        dout = torch.empty((batch, heads, seq_len, head_dim), device=out.device, dtype=out.dtype)
        dlse = torch.empty((batch, heads, seq_len), device=lse.device, dtype=lse.dtype)
        dsinks = torch.empty((batch, heads, seq_len, 1), device=sinks.device, dtype=sinks.dtype)
        if batch * seq_len > 0:
            block_d = _sink_block_d(head_dim)
            n_q_tiles = triton.cdiv(seq_len, _BLOCK_Q)
            _attention_sink_transpose_bwd_kernel[(batch * heads * n_q_tiles,)](
                grad_y,
                out,
                lse,
                sinks,
                dout,
                dlse,
                dsinks,
                seq_len,
                n_q_tiles,
                heads,
                head_dim,
                grad_y.stride(0),
                grad_y.stride(1),
                grad_y.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                lse.stride(2),
                sinks.stride(0),
                sinks.stride(1),
                sinks.stride(2),
                BLOCK_Q=_BLOCK_Q,
                BLOCK_D=block_d,
                num_warps=4,
            )
        return (
            dout if ctx.needs_input_grad[0] else None,
            dlse if ctx.needs_input_grad[1] else None,
            dsinks if ctx.needs_input_grad[2] else None,
        )


class _FusedCombineNearFarSinks(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        out_near: torch.Tensor,
        lse_near: torch.Tensor,
        out_far: torch.Tensor,
        lse_far: torch.Tensor,
        sinks: torch.Tensor,
        far_offset: int,
    ) -> torch.Tensor:
        if out_near.stride(-1) != 1:
            out_near = out_near.contiguous()
        if out_far.stride(-1) != 1:
            out_far = out_far.contiguous()
        batch, heads, seq_len, head_dim = out_near.shape
        y = torch.empty((batch, seq_len, heads, head_dim), device=out_near.device, dtype=out_near.dtype)
        if batch * seq_len > 0:
            block_d = _sink_block_d(head_dim)
            n_q_tiles = triton.cdiv(seq_len, _BLOCK_Q)
            _combine_near_far_sinks_fwd_kernel[(batch * heads * n_q_tiles,)](
                out_near,
                lse_near,
                out_far,
                lse_far,
                sinks,
                y,
                seq_len,
                n_q_tiles,
                far_offset,
                heads,
                head_dim,
                out_near.stride(0),
                out_near.stride(1),
                out_near.stride(2),
                lse_near.stride(0),
                lse_near.stride(1),
                lse_near.stride(2),
                out_far.stride(0),
                out_far.stride(1),
                out_far.stride(2),
                lse_far.stride(0),
                lse_far.stride(1),
                lse_far.stride(2),
                sinks.stride(0),
                sinks.stride(1),
                sinks.stride(2),
                BLOCK_Q=_BLOCK_Q,
                BLOCK_D=block_d,
                num_warps=4,
            )
        ctx.save_for_backward(out_near, lse_near, out_far, lse_far, sinks)
        ctx.far_offset = far_offset
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        out_near, lse_near, out_far, lse_far, sinks = ctx.saved_tensors
        far_offset = ctx.far_offset
        if grad_y.stride(-1) != 1:
            grad_y = grad_y.contiguous()
        batch, heads, seq_len, head_dim = out_near.shape
        far_len = seq_len - far_offset
        dout_near = torch.empty((batch, heads, seq_len, head_dim), device=out_near.device, dtype=out_near.dtype)
        dlse_near = torch.empty((batch, heads, seq_len), device=lse_near.device, dtype=lse_near.dtype)
        dout_far = torch.empty((batch, far_len, heads, head_dim), device=out_far.device, dtype=out_far.dtype)
        dlse_far = torch.empty((batch, heads, far_len), device=lse_far.device, dtype=lse_far.dtype)
        dsinks = torch.empty((batch, heads, seq_len, 1), device=sinks.device, dtype=sinks.dtype)
        if batch * seq_len > 0:
            block_d = _sink_block_d(head_dim)
            n_q_tiles = triton.cdiv(seq_len, _BLOCK_Q)
            _combine_near_far_sinks_bwd_kernel[(batch * heads * n_q_tiles,)](
                grad_y,
                out_near,
                lse_near,
                out_far,
                lse_far,
                sinks,
                dout_near,
                dlse_near,
                dout_far,
                dlse_far,
                dsinks,
                seq_len,
                n_q_tiles,
                far_offset,
                heads,
                head_dim,
                grad_y.stride(0),
                grad_y.stride(1),
                grad_y.stride(2),
                out_near.stride(0),
                out_near.stride(1),
                out_near.stride(2),
                lse_near.stride(0),
                lse_near.stride(1),
                lse_near.stride(2),
                out_far.stride(0),
                out_far.stride(1),
                out_far.stride(2),
                lse_far.stride(0),
                lse_far.stride(1),
                lse_far.stride(2),
                sinks.stride(0),
                sinks.stride(1),
                sinks.stride(2),
                BLOCK_Q=_BLOCK_Q,
                BLOCK_D=block_d,
                num_warps=4,
            )
        return (
            dout_near if ctx.needs_input_grad[0] else None,
            dlse_near if ctx.needs_input_grad[1] else None,
            dout_far if ctx.needs_input_grad[2] else None,
            dlse_far if ctx.needs_input_grad[3] else None,
            dsinks.transpose(1, 2).contiguous().transpose(1, 2) if ctx.needs_input_grad[4] else None,
            None,
        )


def scale_attention_sinks_and_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Scale ``out`` ``[B, H, Q, D]`` by ``sigmoid(lse - sinks)`` in fp32, cast back to ``out.dtype``, and return
    contiguous ``[B, Q, H, D]``."""
    if out.is_cuda and out.shape[-1] <= 256:
        return _FusedAttentionSinkTranspose.apply(out, lse, sinks)
    sink_share = torch.where(lse == float("-inf"), 0.0, torch.sigmoid(lse - sinks.squeeze(-1).float()))
    scaled = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)
    return scaled.transpose(1, 2).contiguous()


def combine_near_far_sinks_and_transpose(
    out_near: torch.Tensor,
    lse_near: torch.Tensor,
    out_far: torch.Tensor,
    lse_far: torch.Tensor,
    sinks: torch.Tensor,
    far_offset: int,
) -> torch.Tensor:
    """Combine near ``[B, H, Q, D]`` + ``lse_near`` ``[B, H, Q]`` with far ``[B, Q - far_offset, H, D]`` +
    ``lse_far`` ``[B, H, Q - far_offset]`` and ``sinks`` ``[B, H, Q, 1]`` under one fp32 softmax normalizer, returning
    contiguous ``[B, Q, H, D]``."""
    if out_near.is_cuda and out_near.shape[-1] <= 256:
        return _FusedCombineNearFarSinks.apply(out_near, lse_near, out_far, lse_far, sinks, far_offset)
    lse_f = torch.full_like(lse_near, float("-inf"))
    lse_f[:, :, far_offset:] = lse_far.float()
    o_f = torch.zeros_like(out_near)
    o_f[:, :, far_offset:] = out_far.transpose(1, 2)
    s_f = sinks.squeeze(-1).float()
    m = torch.maximum(torch.maximum(lse_near, lse_f), s_f)
    en = torch.where(lse_near == float("-inf"), torch.zeros_like(lse_near), torch.exp(lse_near - m))
    ef = torch.where(lse_f == float("-inf"), torch.zeros_like(lse_f), torch.exp(lse_f - m))
    es = torch.where(m == float("-inf"), torch.zeros_like(s_f), torch.exp(s_f - m))
    inv_z = torch.where((en + ef + es) > 0.0, 1.0 / (en + ef + es), torch.zeros_like(en))
    y = (out_near.float() * (en * inv_z).unsqueeze(-1) + o_f.float() * (ef * inv_z).unsqueeze(-1)).to(out_near.dtype)
    return y.transpose(1, 2).contiguous()


def warm_attention_sink_kernels(device: torch.device, dtype: torch.dtype, head_dim: int) -> None:
    """Compile forward and backward sink-epilogue and Near+Far combine kernels at load so no step compiles mid-run."""
    if device.type != "cuda" or head_dim > 256:
        return
    with torch.enable_grad():
        out = torch.zeros((1, 2, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
        lse = torch.zeros((1, 2, 4), device=device, dtype=torch.float32, requires_grad=True)
        sinks = torch.zeros((1, 4, 2, 1), device=device, dtype=dtype, requires_grad=True).transpose(1, 2)
        y = scale_attention_sinks_and_transpose(out, lse, sinks)
        torch.autograd.grad(y.sum(), (out, lse, sinks))

        out_f = torch.zeros((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
        lse_f = torch.zeros((1, 2, 2), device=device, dtype=torch.float32, requires_grad=True)
        y2 = combine_near_far_sinks_and_transpose(out, lse, out_f, lse_f, sinks, 2)
        torch.autograd.grad(y2.sum(), (out, lse, out_f, lse_f, sinks))
