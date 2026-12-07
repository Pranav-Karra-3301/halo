"""Fused attention-sink scaling and ``[B, H, Q, D] -> [B, Q, H, D]`` transpose for Inkling 2's relative FlexAttention."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "n_bq",
        "seq_len",
        "heads",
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
    n_bq,
    seq_len,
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
    BLOCK_D: tl.constexpr,
):
    bq = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if bq >= n_bq:
        return
    b = bq // seq_len
    q = bq - b * seq_len

    lse = tl.load(lse_ptr + b * stride_lb + h * stride_lh + q * stride_lq).to(tl.float32)
    sink = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + q * stride_sq).to(tl.float32)
    share = tl.where(lse == float("-inf"), 0.0, tl.sigmoid(lse - sink))

    out_base = b * stride_ob + h * stride_oh + q * stride_oq
    y_base = (bq * heads + h) * head_dim
    for d0 in range(0, head_dim, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim
        x = tl.load(out_ptr + out_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + y_base + offs_d, x * share, mask=d_mask)


@triton.jit(
    do_not_specialize=[
        "n_bq",
        "seq_len",
        "heads",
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
    n_bq,
    seq_len,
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
    BLOCK_D: tl.constexpr,
):
    bq = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if bq >= n_bq:
        return
    b = bq // seq_len
    q = bq - b * seq_len

    lse = tl.load(lse_ptr + b * stride_lb + h * stride_lh + q * stride_lq).to(tl.float32)
    sink = tl.load(sinks_ptr + b * stride_sb + h * stride_sh + q * stride_sq).to(tl.float32)
    share = tl.where(lse == float("-inf"), 0.0, tl.sigmoid(lse - sink))

    dy_base = b * stride_dyb + q * stride_dyq + h * stride_dyh
    out_base = b * stride_ob + h * stride_oh + q * stride_oq
    dout_base = ((b * heads + h) * seq_len + q) * head_dim

    dot = 0.0
    for d0 in range(0, head_dim, BLOCK_D):
        offs_d = d0 + tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim
        x = tl.load(out_ptr + out_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        g = tl.load(dy_ptr + dy_base + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        tl.store(dout_ptr + dout_base + offs_d, g * share, mask=d_mask)
        dot += tl.sum(tl.where(d_mask, g * x, 0.0), axis=0)

    dlse = share * (1.0 - share) * dot
    scalar_idx = (b * heads + h) * seq_len + q
    tl.store(dlse_ptr + scalar_idx, dlse)
    tl.store(dsinks_ptr + scalar_idx, -dlse)


def _sink_block_d(head_dim: int) -> int:
    return min(256, max(16, triton.next_power_of_2(head_dim)))


class _FusedAttentionSinkTranspose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
        if out.stride(-1) != 1:
            out = out.contiguous()
        batch, heads, seq_len, head_dim = out.shape
        y = torch.empty((batch, seq_len, heads, head_dim), device=out.device, dtype=out.dtype)
        n_bq = batch * seq_len
        if n_bq > 0:
            block_d = _sink_block_d(head_dim)
            _attention_sink_transpose_fwd_kernel[(n_bq, heads)](
                out,
                lse,
                sinks,
                y,
                n_bq,
                seq_len,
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
                BLOCK_D=block_d,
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
        n_bq = batch * seq_len
        if n_bq > 0:
            block_d = _sink_block_d(head_dim)
            _attention_sink_transpose_bwd_kernel[(n_bq, heads)](
                grad_y,
                out,
                lse,
                sinks,
                dout,
                dlse,
                dsinks,
                n_bq,
                seq_len,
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
                BLOCK_D=block_d,
            )
        return (
            dout if ctx.needs_input_grad[0] else None,
            dlse if ctx.needs_input_grad[1] else None,
            dsinks if ctx.needs_input_grad[2] else None,
        )


def scale_attention_sinks_and_transpose(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    """Scale ``out`` ``[B, H, Q, D]`` by ``sigmoid(lse - sinks)`` in fp32, cast back to ``out.dtype``, and return
    contiguous ``[B, Q, H, D]``."""
    if out.is_cuda:
        return _FusedAttentionSinkTranspose.apply(out, lse, sinks)
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    scaled = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)
    return scaled.transpose(1, 2).contiguous()


def warm_attention_sink_kernels(device: torch.device, dtype: torch.dtype, head_dim: int) -> None:
    """Compile forward and backward sink-epilogue kernels at load so no step compiles mid-run."""
    if device.type != "cuda":
        return
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        out = torch.zeros((1, 2, 4, head_dim), device=device, dtype=dtype, requires_grad=True)
        lse = torch.zeros((1, 2, 4), device=device, dtype=torch.float32, requires_grad=True)
        sinks = torch.zeros((1, 4, 2, 1), device=device, dtype=dtype, requires_grad=True).transpose(1, 2)
        y = scale_attention_sinks_and_transpose(out, lse, sinks)
        torch.autograd.grad(y.sum(), (out, lse, sinks))
