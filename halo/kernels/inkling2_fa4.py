"""Blackwell FA4 backward for aligned local attention with a relative-distance bias.

The Triton forward owns the output and log normalizer, including any query-dependent sink.
FA4 recomputes the masked probabilities from them. Its additive score gradient simultaneously
provides the relative projection gradient with no S by S score or gradient matrix.
"""

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from flash_attn.cute.interface import _flash_attn_bwd


@cute.jit
def _relative(score, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    table = aux_tensors[0]
    pos = (q_idx[0] - kv_idx[0]) & (table.shape[3] - 1)
    val = cute.make_rmem_tensor(1, cutlass.Float32)
    val[0] = table[batch[0], head[0], q_idx[0], pos].to(cutlass.Float32)
    return score + val.load()


@cute.jit
def _relative_backward(grad, score, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
    ds = aux_tensors[1]
    pos = q_idx[0] - kv_idx[0]
    # Only complete Q/K tiles enter the specialization. No padded indices can wrap
    # around and overwrite real dS entries. Each (b,h,q,distance) has one writer.
    if (pos >= 0) & (pos < ds.shape[3]):
        ds[batch[0], head[0], q_idx[0], pos] = grad[0].to(cutlass.BFloat16)
    return grad


@triton.jit
def _sink_derivative(
    out,
    do,
    lse,
    sink,
    grad,
    length,
    stride_do_b,
    stride_do_s,
    stride_do_h,
    heads: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
):
    idx = tl.program_id(0) * rows + tl.arange(0, rows)
    b = idx // (length * heads)
    h = idx % heads
    t = idx // heads % length
    by_head = (b * heads + h) * length + t
    logsum = tl.load(lse + by_head)
    z = tl.load(sink + by_head).to(tl.float32)
    offsets = tl.arange(0, width)
    x = tl.load(out + idx[:, None] * width + offsets[None, :]).to(tl.float32)
    # Slices of a larger upstream gradient can have strides wider than the contiguous output.
    dypos = b.to(tl.int64) * stride_do_b + t.to(tl.int64) * stride_do_s + h.to(tl.int64) * stride_do_h
    dy = tl.load(do + dypos[:, None] + offsets[None, :]).to(tl.float32)
    tl.store(grad + idx, -tl.exp(z - logsum) * tl.sum(x * dy, axis=1))


def backward(q, k, v, rel, p, sink, out, lse, do, dlse, scale, window, needs_input_grad):
    """Return the same gradient tuple as the factorized relative-attention function."""
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    batch, length, heads, width = q.shape
    if sink is None:
        out, do = out.transpose(1, 2), do.transpose(1, 2)
    with torch.amp.autocast("cuda", enabled=False):
        table = (rel.reshape(-1, p.shape[0]) @ p).view(batch, heads, length, window)
    ds = torch.zeros_like(table)
    dq, dk, dv, *_ = _flash_attn_bwd(
        q,
        k,
        v,
        out,
        do,
        lse,
        softmax_scale=scale,
        causal=True,
        window_size_left=window - 1,
        window_size_right=0,
        pack_gqa=False,
        score_mod=_relative,
        score_mod_bwd=_relative_backward,
        aux_tensors=[table, ds],
        dlse=dlse,
    )
    del table
    drel = None
    if needs_input_grad[3]:
        with torch.amp.autocast("cuda", enabled=False):
            drel = (ds.view(-1, window) @ p.T).view_as(rel)
    dsink = None
    if sink is not None and needs_input_grad[5]:
        # Return a head-major view over token-major gradients. This keeps the
        # inverse transpose contiguous for packed projection backpropagation.
        dsink = sink.new_empty((batch, length, heads, 1))
        _sink_derivative[(batch * heads * length // 16,)](
            out, do, lse, sink, dsink, length, *do.stride()[:3], heads, width, 16
        )
        dsink = dsink.transpose(1, 2)
    return (
        dq.transpose(1, 2) if needs_input_grad[0] else None,
        dk.transpose(1, 2) if needs_input_grad[1] else None,
        dv.transpose(1, 2) if needs_input_grad[2] else None,
        drel,
        None,
        dsink,
        None,
        None,
        None,
    )
