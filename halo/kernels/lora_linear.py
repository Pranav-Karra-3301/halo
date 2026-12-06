"""Fused CUDA LoRA linear with ``addmm_`` epilogues and bit-packed ``native_dropout`` masks preserving the stock
CUDA Philox RNG stream while cutting saved LoRA dropout memory by 24x."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_LORA_LINEAR_ENABLED = env_flag("HALO_FUSED_LORA_LINEAR", True)


def fused_lora_linear_enabled() -> bool:
    return _FUSED_LORA_LINEAR_ENABLED


@triton.jit(do_not_specialize=["n_elements", "n_bytes"])
def _pack_bool_mask_kernel(mask_ptr, packed_ptr, n_elements, n_bytes, BLOCK_BYTES: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    byte_offs = pid * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
    bit_pos = tl.arange(0, 8)
    elem_offs = byte_offs[:, None] * 8 + bit_pos[None, :]
    b = tl.load(mask_ptr + elem_offs, mask=elem_offs < n_elements, other=0)
    bits = tl.where(b != 0, 1 << bit_pos[None, :], 0).to(tl.int32)
    packed = tl.sum(bits, axis=1).to(tl.uint8)
    tl.store(packed_ptr + byte_offs, packed, mask=byte_offs < n_bytes)


@triton.jit(do_not_specialize=["n_elements", "n_bytes", "scale"])
def _apply_packed_dropout_kernel(src_ptr, packed_ptr, out_ptr, n_elements, n_bytes, scale, BLOCK_BYTES: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    byte_offs = pid * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
    packed = tl.load(packed_ptr + byte_offs, mask=byte_offs < n_bytes, other=0).to(tl.int32)
    bit_pos = tl.arange(0, 8)
    keep = ((packed[:, None] >> bit_pos[None, :]) & 1) != 0
    elem_offs = byte_offs[:, None] * 8 + bit_pos[None, :]
    mask = elem_offs < n_elements
    val = tl.load(src_ptr + elem_offs, mask=mask, other=0.0).to(tl.float32)
    out = tl.where(keep, val * scale, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + elem_offs, out, mask=mask)


def pack_bool_mask(mask: torch.Tensor) -> torch.Tensor:
    """Bit-pack a contiguous bool/uint8 tensor of ``N`` elements into ``ceil(N / 8)`` uint8 bytes."""
    flat = mask.contiguous().view(-1)
    n_elements = flat.numel()
    n_bytes = (n_elements + 7) // 8
    packed = torch.empty((n_bytes,), device=flat.device, dtype=torch.uint8)
    if n_bytes > 0:
        block_bytes = 512
        _pack_bool_mask_kernel[(triton.cdiv(n_bytes, block_bytes),)](
            flat, packed, n_elements, n_bytes, BLOCK_BYTES=block_bytes, num_warps=4
        )
    return packed


def apply_packed_dropout(
    src: torch.Tensor, packed_mask: torch.Tensor, scale: float, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply a bit-packed dropout mask and scale to ``src`` (in place when ``out is src``)."""
    src_c = src if src.is_contiguous() else src.contiguous()
    dst = torch.empty_like(src_c) if out is None else out
    n_elements = src_c.numel()
    n_bytes = packed_mask.numel()
    if n_elements > 0:
        block_bytes = 512
        _apply_packed_dropout_kernel[(triton.cdiv(n_bytes, block_bytes),)](
            src_c.view(-1),
            packed_mask,
            dst.view(-1),
            n_elements,
            n_bytes,
            float(scale),
            BLOCK_BYTES=block_bytes,
            num_warps=4,
        )
    return dst


class _FusedLoraLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        out_features = base_weight.shape[0]
        x2d = x.reshape(-1, in_features)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        out = F.linear(x2d, base_weight, base_bias)

        use_dropout = training and dropout_p > 0.0
        if use_dropout:
            # Native dropout preserves the stock CUDA Philox RNG stream and bit-exact dropout masks.
            x_drop, mask = torch.ops.aten.native_dropout(x2d, dropout_p, True)
            h = F.linear(x_drop, lora_a)
            del x_drop
            packed_mask = pack_bool_mask(mask)
            del mask
        else:
            h = F.linear(x2d, lora_a)
            packed_mask = None

        if out.numel() > 0:
            out.addmm_(h, lora_b.t(), alpha=scaling)

        ctx.save_for_backward(x2d, base_weight, lora_a, lora_b, h, packed_mask)
        ctx.meta = (orig_shape, float(scaling), float(dropout_p), use_dropout)
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, base_weight, lora_a, lora_b, h, packed_mask = ctx.saved_tensors
        orig_shape, scaling, dropout_p, use_dropout = ctx.meta
        out_features = base_weight.shape[0]
        dy2d = dy.reshape(-1, out_features)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        need_dx = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[3]
        need_db = ctx.needs_input_grad[4]

        dx = None
        da = None
        db = None

        if dy2d.numel() == 0:
            if need_dx:
                dx = torch.zeros(orig_shape, device=x2d.device, dtype=x2d.dtype)
            if need_da:
                da = torch.zeros_like(lora_a)
            if need_db:
                db = torch.zeros_like(lora_b)
            return dx, None, None, da, db, None, None, None

        if need_db:
            h_scaled = h * scaling
            db = torch.mm(dy2d.t(), h_scaled)

        dh = None
        if need_da or need_dx:
            dh = torch.mm(dy2d, lora_b)
            dh.mul_(scaling)

        inv_keep = 1.0 / (1.0 - dropout_p) if use_dropout else 1.0

        if need_da:
            if use_dropout:
                x_drop = apply_packed_dropout(x2d, packed_mask, inv_keep)
                da = torch.mm(dh.t(), x_drop)
                del x_drop
            else:
                da = torch.mm(dh.t(), x2d)

        if need_dx:
            dx2d = torch.mm(dh, lora_a)
            if use_dropout:
                apply_packed_dropout(dx2d, packed_mask, inv_keep, out=dx2d)
            # Fuse dx_lora + dy @ W in a single cuBLAS epilogue with no extra [M, K] buffer.
            dx2d.addmm_(dy2d, base_weight)
            dx = dx2d.view(orig_shape)

        return dx, None, None, da, db, None, None, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    training: bool,
) -> torch.Tensor:
    return _FusedLoraLinearFn.apply(x, base_weight, base_bias, lora_a, lora_b, scaling, dropout_p, training)
