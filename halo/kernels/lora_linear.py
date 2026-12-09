"""Fused CUDA LoRA linear kernels with ``addmm_`` epilogues, 1D-vectorized bit-packed ``native_dropout`` masks,
shared-input grouped projections, and fused SwiGLU+down LoRA preserving the stock CUDA Philox RNG stream."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_LORA_LINEAR_ENABLED = env_flag("HALO_FUSED_LORA_LINEAR", True)

# Below this element count per projection, saving (x_drop, mask) skips pack/unpack launches; above it, 1-bit SWAR
# packing cuts saved dropout state by 24x.
_DIRECT_DROPOUT_MAX_ELEMENTS = 16 * 1024 * 1024
_PACK_BLOCK_BYTES = 1024
_PACK_BLOCK_ELEMS = 1024
_BOOL_BLOCK_ELEMS = 1024
# SWAR multiplier: packs 8 little-endian {0, 1} bool bytes in a uint64 into bits 56..63 with zero carry overlap.
_SWAR_PACK_MAGIC = tl.constexpr(0x0102040810204080)


def fused_lora_linear_enabled() -> bool:
    return _FUSED_LORA_LINEAR_ENABLED


def as_row_strided_2d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[B, S, W]`` as ``[B*S, W]`` with unit inner stride and uniform row stride without copying packed slices."""
    if tensor.ndim == 3:
        bsz, seq_len, width = tensor.shape
        if tensor.stride(-1) == 1 and (bsz <= 1 or tensor.stride(0) == seq_len * tensor.stride(1)):
            return tensor.as_strided((bsz * seq_len, width), (tensor.stride(1), 1))
    return tensor.contiguous().view(-1, tensor.shape[-1])


@triton.jit(do_not_specialize=["n_bytes"])
def _pack_bool_mask_swar_kernel(mask_u64_ptr, packed_ptr, n_bytes, BLOCK_BYTES: tl.constexpr):
    """Pack 8 contiguous bool bytes (0x00/0x01) per uint64 load into 1 uint8 byte using SWAR with zero shared memory."""
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_BYTES
    offs = tl.arange(0, BLOCK_BYTES)
    in_bounds = offs < (n_bytes - base)
    word = tl.load(mask_u64_ptr + base + offs, mask=in_bounds, other=0).to(tl.uint64)
    packed = ((word * _SWAR_PACK_MAGIC) >> 56).to(tl.uint8)
    tl.store(packed_ptr + base + offs, packed, mask=in_bounds)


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


@triton.jit(do_not_specialize=["n_elements", "scale"])
def _apply_packed_dropout_kernel(src_ptr, packed_ptr, out_ptr, n_elements, scale, BLOCK_ELEMS: tl.constexpr):
    """Pure 1D coalesced unpack + scale (zero shared-memory reshape); 8 adjacent lanes hit the same L1 packed byte."""
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_ELEMS
    offs = tl.arange(0, BLOCK_ELEMS)
    mask = offs < (n_elements - base)
    packed = tl.load(packed_ptr + (base >> 3) + (offs >> 3), mask=mask, other=0).to(tl.int32)
    keep = ((packed >> (offs & 7)) & 1) != 0
    val = tl.load(src_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    out = tl.where(keep, val * scale, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + base + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements", "scale"])
def _add_packed_dropout_kernel(dst_ptr, src_ptr, packed_ptr, n_elements, scale, BLOCK_ELEMS: tl.constexpr):
    """Pure 1D coalesced ``dst += where(keep, src * scale, 0)`` with zero shared-memory reshape."""
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_ELEMS
    offs = tl.arange(0, BLOCK_ELEMS)
    mask = offs < (n_elements - base)
    packed = tl.load(packed_ptr + (base >> 3) + (offs >> 3), mask=mask, other=0).to(tl.int32)
    keep = ((packed >> (offs & 7)) & 1) != 0
    dst = tl.load(dst_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    src = tl.load(src_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    contrib = tl.where(keep, src * scale, 0.0).to(dst_ptr.dtype.element_ty).to(tl.float32)
    tl.store(dst_ptr + base + offs, (dst + contrib).to(dst_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements", "scale"])
def _add_bool_dropout_kernel(dst_ptr, src_ptr, mask_ptr, n_elements, scale, BLOCK_ELEMS: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_ELEMS
    offs = tl.arange(0, BLOCK_ELEMS)
    in_bounds = offs < (n_elements - base)
    keep = tl.load(mask_ptr + base + offs, mask=in_bounds, other=0) != 0
    dst = tl.load(dst_ptr + base + offs, mask=in_bounds, other=0.0).to(tl.float32)
    src = tl.load(src_ptr + base + offs, mask=in_bounds, other=0.0).to(tl.float32)
    contrib = tl.where(keep, src * scale, 0.0).to(dst_ptr.dtype.element_ty).to(tl.float32)
    tl.store(dst_ptr + base + offs, (dst + contrib).to(dst_ptr.dtype.element_ty), mask=in_bounds)


def pack_bool_mask(mask: torch.Tensor) -> torch.Tensor:
    """Bit-pack a contiguous bool/uint8 tensor of ``N`` elements into ``ceil(N / 8)`` uint8 bytes."""
    flat = mask.contiguous().view(-1)
    n_elements = flat.numel()
    n_bytes = (n_elements + 7) // 8
    packed = torch.empty((n_bytes,), device=flat.device, dtype=torch.uint8)
    if n_bytes == 0:
        return packed
    if flat.dtype == torch.bool and (n_elements & 7) == 0 and (flat.data_ptr() & 7) == 0:
        mask_u64 = flat.view(torch.uint8).view(torch.int64)
        _pack_bool_mask_swar_kernel[(triton.cdiv(n_bytes, _PACK_BLOCK_BYTES),)](
            mask_u64, packed, n_bytes, BLOCK_BYTES=_PACK_BLOCK_BYTES, num_warps=8
        )
        return packed
    _pack_bool_mask_kernel[(triton.cdiv(n_bytes, 512),)](
        flat, packed, n_elements, n_bytes, BLOCK_BYTES=512, num_warps=4
    )
    return packed


def apply_packed_dropout(
    src: torch.Tensor, packed_mask: torch.Tensor, scale: float, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply a bit-packed dropout mask and scale to ``src`` (in place when ``out is src``)."""
    src_c = src if src.is_contiguous() else src.contiguous()
    dst = torch.empty_like(src_c) if out is None else out
    n_elements = src_c.numel()
    if n_elements > 0:
        _apply_packed_dropout_kernel[(triton.cdiv(n_elements, _PACK_BLOCK_ELEMS),)](
            src_c.view(-1),
            packed_mask,
            dst.view(-1),
            n_elements,
            float(scale),
            BLOCK_ELEMS=_PACK_BLOCK_ELEMS,
            num_warps=8,
        )
    return dst


def add_packed_dropout_(dst: torch.Tensor, src: torch.Tensor, packed_mask: torch.Tensor, scale: float) -> None:
    """In-place ``dst += apply_packed_dropout(src, packed_mask, scale)`` in one 1D-vectorized pass."""
    src_c = src if src.is_contiguous() else src.contiguous()
    n_elements = dst.numel()
    if n_elements > 0:
        _add_packed_dropout_kernel[(triton.cdiv(n_elements, _PACK_BLOCK_ELEMS),)](
            dst.view(-1),
            src_c.view(-1),
            packed_mask,
            n_elements,
            float(scale),
            BLOCK_ELEMS=_PACK_BLOCK_ELEMS,
            num_warps=8,
        )


def add_bool_dropout_(dst: torch.Tensor, src: torch.Tensor, mask: torch.Tensor, scale: float) -> None:
    """In-place ``dst += native_dropout_backward(src, mask, scale)`` in one 1D-vectorized pass."""
    src_c = src if src.is_contiguous() else src.contiguous()
    mask_c = mask if mask.is_contiguous() else mask.contiguous()
    n_elements = dst.numel()
    if n_elements > 0:
        _add_bool_dropout_kernel[(triton.cdiv(n_elements, _BOOL_BLOCK_ELEMS),)](
            dst.view(-1),
            src_c.view(-1),
            mask_c.view(-1),
            n_elements,
            float(scale),
            BLOCK_ELEMS=_BOOL_BLOCK_ELEMS,
            num_warps=8,
        )


def _match_dtype(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype == dtype else tensor.to(dtype)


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
        x_dtype = x2d.dtype
        la = _match_dtype(lora_a, x_dtype)
        lb = _match_dtype(lora_b, x_dtype)

        use_dropout = training and dropout_p > 0.0
        direct_mask = use_dropout and x2d.numel() <= _DIRECT_DROPOUT_MAX_ELEMENTS
        saved_x = x2d
        if use_dropout:
            # Native dropout preserves the stock CUDA Philox RNG stream and bit-exact dropout masks.
            x_drop, mask = torch.ops.aten.native_dropout(x2d, dropout_p, True)
            h = F.linear(x_drop, la)
            if direct_mask:
                saved_drop_a, saved_drop_b = x_drop, mask
                saved_x = None
            else:
                del x_drop
                saved_drop_a, saved_drop_b = pack_bool_mask(mask), None
                del mask
        else:
            h = F.linear(x2d, la)
            saved_drop_a, saved_drop_b = None, None

        if out.numel() > 0:
            out.addmm_(h, lb.t(), alpha=scaling)

        ctx.save_for_backward(saved_x, base_weight, lora_a, lora_b, h, saved_drop_a, saved_drop_b)
        ctx.meta = (orig_shape, float(scaling), float(dropout_p), use_dropout, direct_mask)
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved_x, base_weight, lora_a, lora_b, h, saved_drop_a, saved_drop_b = ctx.saved_tensors
        orig_shape, scaling, dropout_p, use_dropout, direct_mask = ctx.meta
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
                dx = torch.zeros(orig_shape, device=dy2d.device, dtype=dy2d.dtype)
            if need_da:
                da = torch.zeros_like(lora_a)
            if need_db:
                db = torch.zeros_like(lora_b)
            return dx, None, None, da, db, None, None, None

        dy_dtype = dy2d.dtype
        if need_db:
            h_scaled = h * scaling
            db = _match_dtype(torch.mm(dy2d.t(), h_scaled), lora_b.dtype)

        dh = None
        if need_da or need_dx:
            dh = torch.mm(dy2d, _match_dtype(lora_b, dy_dtype))
            dh.mul_(scaling)

        inv_keep = 1.0 / (1.0 - dropout_p) if use_dropout else 1.0

        if need_da:
            if direct_mask:
                da = torch.mm(dh.t(), saved_drop_a)
            elif use_dropout:
                x_drop = apply_packed_dropout(saved_x, saved_drop_a, inv_keep)
                da = torch.mm(dh.t(), x_drop)
                del x_drop
            else:
                da = torch.mm(dh.t(), saved_x)
            da = _match_dtype(da, lora_a.dtype)

        if need_dx:
            dx2d = torch.mm(dh, _match_dtype(lora_a, dy_dtype))
            if direct_mask:
                dx2d = torch.ops.aten.native_dropout_backward(dx2d, saved_drop_b, inv_keep)
            elif use_dropout:
                apply_packed_dropout(dx2d, saved_drop_a, inv_keep, out=dx2d)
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


class _FusedSharedInputLoraPackedFn(torch.autograd.Function):
    """Fuses multiple shared-input frozen-base projections (each optionally carrying a LoRA branch) into one forward
    base GEMM, exact-order per-branch LoRA ``addmm_`` epilogues, and one backward base dgrad GEMM."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_base_weight: torch.Tensor,
        branch_slices: tuple[tuple[int, int], ...],
        lora_branch_indices: tuple[int, ...],
        scalings: tuple[float, ...],
        dropout_ps: tuple[float, ...],
        dropout_trainings: tuple[bool, ...],
        *lora_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        in_features = orig_shape[-1]
        total_out = packed_base_weight.shape[0]
        x2d = x.reshape(-1, in_features)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        out = torch.mm(x2d, packed_base_weight.t())
        n_lora = len(lora_branch_indices)
        direct_mask = x2d.numel() <= _DIRECT_DROPOUT_MAX_ELEMENTS

        hs: list[torch.Tensor] = []
        drop_a: list[torch.Tensor | None] = []
        drop_b: list[torch.Tensor | None] = []
        use_dropouts: list[bool] = []
        need_saved_x = False
        x_dtype = x2d.dtype

        for idx in range(n_lora):
            branch_idx = lora_branch_indices[idx]
            start, end = branch_slices[branch_idx]
            lora_a = _match_dtype(lora_weights[2 * idx], x_dtype)
            lora_b = _match_dtype(lora_weights[2 * idx + 1], x_dtype)
            scaling = scalings[idx]
            dropout_p = dropout_ps[idx]
            use_drop = dropout_trainings[idx] and dropout_p > 0.0
            use_dropouts.append(use_drop)

            if use_drop:
                x_drop, mask = torch.ops.aten.native_dropout(x2d, dropout_p, True)
                h = F.linear(x_drop, lora_a)
                if direct_mask:
                    drop_a.append(x_drop)
                    drop_b.append(mask)
                else:
                    del x_drop
                    drop_a.append(pack_bool_mask(mask))
                    drop_b.append(None)
                    del mask
                    need_saved_x = True
            else:
                h = F.linear(x2d, lora_a)
                drop_a.append(None)
                drop_b.append(None)
                need_saved_x = True

            if out.numel() > 0:
                out[:, start:end].addmm_(h, lora_b.t(), alpha=scaling)
            hs.append(h)

        saved_x = x2d if need_saved_x else None
        ctx.save_for_backward(saved_x, packed_base_weight, *lora_weights, *hs, *drop_a, *drop_b)
        ctx.meta = (
            orig_shape,
            branch_slices,
            lora_branch_indices,
            tuple(float(s) for s in scalings),
            tuple(float(p) for p in dropout_ps),
            tuple(use_dropouts),
            direct_mask,
        )
        return out.view(*orig_shape[:-1], total_out)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        (
            orig_shape,
            branch_slices,
            lora_branch_indices,
            scalings,
            dropout_ps,
            use_dropouts,
            direct_mask,
        ) = ctx.meta
        n_lora = len(lora_branch_indices)
        saved_x = saved[0]
        packed_base_weight = saved[1]
        offset = 2
        lora_weights = saved[offset : offset + 2 * n_lora]
        offset += 2 * n_lora
        hs = saved[offset : offset + n_lora]
        offset += n_lora
        drop_a = saved[offset : offset + n_lora]
        offset += n_lora
        drop_b = saved[offset : offset + n_lora]

        total_out = packed_base_weight.shape[0]
        dy2d = dy.reshape(-1, total_out)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        need_dx = ctx.needs_input_grad[0]
        lora_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)

        if dy2d.numel() == 0:
            dx = torch.zeros(orig_shape, device=dy2d.device, dtype=dy2d.dtype) if need_dx else None
            for idx in range(n_lora):
                if ctx.needs_input_grad[7 + 2 * idx]:
                    lora_grads[2 * idx] = torch.zeros_like(lora_weights[2 * idx])
                if ctx.needs_input_grad[7 + 2 * idx + 1]:
                    lora_grads[2 * idx + 1] = torch.zeros_like(lora_weights[2 * idx + 1])
            return (dx, None, None, None, None, None, None, *lora_grads)

        dx2d = torch.mm(dy2d, packed_base_weight) if need_dx else None
        dx_buf: torch.Tensor | None = None
        x_drop_buf: torch.Tensor | None = None
        dy_dtype = dy2d.dtype

        for idx in range(n_lora):
            branch_idx = lora_branch_indices[idx]
            start, end = branch_slices[branch_idx]
            lora_a_orig = lora_weights[2 * idx]
            lora_b_orig = lora_weights[2 * idx + 1]
            lora_a = _match_dtype(lora_a_orig, dy_dtype)
            lora_b = _match_dtype(lora_b_orig, dy_dtype)
            h = hs[idx]
            scaling = scalings[idx]
            dropout_p = dropout_ps[idx]
            use_drop = use_dropouts[idx]
            need_da = ctx.needs_input_grad[7 + 2 * idx]
            need_db = ctx.needs_input_grad[7 + 2 * idx + 1]

            if not (need_dx or need_da or need_db):
                continue

            dy_b = dy2d[:, start:end]
            if need_db:
                lora_grads[2 * idx + 1] = _match_dtype(torch.mm(dy_b.t(), h * scaling), lora_b_orig.dtype)

            dh = None
            if need_da or need_dx:
                dh = torch.mm(dy_b, lora_b)
                dh.mul_(scaling)

            inv_keep = 1.0 / (1.0 - dropout_p) if use_drop else 1.0

            if need_da:
                if use_drop and direct_mask:
                    da_val = torch.mm(dh.t(), drop_a[idx])
                elif use_drop:
                    if x_drop_buf is None:
                        x_drop_buf = torch.empty_like(saved_x)
                    apply_packed_dropout(saved_x, drop_a[idx], inv_keep, out=x_drop_buf)
                    da_val = torch.mm(dh.t(), x_drop_buf)
                else:
                    da_val = torch.mm(dh.t(), saved_x)
                lora_grads[2 * idx] = _match_dtype(da_val, lora_a_orig.dtype)

            if need_dx:
                if use_drop:
                    if dx_buf is None:
                        dx_buf = torch.empty_like(dx2d)
                    torch.mm(dh, lora_a, out=dx_buf)
                    if direct_mask:
                        add_bool_dropout_(dx2d, dx_buf, drop_b[idx], inv_keep)
                    else:
                        add_packed_dropout_(dx2d, dx_buf, drop_a[idx], inv_keep)
                else:
                    dx2d.addmm_(dh, lora_a)

        dx = dx2d.view(orig_shape) if dx2d is not None else None
        return (dx, None, None, None, None, None, None, *lora_grads)


def fused_shared_input_lora_packed(
    x: torch.Tensor,
    packed_base_weight: torch.Tensor,
    branch_slices: tuple[tuple[int, int], ...],
    lora_branch_indices: tuple[int, ...],
    scalings: tuple[float, ...],
    dropout_ps: tuple[float, ...],
    dropout_trainings: tuple[bool, ...],
    *lora_weights: torch.Tensor,
) -> torch.Tensor:
    return _FusedSharedInputLoraPackedFn.apply(
        x,
        packed_base_weight,
        branch_slices,
        lora_branch_indices,
        scalings,
        dropout_ps,
        dropout_trainings,
        *lora_weights,
    )


# --- Fused SwiGLU + Down-Projection LoRA (no intermediate activation saved for backward) -----------------------------


@triton.jit(do_not_specialize=["n_rows"])
def _packed_silu_glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width: tl.constexpr,
    stride_gu,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        out = gate * tl.sigmoid(gate) * up
        tl.store(out_ptr + row * width + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "inv_keep"])
def _packed_silu_glu_bwd_with_act_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    act_out_ptr,
    packed_mask_ptr,
    n_rows,
    width: tl.constexpr,
    stride_gu,
    stride_dgu,
    inv_keep,
    WRITE_ACT: tl.constexpr,
    APPLY_PACKED_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single-pass packed SwiGLU backward that optionally recomputes the (dropout-masked) activation for ``dA`` in
    registers, saving the entire ``[M, intermediate]`` activation buffer and eliminating ``apply_packed_dropout``."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(gate)
        activated = gate * s
        dgate = dout * up * (s * (1.0 + gate * (1.0 - s)))
        dup = dout * activated
        tl.store(dgate_ptr + row * stride_dgu + cols, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + row * stride_dgu + cols, dup.to(dup_ptr.dtype.element_ty), mask=mask)
        if WRITE_ACT:
            out_ty = act_out_ptr.dtype.element_ty
            act_bf16 = (activated * up).to(out_ty)
            elem_idx = row * width + cols
            if APPLY_PACKED_MASK:
                packed = tl.load(packed_mask_ptr + (elem_idx >> 3), mask=mask, other=0).to(tl.int32)
                keep = ((packed >> (elem_idx & 7)) & 1) != 0
                act_val = tl.where(keep, act_bf16.to(tl.float32) * inv_keep, 0.0).to(out_ty)
            else:
                act_val = act_bf16
            tl.store(act_out_ptr + elem_idx, act_val, mask=mask)


class _FusedPackedSiluGluLoraFn(torch.autograd.Function):
    """Fuses ``down_proj(silu(gate) * up)`` over packed ``gu [..., 2I]`` without saving ``act [..., I]``."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        base_weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        orig_shape = gate_up.shape
        width = orig_shape[-1] // 2
        out_features = base_weight.shape[0]
        gu2d = gate_up.reshape(-1, 2 * width)
        if gu2d.stride(-1) != 1:
            gu2d = gu2d.contiguous()
        n_rows = gu2d.shape[0]

        act = torch.empty((n_rows, width), device=gu2d.device, dtype=gu2d.dtype)
        if n_rows > 0:
            block_m, rows = 512, 8
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
            _packed_silu_glu_fwd_kernel[grid](
                gu2d[:, :width],
                gu2d[:, width:],
                act,
                n_rows,
                width,
                gu2d.stride(0),
                BLOCK_M=block_m,
                ROWS=rows,
                num_warps=4,
            )

        out = F.linear(act, base_weight)
        la = _match_dtype(lora_a, act.dtype)
        lb = _match_dtype(lora_b, act.dtype)
        use_dropout = training and dropout_p > 0.0
        direct_mask = use_dropout and act.numel() <= _DIRECT_DROPOUT_MAX_ELEMENTS
        if use_dropout:
            act_drop, mask = torch.ops.aten.native_dropout(act, dropout_p, True)
            h = F.linear(act_drop, la)
            if direct_mask:
                saved_drop_a, saved_drop_b = act_drop, mask
            else:
                del act_drop
                saved_drop_a, saved_drop_b = pack_bool_mask(mask), None
                del mask
        else:
            h = F.linear(act, la)
            saved_drop_a, saved_drop_b = None, None
        del act

        if out.numel() > 0:
            out.addmm_(h, lb.t(), alpha=scaling)

        ctx.save_for_backward(gu2d, base_weight, lora_a, lora_b, h, saved_drop_a, saved_drop_b)
        ctx.meta = (orig_shape, float(scaling), float(dropout_p), use_dropout, direct_mask)
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gu2d, base_weight, lora_a, lora_b, h, saved_drop_a, saved_drop_b = ctx.saved_tensors
        orig_shape, scaling, dropout_p, use_dropout, direct_mask = ctx.meta
        n_rows = gu2d.shape[0]
        width = gu2d.shape[1] // 2
        out_features = base_weight.shape[0]
        dy2d = dy.reshape(-1, out_features)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        need_dgu = ctx.needs_input_grad[0]
        need_da = ctx.needs_input_grad[2]
        need_db = ctx.needs_input_grad[3]

        dgu = None
        da = None
        db = None

        if dy2d.numel() == 0:
            if need_dgu:
                dgu = torch.zeros(orig_shape, device=dy2d.device, dtype=dy2d.dtype)
            if need_da:
                da = torch.zeros_like(lora_a)
            if need_db:
                db = torch.zeros_like(lora_b)
            return dgu, None, da, db, None, None, None

        dy_dtype = dy2d.dtype
        if need_db:
            db = _match_dtype(torch.mm(dy2d.t(), h * scaling), lora_b.dtype)

        dh = None
        if need_da or need_dgu:
            dh = torch.mm(dy2d, _match_dtype(lora_b, dy_dtype))
            dh.mul_(scaling)

        inv_keep = 1.0 / (1.0 - dropout_p) if use_dropout else 1.0

        dact: torch.Tensor | None = None
        if need_dgu:
            dact = torch.mm(dh, _match_dtype(lora_a, dy_dtype))
            if direct_mask:
                dact = torch.ops.aten.native_dropout_backward(dact, saved_drop_b, inv_keep)
            elif use_dropout:
                apply_packed_dropout(dact, saved_drop_a, inv_keep, out=dact)
            dact.addmm_(dy2d, base_weight)

        write_act = need_da and not direct_mask
        act_buf = torch.empty((n_rows, width), device=gu2d.device, dtype=gu2d.dtype) if write_act else None

        if need_dgu:
            dgu2d = torch.empty((n_rows, 2 * width), device=gu2d.device, dtype=gu2d.dtype)
            block_m, rows = 512, 8
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
            dummy_u8 = gu2d.new_empty((0,), dtype=torch.uint8)
            _packed_silu_glu_bwd_with_act_kernel[grid](
                gu2d[:, :width],
                gu2d[:, width:],
                dact,
                dgu2d[:, :width],
                dgu2d[:, width:],
                act_buf if write_act else dact,
                saved_drop_a if (write_act and use_dropout) else dummy_u8,
                n_rows,
                width,
                gu2d.stride(0),
                dgu2d.stride(0),
                inv_keep,
                WRITE_ACT=write_act,
                APPLY_PACKED_MASK=bool(write_act and use_dropout),
                BLOCK_M=block_m,
                ROWS=rows,
                num_warps=4,
            )
            del dact
            dgu = dgu2d.view(orig_shape)
        elif write_act:
            block_m, rows = 512, 8
            grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
            _packed_silu_glu_fwd_kernel[grid](
                gu2d[:, :width],
                gu2d[:, width:],
                act_buf,
                n_rows,
                width,
                gu2d.stride(0),
                BLOCK_M=block_m,
                ROWS=rows,
                num_warps=4,
            )
            if use_dropout:
                apply_packed_dropout(act_buf, saved_drop_a, inv_keep, out=act_buf)

        if need_da:
            if direct_mask:
                da = torch.mm(dh.t(), saved_drop_a)
            else:
                da = torch.mm(dh.t(), act_buf)
                del act_buf
            da = _match_dtype(da, lora_a.dtype)

        return dgu, None, da, db, None, None, None


def fused_packed_silu_glu_lora_linear(
    gate_up: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    training: bool,
) -> torch.Tensor:
    return _FusedPackedSiluGluLoraFn.apply(gate_up, base_weight, lora_a, lora_b, scaling, dropout_p, training)


def warm_fused_silu_glu_lora_kernels(device: torch.device, dtype: torch.dtype, inter: int) -> None:
    """Compile every specialization of the fused SwiGLU+LoRA kernels (including ``APPLY_PACKED_MASK=True``)."""
    n_rows = 16
    block_m, rows = 512, 8
    gu = torch.randn((n_rows, 2 * inter), device=device, dtype=dtype)
    dact = torch.randn((n_rows, inter), device=device, dtype=dtype)
    dgu = torch.empty_like(gu)
    act_out = torch.empty_like(dact)
    packed_i = torch.zeros(((n_rows * inter + 7) // 8,), device=device, dtype=torch.uint8)
    grid_i = (triton.cdiv(n_rows, rows), triton.cdiv(inter, block_m))
    _packed_silu_glu_fwd_kernel[grid_i](
        gu[:, :inter], gu[:, inter:], act_out, n_rows, inter, gu.stride(0), BLOCK_M=block_m, ROWS=rows, num_warps=4
    )
    for write_act, apply_mask in ((False, False), (True, False), (True, True)):
        _packed_silu_glu_bwd_with_act_kernel[grid_i](
            gu[:, :inter],
            gu[:, inter:],
            dact,
            dgu[:, :inter],
            dgu[:, inter:],
            act_out,
            packed_i,
            n_rows,
            inter,
            gu.stride(0),
            dgu.stride(0),
            1.0 / 0.95,
            WRITE_ACT=write_act,
            APPLY_PACKED_MASK=apply_mask,
            BLOCK_M=block_m,
            ROWS=rows,
            num_warps=4,
        )
