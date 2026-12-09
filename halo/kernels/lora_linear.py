"""Fused CUDA LoRA linear kernels with ``addmm_`` epilogues, stateless 32-bit bijective-hash Triton dropout (zero mask
storage and zero ``CUDAGeneratorImpl`` capture state), shared-input grouped projections, fused SwiGLU+down LoRA,
and sub-layer ``recompute_gu`` fused MLP."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag

_FUSED_LORA_LINEAR_ENABLED = env_flag("HALO_FUSED_LORA_LINEAR", True)

_PHILOX_BLOCK_ELEMS = 2048
_MAX_INT32_ELEMS = (1 << 31) - 1

# SplitMix64 odd multipliers fitting signed int64 (no unsigned literal overflow in Triton).
_MIX_MUL_A = tl.constexpr(0x5851F42D4C957F2D)
_MIX_MUL_B = tl.constexpr(0x2545F4914F6CDD1D)
_MIX_MUL_C = tl.constexpr(0x14057B7EF767814F)
# Bijective 32-bit hash constants fitting positive signed int32 (<= 0x7FFFFFFF).
_HASH_MUL_1 = tl.constexpr(0x7FEB352D)
_HASH_MUL_2 = tl.constexpr(0x45D9F3B)
_HASH_MASK_31 = tl.constexpr(0x7FFFFFFF)
_HASH_SCALE_31 = float(1 << 31)

# Mutable per-device step counters, initial seeds, and active step seeds (lowercase per Halo conventions).
_philox_counters: dict[torch.device, torch.Tensor] = {}
_philox_counter_seeds: dict[torch.device, int] = {}
_active_step_seeds: dict[torch.device, torch.Tensor] = {}


def fused_lora_linear_enabled() -> bool:
    return _FUSED_LORA_LINEAR_ENABLED


def as_row_strided_2d(tensor: torch.Tensor) -> torch.Tensor:
    """View ``[B, S, W]`` as ``[B*S, W]`` with unit inner stride and uniform row stride without copying packed slices."""
    if tensor.ndim == 3:
        bsz, seq_len, width = tensor.shape
        if tensor.stride(-1) == 1 and (bsz <= 1 or tensor.stride(0) == seq_len * tensor.stride(1)):
            return tensor.as_strided((bsz * seq_len, width), (tensor.stride(1), 1))
    return tensor.contiguous().view(-1, tensor.shape[-1])


# --- CUDA-Graph-Safe Device-Resident Philox Counter & Stateless Dropout Kernels --------------------------------------


@triton.jit
def _bump_philox_counter_kernel(counter_ptr):
    val = tl.load(counter_ptr)
    tl.store(counter_ptr, val + 1)


@triton.jit
def _mix_philox_seed(step_seed, salt):
    """Mix 64-bit device step counter and per-projection runtime salt into a uint32 hash seed."""
    x = step_seed.to(tl.int64) + salt.to(tl.int64) * _MIX_MUL_A
    x = (x ^ (x >> 30)) * _MIX_MUL_B
    x = (x ^ (x >> 27)) * _MIX_MUL_C
    x = x ^ (x >> 31)
    return (x ^ (x >> 32)).to(tl.uint32)


@triton.jit
def _hash_keep_mask(seed_u32, elem_idx, thresh_i31):
    """Fast bijective 32-bit stateless hash returning uniform Bernoulli keep masks (~10x less ALU than tl.rand)."""
    u = (elem_idx.to(tl.uint32) + seed_u32) * _HASH_MUL_1
    u = (u ^ (u >> 16)) * _HASH_MUL_2
    u = (u ^ (u >> 15)) * _HASH_MUL_1
    u = u ^ (u >> 16)
    return (u & _HASH_MASK_31).to(tl.int32) >= thresh_i31


def _dropout_thresh_i31(dropout_p: float) -> int:
    return min(max(int(dropout_p * _HASH_SCALE_31), 0), 0x7FFFFFFF)


def _derive_counter_init(seed: int) -> int:
    """Deterministically mix ``torch.initial_seed()`` into a positive int64 without mutating global RNG state."""
    x = (int(seed) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return max(1, (x ^ (x >> 31)) & 0x0FFFFFFFFFFFFFFF)


def _get_philox_counter(device: torch.device) -> torch.Tensor:
    counter = _philox_counters.get(device)
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        if counter is None:
            raise RuntimeError("LoRA dropout step counter must be initialized before CUDA graph capture")
        return counter
    cur_seed = int(torch.initial_seed())
    if counter is None:
        counter = torch.tensor(_derive_counter_init(cur_seed), dtype=torch.int64, device=device)
        _philox_counters[device] = counter
        _philox_counter_seeds[device] = cur_seed
    elif _philox_counter_seeds.get(device) != cur_seed:
        counter.fill_(_derive_counter_init(cur_seed))
        _philox_counter_seeds[device] = cur_seed
        _active_step_seeds.pop(device, None)
    return counter


def advance_lora_philox_step(device: torch.device) -> torch.Tensor:
    """Advance the per-device Philox step counter once on GPU (100% CUDA-graph-safe, zero host sync).

    Inside stream capture, returns the live device counter so ``fwd_graph`` and ``bwd_graph`` share it; outside
    capture, returns an 8-byte snapshot so checkpoint recompute and nested autograd calls stay bit-exact.
    """
    counter = _get_philox_counter(device)
    _bump_philox_counter_kernel[(1,)](counter)
    seed = counter if torch.cuda.is_current_stream_capturing() else counter.clone()
    _active_step_seeds[device] = seed
    return seed


def resolve_lora_philox_seed(device: torch.device, salt: int) -> torch.Tensor:
    """Return the active step seed for salted model projections, or advance once for standalone calls (``salt == 0``)."""
    if salt > 0:
        seed = _active_step_seeds.get(device)
        if seed is not None:
            return seed
    return advance_lora_philox_step(device)


def get_lora_dropout_counter_state(device: torch.device | None = None) -> dict[str, int]:
    """Snapshot live per-device LoRA dropout step counters for checkpoint save (no sync when unused)."""
    if device is not None:
        counter = _philox_counters.get(device)
        return {} if counter is None else {str(device): int(counter.item())}
    return {str(dev): int(counter.item()) for dev, counter in _philox_counters.items()}


def load_lora_dropout_counter_state(state: dict[str, int], *, device: torch.device | None = None) -> None:
    """Restore persisted per-device LoRA dropout step counters so checkpoint resume continues the exact mask stream."""
    if not state:
        return
    cur_seed = int(torch.initial_seed())
    entries = list(state.items())
    if device is not None and len(entries) == 1 and str(device) not in state:
        entries = [(str(device), entries[0][1])]
    for dev_str, counter_val in entries:
        target = torch.device(dev_str)
        if target.type == "cuda" and not torch.cuda.is_available():
            continue
        val = int(counter_val)
        existing = _philox_counters.get(target)
        if existing is not None:
            existing.fill_(val)
        else:
            _philox_counters[target] = torch.tensor(val, dtype=torch.int64, device=target)
        _philox_counter_seeds[target] = cur_seed
        _active_step_seeds.pop(target, None)


def advance_lora_dropout_counter_from_step(device: torch.device, step_offset: int) -> None:
    """Position a device counter after ``step_offset`` forwards when resuming a checkpoint without our RNG sidecar."""
    if step_offset <= 0 or (device.type == "cuda" and not torch.cuda.is_available()):
        return
    cur_seed = int(torch.initial_seed())
    val = _derive_counter_init(cur_seed) + int(step_offset)
    existing = _philox_counters.get(device)
    if existing is not None:
        existing.fill_(val)
    else:
        _philox_counters[device] = torch.tensor(val, dtype=torch.int64, device=device)
    _philox_counter_seeds[device] = cur_seed
    _active_step_seeds.pop(device, None)


@triton.jit(do_not_specialize=["salt", "n_elements", "thresh_i31", "inv_keep"])
def _philox_dropout_fwd_kernel(
    src_ptr,
    out_ptr,
    seed_ptr,
    salt,
    n_elements,
    thresh_i31,
    inv_keep,
    BLOCK_ELEMS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_ELEMS
    offs = tl.arange(0, BLOCK_ELEMS)
    elem_idx = base + offs
    in_bounds = elem_idx < n_elements
    seed_u32 = _mix_philox_seed(tl.load(seed_ptr), salt)
    keep = _hash_keep_mask(seed_u32, elem_idx, thresh_i31)
    val = tl.load(src_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    out = tl.where(keep, val * inv_keep, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + elem_idx, out, mask=in_bounds)


@triton.jit(do_not_specialize=["salt", "n_elements", "thresh_i31", "inv_keep"])
def _philox_dropout_add_kernel(
    dst_ptr,
    src_ptr,
    seed_ptr,
    salt,
    n_elements,
    thresh_i31,
    inv_keep,
    BLOCK_ELEMS: tl.constexpr,
):
    """In-place ``dst += philox_dropout(src)`` in one coalesced pass with zero mask storage."""
    pid = tl.program_id(0).to(tl.int64)
    base = pid * BLOCK_ELEMS
    offs = tl.arange(0, BLOCK_ELEMS)
    elem_idx = base + offs
    in_bounds = elem_idx < n_elements
    seed_u32 = _mix_philox_seed(tl.load(seed_ptr), salt)
    keep = _hash_keep_mask(seed_u32, elem_idx, thresh_i31)
    dst = tl.load(dst_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    src = tl.load(src_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    contrib = tl.where(keep, src * inv_keep, 0.0).to(dst_ptr.dtype.element_ty).to(tl.float32)
    tl.store(dst_ptr + elem_idx, (dst + contrib).to(dst_ptr.dtype.element_ty), mask=in_bounds)


def philox_dropout(
    src: torch.Tensor,
    seed_tensor: torch.Tensor,
    salt: int,
    dropout_p: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stateless Triton dropout (in-place when ``out is src``)."""
    src_c = src if src.is_contiguous() else src.contiguous()
    dst = torch.empty_like(src_c) if out is None else out
    n_elements = src_c.numel()
    if n_elements > 0:
        if n_elements > _MAX_INT32_ELEMS:
            raise ValueError(f"philox_dropout supports up to {_MAX_INT32_ELEMS} elements, got {n_elements}")
        inv_keep = 1.0 / (1.0 - dropout_p)
        _philox_dropout_fwd_kernel[(triton.cdiv(n_elements, _PHILOX_BLOCK_ELEMS),)](
            src_c.view(-1),
            dst.view(-1),
            seed_tensor,
            int(salt),
            n_elements,
            _dropout_thresh_i31(dropout_p),
            float(inv_keep),
            BLOCK_ELEMS=_PHILOX_BLOCK_ELEMS,
            num_warps=8,
        )
    return dst


def philox_dropout_add_(
    dst: torch.Tensor, src: torch.Tensor, seed_tensor: torch.Tensor, salt: int, dropout_p: float
) -> None:
    """In-place ``dst += philox_dropout(src, seed_tensor, salt, dropout_p)`` with zero mask HBM traffic."""
    src_c = src if src.is_contiguous() else src.contiguous()
    n_elements = dst.numel()
    if n_elements > 0:
        if n_elements > _MAX_INT32_ELEMS:
            raise ValueError(f"philox_dropout_add_ supports up to {_MAX_INT32_ELEMS} elements, got {n_elements}")
        inv_keep = 1.0 / (1.0 - dropout_p)
        _philox_dropout_add_kernel[(triton.cdiv(n_elements, _PHILOX_BLOCK_ELEMS),)](
            dst.view(-1),
            src_c.view(-1),
            seed_tensor,
            int(salt),
            n_elements,
            _dropout_thresh_i31(dropout_p),
            float(inv_keep),
            BLOCK_ELEMS=_PHILOX_BLOCK_ELEMS,
            num_warps=8,
        )


@triton.jit(do_not_specialize=["salt0", "salt1", "n_elements", "thresh0", "inv_keep0", "thresh1", "inv_keep1"])
def _philox_dropout_add2_kernel(
    dst_ptr,
    src0_ptr,
    src1_ptr,
    seed_ptr,
    salt0,
    salt1,
    n_elements,
    thresh0,
    inv_keep0,
    thresh1,
    inv_keep1,
    BLOCK_ELEMS: tl.constexpr,
):
    """Fused 2-branch ``dst += drop(src0) + drop(src1)`` in one coalesced pass over ``dst``."""
    pid = tl.program_id(0).to(tl.int64)
    elem_idx = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    in_bounds = elem_idx < n_elements
    step_seed = tl.load(seed_ptr)
    dst_ty = dst_ptr.dtype.element_ty
    acc = tl.load(dst_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)

    k0 = _hash_keep_mask(_mix_philox_seed(step_seed, salt0), elem_idx, thresh0)
    v0 = tl.load(src0_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    c0 = tl.where(k0, v0 * inv_keep0, 0.0).to(dst_ty).to(tl.float32)
    acc = (acc + c0).to(dst_ty).to(tl.float32)

    k1 = _hash_keep_mask(_mix_philox_seed(step_seed, salt1), elem_idx, thresh1)
    v1 = tl.load(src1_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    c1 = tl.where(k1, v1 * inv_keep1, 0.0).to(dst_ty).to(tl.float32)
    tl.store(dst_ptr + elem_idx, (acc + c1).to(dst_ty), mask=in_bounds)


@triton.jit(
    do_not_specialize=[
        "salt0",
        "salt1",
        "salt2",
        "n_elements",
        "thresh0",
        "inv_keep0",
        "thresh1",
        "inv_keep1",
        "thresh2",
        "inv_keep2",
    ]
)
def _philox_dropout_add3_kernel(
    dst_ptr,
    src0_ptr,
    src1_ptr,
    src2_ptr,
    seed_ptr,
    salt0,
    salt1,
    salt2,
    n_elements,
    thresh0,
    inv_keep0,
    thresh1,
    inv_keep1,
    thresh2,
    inv_keep2,
    BLOCK_ELEMS: tl.constexpr,
):
    """Fused 3-branch ``dst += drop(src0) + drop(src1) + drop(src2)`` in one coalesced pass over ``dst``."""
    pid = tl.program_id(0).to(tl.int64)
    elem_idx = pid * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
    in_bounds = elem_idx < n_elements
    step_seed = tl.load(seed_ptr)
    dst_ty = dst_ptr.dtype.element_ty
    acc = tl.load(dst_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)

    k0 = _hash_keep_mask(_mix_philox_seed(step_seed, salt0), elem_idx, thresh0)
    v0 = tl.load(src0_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    c0 = tl.where(k0, v0 * inv_keep0, 0.0).to(dst_ty).to(tl.float32)
    acc = (acc + c0).to(dst_ty).to(tl.float32)

    k1 = _hash_keep_mask(_mix_philox_seed(step_seed, salt1), elem_idx, thresh1)
    v1 = tl.load(src1_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    c1 = tl.where(k1, v1 * inv_keep1, 0.0).to(dst_ty).to(tl.float32)
    acc = (acc + c1).to(dst_ty).to(tl.float32)

    k2 = _hash_keep_mask(_mix_philox_seed(step_seed, salt2), elem_idx, thresh2)
    v2 = tl.load(src2_ptr + elem_idx, mask=in_bounds, other=0.0).to(tl.float32)
    c2 = tl.where(k2, v2 * inv_keep2, 0.0).to(dst_ty).to(tl.float32)
    tl.store(dst_ptr + elem_idx, (acc + c2).to(dst_ty), mask=in_bounds)


def philox_dropout_add_multi_(
    dst: torch.Tensor,
    items: list[tuple[torch.Tensor, int, float]],
    seed_tensor: torch.Tensor,
) -> None:
    """In-place ``dst += sum(drop(src_i))``, fusing 2-branch (gate+up) and 3-branch (qkv) updates into one pass."""
    n_items = len(items)
    n_elements = dst.numel()
    if n_items == 0 or n_elements == 0:
        return
    if n_elements > _MAX_INT32_ELEMS:
        raise ValueError(f"philox_dropout_add_multi_ supports up to {_MAX_INT32_ELEMS} elements, got {n_elements}")
    grid = (triton.cdiv(n_elements, _PHILOX_BLOCK_ELEMS),)
    if n_items == 2:
        (s0, salt0, p0), (s1, salt1, p1) = items
        _philox_dropout_add2_kernel[grid](
            dst.view(-1),
            (s0 if s0.is_contiguous() else s0.contiguous()).view(-1),
            (s1 if s1.is_contiguous() else s1.contiguous()).view(-1),
            seed_tensor,
            int(salt0),
            int(salt1),
            n_elements,
            _dropout_thresh_i31(p0),
            float(1.0 / (1.0 - p0)),
            _dropout_thresh_i31(p1),
            float(1.0 / (1.0 - p1)),
            BLOCK_ELEMS=_PHILOX_BLOCK_ELEMS,
            num_warps=8,
        )
        return
    if n_items == 3:
        (s0, salt0, p0), (s1, salt1, p1), (s2, salt2, p2) = items
        _philox_dropout_add3_kernel[grid](
            dst.view(-1),
            (s0 if s0.is_contiguous() else s0.contiguous()).view(-1),
            (s1 if s1.is_contiguous() else s1.contiguous()).view(-1),
            (s2 if s2.is_contiguous() else s2.contiguous()).view(-1),
            seed_tensor,
            int(salt0),
            int(salt1),
            int(salt2),
            n_elements,
            _dropout_thresh_i31(p0),
            float(1.0 / (1.0 - p0)),
            _dropout_thresh_i31(p1),
            float(1.0 / (1.0 - p1)),
            _dropout_thresh_i31(p2),
            float(1.0 / (1.0 - p2)),
            BLOCK_ELEMS=_PHILOX_BLOCK_ELEMS,
            num_warps=8,
        )
        return
    for src, salt, dp in items:
        philox_dropout_add_(dst, src, seed_tensor, salt, dp)


def _match_dtype(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return tensor if tensor.dtype == dtype else tensor.to(dtype)


# --- Single Fused LoRA Linear ----------------------------------------------------------------------------------------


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
        salt: int,
        seed_tensor: torch.Tensor | None,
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
        if use_dropout:
            if seed_tensor is None:
                seed_tensor = resolve_lora_philox_seed(x2d.device, salt)
            x_drop = philox_dropout(x2d, seed_tensor, salt, dropout_p)
            h = F.linear(x_drop, la)
            del x_drop
        else:
            h = F.linear(x2d, la)

        if out.numel() > 0:
            out.addmm_(h, lb.t(), alpha=scaling)

        ctx.save_for_backward(x2d, base_weight, lora_a, lora_b, h, seed_tensor if use_dropout else None)
        ctx.meta = (orig_shape, float(scaling), float(dropout_p), use_dropout, int(salt))
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2d, base_weight, lora_a, lora_b, h, seed_tensor = ctx.saved_tensors
        orig_shape, scaling, dropout_p, use_dropout, salt = ctx.meta
        out_features = base_weight.shape[0]
        dy2d = _match_dtype(dy.reshape(-1, out_features), x2d.dtype)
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
            return dx, None, None, da, db, None, None, None, None, None

        dy_dtype = dy2d.dtype
        if need_db:
            db = _match_dtype(torch.mm(dy2d.t(), h * scaling), lora_b.dtype)

        dh = None
        if need_da or need_dx:
            dh = torch.mm(dy2d, _match_dtype(lora_b, dy_dtype))
            dh.mul_(scaling)

        if need_da:
            if use_dropout:
                x_drop = philox_dropout(x2d, seed_tensor, salt, dropout_p)
                da = _match_dtype(torch.mm(dh.t(), x_drop), lora_a.dtype)
                del x_drop
            else:
                da = _match_dtype(torch.mm(dh.t(), x2d), lora_a.dtype)

        if need_dx:
            dx2d = torch.mm(dh, _match_dtype(lora_a, dy_dtype))
            if use_dropout:
                philox_dropout(dx2d, seed_tensor, salt, dropout_p, out=dx2d)
            dx2d.addmm_(dy2d, base_weight)
            dx = dx2d.view(orig_shape)

        return dx, None, None, da, db, None, None, None, None, None


def fused_lora_linear(
    x: torch.Tensor,
    base_weight: torch.Tensor,
    base_bias: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    training: bool,
    *,
    salt: int = 0,
    seed_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    return _FusedLoraLinearFn.apply(
        x, base_weight, base_bias, lora_a, lora_b, scaling, dropout_p, training, salt, seed_tensor
    )


# --- Shared-Input Packed Frozen Base + LoRA Projections --------------------------------------------------------------


class _FusedSharedInputLoraPackedFn(torch.autograd.Function):
    """Fuses multiple shared-input frozen-base projections (each optionally carrying a LoRA branch) into one forward
    base GEMM, stateless Triton Philox dropout + ``addmm_`` LoRA epilogues, and one backward base dgrad GEMM."""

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
        salts: tuple[int, ...],
        seed_tensor: torch.Tensor | None,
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
        use_dropouts = tuple(dropout_trainings[i] and dropout_ps[i] > 0.0 for i in range(n_lora))
        any_drop = any(use_dropouts)
        if any_drop and seed_tensor is None:
            seed_tensor = resolve_lora_philox_seed(x2d.device, salts[0] if salts else 0)

        x_drop_buf = torch.empty_like(x2d) if (any_drop and x2d.numel() > 0) else None
        hs: list[torch.Tensor] = []
        x_dtype = x2d.dtype

        for idx in range(n_lora):
            branch_idx = lora_branch_indices[idx]
            start, end = branch_slices[branch_idx]
            lora_a = _match_dtype(lora_weights[2 * idx], x_dtype)
            lora_b = _match_dtype(lora_weights[2 * idx + 1], x_dtype)
            scaling = scalings[idx]
            if use_dropouts[idx] and x_drop_buf is not None:
                philox_dropout(x2d, seed_tensor, salts[idx], dropout_ps[idx], out=x_drop_buf)
                h = F.linear(x_drop_buf, lora_a)
            else:
                h = F.linear(x2d, lora_a)
            if out.numel() > 0:
                out[:, start:end].addmm_(h, lora_b.t(), alpha=scaling)
            hs.append(h)
        del x_drop_buf

        ctx.save_for_backward(x2d, packed_base_weight, seed_tensor if any_drop else None, *lora_weights, *hs)
        ctx.meta = (
            orig_shape,
            branch_slices,
            lora_branch_indices,
            tuple(float(s) for s in scalings),
            tuple(float(p) for p in dropout_ps),
            use_dropouts,
            tuple(int(s) for s in salts),
        )
        return out.view(*orig_shape[:-1], total_out)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        saved = ctx.saved_tensors
        orig_shape, branch_slices, lora_branch_indices, scalings, dropout_ps, use_dropouts, salts = ctx.meta
        n_lora = len(lora_branch_indices)
        x2d = saved[0]
        packed_base_weight = saved[1]
        seed_tensor = saved[2]
        lora_weights = saved[3 : 3 + 2 * n_lora]
        hs = saved[3 + 2 * n_lora : 3 + 3 * n_lora]

        total_out = packed_base_weight.shape[0]
        dy2d = _match_dtype(dy.reshape(-1, total_out), x2d.dtype)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        need_dx = ctx.needs_input_grad[0]
        lora_grads: list[torch.Tensor | None] = [None] * (2 * n_lora)

        if dy2d.numel() == 0:
            dx = torch.zeros(orig_shape, device=dy2d.device, dtype=dy2d.dtype) if need_dx else None
            for idx in range(n_lora):
                if ctx.needs_input_grad[9 + 2 * idx]:
                    lora_grads[2 * idx] = torch.zeros_like(lora_weights[2 * idx])
                if ctx.needs_input_grad[9 + 2 * idx + 1]:
                    lora_grads[2 * idx + 1] = torch.zeros_like(lora_weights[2 * idx + 1])
            return (dx, None, None, None, None, None, None, None, None, *lora_grads)

        dx2d = torch.mm(dy2d, packed_base_weight) if need_dx else None
        x_drop_buf: torch.Tensor | None = None
        drop_dx_items: list[tuple[torch.Tensor, int, float]] = []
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
            salt = salts[idx]
            need_da = ctx.needs_input_grad[9 + 2 * idx]
            need_db = ctx.needs_input_grad[9 + 2 * idx + 1]

            if not (need_dx or need_da or need_db):
                continue

            dy_b = dy2d[:, start:end]
            if need_db:
                lora_grads[2 * idx + 1] = _match_dtype(torch.mm(dy_b.t(), h * scaling), lora_b_orig.dtype)

            dh = None
            if need_da or need_dx:
                dh = torch.mm(dy_b, lora_b)
                dh.mul_(scaling)

            if need_da:
                if use_drop:
                    if x_drop_buf is None:
                        x_drop_buf = torch.empty_like(x2d)
                    philox_dropout(x2d, seed_tensor, salt, dropout_p, out=x_drop_buf)
                    da_val = torch.mm(dh.t(), x_drop_buf)
                else:
                    da_val = torch.mm(dh.t(), x2d)
                lora_grads[2 * idx] = _match_dtype(da_val, lora_a_orig.dtype)

            if need_dx:
                if use_drop:
                    drop_dx_items.append((torch.mm(dh, lora_a), salt, dropout_p))
                else:
                    dx2d.addmm_(dh, lora_a)

        del x_drop_buf
        if drop_dx_items:
            philox_dropout_add_multi_(dx2d, drop_dx_items, seed_tensor)
            del drop_dx_items

        dx = dx2d.view(orig_shape) if dx2d is not None else None
        return (dx, None, None, None, None, None, None, None, None, *lora_grads)


def fused_shared_input_lora_packed(
    x: torch.Tensor,
    packed_base_weight: torch.Tensor,
    branch_slices: tuple[tuple[int, int], ...],
    lora_branch_indices: tuple[int, ...],
    scalings: tuple[float, ...],
    dropout_ps: tuple[float, ...],
    dropout_trainings: tuple[bool, ...],
    salts: tuple[int, ...],
    seed_tensor: torch.Tensor | None,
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
        salts,
        seed_tensor,
        *lora_weights,
    )


# --- Fused SwiGLU + Philox Dropout + Down-Projection LoRA (no intermediate activation saved) -------------------------


@triton.jit(do_not_specialize=["n_rows", "salt", "thresh_i31", "inv_keep"])
def _packed_silu_glu_philox_fwd_kernel(
    gate_ptr,
    up_ptr,
    act_ptr,
    act_drop_ptr,
    seed_ptr,
    salt,
    n_rows,
    width: tl.constexpr,
    stride_gu,
    thresh_i31,
    inv_keep,
    WRITE_DROP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single-pass SwiGLU forward writing ``act`` and optionally stateless-dropped ``act_drop`` in registers."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    if WRITE_DROP:
        seed_u32 = _mix_philox_seed(tl.load(seed_ptr), salt)
    out_ty = act_ptr.dtype.element_ty
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        act_bf16 = (gate * tl.sigmoid(gate) * up).to(out_ty)
        elem_idx = row * width + cols
        tl.store(act_ptr + elem_idx, act_bf16, mask=mask)
        if WRITE_DROP:
            keep = _hash_keep_mask(seed_u32, elem_idx, thresh_i31)
            drop_val = tl.where(keep, act_bf16.to(tl.float32) * inv_keep, 0.0).to(out_ty)
            tl.store(act_drop_ptr + elem_idx, drop_val, mask=mask)


@triton.jit(do_not_specialize=["n_rows", "salt", "thresh_i31", "inv_keep"])
def _packed_silu_glu_philox_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    act_out_ptr,
    seed_ptr,
    salt,
    n_rows,
    width: tl.constexpr,
    stride_gu,
    stride_dgu,
    thresh_i31,
    inv_keep,
    WRITE_ACT: tl.constexpr,
    APPLY_DROPOUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Single-pass packed SwiGLU backward that recomputes stateless-dropped ``act`` for ``dA`` in registers with zero
    mask storage or HBM mask loads."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    if WRITE_ACT and APPLY_DROPOUT:
        seed_u32 = _mix_philox_seed(tl.load(seed_ptr), salt)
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
            if APPLY_DROPOUT:
                keep = _hash_keep_mask(seed_u32, elem_idx, thresh_i31)
                act_val = tl.where(keep, act_bf16.to(tl.float32) * inv_keep, 0.0).to(out_ty)
            else:
                act_val = act_bf16
            tl.store(act_out_ptr + elem_idx, act_val, mask=mask)


def _silu_glu_philox_fwd(
    gu2d: torch.Tensor,
    width: int,
    seed_tensor: torch.Tensor | None,
    salt: int,
    dropout_p: float,
    use_dropout: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows = gu2d.shape[0]
    act = torch.empty((n_rows, width), device=gu2d.device, dtype=gu2d.dtype)
    act_drop = torch.empty((n_rows, width), device=gu2d.device, dtype=gu2d.dtype) if use_dropout else None
    if n_rows > 0:
        if n_rows * width > _MAX_INT32_ELEMS:
            raise ValueError(f"SwiGLU Philox supports up to {_MAX_INT32_ELEMS} elements, got {n_rows * width}")
        block_m, rows = 512, 8
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
        inv_keep = 1.0 / (1.0 - dropout_p) if use_dropout else 1.0
        _packed_silu_glu_philox_fwd_kernel[grid](
            gu2d[:, :width],
            gu2d[:, width:],
            act,
            act_drop if use_dropout else act,
            seed_tensor if seed_tensor is not None else gu2d,
            int(salt),
            n_rows,
            width,
            gu2d.stride(0),
            _dropout_thresh_i31(dropout_p) if use_dropout else 0,
            float(inv_keep),
            WRITE_DROP=use_dropout,
            BLOCK_M=block_m,
            ROWS=rows,
            num_warps=4,
        )
    return act, act_drop


def _silu_glu_philox_bwd(
    gu2d: torch.Tensor,
    dact: torch.Tensor,
    width: int,
    seed_tensor: torch.Tensor | None,
    salt: int,
    dropout_p: float,
    use_dropout: bool,
    write_act: bool,
    *,
    inplace_gu: bool = False,
    inplace_dact: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    n_rows = gu2d.shape[0]
    dgu2d = gu2d if inplace_gu else torch.empty((n_rows, 2 * width), device=gu2d.device, dtype=gu2d.dtype)
    if write_act:
        act_buf = dact if inplace_dact else torch.empty((n_rows, width), device=gu2d.device, dtype=gu2d.dtype)
    else:
        act_buf = None
    if n_rows > 0:
        block_m, rows = 512, 8
        grid = (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m))
        inv_keep = 1.0 / (1.0 - dropout_p) if use_dropout else 1.0
        _packed_silu_glu_philox_bwd_kernel[grid](
            gu2d[:, :width],
            gu2d[:, width:],
            dact,
            dgu2d[:, :width],
            dgu2d[:, width:],
            act_buf if write_act else dact,
            seed_tensor if seed_tensor is not None else gu2d,
            int(salt),
            n_rows,
            width,
            gu2d.stride(0),
            dgu2d.stride(0),
            _dropout_thresh_i31(dropout_p) if use_dropout else 0,
            float(inv_keep),
            WRITE_ACT=write_act,
            APPLY_DROPOUT=bool(write_act and use_dropout),
            BLOCK_M=block_m,
            ROWS=rows,
            num_warps=4,
        )
    return dgu2d, act_buf


class _FusedPackedSiluGluLoraFn(torch.autograd.Function):
    """Fuses ``down_proj(silu(gate) * up)`` over packed ``gu [..., 2I]`` without saving ``act [..., I]`` or masks."""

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
        salt: int,
        seed_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = gate_up.shape
        width = orig_shape[-1] // 2
        out_features = base_weight.shape[0]
        gu2d = gate_up.reshape(-1, 2 * width)
        if gu2d.stride(-1) != 1:
            gu2d = gu2d.contiguous()

        use_dropout = training and dropout_p > 0.0
        if use_dropout and seed_tensor is None:
            seed_tensor = resolve_lora_philox_seed(gu2d.device, salt)
        active_seed = seed_tensor if use_dropout else None
        act, act_drop = _silu_glu_philox_fwd(gu2d, width, active_seed, salt, dropout_p, use_dropout)

        out = F.linear(act, base_weight)
        la = _match_dtype(lora_a, act.dtype)
        lb = _match_dtype(lora_b, act.dtype)
        if use_dropout:
            del act
            h = F.linear(act_drop, la)
            del act_drop
        else:
            h = F.linear(act, la)
            del act

        if out.numel() > 0:
            out.addmm_(h, lb.t(), alpha=scaling)

        ctx.save_for_backward(gu2d, base_weight, lora_a, lora_b, h, active_seed)
        ctx.meta = (orig_shape, float(scaling), float(dropout_p), use_dropout, int(salt))
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        gu2d, base_weight, lora_a, lora_b, h, seed_tensor = ctx.saved_tensors
        orig_shape, scaling, dropout_p, use_dropout, salt = ctx.meta
        width = gu2d.shape[1] // 2
        out_features = base_weight.shape[0]
        dy2d = _match_dtype(dy.reshape(-1, out_features), gu2d.dtype)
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
            return dgu, None, da, db, None, None, None, None, None

        dy_dtype = dy2d.dtype
        if need_db:
            db = _match_dtype(torch.mm(dy2d.t(), h * scaling), lora_b.dtype)

        dh = None
        if need_da or need_dgu:
            dh = torch.mm(dy2d, _match_dtype(lora_b, dy_dtype))
            dh.mul_(scaling)

        dact: torch.Tensor | None = None
        if need_dgu:
            dact = torch.mm(dh, _match_dtype(lora_a, dy_dtype))
            if use_dropout:
                philox_dropout(dact, seed_tensor, salt, dropout_p, out=dact)
            dact.addmm_(dy2d, base_weight)

        if need_dgu:
            dgu2d, act_buf = _silu_glu_philox_bwd(
                gu2d, dact, width, seed_tensor, salt, dropout_p, use_dropout, need_da, inplace_dact=True
            )
            del dact
            dgu = dgu2d.view(orig_shape)
        elif need_da:
            act, act_drop = _silu_glu_philox_fwd(gu2d, width, seed_tensor, salt, dropout_p, use_dropout)
            if use_dropout:
                del act
                act_buf = act_drop
            else:
                act_buf = act
        else:
            act_buf = None

        if need_da:
            da = _match_dtype(torch.mm(dh.t(), act_buf), lora_a.dtype)
            del act_buf

        return dgu, None, da, db, None, None, None, None, None


def fused_packed_silu_glu_lora_linear(
    gate_up: torch.Tensor,
    base_weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    training: bool,
    *,
    salt: int = 0,
    seed_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    return _FusedPackedSiluGluLoraFn.apply(
        gate_up, base_weight, lora_a, lora_b, scaling, dropout_p, training, salt, seed_tensor
    )


# --- Sub-layer recompute_gu Fused MLP (drops [N, 2*I] gate_up activation, keeps attention uncheckpointed) ------------


class _FusedMlpRecomputeGuLoraFn(torch.autograd.Function):
    """Runs packed ``gate+up -> SwiGLU -> down_proj`` LoRA while dropping ``[N, 2*I]`` ``gu`` after forward.

    Backward reconstructs ``gu`` bit-identically via one base GEMM + two LoRA-B ``addmm_`` calls from saved low-rank
    ``(h_gate, h_up)`` without re-running dropout or ``lora_A``, eliminating ~40% of per-layer saved activations so
    all attention layers stay uncheckpointed at max batch size.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed_gu_weight: torch.Tensor,
        down_base_weight: torch.Tensor,
        la_g: torch.Tensor,
        lb_g: torch.Tensor,
        la_u: torch.Tensor,
        lb_u: torch.Tensor,
        la_d: torch.Tensor,
        lb_d: torch.Tensor,
        scalings: tuple[float, float, float],
        dropout_ps: tuple[float, float, float],
        dropout_trainings: tuple[bool, bool, bool],
        salts: tuple[int, int, int],
        seed_tensor: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        hidden_dim = orig_shape[-1]
        width = packed_gu_weight.shape[0] // 2
        out_features = down_base_weight.shape[0]
        x2d = x.reshape(-1, hidden_dim)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()

        use_drop = tuple(dropout_trainings[i] and dropout_ps[i] > 0.0 for i in range(3))
        any_drop = any(use_drop)
        if any_drop and seed_tensor is None:
            seed_tensor = resolve_lora_philox_seed(x2d.device, salts[0])
        active_seed = seed_tensor if any_drop else None
        x_dtype = x2d.dtype

        gu = torch.mm(x2d, packed_gu_weight.t())
        x_drop_buf = torch.empty_like(x2d) if ((use_drop[0] or use_drop[1]) and x2d.numel() > 0) else None

        la_g_d, lb_g_d = _match_dtype(la_g, x_dtype), _match_dtype(lb_g, x_dtype)
        if use_drop[0] and x_drop_buf is not None:
            philox_dropout(x2d, active_seed, salts[0], dropout_ps[0], out=x_drop_buf)
            h_g = F.linear(x_drop_buf, la_g_d)
        else:
            h_g = F.linear(x2d, la_g_d)
        if gu.numel() > 0:
            gu[:, :width].addmm_(h_g, lb_g_d.t(), alpha=scalings[0])

        la_u_d, lb_u_d = _match_dtype(la_u, x_dtype), _match_dtype(lb_u, x_dtype)
        if use_drop[1] and x_drop_buf is not None:
            philox_dropout(x2d, active_seed, salts[1], dropout_ps[1], out=x_drop_buf)
            h_u = F.linear(x_drop_buf, la_u_d)
        else:
            h_u = F.linear(x2d, la_u_d)
        if gu.numel() > 0:
            gu[:, width:].addmm_(h_u, lb_u_d.t(), alpha=scalings[1])
        del x_drop_buf

        act, act_drop = _silu_glu_philox_fwd(gu, width, active_seed, salts[2], dropout_ps[2], use_drop[2])
        del gu

        out = F.linear(act, down_base_weight)
        la_d_d, lb_d_d = _match_dtype(la_d, x_dtype), _match_dtype(lb_d, x_dtype)
        if use_drop[2]:
            del act
            h_d = F.linear(act_drop, la_d_d)
            del act_drop
        else:
            h_d = F.linear(act, la_d_d)
            del act

        if out.numel() > 0:
            out.addmm_(h_d, lb_d_d.t(), alpha=scalings[2])

        ctx.save_for_backward(
            x2d, packed_gu_weight, down_base_weight, la_g, lb_g, la_u, lb_u, la_d, lb_d, h_g, h_u, h_d, active_seed
        )
        ctx.meta = (
            orig_shape,
            tuple(float(s) for s in scalings),
            tuple(float(p) for p in dropout_ps),
            use_drop,
            tuple(int(s) for s in salts),
        )
        return out.view(*orig_shape[:-1], out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (
            x2d,
            packed_gu_weight,
            down_base_weight,
            la_g,
            lb_g,
            la_u,
            lb_u,
            la_d,
            lb_d,
            h_g,
            h_u,
            h_d,
            seed_tensor,
        ) = ctx.saved_tensors
        orig_shape, scalings, dropout_ps, use_drop, salts = ctx.meta
        width = packed_gu_weight.shape[0] // 2
        out_features = down_base_weight.shape[0]
        dy2d = _match_dtype(dy.reshape(-1, out_features), x2d.dtype)
        if not dy2d.is_contiguous():
            dy2d = dy2d.contiguous()

        need_dx = ctx.needs_input_grad[0]
        need_da_g, need_db_g = ctx.needs_input_grad[3], ctx.needs_input_grad[4]
        need_da_u, need_db_u = ctx.needs_input_grad[5], ctx.needs_input_grad[6]
        need_da_d, need_db_d = ctx.needs_input_grad[7], ctx.needs_input_grad[8]
        need_dgu = need_dx or need_da_g or need_db_g or need_da_u or need_db_u

        dx = da_g = db_g = da_u = db_u = da_d = db_d = None
        if dy2d.numel() == 0:
            if need_dx:
                dx = torch.zeros(orig_shape, device=dy2d.device, dtype=dy2d.dtype)
            if need_da_g:
                da_g = torch.zeros_like(la_g)
            if need_db_g:
                db_g = torch.zeros_like(lb_g)
            if need_da_u:
                da_u = torch.zeros_like(la_u)
            if need_db_u:
                db_u = torch.zeros_like(lb_u)
            if need_da_d:
                da_d = torch.zeros_like(la_d)
            if need_db_d:
                db_d = torch.zeros_like(lb_d)
            return dx, None, None, da_g, db_g, da_u, db_u, da_d, db_d, None, None, None, None, None

        dy_dtype = dy2d.dtype
        if need_db_d:
            db_d = _match_dtype(torch.mm(dy2d.t(), h_d * scalings[2]), lb_d.dtype)

        dh_d = None
        if need_da_d or need_dgu:
            dh_d = torch.mm(dy2d, _match_dtype(lb_d, dy_dtype))
            dh_d.mul_(scalings[2])

        dact: torch.Tensor | None = None
        if need_dgu:
            dact = torch.mm(dh_d, _match_dtype(la_d, dy_dtype))
            if use_drop[2]:
                philox_dropout(dact, seed_tensor, salts[2], dropout_ps[2], out=dact)
            dact.addmm_(dy2d, down_base_weight)

        # Reconstruct exact gu from x2d and saved low-rank (h_g, h_u): 1 base GEMM + 2 tiny addmm_.
        gu = torch.mm(x2d, packed_gu_weight.t())
        gu[:, :width].addmm_(h_g, _match_dtype(lb_g, dy_dtype).t(), alpha=scalings[0])
        gu[:, width:].addmm_(h_u, _match_dtype(lb_u, dy_dtype).t(), alpha=scalings[1])

        dgu: torch.Tensor | None = None
        if need_dgu:
            # Write dgu in-place into reconstructed gu and act_buf in-place into dact (halves transient peak).
            dgu, act_buf = _silu_glu_philox_bwd(
                gu,
                dact,
                width,
                seed_tensor,
                salts[2],
                dropout_ps[2],
                use_drop[2],
                need_da_d,
                inplace_gu=True,
                inplace_dact=True,
            )
            del gu, dact
        elif need_da_d:
            act, act_drop = _silu_glu_philox_fwd(gu, width, seed_tensor, salts[2], dropout_ps[2], use_drop[2])
            del gu
            act_buf = act_drop if use_drop[2] else act
            if use_drop[2]:
                del act
        else:
            del gu
            act_buf = None

        if need_da_d:
            da_d = _match_dtype(torch.mm(dh_d.t(), act_buf), la_d.dtype)
            del act_buf
        del dh_d

        if need_dgu:
            dx2d = torch.mm(dgu, packed_gu_weight) if need_dx else None
            x_drop_buf: torch.Tensor | None = None
            pending_dx: list[tuple[torch.Tensor, torch.Tensor, bool, int, float]] = []

            branches = (
                (0, width, la_g, lb_g, h_g, scalings[0], dropout_ps[0], use_drop[0], salts[0], need_da_g, need_db_g),
                (
                    width,
                    2 * width,
                    la_u,
                    lb_u,
                    h_u,
                    scalings[1],
                    dropout_ps[1],
                    use_drop[1],
                    salts[1],
                    need_da_u,
                    need_db_u,
                ),
            )
            branch_grads: list[tuple[torch.Tensor | None, torch.Tensor | None]] = []
            for start, end, la_orig, lb_orig, h_b, sc, dp, ud, slt, n_da, n_db in branches:
                if not (need_dx or n_da or n_db):
                    branch_grads.append((None, None))
                    continue
                dgu_b = dgu[:, start:end]
                la_b = _match_dtype(la_orig, dy_dtype)
                lb_b = _match_dtype(lb_orig, dy_dtype)
                db_b = _match_dtype(torch.mm(dgu_b.t(), h_b * sc), lb_orig.dtype) if n_db else None
                dh_b = None
                if n_da or need_dx:
                    dh_b = torch.mm(dgu_b, lb_b)
                    dh_b.mul_(sc)
                da_b = None
                if n_da:
                    if ud:
                        if x_drop_buf is None:
                            x_drop_buf = torch.empty_like(x2d)
                        philox_dropout(x2d, seed_tensor, slt, dp, out=x_drop_buf)
                        da_b = _match_dtype(torch.mm(dh_b.t(), x_drop_buf), la_orig.dtype)
                    else:
                        da_b = _match_dtype(torch.mm(dh_b.t(), x2d), la_orig.dtype)
                if need_dx and dh_b is not None:
                    pending_dx.append((dh_b, la_b, ud, slt, dp))
                branch_grads.append((da_b, db_b))
            # Free dgu (2*I wide) before materializing any dropout dx buffers and fuse both branches in one pass.
            del dgu, x_drop_buf
            drop_dx_items: list[tuple[torch.Tensor, int, float]] = []
            for dh_b, la_b, ud, slt, dp in pending_dx:
                if ud:
                    drop_dx_items.append((torch.mm(dh_b, la_b), slt, dp))
                else:
                    dx2d.addmm_(dh_b, la_b)
            del pending_dx
            if drop_dx_items:
                philox_dropout_add_multi_(dx2d, drop_dx_items, seed_tensor)
                del drop_dx_items
            da_g, db_g = branch_grads[0]
            da_u, db_u = branch_grads[1]
            if dx2d is not None:
                dx = dx2d.view(orig_shape)

        return dx, None, None, da_g, db_g, da_u, db_u, da_d, db_d, None, None, None, None, None


def fused_mlp_recompute_gu_lora(
    x: torch.Tensor,
    packed_gu_weight: torch.Tensor,
    down_base_weight: torch.Tensor,
    la_g: torch.Tensor,
    lb_g: torch.Tensor,
    la_u: torch.Tensor,
    lb_u: torch.Tensor,
    la_d: torch.Tensor,
    lb_d: torch.Tensor,
    scalings: tuple[float, float, float],
    dropout_ps: tuple[float, float, float],
    dropout_trainings: tuple[bool, bool, bool],
    salts: tuple[int, int, int],
    seed_tensor: torch.Tensor | None,
) -> torch.Tensor:
    return _FusedMlpRecomputeGuLoraFn.apply(
        x,
        packed_gu_weight,
        down_base_weight,
        la_g,
        lb_g,
        la_u,
        lb_u,
        la_d,
        lb_d,
        scalings,
        dropout_ps,
        dropout_trainings,
        salts,
        seed_tensor,
    )


def warm_lora_philox_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the step counter and 1D/multi-branch dropout Triton kernels once at setup without touching CUDA RNG."""
    seed = torch.ones((), dtype=torch.int64, device=device)
    _bump_philox_counter_kernel[(1,)](seed)
    src = torch.zeros((16, 64), device=device, dtype=dtype)
    dst = torch.zeros((16, 64), device=device, dtype=dtype)
    philox_dropout(src, seed, 1, 0.05)
    philox_dropout(src, seed, 1, 0.05, out=src)
    philox_dropout_add_(dst, src, seed, 1, 0.05)
    philox_dropout_add_multi_(dst, [(src, 1, 0.05), (src, 2, 0.05)], seed)
    philox_dropout_add_multi_(dst, [(src, 1, 0.05), (src, 2, 0.05), (src, 3, 0.05)], seed)


def warm_fused_silu_glu_lora_kernels(device: torch.device, dtype: torch.dtype, inter: int) -> None:
    """Compile every specialization of the fused SwiGLU+Philox LoRA kernels."""
    n_rows = 16
    seed = torch.ones((), dtype=torch.int64, device=device)
    gu = torch.zeros((n_rows, 2 * inter), device=device, dtype=dtype)
    dact = torch.zeros((n_rows, inter), device=device, dtype=dtype)
    for use_drop in (False, True):
        _silu_glu_philox_fwd(gu, inter, seed, 1, 0.05, use_drop)
    for write_act, use_drop in ((False, False), (True, False), (True, True)):
        _silu_glu_philox_bwd(gu, dact, inter, seed, 1, 0.05, use_drop, write_act)
