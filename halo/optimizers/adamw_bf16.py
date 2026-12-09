"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step advances ``_version`` itself, as its Triton stores
are invisible to ATen and every reader of the counter, autograd's check on saved tensors among them, must see each
write."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_from_mix,
    sr_seed_pair,
    sr_step_mix,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# B200 and B300, where the multi-tensor launch is measured. Elsewhere each launch steps one tensor at TABLE_SIZE 1,
# which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
# Ring depth for pre-allocated pinned staging buffers so async H2D copies never race host writes.
_STAGING_RING_DEPTH = 3


@functools.cache
def _cached_sr_param_index(name: str) -> int:
    return sr_param_index(name)


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_fp32_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused multi-tensor AdamW step for fp32 parameters and moments (e.g. PEFT LoRA master weights under bf16)."""
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask)
        grad = tl.load(grad_base + grad_off + offsets, mask=mask).to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = grad * tl.load(grad_scale_ptr)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask)

        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)
        tl.store(ea_base + ea_off + offsets, ea, mask=mask)
        tl.store(easq_base + easq_off + offsets, easq, mask=mask)

        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, p, mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    *,
    hparams: tuple[float, float, float, float, float, float, float, float] | None = None,
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    if hparams is None:
        beta1, beta2 = group["betas"]
        hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    # The kernel derives both noise streams from the first seed.
    seed = sr_seed_pair(_SR_KEY, step, _cached_sr_param_index(name))[0]
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


class _LaunchStagingSlot:
    """One pinned host buffer pair plus the CUDA event marking when its last async H2D copy finished."""

    __slots__ = ("index_cpu", "hparams_cpu", "index_np", "hparams_np", "event")

    def __init__(self, capacity: int):
        self.index_cpu = torch.empty((_INDEX_ROWS, capacity), dtype=torch.int64, pin_memory=True)
        self.hparams_cpu = torch.empty((8, capacity), dtype=torch.float32, pin_memory=True)
        self.index_np = self.index_cpu.numpy()
        self.hparams_np = self.hparams_cpu.numpy()
        self.event: torch.cuda.Event | None = None


class _LaunchStagingPool:
    """Event-guarded ring of contiguous pinned staging tables so steady-state steps avoid per-launch ``pin_memory()``
    allocations without non-contiguous slice copies."""

    def __init__(self):
        self._slots: dict[tuple[torch.device, int, int], list[_LaunchStagingSlot]] = {}
        self._cursor: dict[tuple[torch.device, int, int], int] = {}

    def acquire(self, device: torch.device, slot_id: int, count: int) -> _LaunchStagingSlot:
        key = (device, slot_id, count)
        ring = self._slots.get(key)
        if ring is None:
            ring = [_LaunchStagingSlot(count) for _ in range(_STAGING_RING_DEPTH)]
            self._slots[key] = ring
            self._cursor[key] = 0
        idx = self._cursor[key]
        self._cursor[key] = (idx + 1) % len(ring)
        slot = ring[idx]
        if slot.event is not None:
            slot.event.synchronize()
        return slot


def _fill_launch_tables_into(
    updates: Sequence[_FusedUpdate], index_np: np.ndarray, hparams_np: np.ndarray
) -> int:
    """Populate ``index_np[:, :k]`` and ``hparams_np[:, :k]`` identically to :func:`_launch_tables`."""
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    first_programs = []
    numels = []
    seeds = []
    p_offs = []
    grad_offs = []
    ea_offs = []
    easq_offs = []
    num_programs = 0
    for update in updates:
        t0, t1, t2, t3 = update.tensors
        n = t0.numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for col, tensor, base, size in (
            (p_offs, t0, bases[0], sizes[0]),
            (grad_offs, t1, bases[1], sizes[1]),
            (ea_offs, t2, bases[2], sizes[2]),
            (easq_offs, t3, bases[3], sizes[3]),
        ):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            col.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    k = len(updates)
    index_np[_ROW_FIRST_PROGRAM.value, :k] = first_programs
    index_np[_ROW_NUMEL.value, :k] = numels
    index_np[_ROW_SEED.value, :k] = seeds
    index_np[_ROW_P.value, :k] = p_offs
    index_np[_ROW_GRAD.value, :k] = grad_offs
    index_np[_ROW_EA.value, :k] = ea_offs
    index_np[_ROW_EASQ.value, :k] = easq_offs
    first_hp = updates[0].hparams
    if all(update.hparams == first_hp for update in updates):
        hparams_np[:, :k] = np.asarray(first_hp, dtype=np.float32)[:, None]
    else:
        hparams_np[:, :k] = np.asarray([update.hparams for update in updates], dtype=np.float32).T
    return num_programs


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    kernel = _adam_fp32_kernel if p.dtype == torch.float32 else _adam_bf16_sr_kernel
    kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    *,
    staging_pool: _LaunchStagingPool | None = None,
    launch_slot: int = 0,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    k = len(updates)
    if staging_pool is not None and device.type == "cuda" and torch.cuda.is_available():
        slot = staging_pool.acquire(device, launch_slot, k)
        num_programs = _fill_launch_tables_into(updates, slot.index_np, slot.hparams_np)
        index = slot.index_cpu.to(device, non_blocking=True)
        hparams = slot.hparams_cpu.to(device, non_blocking=True)
        if slot.event is None:
            slot.event = torch.cuda.Event()
        slot.event.record(torch.cuda.current_stream(device))
    else:
        index, hparams, num_programs = _launch_tables(updates)
        # A pageable copy would synchronize the stream at the step's head.
        index = index.pin_memory().to(device, non_blocking=True)
        hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class _StaticLaunchChunk(NamedTuple):
    """Precomputed static per-launch metadata for steady-state bf16 CUDA steps."""

    device: torch.device
    dtype: torch.dtype
    elem_size: int
    num_programs: int
    table_size: int
    static_divisible: tuple[bool, bool, bool, bool]  # numel, p, ea, easq
    params: tuple[Tensor, ...]
    states: tuple[dict, ...]
    param_indices: tuple[int, ...]
    group_indices: tuple[int, ...]
    numels: tuple[int, ...]
    p_ptrs: tuple[int, ...]
    ea_ptrs: tuple[int, ...]
    easq_ptrs: tuple[int, ...]
    p0: Tensor
    ea0: Tensor
    easq0: Tensor
    first_programs_np: np.ndarray
    numels_np: np.ndarray
    p_offs_np: np.ndarray
    ea_offs_np: np.ndarray
    easq_offs_np: np.ndarray


class _StaticFusedPlan(NamedTuple):
    group_ids: tuple[int, ...]
    param_counts: tuple[int, ...]
    all_params: list[Tensor]
    chunks: tuple[_StaticLaunchChunk, ...]


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_100/103 and one elsewhere; fp32 params (``fp32_router`` / ``fp32_experts``) take plain AdamW."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._grad_scale: Tensor | None = None
        self._staging_pool = _LaunchStagingPool()
        self._static_plan: _StaticFusedPlan | None = None

    def add_param_group(self, param_group: dict) -> None:
        self._static_plan = None
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict: dict) -> None:
        self._static_plan = None
        super().load_state_dict(state_dict)

    def _build_static_plan(self) -> _StaticFusedPlan | None:
        """Build a reusable static launch plan when every parameter is a plain contiguous CUDA bf16 tensor with
        initialized moments, eliminating per-step offset/divisibility recomputation."""
        if not self._use_triton or not torch.cuda.is_available():
            return None
        plain_types = (torch.Tensor, torch.nn.Parameter)
        divisor = _DIVISIBILITY.value
        per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
        pending: dict[tuple, list[tuple[Tensor, dict, int, int, Tensor, Tensor]]] = defaultdict(list)
        all_params: list[Tensor] = []
        chunks: list[_StaticLaunchChunk] = []

        def _flush(items: list[tuple[Tensor, dict, int, int, Tensor, Tensor]], device: torch.device) -> bool:
            p0, _, _, _, ea0, easq0 = items[0]
            elem_size = p0.element_size()
            p_base, ea_base, easq_base = p0.data_ptr(), ea0.data_ptr(), easq0.data_ptr()
            first_programs: list[int] = []
            numels: list[int] = []
            p_offs: list[int] = []
            ea_offs: list[int] = []
            easq_offs: list[int] = []
            p_ptrs: list[int] = []
            ea_ptrs: list[int] = []
            easq_ptrs: list[int] = []
            num_programs = 0
            for p_t, _, _, _, ea_t, easq_t in items:
                n = p_t.numel()
                first_programs.append(num_programs)
                numels.append(n)
                pp, eap, easqp = p_t.data_ptr(), ea_t.data_ptr(), easq_t.data_ptr()
                if (pp - p_base) % elem_size or (eap - ea_base) % elem_size or (easqp - easq_base) % elem_size:
                    return False
                p_ptrs.append(pp)
                ea_ptrs.append(eap)
                easq_ptrs.append(easqp)
                p_offs.append((pp - p_base) // elem_size)
                ea_offs.append((eap - ea_base) // elem_size)
                easq_offs.append((easqp - easq_base) // elem_size)
                num_programs += (n + per_program - 1) // per_program
            static_div = (
                numels[0] % divisor == 0,
                p_ptrs[0] % divisor == 0,
                ea_ptrs[0] % divisor == 0,
                easq_ptrs[0] % divisor == 0,
            )
            chunks.append(
                _StaticLaunchChunk(
                    device=device,
                    dtype=p0.dtype,
                    elem_size=elem_size,
                    num_programs=num_programs,
                    table_size=_tensors_per_launch(device),
                    static_divisible=static_div,
                    params=tuple(x[0] for x in items),
                    states=tuple(x[1] for x in items),
                    param_indices=tuple(x[2] for x in items),
                    group_indices=tuple(x[3] for x in items),
                    numels=tuple(numels),
                    p_ptrs=tuple(p_ptrs),
                    ea_ptrs=tuple(ea_ptrs),
                    easq_ptrs=tuple(easq_ptrs),
                    p0=p0,
                    ea0=ea0,
                    easq0=easq0,
                    first_programs_np=np.asarray(first_programs, dtype=np.int64),
                    numels_np=np.asarray(numels, dtype=np.int64),
                    p_offs_np=np.asarray(p_offs, dtype=np.int64),
                    ea_offs_np=np.asarray(ea_offs, dtype=np.int64),
                    easq_offs_np=np.asarray(easq_offs, dtype=np.int64),
                )
            )
            return True

        for g_idx, group in enumerate(self.param_groups):
            for p, name in zip(group["params"], group["param_names"], strict=True):
                state = self.state.get(p)
                if (
                    not state
                    or type(p) not in plain_types
                    or p.dtype not in (torch.bfloat16, torch.float32)
                    or not p.is_cuda
                    or not p.is_contiguous()
                    or p.numel() == 0
                ):
                    return None
                ea = state.get("exp_avg")
                easq = state.get("exp_avg_sq")
                if (
                    type(ea) not in plain_types
                    or type(easq) not in plain_types
                    or ea.dtype != p.dtype
                    or easq.dtype != p.dtype
                    or ea.device != p.device
                    or easq.device != p.device
                    or not ea.is_contiguous()
                    or not easq.is_contiguous()
                    or ea.numel() != p.numel()
                    or easq.numel() != p.numel()
                ):
                    return None
                all_params.append(p)
                static_div = (
                    p.numel() % divisor == 0,
                    p.data_ptr() % divisor == 0,
                    ea.data_ptr() % divisor == 0,
                    easq.data_ptr() % divisor == 0,
                )
                key = (p.device, p.dtype, static_div)
                bucket = pending[key]
                bucket.append((p, state, _cached_sr_param_index(name), g_idx, ea, easq))
                if len(bucket) == _tensors_per_launch(p.device):
                    if not _flush(bucket, p.device):
                        return None
                    bucket.clear()
        for (device, _, _), bucket in pending.items():
            if bucket and not _flush(bucket, device):
                return None
        if not chunks:
            return None
        return _StaticFusedPlan(
            group_ids=tuple(id(g) for g in self.param_groups),
            param_counts=tuple(len(g["params"]) for g in self.param_groups),
            all_params=all_params,
            chunks=tuple(chunks),
        )

    def _try_static_step(self, grad_scale: Tensor | None, skip: Tensor | None) -> bool:
        """Fast steady-state path for all-bf16 CUDA runs, supporting both ``grad_scale`` and device ``skip`` flags.
        If a previous step rolled back via :meth:`settle_step`, ``self.state[p]`` was replaced with a backup dict,
        so the ``self.state.get(p) is not st`` identity check invalidates the plan and falls back cleanly."""
        plan = self._static_plan
        if plan is None:
            return False
        if (
            len(self.param_groups) != len(plan.group_ids)
            or any(
                id(g) != gid or len(g["params"]) != cnt
                for g, gid, cnt in zip(self.param_groups, plan.group_ids, plan.param_counts, strict=True)
            )
        ):
            self._static_plan = None
            return False

        divisor = _DIVISIBILITY.value
        chunk_grads: list[tuple[Tensor, list[int], bool]] = []
        for chunk in plan.chunks:
            grads: list[Tensor] = []
            grad_ptrs: list[int] = []
            for p, st, n, pp, eap, easqp in zip(
                chunk.params, chunk.states, chunk.numels, chunk.p_ptrs, chunk.ea_ptrs, chunk.easq_ptrs, strict=True
            ):
                g = p.grad
                if (
                    g is None
                    or self.state.get(p) is not st
                    or type(g) is not torch.Tensor
                    or g.dtype != chunk.dtype
                    or g.device != chunk.device
                    or not g.is_contiguous()
                    or g.numel() != n
                    or p.data_ptr() != pp
                    or st.get("exp_avg") is None
                    or st["exp_avg"].data_ptr() != eap
                    or st.get("exp_avg_sq") is None
                    or st["exp_avg_sq"].data_ptr() != easqp
                ):
                    self._static_plan = None
                    return False
                grads.append(g)
                grad_ptrs.append(g.data_ptr())
            grad_aligned = grad_ptrs[0] % divisor == 0
            if any((ptr % divisor == 0) != grad_aligned for ptr in grad_ptrs[1:]):
                self._static_plan = None
                return False
            g_base = grad_ptrs[0]
            elem_size = chunk.elem_size
            if any((ptr - g_base) % elem_size != 0 for ptr in grad_ptrs):
                self._static_plan = None
                return False
            chunk_grads.append((grads[0], [(ptr - g_base) // elem_size for ptr in grad_ptrs], grad_aligned))

        # Validation succeeded — advance steps and launch every chunk through the pinned staging ring.
        step_mix_cache: dict[int, int] = {}
        group_hparams_cache: dict[tuple[int, int], tuple[float, float, float, float, float, float, float, float]] = {}
        group_betas = [
            (g["betas"][0], g["betas"][1], 1.0 - g["betas"][0], 1.0 - g["betas"][1]) for g in self.param_groups
        ]

        for slot_idx, (chunk, (g0, grad_offs, grad_aligned)) in enumerate(zip(plan.chunks, chunk_grads, strict=True)):
            k = len(chunk.params)
            slot = self._staging_pool.acquire(chunk.device, slot_idx, k)
            index_np = slot.index_np
            hparams_np = slot.hparams_np
            index_np[_ROW_FIRST_PROGRAM.value, :k] = chunk.first_programs_np
            index_np[_ROW_NUMEL.value, :k] = chunk.numels_np
            index_np[_ROW_P.value, :k] = chunk.p_offs_np
            index_np[_ROW_GRAD.value, :k] = grad_offs
            index_np[_ROW_EA.value, :k] = chunk.ea_offs_np
            index_np[_ROW_EASQ.value, :k] = chunk.easq_offs_np

            seeds = [0] * k
            hp_list: list[tuple[float, float, float, float, float, float, float, float]] = []
            for i in range(k):
                st = chunk.states[i]
                step = st["step"] + 1
                st["step"] = step
                step_mix = step_mix_cache.get(step)
                if step_mix is None:
                    step_mix = sr_step_mix(_SR_KEY, step)
                    step_mix_cache[step] = step_mix
                seeds[i] = sr_seed_from_mix(step_mix, chunk.param_indices[i])
                g_idx = chunk.group_indices[i]
                hp_key = (g_idx, step)
                hp = group_hparams_cache.get(hp_key)
                if hp is None:
                    _, _, omb1, omb2 = group_betas[g_idx]
                    hp = (*_step_hparams(self.param_groups[g_idx], step), omb1, omb2)
                    group_hparams_cache[hp_key] = hp
                hp_list.append(hp)

            index_np[_ROW_SEED.value, :k] = seeds
            first_hp = hp_list[0]
            if all(hp == first_hp for hp in hp_list):
                hparams_np[:, :k] = np.asarray(first_hp, dtype=np.float32)[:, None]
            else:
                hparams_np[:, :k] = np.asarray(hp_list, dtype=np.float32).T

            index = slot.index_cpu.to(chunk.device, non_blocking=True)
            hparams = slot.hparams_cpu.to(chunk.device, non_blocking=True)
            if slot.event is None:
                slot.event = torch.cuda.Event()
            slot.event.record(torch.cuda.current_stream(chunk.device))

            numel_div, p_al, ea_al, easq_al = chunk.static_divisible
            kernel = _adam_fp32_kernel if chunk.dtype == torch.float32 else _adam_bf16_sr_kernel
            kernel[(chunk.num_programs,)](
                chunk.p0,
                g0,
                chunk.ea0,
                chunk.easq0,
                index,
                hparams,
                k,
                grad_scale if grad_scale is not None else g0,
                skip if skip is not None else g0,
                HAS_GRAD_SCALE=grad_scale is not None,
                HAS_SKIP=skip is not None,
                NUMEL_DIVISIBLE=numel_div,
                P_ALIGNED=p_al,
                GRAD_ALIGNED=grad_aligned,
                EA_ALIGNED=ea_al,
                EASQ_ALIGNED=easq_al,
                TABLE_SIZE=chunk.table_size,
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                BLOCK_SIZE=SR_BLOCK_SIZE,
                num_warps=_ADAM_NUM_WARPS,
                maxnreg=_ADAM_MAX_REGISTERS,
            )

        torch.autograd.graph.increment_version(plan.all_params)
        return True

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        if self._try_static_step(grad_scale, skip):
            return loss
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fused_params = []
        launch_slot = 0
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            group_hparams_by_step: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            beta1, beta2 = group["betas"]
            one_minus_beta1, one_minus_beta2 = 1.0 - beta1, 1.0 - beta2
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                if p.grad is None:
                    continue

                can_fuse_triton = (
                    self._use_triton
                    and p.is_cuda
                    and (
                        p.dtype == torch.bfloat16
                        or (
                            p.dtype == torch.float32
                            and p.grad.dtype == torch.float32
                            and state["exp_avg"].dtype == torch.float32
                            and state["exp_avg_sq"].dtype == torch.float32
                        )
                    )
                )
                if can_fuse_triton:
                    fused_params.append(p)
                    step = state["step"]
                    hp = group_hparams_by_step.get(step)
                    if hp is None:
                        hp = (*_step_hparams(group, step), one_minus_beta1, one_minus_beta2)
                        group_hparams_by_step[step] = hp
                    update = _fused_update(p, name, state, group, hparams=hp)
                    if not update.tensors[0].numel():
                        continue
                    launch = pending[update.group_key]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(update.tensors[0].device):
                        _fused_adam_bf16_step(
                            launch,
                            grad_scale,
                            skip,
                            staging_pool=self._staging_pool,
                            launch_slot=launch_slot,
                        )
                        launch_slot += 1
                        launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], _cached_sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = _scaled_grad(to_local(p.grad), grad_scale).float()
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for launch in pending.values():
            if launch:
                _fused_adam_bf16_step(
                    launch,
                    grad_scale,
                    skip,
                    staging_pool=self._staging_pool,
                    launch_slot=launch_slot,
                )
                launch_slot += 1
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
            if self._static_plan is None and len(fused_params) == sum(len(g["params"]) for g in self.param_groups):
                self._static_plan = self._build_static_plan()
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (standard)"
        )
    return optimizer
