"""Packed frozen-base projection groups for Inkling 2 and Inkling-2-Mini attention and message-gate modules.
Aliases concatenated base weights back onto member ``nn.Linear`` layers with zero extra weight memory, falling back
cleanly on hooks, DTensors, active dropout ordering conflicts, or mutated weights."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels.lora_linear import (
    fused_lora_linear_enabled,
    warm_fused_mul_sigmoid_lora_kernels,
)
from halo.models.introspection.unwrapping import find_peft_model
from halo.models.lora_fast_linear import extract_fast_lora_params
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

PACKED_Q6_ATTR = "_halo_inkling2_packed_q6"
PACKED_Q4_ATTR = "_halo_inkling2_packed_q4"
PACKED_KV_DYN_ATTR = "_halo_inkling2_packed_kv_dyn"
PACKED_FM_ATTR = "_halo_inkling2_packed_fm"

_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_PACKED_ATTN_DTYPES = (torch.bfloat16, torch.float16)
_PACKED_GATE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_SLIDING_ATTN_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
)
_FULL_ATTN_CLASSES = (
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)
_DYN_SCONV_CLASSES = (
    inkling2_modeling.Inkling2DynamicShortConvolution,
    inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
)


@dataclass(frozen=True)
class PackedProjectionGroup:
    """One concatenated frozen base weight aliased back onto its member ``nn.Linear`` layers."""

    weight: torch.Tensor
    packed_version: int
    slices: tuple[tuple[int, int], ...]
    widths: tuple[int, ...]
    expected_params: tuple[nn.Parameter, ...]
    expected_ptrs: tuple[int, ...]
    expected_versions: tuple[int, ...]


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        hasattr(module, "_hf_hook")
        or module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _extract_frozen_base_linear(module: nn.Module, allowed_dtypes: tuple[torch.dtype, ...]) -> nn.Linear | None:
    if _has_hooks(module):
        return None
    base = module.base_layer if type(module) is PeftLoraLinear else module
    if type(base) is not nn.Linear or type(base).forward is not nn.Linear.forward or _has_hooks(base) or base.bias is not None:
        return None
    w = base.weight
    if w.requires_grad or not w.is_cuda or w.dtype not in allowed_dtypes or type(w) not in _PLAIN_TENSOR_TYPES:
        return None
    return base


def _pack_frozen_group(
    modules: tuple[nn.Module, ...], *, allowed_dtypes: tuple[torch.dtype, ...] = _PACKED_ATTN_DTYPES
) -> PackedProjectionGroup | None:
    bases: list[nn.Linear] = []
    for mod in modules:
        base = _extract_frozen_base_linear(mod, allowed_dtypes)
        if base is None:
            return None
        bases.append(base)
    first_w = bases[0].weight
    if any(
        b.weight.device != first_w.device
        or b.weight.dtype != first_w.dtype
        or b.weight.shape[1] != first_w.shape[1]
        for b in bases[1:]
    ):
        return None

    slices: list[tuple[int, int]] = []
    widths: list[int] = []
    offset = 0
    for base in bases:
        width = base.weight.shape[0]
        slices.append((offset, offset + width))
        widths.append(width)
        offset += width

    packed = torch.cat([base.weight.detach() for base in bases], dim=0).contiguous()
    expected_params: list[nn.Parameter] = []
    expected_ptrs: list[int] = []
    expected_versions: list[int] = []
    for base, (start, end) in zip(bases, slices, strict=True):
        base.weight.data = packed[start:end]
        expected_params.append(base.weight)
        expected_ptrs.append(base.weight.data_ptr())
        expected_versions.append(base.weight._version)

    return PackedProjectionGroup(
        weight=packed,
        packed_version=packed._version,
        slices=tuple(slices),
        widths=tuple(widths),
        expected_params=tuple(expected_params),
        expected_ptrs=tuple(expected_ptrs),
        expected_versions=tuple(expected_versions),
    )


def _prefix_group(group: PackedProjectionGroup, count: int) -> PackedProjectionGroup:
    """Contiguous prefix view of the first ``count`` branches in ``group`` with zero extra weight memory."""
    end = group.slices[count - 1][1]
    prefix_weight = group.weight[:end]
    return PackedProjectionGroup(
        weight=prefix_weight,
        packed_version=prefix_weight._version,
        slices=group.slices[:count],
        widths=group.widths[:count],
        expected_params=group.expected_params[:count],
        expected_ptrs=group.expected_ptrs[:count],
        expected_versions=group.expected_versions[:count],
    )


def resolve_packed_group_call(
    group: PackedProjectionGroup,
    modules: tuple[nn.Module, ...],
    x: torch.Tensor,
    *,
    lora_eval_order: tuple[int, ...] | None = None,
    allow_active_dropout: bool = True,
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[bool, ...], list[torch.Tensor]] | None:
    """Validate ``group`` against live member modules and return ``fused_shared_input_lora_packed`` arguments."""
    if (
        x.dtype != group.weight.dtype
        or x.device != group.weight.device
        or group.weight._version != group.packed_version
    ):
        return None

    per_branch_lora: dict[int, tuple[torch.Tensor, torch.Tensor, float, float, bool]] = {}
    for idx, (mod, exp_param, exp_ptr, exp_ver) in enumerate(
        zip(modules, group.expected_params, group.expected_ptrs, group.expected_versions, strict=True)
    ):
        if _has_hooks(mod):
            return None
        if type(mod) is PeftLoraLinear:
            fast = extract_fast_lora_params(mod, x)
            if fast is None:
                return None
            base_w, base_b, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training = fast
            if base_b is not None or base_w is not exp_param or base_w.data_ptr() != exp_ptr or base_w._version != exp_ver:
                return None
            if not allow_active_dropout and dropout_training and dropout_p > 0.0:
                return None
            per_branch_lora[idx] = (lora_a_w, lora_b_w, scaling, dropout_p, dropout_training)
        elif type(mod) is nn.Linear:
            if (
                mod.weight.requires_grad
                or mod.bias is not None
                or mod.weight is not exp_param
                or mod.weight.data_ptr() != exp_ptr
                or mod.weight._version != exp_ver
            ):
                return None
        else:
            return None

    order = lora_eval_order if lora_eval_order is not None else tuple(range(len(modules)))
    lora_indices: list[int] = []
    scalings: list[float] = []
    dropout_ps: list[float] = []
    dropout_trainings: list[bool] = []
    lora_weights: list[torch.Tensor] = []
    for idx in order:
        if idx in per_branch_lora:
            lora_a_w, lora_b_w, scaling, dropout_p, dropout_training = per_branch_lora[idx]
            lora_indices.append(idx)
            scalings.append(scaling)
            dropout_ps.append(dropout_p)
            dropout_trainings.append(dropout_training)
            lora_weights.append(lora_a_w)
            lora_weights.append(lora_b_w)

    return tuple(lora_indices), tuple(scalings), tuple(dropout_ps), tuple(dropout_trainings), lora_weights


def resolve_packed_fm_weight(gate_mod: nn.Module) -> torch.Tensor | None:
    """Return the validated packed ``[2H, r]`` weight of ``Inkling2LoopMessageGate``'s forget+message projections."""
    group: PackedProjectionGroup | None = getattr(gate_mod, PACKED_FM_ATTR, None)
    if group is None or group.weight._version != group.packed_version:
        return None
    for mod, exp_param, exp_ptr, exp_ver in zip(
        (gate_mod.forget_gate_proj, gate_mod.message_gate_proj),
        group.expected_params,
        group.expected_ptrs,
        group.expected_versions,
        strict=True,
    ):
        if (
            type(mod) is not nn.Linear
            or _has_hooks(mod)
            or mod.bias is not None
            or mod.weight.requires_grad
            or mod.weight is not exp_param
            or mod.weight.data_ptr() != exp_ptr
            or mod.weight._version != exp_ver
        ):
            return None
    return group.weight


def install_packed_inkling2_projections(model: nn.Module) -> int:
    """Pack frozen base weights of Inkling 2 / Inkling-2-Mini shared-input attention and message-gate projections into
    contiguous GEMM buffers aliased back onto member ``nn.Linear`` parameters. Restricted to PEFT LoRA models whose
    frozen base weights are not serialized by adapter ``save_pretrained``. Idempotent."""
    if not fused_lora_linear_enabled():
        return 0
    if find_peft_model(model) is None:
        return 0

    packed_attn = 0
    packed_kv = 0
    packed_gates = 0
    warm_o_shapes: set[tuple[torch.device, torch.dtype, int]] = set()

    for module in model.modules():
        if isinstance(module, _SLIDING_ATTN_CLASSES):
            if getattr(module, PACKED_Q4_ATTR, None) is not None:
                packed_attn += 1
                continue
            q_mods = (
                module.q_proj.linear,
                module.relative_position_bias.linear,
                module.o_proj.gate_proj,
                module.sink_proj,
            )
            qkv_mods = (*q_mods, module.k_proj.linear, module.v_proj.linear)
            q6 = _pack_frozen_group(qkv_mods)
            if q6 is not None:
                setattr(module, PACKED_Q6_ATTR, q6)
                setattr(module, PACKED_Q4_ATTR, _prefix_group(q6, 4))
                packed_attn += 1
            else:
                q4 = _pack_frozen_group(q_mods)
                if q4 is not None:
                    setattr(module, PACKED_Q4_ATTR, q4)
                    packed_attn += 1
            if type(module.o_proj.linear) is PeftLoraLinear and module.o_proj.linear.base_layer.weight.is_cuda:
                bw = module.o_proj.linear.base_layer.weight
                if bw.dtype in _PACKED_ATTN_DTYPES:
                    warm_o_shapes.add((bw.device, bw.dtype, bw.shape[1]))

        elif isinstance(module, _FULL_ATTN_CLASSES):
            if getattr(module, PACKED_Q4_ATTR, None) is None:
                q_mods = (
                    module.q_proj.linear,
                    module.relative_position_bias.linear,
                    module.o_proj.gate_proj,
                    module.sink_proj,
                )
                q4 = _pack_frozen_group(q_mods)
                if q4 is not None:
                    setattr(module, PACKED_Q4_ATTR, q4)
                    packed_attn += 1
            else:
                packed_attn += 1
            for kv_mod in (module.k_proj, module.v_proj):
                if getattr(kv_mod, PACKED_KV_DYN_ATTR, None) is not None:
                    packed_kv += 1
                    continue
                if isinstance(kv_mod.sconv, _DYN_SCONV_CLASSES):
                    kv_group = _pack_frozen_group((kv_mod.linear, kv_mod.sconv.weight_proj))
                    if kv_group is not None:
                        setattr(kv_mod, PACKED_KV_DYN_ATTR, kv_group)
                        packed_kv += 1
            if type(module.o_proj.linear) is PeftLoraLinear and module.o_proj.linear.base_layer.weight.is_cuda:
                bw = module.o_proj.linear.base_layer.weight
                if bw.dtype in _PACKED_ATTN_DTYPES:
                    warm_o_shapes.add((bw.device, bw.dtype, bw.shape[1]))

        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate):
            if getattr(module, PACKED_FM_ATTR, None) is not None:
                packed_gates += 1
                continue
            fm_group = _pack_frozen_group(
                (module.forget_gate_proj, module.message_gate_proj),
                allowed_dtypes=_PACKED_GATE_DTYPES,
            )
            if fm_group is not None:
                setattr(module, PACKED_FM_ATTR, fm_group)
                packed_gates += 1

    for device, dtype, q_w in sorted(warm_o_shapes, key=str):
        warm_fused_mul_sigmoid_lora_kernels(device, dtype, q_w)

    total = packed_attn + packed_kv + packed_gates
    if total and is_global_main_process():
        logger.info(
            f"Packed Inkling 2 frozen projections: {packed_attn} attention, "
            f"{packed_kv} dynamic-KV, {packed_gates} message-gate group(s)"
        )
    return total


def unpack_inkling2_projections(model: nn.Module) -> int:
    """Restore independent contiguous storages for any packed Inkling 2 frozen base weights (safe before full-model
    serialization or ``merge_and_unload``). Idempotent."""
    unpacked = 0
    for module in model.modules():
        for attr in (PACKED_Q6_ATTR, PACKED_Q4_ATTR, PACKED_KV_DYN_ATTR, PACKED_FM_ATTR):
            group: PackedProjectionGroup | None = getattr(module, attr, None)
            if group is None:
                continue
            for param, exp_ptr in zip(group.expected_params, group.expected_ptrs, strict=True):
                if param.data_ptr() == exp_ptr:
                    param.data = param.detach().clone()
            delattr(module, attr)
            unpacked += 1
    return unpacked
