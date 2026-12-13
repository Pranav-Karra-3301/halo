"""The gradient-checkpointing plan: which text decoder layers a run checkpoints, chosen from one fully checkpointed
step. Policies replay the same forward, so losses and gradients match full checkpointing on deterministic kernels."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

RUN_PLAN_VERSION = 1
CHECKPOINTING_OFF = 0
# Device share a prediction may fill. Dropless EP routing moves the hot rank's receive count from step to
# step, so an EP group plans with more headroom than its measured step showed.
DENSE_BUDGET_FRACTION = 0.85
SINGLE_GPU_ADAPTIVE_BUDGET_FRACTION = 0.95
EP_BUDGET_FRACTION = 0.75
# Cap bounded-row activation extrapolation so a short measured step never over-extrapolates quadratic workspace.
MAX_BOUNDED_ROW_SCALE_RATIO = 4.0
PASS_POLICY_STATE_ATTR = "_halo_gc_pass_policy_state"
_PASS_POLICY_STATE_ATTR = PASS_POLICY_STATE_ATTR
PLAN_OFF_REMEDY = (
    "Set gradient_checkpointing_plan: off (with gradient_checkpointing_kwargs.every_n_layers for a fixed policy)"
)


@dataclass(frozen=True)
class StepMemory:
    """Bytes. ``head_phase_peak`` is the peak before the first backward recompute, ``backward_peak`` before the
    optimizer step; ``layer_recompute_bytes`` is what one layer's recompute leaves allocated (its uncheckpointed saved
    set) and ``non_torch_bytes`` the memory outside the allocator (CUDA context, DeepEP and NCCL buffers)."""

    peak: int
    head_phase_peak: int
    backward_peak: int
    layer_recompute_bytes: int
    layer_input_bytes: int
    reserved_peak: int
    non_torch_bytes: int


@dataclass(frozen=True)
class PlanContext:
    """The rank-uniform facts the refusal rules read, and the fingerprint a recorded plan is valid for."""

    num_layers: int
    gradient_checkpointing: bool
    every_n_layers_configured: bool
    offload: bool
    pp_size: int
    torch_compile: bool
    trains_on_generated_rollouts: bool
    auto_find_batch_size: bool
    packed_rows: bool
    multimodal_rows: bool
    ep_group_size: int
    looped_layers: bool
    fingerprint: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GradientCheckpointingPlan:
    every_n_layers: int
    fingerprint: dict[str, Any]
    finished: bool = False
    version: int = RUN_PLAN_VERSION


def refusal_reasons(ctx: PlanContext) -> list[str]:
    reasons = []
    if not ctx.gradient_checkpointing:
        reasons.append("gradient_checkpointing is off: there is no recompute to relax")
    if ctx.num_layers == 0:
        reasons.append(
            "the text decoder layers are not GradientCheckpointingLayer (the model checkpoints at the model level), "
            "so no per-layer policy applies"
        )
    if ctx.every_n_layers_configured:
        reasons.append("gradient_checkpointing_kwargs sets every_n_layers: an explicit policy is never overridden")
    if ctx.offload:
        reasons.append("activation offload holds the checkpoints on the host, so device readings do not price them")
    if ctx.pp_size > 1:
        reasons.append(
            "pipeline parallelism: a stage holds one activation set per in-flight microbatch, so one step's "
            "reading prices no schedule position, and the stage builder owns its checkpointing"
        )
    if ctx.torch_compile:
        reasons.append("torch_compile: flipping a layer's checkpointing retraces its graph on every rank")
    if ctx.trains_on_generated_rollouts:
        reasons.append(
            "the trainer re-enables checkpointing around each generation (TRL), which resets every layer's flag"
        )
    if ctx.auto_find_batch_size:
        reasons.append(
            "auto_find_batch_size answers an OOM by halving the batch mid-run, under a plan measured for the full one"
        )
    if not ctx.packed_rows:
        reasons.append(
            "the collator does not pack the rows, so micro-batches vary in token count and the measured step need "
            "not be the largest (SFT packs them under packing: true or from a corpus pre-processed packed)"
        )
    if ctx.multimodal_rows:
        reasons.append("multimodal rows: vision activations do not scale with the measured text shape")
    if ctx.looped_layers:
        reasons.append(
            "the model loops some of its layers (Inkling-2-Mini): an unchecked looped layer keeps one activation set "
            "per pass, where the plan prices one per layer"
        )
    return reasons


def reject_unplannable_run(ctx: PlanContext) -> None:
    reasons = refusal_reasons(ctx)
    if reasons:
        raise ValueError(
            f"gradient_checkpointing_plan: auto is refused for this run: {'; '.join(reasons)}. {PLAN_OFF_REMEDY}, "
            "or change what a reason names."
        )


def checkpointed_layer_count(num_layers: int, every_n_layers: int) -> int:
    """Under transformers' ``index % k == 0`` rule; 0 for off."""
    if every_n_layers == CHECKPOINTING_OFF:
        return 0
    return -(-num_layers // every_n_layers)


def predict_peak(step: StepMemory, num_layers: int, every_n_layers: int) -> int:
    """A layer that stops being checkpointed holds ``layer_recompute_bytes - layer_input_bytes`` more through the
    forward and the backward, and with no layer checkpointed the backward loses its recompute; the optimizer phase,
    after the activations are freed, is the same under every policy."""
    checkpointed = checkpointed_layer_count(num_layers, every_n_layers)
    extra = (num_layers - checkpointed) * (step.layer_recompute_bytes - step.layer_input_bytes)
    head_phase = step.head_phase_peak + extra
    backward = step.backward_peak + extra - (step.layer_recompute_bytes if checkpointed == 0 else 0)
    return max(head_phase, backward, step.peak)


def candidate_policies(num_layers: int) -> list[int]:
    """From least to most recompute. Every step checkpoints more layers than the last, so a restart whose floor rises
    one step (:func:`recompute_floor_index`) always moves activations into recompute."""
    policies, checkpointed = [CHECKPOINTING_OFF], 0
    for k in (8, 4, 3, 2):
        count = checkpointed_layer_count(num_layers, k)
        if k <= num_layers and count > checkpointed:
            policies.append(k)
            checkpointed = count
    return [*policies, 1]


def plan_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The budget fraction net of the memory outside the allocator, scaled by the measured allocated-to-reserved ratio,
    since the device holds what the allocator reserves, fragmentation included."""
    fraction = EP_BUDGET_FRACTION if ep_group_size > 1 else DENSE_BUDGET_FRACTION
    device_share = int(total_device_bytes * fraction) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def adaptive_single_gpu_budget_bytes(step: StepMemory, total_device_bytes: int) -> int:
    """Single-GPU budget for :class:`AdaptiveSingleGpuCheckpointingCallback` (no cross-rank routing skew)."""
    device_share = int(total_device_bytes * SINGLE_GPU_ADAPTIVE_BUDGET_FRACTION) - step.non_torch_bytes
    return device_share * step.peak // max(step.reserved_peak, step.peak)


def resolve_policy(step: StepMemory, num_layers: int, budget_bytes: int, floor_index: int = 0) -> tuple[int, int]:
    """The least-recompute policy from ``floor_index`` on whose predicted peak fits, with that prediction."""
    for k in candidate_policies(num_layers)[floor_index:]:
        predicted = predict_peak(step, num_layers, k)
        if predicted <= budget_bytes or k == 1:
            return k, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def predict_call_prefix_peak(
    step: StepMemory,
    call_recompute_bytes: tuple[int, ...],
    call_input_bytes: tuple[int, ...],
    checkpointed_calls: int,
) -> int:
    """Peak allocated bytes when forward calls ``0..checkpointed_calls - 1`` stay checkpointed and trailing calls
    ``checkpointed_calls..N - 1`` run uncheckpointed. Works for both standard (``N == num_layers``) and looped
    backbones (e.g. Inkling-2-Mini's 48 calls across 24 physical layers)."""
    total_calls = len(call_recompute_bytes)
    clamped = min(max(checkpointed_calls, 0), total_calls)
    extra = sum(
        max(call_recompute_bytes[i] - call_input_bytes[i], 0) for i in range(clamped, total_calls)
    )
    head_phase = step.head_phase_peak + extra
    relaxed = total_calls - clamped
    recompute_credit = call_recompute_bytes[-1] if (relaxed > 0 and total_calls > 0) else 0
    backward = step.backward_peak + extra - recompute_credit
    return max(head_phase, backward, step.peak)


def resolve_call_prefix_checkpoint_count(
    step: StepMemory,
    call_recompute_bytes: tuple[int, ...],
    call_input_bytes: tuple[int, ...],
    budget_bytes: int,
) -> tuple[int, int]:
    """Fewest checkpointed leading calls ``M`` in ``0..len(call_recompute_bytes)`` whose predicted peak fits."""
    total_calls = len(call_recompute_bytes)
    for checkpointed in range(total_calls + 1):
        predicted = predict_call_prefix_peak(step, call_recompute_bytes, call_input_bytes, checkpointed)
        if predicted <= budget_bytes or checkpointed == total_calls:
            return checkpointed, predicted
    raise AssertionError("unreachable: full checkpointing is always a candidate")


def _call_tier_extras(
    call_full_bytes: tuple[int, ...],
    call_mlp_bytes: tuple[int, ...],
    call_input_bytes: tuple[int, ...],
    call_mlp_io_bytes: tuple[int, ...],
) -> tuple[list[int], list[int]]:
    full_extra: list[int] = []
    moe_only_extra: list[int] = []
    for full_b, mlp_b, inp_b, mlp_io_b in zip(
        call_full_bytes, call_mlp_bytes, call_input_bytes, call_mlp_io_bytes, strict=True
    ):
        f_ext = max(full_b - inp_b, 0)
        saved_by_moe_gc = max(mlp_b - mlp_io_b, 0)
        m_ext = max(f_ext - saved_by_moe_gc, 0)
        full_extra.append(f_ext)
        moe_only_extra.append(m_ext)
    return full_extra, moe_only_extra


def predict_two_tier_peak(
    step: StepMemory,
    call_full_bytes: tuple[int, ...],
    call_mlp_bytes: tuple[int, ...],
    call_input_bytes: tuple[int, ...],
    call_mlp_io_bytes: tuple[int, ...],
    full_calls: int,
    moe_only_calls: int,
) -> int:
    """Peak allocated bytes for a two-tier call policy: calls ``0..full_calls - 1`` checkpoint the whole layer,
    calls ``full_calls..full_calls + moe_only_calls - 1`` keep attention uncheckpointed and checkpoint only
    ``layer.mlp``, and trailing calls run completely uncheckpointed."""
    total_calls = len(call_full_bytes)
    if total_calls == 0:
        return step.peak
    f = min(max(full_calls, 0), total_calls)
    m = min(max(moe_only_calls, 0), total_calls - f)
    cut_none = f + m
    full_extra, moe_only_extra = _call_tier_extras(
        call_full_bytes, call_mlp_bytes, call_input_bytes, call_mlp_io_bytes
    )
    extra = sum(moe_only_extra[f:cut_none]) + sum(full_extra[cut_none:])
    head_phase = step.head_phase_peak + extra

    live = extra
    bwd_peak = step.backward_peak
    for k in range(total_calls - 1, -1, -1):
        if k >= cut_none:
            recompute_k = 0
            freed_k = full_extra[k]
        elif k >= f:
            recompute_k = call_mlp_bytes[k]
            freed_k = moe_only_extra[k]
        else:
            recompute_k = call_full_bytes[k]
            freed_k = 0
        peak_k = step.backward_peak + live - max(call_full_bytes[k] - recompute_k, 0)
        if peak_k > bwd_peak:
            bwd_peak = peak_k
        live -= freed_k
    return max(head_phase, bwd_peak, step.peak)


def resolve_two_tier_checkpoint_counts(
    step: StepMemory,
    call_full_bytes: tuple[int, ...],
    call_mlp_bytes: tuple[int, ...],
    call_input_bytes: tuple[int, ...],
    call_mlp_io_bytes: tuple[int, ...],
    budget_bytes: int,
) -> tuple[int, int, int]:
    """Resolve ``(full_calls, moe_only_calls, predicted_peak)`` minimizing full-layer checkpointing first (so
    attention stays uncheckpointed across all calls whenever possible), then minimizing ``moe_only`` checkpointing."""
    total_calls = len(call_full_bytes)
    for full_calls in range(total_calls + 1):
        moe_only = total_calls - full_calls
        predicted = predict_two_tier_peak(
            step, call_full_bytes, call_mlp_bytes, call_input_bytes, call_mlp_io_bytes, full_calls, moe_only
        )
        if predicted <= budget_bytes or full_calls == total_calls:
            if full_calls > 0:
                return full_calls, moe_only, predicted
            break

    # All calls fit with zero full-layer GC; now relax trailing moe_only calls to completely uncheckpointed.
    for moe_only in range(total_calls + 1):
        predicted = predict_two_tier_peak(
            step, call_full_bytes, call_mlp_bytes, call_input_bytes, call_mlp_io_bytes, 0, moe_only
        )
        if predicted <= budget_bytes or moe_only == total_calls:
            return 0, moe_only, predicted
    raise AssertionError("unreachable: moe_only == total_calls always terminates")


def scale_step_memory_to_max_tokens(
    step: StepMemory,
    *,
    base_allocated_bytes: int,
    measured_tokens: int,
    max_tokens: int,
    call_recompute_bytes: tuple[int, ...] = (),
) -> tuple[StepMemory, tuple[int, ...]] | None:
    """Conservatively scale only the dynamic activation delta above ``base_allocated_bytes`` (weights and optimizer
    state) from ``measured_tokens`` up to ``max_tokens``. Returns ``None`` when the measured step had no tokens or
    would require extrapolating beyond :data:`MAX_BOUNDED_ROW_SCALE_RATIO`."""
    if measured_tokens <= 0 or max_tokens <= 0:
        return None
    if max_tokens <= measured_tokens:
        return step, call_recompute_bytes
    ratio = max_tokens / measured_tokens
    if ratio > MAX_BOUNDED_ROW_SCALE_RATIO:
        return None
    base = min(max(base_allocated_bytes, 0), step.peak)

    def scale_peak(value: int) -> int:
        delta = max(value - base, 0)
        return max(value, base + math.ceil(delta * ratio))

    scaled_step = StepMemory(
        peak=scale_peak(step.peak),
        head_phase_peak=scale_peak(step.head_phase_peak),
        backward_peak=scale_peak(step.backward_peak),
        layer_recompute_bytes=math.ceil(step.layer_recompute_bytes * ratio),
        layer_input_bytes=step.layer_input_bytes,
        reserved_peak=scale_peak(step.reserved_peak),
        non_torch_bytes=step.non_torch_bytes,
    )
    scaled_calls = tuple(math.ceil(b * ratio) for b in call_recompute_bytes)
    return scaled_step, scaled_calls


def _checkpoint_is_non_reentrant(checkpoint_func: Any) -> bool:
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def has_active_sublayer_checkpointing(model: torch.nn.Module) -> bool:
    """True when any decoder layer currently wraps ``layer.mlp`` with selective sub-layer checkpointing."""
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None:
        return False
    state = getattr(backbone, _PASS_POLICY_STATE_ATTR, None)
    return bool(state is not None and len(state) >= 3 and state[1])


def restore_call_prefix_checkpointing_policy(model: torch.nn.Module) -> None:
    """Remove any per-pass or sub-layer checkpointing dispatchers installed on the decoder backbone."""
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None:
        return
    state = getattr(backbone, _PASS_POLICY_STATE_ATTR, None)
    if state is None:
        return
    orig_funcs, orig_mlp_forwards, hook_handle = state
    for layer, orig_fn in orig_funcs.items():
        layer._gradient_checkpointing_func = orig_fn
    for module, (had_instance_fwd, orig_mlp_fwd) in orig_mlp_forwards.items():
        if had_instance_fwd:
            module.forward = orig_mlp_fwd
        elif "forward" in module.__dict__:
            delattr(module, "forward")
    if hook_handle is not None:
        hook_handle.remove()
    delattr(backbone, _PASS_POLICY_STATE_ATTR)


def apply_two_tier_checkpointing_policy(
    model: torch.nn.Module,
    full_calls: int,
    moe_only_calls: int,
    call_layer_indices: tuple[int, ...],
) -> tuple[int, int]:
    """Apply a two-tier checkpointing policy across ``call_layer_indices``:
    - Calls ``0..full_calls - 1``: full-layer checkpointing.
    - Calls ``full_calls..full_calls + moe_only_calls - 1``: attention uncheckpointed, ``layer.mlp`` checkpointed.
    - Trailing calls: completely uncheckpointed (leaves bare flags and zero wrappers when ``full == moe_only == 0``)."""
    restore_call_prefix_checkpointing_policy(model)
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = plan_layers(model)
    if backbone is None or not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    total_calls = len(call_layer_indices)
    f = min(max(full_calls, 0), total_calls)
    m = min(max(moe_only_calls, 0), total_calls - f)
    if f == 0 and m == 0:
        for layer in layers:
            layer.gradient_checkpointing = False
        return 0, 0
    if f >= total_calls:
        for layer in layers:
            layer.gradient_checkpointing = True
        return total_calls, 0

    # Per-call mode per physical layer: 2 = full, 1 = moe_only, 0 = none.
    per_layer_modes: list[list[int]] = [[] for _ in layers]
    cut_none = f + m
    for call_pos, layer_idx in enumerate(call_layer_indices):
        if 0 <= layer_idx < len(layers):
            if call_pos < f:
                per_layer_modes[layer_idx].append(2)
            elif call_pos < cut_none:
                per_layer_modes[layer_idx].append(1)
            else:
                per_layer_modes[layer_idx].append(0)

    orig_funcs: dict[GradientCheckpointingLayer, Any] = {}
    orig_mlp_forwards: dict[torch.nn.Module, tuple[bool, Any]] = {}
    cursors: list[list[int]] = []

    for layer, modes in zip(layers, per_layer_modes, strict=True):
        if not modes:
            layer.gradient_checkpointing = False
            continue
        has_full = any(mode == 2 for mode in modes)
        all_full = all(mode == 2 for mode in modes)
        has_moe = any(mode == 1 for mode in modes)
        orig_gc = layer._gradient_checkpointing_func

        if all_full:
            layer.gradient_checkpointing = True
            continue
        if not has_full:
            layer.gradient_checkpointing = False
        else:
            layer.gradient_checkpointing = True
            orig_funcs[layer] = orig_gc
            layer_cursor = [0]
            cursors.append(layer_cursor)
            full_flags = tuple(mode == 2 for mode in modes)

            @functools.wraps(orig_gc)
            def _pass_dispatch(
                function,
                *args,
                _orig=orig_gc,
                _flags=full_flags,
                _cursor=layer_cursor,
                **kwargs,
            ):
                idx = _cursor[0]
                _cursor[0] = idx + 1
                if idx < len(_flags) and _flags[idx]:
                    return _orig(function, *args, **kwargs)
                return function(*args, **kwargs)

            layer._gradient_checkpointing_func = _pass_dispatch

        if has_moe:
            module = getattr(layer, "mlp", None)
            if isinstance(module, torch.nn.Module) and orig_gc is not None and getattr(orig_gc, "_ep_scoped", False):
                had_instance_fwd = "forward" in module.__dict__
                orig_mlp_fwd = module.forward
                orig_mlp_forwards[module] = (had_instance_fwd, orig_mlp_fwd)
                mlp_cursor = [0]
                cursors.append(mlp_cursor)
                mode_tuple = tuple(modes)
                non_reentrant = _checkpoint_is_non_reentrant(orig_gc)

                @functools.wraps(orig_mlp_fwd)
                def _mlp_pass_dispatch(
                    *args,
                    _layer=layer,
                    _orig_gc=orig_gc,
                    _orig_mlp=orig_mlp_fwd,
                    _modes=mode_tuple,
                    _cursor=mlp_cursor,
                    _non_reentrant=non_reentrant,
                    **kwargs,
                ):
                    if not _layer.training or in_backward_pass():
                        return _orig_mlp(*args, **kwargs)
                    scope = active_recompute_scope()
                    grad_active = torch.is_grad_enabled() or (
                        scope is not None and scope.grad_enabled and not scope.is_recompute
                    )
                    if not grad_active:
                        return _orig_mlp(*args, **kwargs)
                    idx = _cursor[0]
                    _cursor[0] = idx + 1
                    if (
                        idx < len(_modes)
                        and _modes[idx] == 1
                        and (
                            _non_reentrant
                            or (not kwargs and any(isinstance(a, torch.Tensor) and a.requires_grad for a in args))
                        )
                    ):
                        return _orig_gc(_orig_mlp, *args, **kwargs)
                    return _orig_mlp(*args, **kwargs)

                module.forward = _mlp_pass_dispatch

    if orig_funcs or orig_mlp_forwards:
        def _reset_cursors(_module, _args):
            if not in_backward_pass():
                for c in cursors:
                    c[0] = 0

        hook_handle = backbone.register_forward_pre_hook(_reset_cursors)
        setattr(backbone, _PASS_POLICY_STATE_ATTR, (orig_funcs, orig_mlp_forwards, hook_handle))
    return f, m


def apply_call_prefix_checkpointing_policy(
    model: torch.nn.Module, checkpointed_calls: int, call_layer_indices: tuple[int, ...]
) -> int:
    """Checkpoint the first ``checkpointed_calls`` forward calls in ``call_layer_indices`` and relax trailing calls."""
    full_applied, _ = apply_two_tier_checkpointing_policy(model, checkpointed_calls, 0, call_layer_indices)
    return full_applied


def fingerprint_mismatches(saved: dict[str, Any], live: dict[str, Any]) -> list[str]:
    return [
        f"{key}: saved={saved.get(key, '<absent>')!r} live={live.get(key, '<absent>')!r}"
        for key in sorted(set(saved) | set(live))
        if saved.get(key) != live.get(key)
    ]


def recompute_floor_index(
    record: GradientCheckpointingPlan | None, fingerprint: dict[str, Any], num_layers: int
) -> int:
    """One step more recompute than a plan the previous run ended before finishing on (an OOM, a crash or a
    preemption), so a plan never replays into the same OOM. 0 without a record for these inputs or a finished run."""
    if record is None or record.finished or fingerprint_mismatches(record.fingerprint, fingerprint):
        return 0
    policies = candidate_policies(num_layers)
    if record.every_n_layers not in policies:
        raise ValueError(
            f"The checkpointing plan record names every_n_layers={record.every_n_layers}, not one of the policies "
            f"{policies} the plan chooses from for {num_layers} layers."
        )
    return min(policies.index(record.every_n_layers) + 1, len(policies) - 1)


def plan_layers(model: torch.nn.Module) -> list[GradientCheckpointingLayer]:
    """The text decoder list, or none when its layers are not all ``GradientCheckpointingLayer``. A multimodal
    checkpoint's vision blocks keep their flags, as a text run never calls them."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    return layers if all(isinstance(layer, GradientCheckpointingLayer) for layer in layers) else []


def apply_checkpointing_policy(model: torch.nn.Module, every_n_layers: int) -> int:
    """Only the flags move, as ``gradient_checkpointing_disable``/``enable`` would replace the installed scoped
    checkpoint function. Returns the count checkpointed."""
    layers = plan_layers(model)
    if not layers:
        raise RuntimeError(
            f"{type(model).__name__} has no text decoder GradientCheckpointingLayer to set a policy on."
        )
    for index, layer in enumerate(layers):
        layer.gradient_checkpointing = every_n_layers != CHECKPOINTING_OFF and index % every_n_layers == 0
    return sum(layer.gradient_checkpointing for layer in layers)
