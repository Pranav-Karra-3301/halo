"""Single-GPU static-shape CUDA Graph capture and replay for dense causal-LM backbones (forward + backward),
auto-guarded against checkpointed layers, hooks, dynamic masks, and tight memory."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.env import env_flag
from halo.kernels.lora_linear import fused_lora_linear_enabled
from halo.models.gradient_checkpointing_plan import RECOMPUTE_GU_ATTR
from halo.models.introspection.module_tree import decoder_layers
from halo.models.lora_fast_linear import is_fast_lora_installed
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_CUDA_GRAPH_BACKBONE_ENABLED = env_flag("HALO_CUDA_GRAPH_BACKBONE", True)

# Minimum free device headroom (above current live tensors) required to keep a captured activation graph pool.
_MIN_CAPTURE_HEADROOM_BYTES = 4 * 1024**3
# Cap captured activation pools at 10% of device VRAM: captures small launch-bound shapes without bloating large runs.
_MAX_CAPTURE_VRAM_FRACTION = 0.10
_DEFAULT_MAX_CAPTURES = 2
_ALLOWED_BACKBONE_KEYS = frozenset({"input_ids", "attention_mask", "use_cache"})
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)


def cuda_graph_backbone_enabled() -> bool:
    return _CUDA_GRAPH_BACKBONE_ENABLED


def exceeds_vram_capture_cap(dynamic_bytes: int, total_device_bytes: int) -> bool:
    """True when one eager forward's dynamic activation footprint exceeds the private graph-pool VRAM budget."""
    if dynamic_bytes <= 0 or total_device_bytes <= 0:
        return False
    return dynamic_bytes > int(total_device_bytes * _MAX_CAPTURE_VRAM_FRACTION)


@dataclass
class _CapturedBackbone:
    key: tuple
    trainable_params: tuple[nn.Parameter, ...]
    frozen_params: tuple[nn.Parameter, ...]
    param_ptrs: tuple[int, ...]
    peft_modules: tuple[PeftLoraLinear, ...]
    peft_states: tuple[tuple, ...]
    peft_fast_attrs: bool
    static_input_ids: torch.Tensor
    static_hidden: torch.Tensor
    static_grad_hidden: torch.Tensor
    static_param_grads: tuple[torch.Tensor | None, ...]
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    pool: object


class _GraphedBackboneFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        captured: _CapturedBackbone,
        input_ids: torch.Tensor,
        *trainable_params: torch.Tensor,
    ) -> torch.Tensor:
        for p, g in zip(trainable_params, captured.static_param_grads, strict=True):
            if g is not None and p.grad is g:
                p.grad = g.clone()
        captured.static_input_ids.copy_(input_ids)
        captured.fwd_graph.replay()
        ctx.captured = captured
        return captured.static_hidden.view_as(captured.static_hidden)

    @staticmethod
    def backward(ctx, grad_hidden: torch.Tensor):
        captured: _CapturedBackbone = ctx.captured
        if grad_hidden.data_ptr() != captured.static_grad_hidden.data_ptr():
            captured.static_grad_hidden.copy_(grad_hidden)
        captured.bwd_graph.replay()
        return (None, None, *captured.static_param_grads)


def _has_checkpointed_layer(backbone: nn.Module) -> bool:
    layers = decoder_layers(backbone)
    if layers is None:
        return True
    return any(
        bool(getattr(layer, "gradient_checkpointing", False)) or bool(getattr(layer, RECOMPUTE_GU_ATTR, False))
        for layer in layers
    )


_ALLOWED_EMBED_HOOK_NAMES = frozenset({"make_inputs_require_grad", "make_inputs_require_grads"})


def _has_active_dropout(backbone: nn.Module) -> bool:
    """True when any active training-mode dropout outside our stateless Triton Philox LoRA path exists in ``backbone``.

    Fast-LoRA dropouts run via stateless device-counter Philox kernels that never touch PyTorch's ``CUDAGeneratorImpl``
    and are therefore 100% CUDA-graph-safe; any other active ``nn.Dropout`` or ``attention_dropout`` still skips capture.
    """
    philox_dropouts: set[int] = set()
    if fused_lora_linear_enabled():
        for module in backbone.modules():
            if type(module) is PeftLoraLinear and is_fast_lora_installed(module):
                for drop_mod in module.lora_dropout.values():
                    philox_dropouts.add(id(drop_mod))
    for module in backbone.modules():
        if not module.training:
            continue
        if isinstance(module, nn.Dropout) and module.p > 0.0 and id(module) not in philox_dropouts:
            return True
        if getattr(module, "attention_dropout", 0.0) > 0.0:
            return True
    return False


def _has_blocking_hooks(backbone: nn.Module) -> bool:
    """Allow PEFT/Transformers ``make_inputs_require_grad[s]`` hooks on the input embedding; reject any other hook."""
    embed = getattr(backbone, "embed_tokens", None)
    for module in backbone.modules():
        if module._backward_hooks or module._backward_pre_hooks or module._forward_pre_hooks:
            return True
        if module._forward_hooks:
            if module is not embed:
                return True
            if any(
                getattr(hook, "__name__", "") not in _ALLOWED_EMBED_HOOK_NAMES
                for hook in module._forward_hooks.values()
            ):
                return True
    return False


def _is_eligible_backbone_inputs(backbone_inputs: dict, *, all_attended: bool) -> torch.Tensor | None:
    if not set(backbone_inputs) <= _ALLOWED_BACKBONE_KEYS:
        return None
    if backbone_inputs.get("use_cache"):
        return None
    mask = backbone_inputs.get("attention_mask")
    if mask is not None and not all_attended:
        return None
    input_ids = backbone_inputs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or not input_ids.is_cuda or input_ids.ndim != 2:
        return None
    return input_ids


class BackboneCudaGraphRunner:
    """Captures and replays one static-shape ``(fwd_graph, bwd_graph)`` pair for a single-GPU uncheckpointed backbone.

    Wait ``warmup_steps_after_ready`` eager steps after all layers are uncheckpointed so allocator blocks and lazy
    kernels settle, then capture on a side stream without mutating model weights or ``.grad`` attributes (fast-LoRA
    dropout uses a captured device Philox counter, leaving PyTorch's CUDA RNG untouched). Any OOM or capture failure
    permanently disables capture for that shape key and falls back transparently to eager execution.
    """

    def __init__(self, *, warmup_steps_after_ready: int = 1, max_captures: int = _DEFAULT_MAX_CAPTURES):
        self._warmup_steps_after_ready = warmup_steps_after_ready
        self._max_captures = max_captures
        self._captured: _CapturedBackbone | None = None
        self._last_shape_key: tuple | None = None
        self._consecutive_count: int = 0
        self._capture_count: int = 0
        self._permanently_disabled: bool = False
        self._disabled_keys: set[tuple] = set()
        self._last_dynamic_bytes: dict[tuple, int] = {}

    def invalidate(self) -> None:
        self._captured = None
        self._last_shape_key = None
        self._consecutive_count = 0

    def _shape_key(self, backbone: nn.Module, input_ids: torch.Tensor) -> tuple:
        return (id(backbone), tuple(input_ids.shape), input_ids.dtype, input_ids.device)

    def _peft_adapter_snapshot(
        self, backbone: nn.Module
    ) -> tuple[tuple[PeftLoraLinear, ...], tuple[tuple, ...], bool]:
        mods = tuple(m for m in backbone.modules() if type(m) is PeftLoraLinear)
        fast = all(
            hasattr(m, "_disable_adapters") and hasattr(m, "merged_adapters") and hasattr(m, "_active_adapter")
            for m in mods
        )
        if fast:
            states: tuple[tuple, ...] = tuple(
                (
                    m._disable_adapters,
                    list(m.merged_adapters),
                    list(m._active_adapter) if isinstance(m._active_adapter, list) else m._active_adapter,
                )
                for m in mods
            )
        else:
            states = tuple((bool(m.disable_adapters), bool(m.merged), tuple(m.active_adapters)) for m in mods)
        return mods, states, fast

    def _params_match(self, backbone: nn.Module, captured: _CapturedBackbone) -> bool:
        for p, ptr in zip(captured.trainable_params, captured.param_ptrs, strict=True):
            if not p.requires_grad or p.data_ptr() != ptr:
                return False
        for p in captured.frozen_params:
            if p.requires_grad:
                return False
        if captured.peft_fast_attrs:
            for m, (dis, mg, act) in zip(captured.peft_modules, captured.peft_states, strict=True):
                if m._disable_adapters != dis or m.merged_adapters != mg or m._active_adapter != act:
                    return False
            return True
        return all(
            (bool(m.disable_adapters), bool(m.merged), tuple(m.active_adapters)) == st
            for m, st in zip(captured.peft_modules, captured.peft_states, strict=True)
        )

    def _try_capture(
        self,
        key: tuple,
        backbone: nn.Module,
        input_ids: torch.Tensor,
        autocast_factory: Callable[[], AbstractContextManager],
    ) -> _CapturedBackbone | None:
        device = input_ids.device
        all_params = tuple(backbone.parameters())
        trainable = tuple(p for p in all_params if p.requires_grad)
        frozen = tuple(p for p in all_params if not p.requires_grad)
        if not trainable or any(
            type(p) not in _PLAIN_TENSOR_TYPES or not p.is_cuda or not p.is_contiguous() for p in trainable
        ):
            self._disabled_keys.add(key)
            return None
        if _has_blocking_hooks(backbone) or _has_active_dropout(backbone):
            self._disabled_keys.add(key)
            return None

        dynamic_bytes = self._last_dynamic_bytes.get(key, 0)
        total_bytes = torch.cuda.get_device_properties(device).total_memory
        if exceeds_vram_capture_cap(dynamic_bytes, total_bytes):
            self._disabled_keys.add(key)
            if is_global_main_process():
                gib = 2**30
                cap_gib = int(total_bytes * _MAX_CAPTURE_VRAM_FRACTION) / gib
                logger.info(
                    f"Skipping backbone CUDA Graph capture for {tuple(input_ids.shape)}: "
                    f"activation footprint {dynamic_bytes / gib:.1f} GiB > "
                    f"{_MAX_CAPTURE_VRAM_FRACTION:.0%} VRAM cap ({cap_gib:.1f} GiB)"
                )
            return None

        # Release any previously captured graph and uncollected autograd graphs before measuring free VRAM.
        self._captured = None
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        needed = int(dynamic_bytes * 1.25) + _MIN_CAPTURE_HEADROOM_BYTES
        if needed > free_bytes:
            self._disabled_keys.add(key)
            if is_global_main_process():
                gib = 2**30
                logger.info(
                    f"Skipping backbone CUDA Graph capture for {tuple(input_ids.shape)}: "
                    f"free {free_bytes / gib:.1f} GiB < required {needed / gib:.1f} GiB"
                )
            return None

        try:
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                static_input_ids = input_ids.detach().clone()
                kw = {"input_ids": static_input_ids, "use_cache": False}

                # One eager warmup pass on capture_stream initializes cuBLAS/Triton stream handles before capture.
                with autocast_factory():
                    warm_hidden = backbone(**kw).last_hidden_state
                warm_grad = torch.zeros_like(warm_hidden)
                warm_param_grads = torch.autograd.grad((warm_hidden,), trainable, (warm_grad,), allow_unused=True)
                del warm_hidden, warm_grad, warm_param_grads
                capture_stream.synchronize()

                pool = torch.cuda.graph_pool_handle()
                fwd_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream), autocast_factory():
                    static_hidden = backbone(**kw).last_hidden_state

                static_grad_hidden = torch.zeros_like(static_hidden)
                bwd_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream):
                    static_param_grads = torch.autograd.grad(
                        (static_hidden,), trainable, (static_grad_hidden,), allow_unused=True
                    )

            torch.cuda.current_stream(device).wait_stream(capture_stream)
            peft_modules, peft_states, peft_fast_attrs = self._peft_adapter_snapshot(backbone)
            captured = _CapturedBackbone(
                key=key,
                trainable_params=trainable,
                frozen_params=frozen,
                param_ptrs=tuple(p.data_ptr() for p in trainable),
                peft_modules=peft_modules,
                peft_states=peft_states,
                peft_fast_attrs=peft_fast_attrs,
                static_input_ids=static_input_ids,
                static_hidden=static_hidden.detach(),
                static_grad_hidden=static_grad_hidden,
                static_param_grads=tuple(g.detach() if g is not None else None for g in static_param_grads),
                fwd_graph=fwd_graph,
                bwd_graph=bwd_graph,
                pool=pool,
            )
            if is_global_main_process():
                logger.info(
                    f"Captured backbone CUDA Graph for shape {tuple(input_ids.shape)} "
                    f"({len(trainable)} trainable params)"
                )
            return captured
        except Exception as exc:
            self._disabled_keys.add(key)
            torch.cuda.empty_cache()
            if is_global_main_process():
                logger.warning(
                    f"Backbone CUDA Graph capture skipped for {tuple(input_ids.shape)} ({type(exc).__name__}: {exc}); "
                    "falling back to eager."
                )
            return None

    def maybe_forward(
        self,
        backbone: nn.Module,
        backbone_inputs: dict,
        *,
        all_attended: bool,
        gc_settled: bool,
        autocast_factory: Callable[[], AbstractContextManager],
    ) -> torch.Tensor | None:
        """Return ``last_hidden_state`` replayed from CUDA Graph when eligible, else ``None`` (caller runs eager)."""
        if (
            self._permanently_disabled
            or not cuda_graph_backbone_enabled()
            or not gc_settled
            or not backbone.training
            or not torch.is_grad_enabled()
            or _has_checkpointed_layer(backbone)
        ):
            return None

        input_ids = _is_eligible_backbone_inputs(backbone_inputs, all_attended=all_attended)
        if input_ids is None:
            self._last_shape_key = None
            self._consecutive_count = 0
            return None
        key = self._shape_key(backbone, input_ids)
        if key in self._disabled_keys:
            self._last_shape_key = key
            self._consecutive_count = 0
            return None

        captured = self._captured
        if captured is not None and captured.key == key and self._params_match(backbone, captured):
            self._last_shape_key = key
            self._consecutive_count += 1
            return _GraphedBackboneFn.apply(captured, input_ids, *captured.trainable_params)

        if key == self._last_shape_key:
            self._consecutive_count += 1
        else:
            self._last_shape_key = key
            self._consecutive_count = 1

        if self._consecutive_count <= self._warmup_steps_after_ready:
            return None

        if self._capture_count >= self._max_captures:
            self._permanently_disabled = True
            self._captured = None
            if is_global_main_process():
                logger.info(
                    f"Disabling backbone CUDA Graph capture after {self._capture_count} captures "
                    "due to changing batch shapes; continuing in eager mode."
                )
            return None

        captured = self._try_capture(key, backbone, input_ids, autocast_factory)
        if captured is None:
            return None
        self._capture_count += 1
        self._captured = captured
        return _GraphedBackboneFn.apply(captured, input_ids, *captured.trainable_params)

    def record_eager_dynamic_bytes(
        self, backbone: nn.Module, backbone_inputs: dict, dynamic_bytes: int, *, all_attended: bool
    ) -> None:
        input_ids = _is_eligible_backbone_inputs(backbone_inputs, all_attended=all_attended)
        if input_ids is None or dynamic_bytes <= 0:
            return
        key = self._shape_key(backbone, input_ids)
        self._last_dynamic_bytes[key] = max(self._last_dynamic_bytes.get(key, 0), dynamic_bytes)
