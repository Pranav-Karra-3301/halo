"""Dual forward/backward CUDA Graph capture for uncheckpointed single-GPU decoder backbones with static input shapes,
zero active dropout, and pre-cached positional metadata. Falls back transparently to eager on any ineligible step or
capture failure."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.modeling_outputs import BaseModelOutputWithPast

from halo.env import env_flag
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing_plan import (
    PASS_POLICY_STATE_ATTR,
    plan_layers,
)
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_INKLING2_BACKBONE_CLASSES = (
    inkling2_modeling.Inkling2Model,
    inkling2_modeling.Inkling2TextModel,
    inkling2_loop_modeling.Inkling2LoopModel,
    inkling2_loop_modeling.Inkling2LoopTextModel,
)
_ALLOWED_KWARGS = frozenset({"input_ids", "attention_mask", "position_ids", "use_cache"})
_MAX_GRAPH_TOKENS = 16384
_MIN_FREE_HEADROOM_BYTES = 8 * (1024**3)
_MAX_CACHED_SHAPES = 2
_MAX_STATIC_POS_ENTRIES = 16


def cuda_graph_backbone_enabled() -> bool:
    return env_flag("HALO_CUDA_GRAPH_BACKBONE", True)


@dataclass
class _CapturedBackbone:
    fwd_graph: torch.cuda.CUDAGraph
    bwd_graph: torch.cuda.CUDAGraph
    pool: Any
    static_input_ids: torch.Tensor
    static_pos_ids: torch.Tensor
    static_hidden: torch.Tensor
    static_grad_hidden: torch.Tensor
    trainable_params: tuple[nn.Parameter, ...]
    static_param_grads: tuple[torch.Tensor | None, ...]
    param_bindings: tuple[tuple[dict[str, nn.Parameter | None], str, nn.Parameter, int], ...]
    lora_states: tuple[tuple[PeftLoraLinear, bool, bool, tuple[str, ...], dict[str, Any]], ...]
    lora_fast_attrs: bool
    lora_fast_states: tuple[tuple[PeftLoraLinear, Any, list, Any, dict[str, Any]], ...]
    watched_embed_modules: tuple[nn.Module, ...]
    watched_hook_dicts: tuple[dict[Any, Any], ...]
    watched_module_dicts: tuple[dict[str, Any], ...]
    watched_moe_modules: tuple[nn.Module, ...]
    ac_enabled: bool
    ac_dtype: torch.dtype
    module_layouts: tuple[tuple[dict[str, Any], str, dict, int], ...] = ()
    empty_params: tuple[tuple[dict[str, nn.Parameter | None], str], ...] = ()
    frozen_params: tuple[nn.Parameter, ...] = ()
    empty_buffers: tuple[tuple[dict[str, torch.Tensor | None], str], ...] = ()
    child_bindings: tuple[tuple[dict[str, nn.Module | None], str, nn.Module | None], ...] = ()
    buffer_bindings: tuple[
        tuple[dict[str, torch.Tensor | None], str, torch.Tensor, int, torch.Size, tuple[int, ...]], ...
    ] = ()


class _CapturedBackboneFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, captured: _CapturedBackbone, input_ids: torch.Tensor, *trainable_params: torch.Tensor):
        # Preserve any accumulated p.grad aliasing static_param_grads before fwd_graph.replay() reuses pool memory.
        if trainable_params and (
            trainable_params[0].grad is not None or any(p.grad is not None for p in trainable_params)
        ):
            for p, g in zip(trainable_params, captured.static_param_grads, strict=True):
                if g is not None and p.grad is g:
                    p.grad = g.clone()
        captured.static_input_ids.copy_(input_ids)
        captured.fwd_graph.replay()
        ctx.captured = captured
        ctx.trainable_params = trainable_params
        return captured.static_hidden.detach()

    @staticmethod
    def backward(ctx, grad_hidden: torch.Tensor):
        captured: _CapturedBackbone = ctx.captured
        grads = captured.static_param_grads
        if grad_hidden.data_ptr() != captured.static_grad_hidden.data_ptr():
            captured.static_grad_hidden.copy_(grad_hidden)
        captured.bwd_graph.replay()
        return (None, None, *grads)


_ALLOWED_EMBED_HOOK_NAMES = frozenset({"make_inputs_require_grad", "make_inputs_require_grads"})


def _has_disqualifying_hooks(module: nn.Module, *, allow_input_req_grad: bool = False) -> bool:
    if (
        hasattr(module, "_hf_hook")
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    ):
        return True
    if not module._forward_hooks:
        return False
    if allow_input_req_grad:
        return any(
            getattr(fn, "__name__", "") not in _ALLOWED_EMBED_HOOK_NAMES for fn in module._forward_hooks.values()
        )
    return True


def _allowed_embed_modules(root: nn.Module) -> set[int]:
    text_backbone = getattr(root, "language_model", root)
    allowed_embeds: set[int] = set()
    for owner in (root, text_backbone):
        if hasattr(owner, "get_input_embeddings"):
            emb = owner.get_input_embeddings()
            if isinstance(emb, nn.Module):
                allowed_embeds.add(id(emb))
        emb_attr = getattr(owner, "embed_tokens", None)
        if isinstance(emb_attr, nn.Module):
            allowed_embeds.add(id(emb_attr))
    return allowed_embeds


def _has_any_hooks(root: nn.Module) -> bool:
    allowed_embeds = _allowed_embed_modules(root)
    return any(
        _has_disqualifying_hooks(mod, allow_input_req_grad=(id(mod) in allowed_embeds)) for mod in root.modules()
    )


def _has_dynamic_balancing(root: nn.Module) -> bool:
    return any(
        getattr(mod, BALANCING_BIASES_ATTR, None) is not None
        or isinstance(getattr(mod, "expert_load_counter", None), torch.Tensor)
        for mod in root.modules()
    )


def _snapshot_lora_states(
    root: nn.Module,
) -> tuple[
    tuple[tuple[PeftLoraLinear, bool, bool, tuple[str, ...], dict[str, Any]], ...],
    bool,
    tuple[tuple[PeftLoraLinear, Any, list, Any, dict[str, Any]], ...],
]:
    mods = tuple(mod for mod in root.modules() if type(mod) is PeftLoraLinear)
    states = tuple(
        (mod, bool(mod.disable_adapters), bool(mod.merged), tuple(mod.active_adapters), dict(mod.scaling))
        for mod in mods
    )
    fast = all(
        hasattr(m, "_disable_adapters") and hasattr(m, "merged_adapters") and hasattr(m, "_active_adapter")
        for m in mods
    )
    fast_states = (
        tuple(
            (
                m,
                m._disable_adapters,
                list(m.merged_adapters),
                list(m._active_adapter) if isinstance(m._active_adapter, list) else m._active_adapter,
                dict(m.scaling),
            )
            for m in mods
        )
        if fast
        else ()
    )
    return states, fast, fast_states


def _lora_states_valid(captured: _CapturedBackbone) -> bool:
    if captured.lora_fast_attrs:
        return all(
            mod._disable_adapters == dis
            and mod.merged_adapters == mrg
            and mod._active_adapter == active
            and mod.scaling == scaling
            for mod, dis, mrg, active, scaling in captured.lora_fast_states
        )
    return all(
        bool(mod.disable_adapters) == dis
        and bool(mod.merged) == mrg
        and tuple(mod.active_adapters) == active
        and mod.scaling == scaling
        for mod, dis, mrg, active, scaling in captured.lora_states
    )


def _has_active_dropout(backbone: nn.Module) -> bool:
    for mod in backbone.modules():
        if not mod.training:
            continue
        if isinstance(mod, nn.Dropout) and mod.p > 0.0:
            return True
        if getattr(mod, "attention_dropout", 0.0) > 0.0:
            return True
    return False


def _text_attn_impl(backbone: nn.Module) -> str | None:
    cfg = getattr(backbone, "config", None)
    if cfg is None:
        return None
    impl = getattr(cfg, "_attn_implementation", None)
    if impl == INKLING2_RELATIVE_FLEX:
        return impl
    text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else None
    return getattr(text_cfg, "_attn_implementation", None)


def _fast_mask_arg(backbone: nn.Module) -> dict[str, None] | None:
    if isinstance(backbone, _INKLING2_BACKBONE_CLASSES):
        if _text_attn_impl(backbone) == INKLING2_RELATIVE_FLEX:
            return {"full_attention": None, "sliding_attention": None, "linear_attention": None}
        return None
    return None


def _can_skip_mask_builder(backbone: nn.Module) -> bool:
    if isinstance(backbone, _INKLING2_BACKBONE_CLASSES):
        return _text_attn_impl(backbone) == INKLING2_RELATIVE_FLEX
    return False


class BackboneGraphRunner:
    """Capture and replay an uncheckpointed single-GPU backbone forward+backward as paired CUDA Graphs once GC has
    settled and one eager warmup step has compiled kernels and populated static positional caches."""

    def __init__(self) -> None:
        self._enabled = cuda_graph_backbone_enabled()
        self._disabled = not self._enabled
        self._eager_warmups: dict[tuple[int, int, int, torch.dtype, bool, torch.dtype], int] = {}
        self._captured: dict[tuple[int, int, int, torch.dtype, bool, torch.dtype], _CapturedBackbone] = {}
        self._skipped_keys: set[tuple[int, int, int, torch.dtype, bool, torch.dtype]] = set()
        self._static_pos_ids: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._capture_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._plan_info_cache: dict[int, tuple[tuple[nn.Module, ...], nn.Module | None]] = {}

    def _get_capture_stream(self, device: torch.device) -> torch.cuda.Stream:
        stream = self._capture_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._capture_streams[device] = stream
        return stream

    def invalidate(self) -> None:
        """Drop all captured graphs and cached static buffers (e.g. after GC backoff or OOM)."""
        self._captured.clear()
        self._eager_warmups.clear()
        self._skipped_keys.clear()
        self._static_pos_ids.clear()
        self._plan_info_cache.clear()

    def disable(self) -> None:
        self._disabled = True
        self.invalidate()

    def _get_static_pos_ids(self, device: torch.device, seq_len: int) -> torch.Tensor:
        key = (device, seq_len)
        pos = self._static_pos_ids.get(key)
        if pos is not None:
            # Refresh LRU recency order.
            self._static_pos_ids[key] = self._static_pos_ids.pop(key)
            return pos
        if len(self._static_pos_ids) >= _MAX_STATIC_POS_ENTRIES:
            self._static_pos_ids.pop(next(iter(self._static_pos_ids)))
        pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
        self._static_pos_ids[key] = pos
        return pos

    def _all_layers_uncheckpointed(self, model: nn.Module) -> bool:
        key = id(model)
        info = self._plan_info_cache.get(key)
        if info is None:
            layers = tuple(plan_layers(model))
            layer_backbone = backbone_with_layers(base_transformers_model(model))
            info = (layers, layer_backbone)
            self._plan_info_cache[key] = info
        layers, layer_backbone = info
        if not layers or any(layer.gradient_checkpointing for layer in layers):
            return False
        if layer_backbone is None:
            return True
        state = getattr(layer_backbone, PASS_POLICY_STATE_ATTR, None)
        return not (state is not None and len(state) >= 3 and state[1])

    @staticmethod
    def _ptrs_valid(captured: _CapturedBackbone) -> bool:
        return (
            not any(captured.watched_hook_dicts)
            and all(p.requires_grad for p in captured.trainable_params)
            and all(
                params_dict.get(attr) is p and p.data_ptr() == ptr
                for params_dict, attr, p, ptr in captured.param_bindings
            )
            and all(
                owner.get(key) is mapping and len(mapping) == size
                for owner, key, mapping, size in captured.module_layouts
            )
            and all(params.get(name, ...) is None for params, name in captured.empty_params)
            and not any(p.requires_grad for p in captured.frozen_params)
            and all(buffers.get(name, ...) is None for buffers, name in captured.empty_buffers)
            and all(children.get(name, ...) is child for children, name, child in captured.child_bindings)
            and all(
                buffers.get(name) is buf and buf.data_ptr() == ptr and buf.shape == shape and buf.stride() == strides
                for buffers, name, buf, ptr, shape, strides in captured.buffer_bindings
            )
            and _lora_states_valid(captured)
            and not any("_hf_hook" in d for d in captured.watched_module_dicts)
            and not any(
                _has_disqualifying_hooks(mod, allow_input_req_grad=True) for mod in captured.watched_embed_modules
            )
            and not any(
                getattr(mod, BALANCING_BIASES_ATTR, None) is not None
                or isinstance(getattr(mod, "expert_load_counter", None), torch.Tensor)
                for mod in captured.watched_moe_modules
            )
        )

    def _capture(
        self,
        backbone: nn.Module,
        input_ids: torch.Tensor,
        static_pos_ids: torch.Tensor,
        mask_arg: dict[str, None] | None,
        ac_enabled: bool,
        ac_dtype: torch.dtype,
    ) -> _CapturedBackbone | None:
        device = input_ids.device
        text_backbone = getattr(backbone, "language_model", backbone)
        if (
            torch.are_deterministic_algorithms_enabled()
            or _has_any_hooks(backbone)
            or _has_active_dropout(text_backbone)
            or _has_dynamic_balancing(text_backbone)
        ):
            return None

        trainable_params = tuple(p for p in text_backbone.parameters() if p.requires_grad)
        if not trainable_params:
            return None

        lora_states, lora_fast_attrs, lora_fast_states = _snapshot_lora_states(text_backbone)
        allowed_embeds = _allowed_embed_modules(backbone)
        all_backbone_mods = tuple(backbone.modules())
        watched_embed_modules = tuple(mod for mod in all_backbone_mods if id(mod) in allowed_embeds)
        non_embed_mods = tuple(mod for mod in all_backbone_mods if id(mod) not in allowed_embeds)
        watched_hook_dicts = tuple(
            d
            for mod in non_embed_mods
            for d in (mod._forward_hooks, mod._forward_pre_hooks, mod._backward_hooks, mod._backward_pre_hooks)
        )
        watched_module_dicts = tuple(mod.__dict__ for mod in non_embed_mods)
        watched_moe_modules = tuple(
            mod
            for mod in text_backbone.modules()
            if hasattr(mod, "num_experts")
            or hasattr(mod, BALANCING_BIASES_ATTR)
            or hasattr(mod, "expert_load_counter")
        )
        param_bindings = tuple(
            (mod._parameters, attr, p, p.data_ptr())
            for mod in text_backbone.modules()
            for attr, p in mod._parameters.items()
            if p is not None
        )

        # Release any cyclic autograd references (e.g. default-stream AccumulateGrad nodes) and idle cached blocks
        # from the eager warmup step so the graph pool does not double-reserve VRAM or hit stream-mismatch capture errors.
        gc.collect()
        torch.cuda.synchronize(device)
        peak_before = torch.cuda.max_memory_allocated(device)
        alloc_now = torch.cuda.memory_allocated(device)
        est_act_bytes = max(peak_before - alloc_now, 0)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < int(est_act_bytes * 1.15) + _MIN_FREE_HEADROOM_BYTES:
            return None

        static_input_ids = input_ids.detach().clone()
        pool = torch.cuda.graph_pool_handle()
        fwd_graph = torch.cuda.CUDAGraph()
        bwd_graph = torch.cuda.CUDAGraph()
        capture_stream = self._get_capture_stream(device)
        capture_stream.wait_stream(torch.cuda.current_stream(device))

        with torch.cuda.stream(capture_stream):
            with (
                torch.cuda.graph(fwd_graph, pool=pool, stream=capture_stream),
                torch.amp.autocast("cuda", enabled=ac_enabled, dtype=ac_dtype),
            ):
                out_obj = backbone(
                    input_ids=static_input_ids,
                    attention_mask=mask_arg,
                    position_ids=static_pos_ids,
                    use_cache=False,
                )
                static_hidden = out_obj.last_hidden_state

            static_grad_hidden = torch.zeros_like(static_hidden)

            with torch.cuda.graph(bwd_graph, pool=pool, stream=capture_stream):
                static_param_grads = torch.autograd.grad(
                    static_hidden,
                    trainable_params,
                    grad_outputs=static_grad_hidden,
                    allow_unused=True,
                )

        torch.cuda.current_stream(device).wait_stream(capture_stream)
        return _CapturedBackbone(
            fwd_graph=fwd_graph,
            bwd_graph=bwd_graph,
            pool=pool,
            static_input_ids=static_input_ids,
            static_pos_ids=static_pos_ids,
            static_hidden=static_hidden.detach(),
            static_grad_hidden=static_grad_hidden,
            trainable_params=trainable_params,
            static_param_grads=static_param_grads,
            param_bindings=param_bindings,
            # A replaced child leaves the old parameter dictionary intact. Graph replay also
            # depends on registered buffers, including nonpersistent frozen expert weights.
            module_layouts=tuple(
                (mod.__dict__, key, mod.__dict__[key], len(mod.__dict__[key]))
                for mod in all_backbone_mods
                for key in ("_modules", "_buffers", "_parameters")
            ),
            # A previously absent bias or a newly unfrozen parameter changes the captured computation
            # even though the dictionary sizes and all existing storage addresses still match.
            empty_params=tuple(
                (mod._parameters, key)
                for mod in all_backbone_mods
                for key, param in mod._parameters.items()
                if param is None
            ),
            frozen_params=tuple(p for p in text_backbone.parameters() if not p.requires_grad),
            empty_buffers=tuple(
                (mod._buffers, name) for mod in all_backbone_mods for name, buf in mod._buffers.items() if buf is None
            ),
            child_bindings=tuple(
                (mod._modules, name, child) for mod in all_backbone_mods for name, child in mod._modules.items()
            ),
            buffer_bindings=tuple(
                (mod._buffers, name, buf, buf.data_ptr(), buf.shape, buf.stride())
                for mod in all_backbone_mods
                for name, buf in mod._buffers.items()
                if buf is not None
            ),
            lora_states=lora_states,
            lora_fast_attrs=lora_fast_attrs,
            lora_fast_states=lora_fast_states,
            watched_embed_modules=watched_embed_modules,
            watched_hook_dicts=watched_hook_dicts,
            watched_module_dicts=watched_module_dicts,
            watched_moe_modules=watched_moe_modules,
            ac_enabled=ac_enabled,
            ac_dtype=ac_dtype,
        )

    def run(
        self,
        backbone: nn.Module,
        model: nn.Module,
        call_kwargs: dict[str, Any],
        *,
        all_attended: bool,
        sequential_positions: bool,
        gc_settled: bool,
    ):
        """Run ``backbone(**call_kwargs)`` via paired CUDA Graphs when eligible, else eager."""
        input_ids = call_kwargs.get("input_ids")
        active_keys = {k for k, v in call_kwargs.items() if v is not None}
        if (
            not isinstance(input_ids, torch.Tensor)
            or not input_ids.is_cuda
            or input_ids.ndim != 2
            or not all_attended
            or not sequential_positions
            or not (active_keys <= _ALLOWED_KWARGS)
            or not _can_skip_mask_builder(backbone)
        ):
            return backbone(**call_kwargs)

        batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if batch_size * seq_len == 0:
            return backbone(**call_kwargs)

        device = input_ids.device
        static_pos_ids = self._get_static_pos_ids(device, seq_len)
        mask_arg = _fast_mask_arg(backbone)

        # Even on partially checkpointed / long-sequence points, reuse static_pos_ids & pre-built null mask dict so
        # HF skips create_*_mask and BlockMask / crossing_taps / log-scale caches persist across steps with zero syncs.
        if (
            self._disabled
            or not backbone.training
            or not torch.is_grad_enabled()
            or torch.are_deterministic_algorithms_enabled()
            or not gc_settled
            or batch_size * seq_len > _MAX_GRAPH_TOKENS
            or not self._all_layers_uncheckpointed(model)
        ):
            return backbone(
                input_ids=input_ids,
                attention_mask=mask_arg,
                position_ids=static_pos_ids,
                use_cache=False,
            )

        ac_enabled = torch.is_autocast_enabled("cuda")
        ac_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else torch.float32
        key = (id(backbone), batch_size, seq_len, input_ids.dtype, ac_enabled, ac_dtype)

        captured = self._captured.get(key)
        if captured is not None:
            if self._ptrs_valid(captured):
                hidden = _CapturedBackboneFn.apply(captured, input_ids, *captured.trainable_params)
                return BaseModelOutputWithPast(last_hidden_state=hidden)
            self._captured.pop(key, None)
            self._eager_warmups.pop(key, None)
            del captured

        warmups = self._eager_warmups.get(key, 0)
        if warmups < 1:
            # First uncheckpointed step runs eager on the capture side stream with static_pos_ids & fast mask_arg to
            # warm cuBLAS/cuDNN/Triton/FA4 stream handles and populate cached_on_tensor metadata on static_pos_ids.
            # Release idle default-stream cached blocks first so switching streams does not double-reserve VRAM.
            torch.cuda.empty_cache()
            self._eager_warmups[key] = warmups + 1
            capture_stream = self._get_capture_stream(device)
            caller_stream = torch.cuda.current_stream(device)
            capture_stream.wait_stream(caller_stream)
            with torch.cuda.stream(capture_stream):
                out = backbone(
                    input_ids=input_ids,
                    attention_mask=mask_arg,
                    position_ids=static_pos_ids,
                    use_cache=False,
                )
            caller_stream.wait_stream(capture_stream)
            return out

        if key in self._skipped_keys or len(self._captured) >= _MAX_CACHED_SHAPES:
            return backbone(
                input_ids=input_ids,
                attention_mask=mask_arg,
                position_ids=static_pos_ids,
                use_cache=False,
            )

        capture_err: tuple[str, str] | None = None
        try:
            captured = self._capture(backbone, input_ids, static_pos_ids, mask_arg, ac_enabled, ac_dtype)
        except Exception as exc:
            capture_err = (type(exc).__name__, str(exc))
            captured = None
        if capture_err is not None:
            if is_global_main_process():
                logger.warning(
                    "CUDA Graph backbone capture failed (%s: %s); continuing cleanly in eager mode.",
                    capture_err[0],
                    capture_err[1],
                )
            self.disable()
            gc.collect()
            torch.cuda.empty_cache()
            return backbone(**call_kwargs)

        if captured is None:
            self._skipped_keys.add(key)
            return backbone(
                input_ids=input_ids,
                attention_mask=mask_arg,
                position_ids=static_pos_ids,
                use_cache=False,
            )

        self._captured[key] = captured
        if is_global_main_process():
            logger.info(
                "Captured paired fwd+bwd CUDA Graph for %s (shape=%dx%d, trainable_params=%d).",
                type(backbone).__name__,
                batch_size,
                seq_len,
                len(captured.trainable_params),
            )
        hidden = _CapturedBackboneFn.apply(captured, input_ids, *captured.trainable_params)
        return BaseModelOutputWithPast(last_hidden_state=hidden)
