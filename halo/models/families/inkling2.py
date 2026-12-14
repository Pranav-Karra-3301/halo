"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and fused Triton kernels for attention residuals, L2 clips and gates."""

from __future__ import annotations

import contextlib
import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.attention_residual import fused_attention_residual
from halo.kernels.inkling2_gates import (
    fused_add_cast,
    fused_dual_rms_norm_cat,
    fused_message_gate_norm_cast,
    fused_message_mix,
    fused_rms_norm_cast,
    fused_sigmoid_mul,
    fused_triple_dual_rms_norm_cat,
    fused_triple_message_gate_norm_cast,
)
from halo.kernels.inkling2_rel_attn import factorized_rel_attn_enabled
from halo.kernels.l2_clip import fused_l2_clip, fused_unweighted_rms_norm_bhld
from halo.kernels.lora_linear import (
    fused_lora_linear_enabled,
    fused_mul_sigmoid_lora_linear,
    fused_shared_input_lora_packed,
)
from halo.kernels.short_convolution import fused_dynamic_short_conv_k4, fused_static_short_conv_k4
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    FactorizedRelativeBias,
    inkling2_relative_flex_attention,
    positions_have_restart,
)
from halo.models.attention.tensor_memo import cached_on_tensor
from halo.models.families.inkling2_packing import (
    PACKED_KV_DYN_ATTR,
    PACKED_Q4_ATTR,
    PACKED_Q6_ATTR,
    resolve_packed_fm_weight,
    resolve_packed_group_call,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.lora_fast_linear import extract_fast_lora_params
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
_decoder_layer_classes: set[type] = set()
_upstream_patched_forwards: dict[type, object] = {}
_applied_patched_forwards: dict[type, object] = {}


def upstream_decoder_layer_forward(layer_cls: type):
    """Return the saved upstream ``forward`` for a patched Inkling 2 decoder layer class, if recorded."""
    return _upstream_patched_forwards.get(layer_cls) if layer_cls in _decoder_layer_classes else None


def _reference_message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch reference matching base Halo's dtype-safe ``Inkling2LoopMessageGate`` forward (no Triton)."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states).float())
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states).float())
    return (1 - forget_gate) * hidden_states + message_gate * message


def _record_and_patch(
    target_cls: type, new_forward, *, reference_forward=None, is_decoder_layer: bool = False
) -> None:
    """Record the pre-patch (or dtype-safe pure-PyTorch reference) ``forward`` before patching ``target_cls``."""
    raw_current = (
        getattr(target_cls.forward, "__wrapped__", target_cls.forward)
        if issubclass(target_cls, GradientCheckpointingLayer)
        else target_cls.forward
    )
    _upstream_patched_forwards.setdefault(target_cls, raw_current if reference_forward is None else reference_forward)
    _applied_patched_forwards[target_cls] = new_forward
    if is_decoder_layer:
        _decoder_layer_classes.add(target_cls)
    patch_layer_forward(target_cls, new_forward)


@contextlib.contextmanager
def unpatched_inkling2_forwards():
    """Temporarily restore every optimization-patched Inkling 2 class ``forward`` to its pure-PyTorch upstream or
    base-Halo reference (leaving base Halo's bf16-safe router and ``get_relative_distance`` intact) so parity tests
    compare against an independent unpatched decoder stack."""
    try:
        for cls, ref_fwd in _upstream_patched_forwards.items():
            patch_layer_forward(cls, ref_fwd)
        yield
    finally:
        for cls, patched_fwd in _applied_patched_forwards.items():
            patch_layer_forward(cls, patched_fwd)


# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# cached positional log-scale factors (both invalidated automatically on in-place mutation via ``_version``).
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_LOG_SCALE_TAU_ATTR = "_inkling2_log_scale_tau"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps)`` through torch's fused kernel, which accumulates in fp32 and returns ``x.dtype``."""
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), None, self.eps)


_BLOCK_ATTN_RES_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
)


def _trained_low_precision(weight: torch.Tensor) -> bool:
    """Keep native rounding for trainable low-precision parameters upstream of expert selection.

    A small intermediate rounding difference can change a near-tied route and all its downstream gradients.
    Frozen base weights continue to use the fused paths.
    """
    return weight.requires_grad and weight.dtype in (torch.bfloat16, torch.float16)


def _native_block_order(module: nn.Module) -> bool:
    # The original residual delegates to the configured attention backend. Only eager
    # accepts these per-token block matrices without the sequence-attention arguments.
    return (
        _trained_low_precision(module.query)
        and getattr(module.config, "_attn_implementation", None) == "eager"
        and type(module) in _upstream_patched_forwards
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its finished blocks and partial block through the fused Triton residual
    kernel, saving only input aliases and compact softmax statistics for backward."""
    if _native_block_order(self):
        # Preserve the original gradient through the per-block softmax for learned queries.
        return _upstream_patched_forwards[type(self)](self, block_states, partial_block_states)
    hidden_size = partial_block_states.shape[-1]
    queries = self.query.view(-1, hidden_size)
    return fused_attention_residual(
        block_states, partial_block_states, queries, getattr(self.norm, "eps", 1e-6)
    ).unbind(-2)


def _mlp_input_with_extra_block(
    mlp_input: nn.Module,
    block_states: torch.Tensor,
    extra_block: torch.Tensor,
    partial_block_states: torch.Tensor,
) -> torch.Tensor:
    """Fuse ``mlp_input(cat([block_states, extra_block.unsqueeze(-2)], -2), partial)`` without copying ``block_states``."""
    if (
        isinstance(mlp_input, _BLOCK_ATTN_RES_CLASSES)
        and _has_no_hooks(mlp_input)
        and _is_plain_tensor(mlp_input.query)
        and not _native_block_order(mlp_input)
        and _is_plain_tensor(block_states)
        and _is_plain_tensor(extra_block)
        and _is_plain_tensor(partial_block_states)
    ):
        hidden_size = partial_block_states.shape[-1]
        queries = mlp_input.query.view(-1, hidden_size)
        return fused_attention_residual(
            block_states,
            partial_block_states,
            queries,
            getattr(mlp_input.norm, "eps", 1e-6),
            extra_block=extra_block,
        ).unbind(-2)[0]
    joined = torch.cat([block_states, extra_block.unsqueeze(-2)], dim=-2)
    return mlp_input(joined, partial_block_states)[0]


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype))


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message`` via fused dual RMSNorm+cat and tanh-mix kernels
    while keeping all three linear projections on their modules for FSDP2 and PEFT hooks."""
    gate_hidden_states = fused_dual_rms_norm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
    gate_hidden_states = self.down_proj(gate_hidden_states)
    packed_fm = resolve_packed_fm_weight(self) if hidden_states.is_cuda else None
    if packed_fm is not None:
        fg = F.linear(gate_hidden_states.to(packed_fm.dtype), packed_fm)
        h_dim = hidden_states.shape[-1]
        return fused_message_mix(hidden_states, message, fg[..., :h_dim], fg[..., h_dim:])
    forget_logits = _gate_projection(self.forget_gate_proj, gate_hidden_states)
    message_logits = _gate_projection(self.message_gate_proj, gate_hidden_states)
    return fused_message_mix(hidden_states, message, forget_logits, message_logits)


def _is_plain_tensor(t: torch.Tensor | None) -> bool:
    """True for an unsharded tensor or Parameter; a DTensor is a Tensor subclass and this layer imports no
    ``torch.distributed``."""
    return type(t) is torch.Tensor or (type(t) is nn.Parameter and type(t.data) is torch.Tensor)


def _has_no_hooks(module: nn.Module) -> bool:
    return (
        not hasattr(module, "_hf_hook")
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


def _norm_weight_and_eps(norm_mod: nn.Module) -> tuple[torch.Tensor, float] | None:
    weight = getattr(norm_mod, "weight", None)
    eps = getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", None))
    if isinstance(weight, torch.Tensor) and _trained_low_precision(weight):
        return None
    if isinstance(weight, torch.Tensor) and _is_plain_tensor(weight) and eps is not None and _has_no_hooks(norm_mod):
        return weight, float(eps)
    return None


def _norm_cast(norm_mod: nn.Module, hidden_states: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Fused weighted RMSNorm + cast to ``out_dtype`` on CUDA, skipping dW when frozen; falls back on hooks/DTensor."""
    if hidden_states.is_cuda and (spec := _norm_weight_and_eps(norm_mod)) is not None:
        return fused_rms_norm_cast(hidden_states, spec[0], spec[1], out_dtype)
    return norm_mod(hidden_states).to(out_dtype)


def _message_gate_norm_cast(
    gate_mod: nn.Module,
    norm_mod: nn.Module,
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fused ``norm_mod(gate_mod(hidden_states, message)).to(out_dtype)`` recomputing ``[N, 2H]`` gate logits from
    rank-64 ``z`` in backward when packed; falls back cleanly otherwise."""
    if (
        hidden_states.is_cuda
        and isinstance(gate_mod, inkling2_loop_modeling.Inkling2LoopMessageGate)
        and _has_no_hooks(gate_mod)
        and (w_fm := resolve_packed_fm_weight(gate_mod)) is not None
        and (norm_spec := _norm_weight_and_eps(norm_mod)) is not None
    ):
        z = gate_mod.down_proj(
            fused_dual_rms_norm_cat(hidden_states, message, gate_mod.norm.eps, gate_mod.down_proj.weight.dtype)
        )
        return fused_message_gate_norm_cast(hidden_states, message, z, w_fm, norm_spec[0], norm_spec[1], out_dtype)
    return _norm_cast(norm_mod, gate_mod(hidden_states, message), out_dtype)


def _triple_message_gate_norm_cast(
    q_gate: nn.Module,
    k_gate: nn.Module,
    v_gate: nn.Module,
    norm_mod: nn.Module,
    hidden_states: torch.Tensor,
    q_m: torch.Tensor,
    k_m: torch.Tensor,
    v_m: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 3-way Q/K/V message gates + shared ``input_layernorm`` + cast on sliding looped layers."""
    if (
        hidden_states.is_cuda
        and isinstance(q_gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
        and isinstance(k_gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
        and isinstance(v_gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
        and _has_no_hooks(q_gate)
        and _has_no_hooks(k_gate)
        and _has_no_hooks(v_gate)
        and (wq := resolve_packed_fm_weight(q_gate)) is not None
        and (wk := resolve_packed_fm_weight(k_gate)) is not None
        and (wv := resolve_packed_fm_weight(v_gate)) is not None
        and (norm_spec := _norm_weight_and_eps(norm_mod)) is not None
        and q_gate.norm.eps == k_gate.norm.eps == v_gate.norm.eps
        and q_gate.down_proj.weight.dtype == k_gate.down_proj.weight.dtype == v_gate.down_proj.weight.dtype
    ):
        cat_q, cat_k, cat_v = fused_triple_dual_rms_norm_cat(
            hidden_states, q_m, k_m, v_m, q_gate.norm.eps, q_gate.down_proj.weight.dtype
        )
        z_q = q_gate.down_proj(cat_q)
        z_k = k_gate.down_proj(cat_k)
        z_v = v_gate.down_proj(cat_v)
        return fused_triple_message_gate_norm_cast(
            hidden_states, q_m, k_m, v_m, z_q, z_k, z_v, wq, wk, wv, norm_spec[0], norm_spec[1], out_dtype
        )
    return (
        _message_gate_norm_cast(q_gate, norm_mod, hidden_states, q_m, out_dtype),
        _message_gate_norm_cast(k_gate, norm_mod, hidden_states, k_m, out_dtype),
        _message_gate_norm_cast(v_gate, norm_mod, hidden_states, v_m, out_dtype),
    )


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """``self.linear((attn_output.float() * sigmoid(self.gate_proj(hidden_states).float())).to(dtype))``."""
    gate_logits = self.gate_proj(hidden_states)
    if (
        fused_lora_linear_enabled()
        and type(self.linear) is PeftLoraLinear
        and _has_no_hooks(self.linear)
        and (fast := extract_fast_lora_params(self.linear, attn_output)) is not None
        and fast[1] is None
    ):
        base_w, _, lora_a, lora_b, scaling, dropout_p, dropout_training = fast
        return fused_mul_sigmoid_lora_linear(
            attn_output, gate_logits, base_w, lora_a, lora_b, scaling, dropout_p, dropout_training
        )
    return self.linear(fused_sigmoid_mul(attn_output, gate_logits))


def _cached_log_scale_tau(position_ids: torch.Tensor, alpha: float, n_floor: float) -> torch.Tensor:
    """Cache the fp32 positional log-scale vector on ``position_ids``, invalidated on mutation and bypassed in
    inference mode."""

    def _build() -> torch.Tensor:
        with torch.no_grad():
            return (1.0 + alpha * torch.log(((position_ids + 1).float() / n_floor).clamp(min=1.0))).contiguous()

    return cached_on_tensor(position_ids, _LOG_SCALE_TAU_ATTR, (alpha, n_floor), _build)


def _l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and _is_plain_tensor(hidden_states)
            and hidden_states.ndim == 4
            and hidden_states.shape[-1] <= 256
        ):
            return fused_l2_clip(hidden_states, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and _is_plain_tensor(hidden_states)
            and _is_plain_tensor(self.scale)
            and hidden_states.ndim == 4
            and hidden_states.shape[-1] <= 256
        ):
            return fused_l2_clip(hidden_states, self.threshold, scale=self.scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            hidden_states.is_cuda
            and _is_plain_tensor(hidden_states)
            and _is_plain_tensor(self.scale)
            and hidden_states.ndim == 4
            and hidden_states.shape[-1] <= 256
            and position_ids is not None
            and position_ids.ndim == 2
            and position_ids.shape[0] in (1, hidden_states.shape[0])
            and position_ids.shape[1] == hidden_states.shape[1]
        ):
            tau = _cached_log_scale_tau(
                position_ids, self.log_scale.log_scaling_alpha, self.log_scale.log_scaling_n_floor
            )
            return fused_l2_clip(hidden_states, self.l2_clip.threshold, scale=self.scale, tau=tau)
        return upstream(self, hidden_states, position_ids)

    return forward


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states through the fused Triton residual kernel, saving only input aliases and compact statistics."""
    return fused_attention_residual(
        block_states, partial_block_states, self.query[loop_layer_idx], getattr(self.norm, "eps", 1e-6)
    )


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _apply_rel_states_norm(
    rel_bias_mod: nn.Module, relative_states: torch.Tensor, position_ids: torch.Tensor
) -> torch.Tensor:
    """Apply ``RelativePositionBias`` norm + ``[B, L, H, d_rel] -> [B, H, L, d_rel]`` transpose without ``@ proj``."""
    norm = rel_bias_mod.norm
    if (
        relative_states.is_cuda
        and _is_plain_tensor(relative_states)
        and relative_states.ndim == 4
        and relative_states.shape[-1] <= 256
        and _has_no_hooks(norm)
        and (not hasattr(norm, "scale") or _is_plain_tensor(norm.scale))
    ):
        if isinstance(norm, _SCALED_L2_CLIP_CLASSES):
            return fused_l2_clip(relative_states, norm.threshold, scale=norm.scale, transpose_out=True)
        if isinstance(norm, _L2_CLIP_CLASSES):
            return fused_l2_clip(relative_states, norm.threshold, transpose_out=True)
        if (
            isinstance(norm, _LOG_SCALED_L2_CLIP_CLASSES)
            and position_ids is not None
            and position_ids.ndim == 2
            and position_ids.shape[0] in (1, relative_states.shape[0])
            and position_ids.shape[1] == relative_states.shape[1]
        ):
            tau = _cached_log_scale_tau(
                position_ids, norm.log_scale.log_scaling_alpha, norm.log_scale.log_scaling_n_floor
            )
            return fused_l2_clip(
                relative_states, norm.l2_clip.threshold, scale=norm.scale, tau=tau, transpose_out=True
            )
    return norm(relative_states, position_ids).transpose(1, 2).contiguous()


def _apply_rel_bias_after_linear(
    rel_bias_mod: nn.Module, relative_states: torch.Tensor, position_ids: torch.Tensor
) -> torch.Tensor:
    """Apply ``RelativePositionBias`` norm + ``@ proj`` on ``[B, L, H, d_rel]`` (contiguous or row-strided)."""
    if rel_bias_mod.proj.ndim == 2:
        return _apply_rel_states_norm(rel_bias_mod, relative_states, position_ids) @ rel_bias_mod.proj
    relative_states = rel_bias_mod.norm(relative_states, position_ids)
    return (relative_states @ rel_bias_mod.proj).transpose(1, 2).contiguous()


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the contiguous ``[batch, heads, q_len, rel_extent]`` logits (or a
    :class:`FactorizedRelativeBias` when fused factorized Triton attention is active) in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        if (
            getattr(self, "emits_factorized_logits", False)
            and self.proj.ndim == 2
            and hidden_states.is_cuda
            and factorized_rel_attn_enabled()
        ):
            return FactorizedRelativeBias(_apply_rel_states_norm(self, relative_states, position_ids), self.proj)
        return _apply_rel_bias_after_linear(self, relative_states, position_ids)

    return forward


_L2_CLIP_CLASSES = (inkling2_modeling.Inkling2L2Clip, inkling2_loop_modeling.Inkling2LoopL2Clip)
_SCALED_L2_CLIP_CLASSES = (
    inkling2_modeling.Inkling2ScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopScaledL2Clip,
)
_LOG_SCALED_L2_CLIP_CLASSES = (
    inkling2_modeling.Inkling2LogScaledL2Clip,
    inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip,
)
_UNWEIGHTED_RMS_NORM_CLASSES = (
    inkling2_modeling.Inkling2UnweightedRMSNorm,
    inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm,
)


def _apply_query_norm(q_proj_mod: nn.Module, states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Apply ``QueryProjection``'s norm + ``[B, L, H, D] -> [B, H, L, D]`` transpose (contiguous or row-strided)."""
    norm = q_proj_mod.norm
    if (
        states.is_cuda
        and _is_plain_tensor(states)
        and states.ndim == 4
        and q_proj_mod.head_dim <= 256
        and _has_no_hooks(norm)
        and (not hasattr(norm, "scale") or _is_plain_tensor(norm.scale))
    ):
        if isinstance(norm, _SCALED_L2_CLIP_CLASSES):
            return fused_l2_clip(states, norm.threshold, scale=norm.scale, transpose_out=True)
        if (
            isinstance(norm, _LOG_SCALED_L2_CLIP_CLASSES)
            and position_ids is not None
            and position_ids.ndim == 2
            and position_ids.shape[0] in (1, states.shape[0])
            and position_ids.shape[1] == states.shape[1]
        ):
            tau = _cached_log_scale_tau(
                position_ids, norm.log_scale.log_scaling_alpha, norm.log_scale.log_scaling_n_floor
            )
            return fused_l2_clip(states, norm.l2_clip.threshold, scale=norm.scale, tau=tau, transpose_out=True)
    return norm(states, position_ids).transpose(1, 2)


def _query_projection_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Project queries and fuse L2Clip (+ optional log-scale) with the ``[B, L, H, D] -> [B, H, L, D]`` transpose."""
    states = self.linear(hidden_states)
    states = states.view(*states.shape[:-1], -1, self.head_dim)
    return _apply_query_norm(self, states, position_ids)


def _apply_kv_norm_bhld(kv_mod: nn.Module, states: torch.Tensor) -> torch.Tensor:
    """Apply K's ``L2Clip`` or V's ``UnweightedRMSNorm`` fused with ``[B, L, H, D] -> [B, H, L, D]`` transpose."""
    states = states.view(*states.shape[:-1], -1, kv_mod.head_dim)
    norm = kv_mod.norm
    if states.ndim == 4 and _is_plain_tensor(states) and kv_mod.head_dim <= 256 and _has_no_hooks(norm):
        if isinstance(norm, _L2_CLIP_CLASSES):
            return fused_l2_clip(states, norm.threshold, transpose_out=True)
        if isinstance(norm, _UNWEIGHTED_RMS_NORM_CLASSES):
            return fused_unweighted_rms_norm_bhld(states, norm.eps)
    return norm(states).transpose(1, 2)


def _key_value_projection_forward(upstream):
    """Project keys/values through linear + short-conv (packing linear + dynamic conv weight_proj on full layers) and
    fuse K's L2Clip or V's RMSNorm with the BHLD transpose."""

    @takes_legacy_cache_names
    def forward(self, hidden_states: torch.Tensor, cache=None, conv_mask=None, cache_offset: int = 0, **kwargs):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        packed_kv = getattr(self, PACKED_KV_DYN_ATTR, None)
        if (
            packed_kv is not None
            and cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and _has_no_hooks(self.sconv)
            and self.sconv.conv_kernel_size == 4
            and _is_plain_tensor(self.sconv.static_weight)
            and not _trained_low_precision(self.sconv.static_weight)
        ):
            resolved = resolve_packed_group_call(packed_kv, (self.linear, self.sconv.weight_proj), hidden_states)
            if resolved is not None:
                lora_indices, scalings, dropout_ps, dropout_trainings, lora_weights = resolved
                packed_out = fused_shared_input_lora_packed(
                    hidden_states,
                    packed_kv.weight,
                    packed_kv.slices,
                    lora_indices,
                    scalings,
                    dropout_ps,
                    dropout_trainings,
                    *lora_weights,
                )
                states_raw, dyn_raw = packed_out.split(packed_kv.widths, dim=-1)
                batch_size, seq_len, _ = hidden_states.shape
                if (
                    states_raw.shape[-1] % self.sconv.num_heads == 0
                    and (states_raw.shape[-1] // self.sconv.num_heads) <= 256
                ):
                    taps = _layer_crossing_taps(self.sconv, hidden_states)
                    doc_pos = self.sconv.document_positions if taps else None
                    dyn_weights = dyn_raw.contiguous().view(batch_size, seq_len, self.sconv.num_heads, 4)
                    states = fused_dynamic_short_conv_k4(
                        states_raw, self.sconv.static_weight, dyn_weights, self.sconv.num_heads, doc_positions=doc_pos
                    )
                    return _apply_kv_norm_bhld(self, states)
        states = self.linear(hidden_states)
        states = self.sconv(
            states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        return _apply_kv_norm_bhld(self, states)

    return forward


def _attention_forward(upstream, *, is_full: bool):
    """Run packed shared-input attention projections (6-way ``Q+R+gate+sink+K+V`` when sliding inputs alias, else
    4-way ``Q+R+gate+sink``) and fused ``x * sigmoid(gate) + o_proj`` LoRA; falls back transparently to ``upstream``."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        if args or kwargs.get("cache") is not None or kwargs.get("output_attentions", False):
            return upstream(self, *args, **kwargs)
        hidden_states = kwargs.get("hidden_states")
        relative_distance = kwargs.get("relative_distance")
        position_ids = kwargs.get("position_ids")
        if (
            hidden_states is None
            or relative_distance is None
            or position_ids is None
            or not hidden_states.is_cuda
            or not getattr(self.relative_position_bias, "emits_compact_logits", False)
            or relative_distance.shape[-2] != relative_distance.shape[-1]
            or not _has_no_hooks(self.q_proj)
            or not _has_no_hooks(self.relative_position_bias)
            or not _has_no_hooks(self.o_proj)
            or not _has_no_hooks(self.sink_proj)
        ):
            return upstream(self, *args, **kwargs)

        key_hidden_states = kwargs.get("key_hidden_states")
        value_hidden_states = kwargs.get("value_hidden_states")
        if key_hidden_states is None:
            key_hidden_states = hidden_states
        if value_hidden_states is None:
            value_hidden_states = hidden_states

        shared_kv = (
            not is_full
            and key_hidden_states is hidden_states
            and value_hidden_states is hidden_states
            and _has_no_hooks(self.k_proj)
            and _has_no_hooks(self.v_proj)
        )
        packed_q6 = getattr(self, PACKED_Q6_ATTR, None) if shared_kv else None
        packed_q4 = getattr(self, PACKED_Q4_ATTR, None)
        q4_mods = (
            self.q_proj.linear,
            self.relative_position_bias.linear,
            self.o_proj.gate_proj,
            self.sink_proj,
        )

        use_q6 = False
        group = None
        resolved = None
        if packed_q6 is not None:
            q6_mods = (*q4_mods, self.k_proj.linear, self.v_proj.linear)
            # Match upstream dropout RNG order: q_proj -> k_proj -> v_proj -> relative_position_bias -> gate -> sink.
            resolved = resolve_packed_group_call(packed_q6, q6_mods, hidden_states, lora_eval_order=(0, 4, 5, 1, 2, 3))
            if resolved is not None:
                group = packed_q6
                use_q6 = True
        if resolved is None and packed_q4 is not None:
            # Under active dropout, K/V run between Q and rel_bias upstream, so skip 4-way reordering if dropout is on.
            resolved = resolve_packed_group_call(packed_q4, q4_mods, hidden_states, allow_active_dropout=False)
            if resolved is not None:
                group = packed_q4
        if resolved is None or group is None:
            return upstream(self, *args, **kwargs)

        lora_indices, scalings, dropout_ps, dropout_trainings, lora_weights = resolved
        packed_out = fused_shared_input_lora_packed(
            hidden_states,
            group.weight,
            group.slices,
            lora_indices,
            scalings,
            dropout_ps,
            dropout_trainings,
            *lora_weights,
        )
        parts = packed_out.split(group.widths, dim=-1)
        q_raw, rel_raw, gate_logits, sinks_raw = parts[0], parts[1], parts[2], parts[3]

        input_shape = hidden_states.shape[:-1]
        conv_mask = kwargs.get("conv_mask")
        cache_offset = kwargs.get("cache_offset", 0)
        extra_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k
            not in (
                "hidden_states",
                "key_hidden_states",
                "value_hidden_states",
                "attention_mask",
                "relative_distance",
                "conv_mask",
                "cache",
                "cache_offset",
            )
        }

        query_states = _apply_query_norm(
            self.q_proj, q_raw.unflatten(-1, (self.num_heads, self.head_dim)), position_ids
        )
        if use_q6:
            k_raw, v_raw = parts[4], parts[5]
            k_conv = self.k_proj.sconv(
                k_raw, key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
            )
            v_conv = self.v_proj.sconv(
                v_raw, value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
            )
            key_states = _apply_kv_norm_bhld(self.k_proj, k_conv)
            value_states = _apply_kv_norm_bhld(self.v_proj, v_conv)
        else:
            key_states = self.k_proj(
                key_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
            )
            value_states = self.v_proj(
                value_hidden_states, cache=None, conv_mask=conv_mask, cache_offset=cache_offset, **extra_kwargs
            )

        d_rel = rel_raw.shape[-1] // self.num_heads
        rel_states_raw = rel_raw.unflatten(-1, (self.num_heads, d_rel))
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, inkling2_modeling.eager_attention_forward
        )
        if (
            attention_interface is inkling2_relative_flex_attention
            and self.relative_position_bias.proj.ndim == 2
            and factorized_rel_attn_enabled()
        ):
            position_bias = FactorizedRelativeBias(
                _apply_rel_states_norm(self.relative_position_bias, rel_states_raw, position_ids),
                self.relative_position_bias.proj,
            )
        else:
            position_bias = _apply_rel_bias_after_linear(self.relative_position_bias, rel_states_raw, position_ids)
        sinks = sinks_raw.transpose(1, 2).unsqueeze(-1)
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            kwargs.get("attention_mask"),
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_bias=position_bias,
            sinks=sinks,
            **extra_kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1)
        if not attn_output.is_contiguous():
            attn_output = attn_output.contiguous()
        o_linear = self.o_proj.linear
        if (
            fused_lora_linear_enabled()
            and type(o_linear) is PeftLoraLinear
            and _has_no_hooks(o_linear)
            and (fast := extract_fast_lora_params(o_linear, attn_output)) is not None
            and fast[1] is None
        ):
            base_w, _, lora_a, lora_b, scaling, dropout_p, dropout_training = fast
            attn_output = fused_mul_sigmoid_lora_linear(
                attn_output, gate_logits, base_w, lora_a, lora_b, scaling, dropout_p, dropout_training
            )
        else:
            attn_output = o_linear(fused_sigmoid_mul(attn_output, gate_logits))
        return attn_output, attn_weights

    return forward


def _decoder_layer_forward(upstream, *, is_full: bool, is_loop: bool):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). On uncached CUDA calls,
    fuses the weighted RMSNorm + bf16 casts and mixed-precision residual adds while calling every submodule intact."""
    max_pos_args = 3 if is_loop else 2

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        is_rel_flex = attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        attention.relative_position_bias.emits_compact_logits = is_rel_flex
        attention.relative_position_bias.emits_factorized_logits = is_rel_flex
        cache = kwargs.get("cache")
        positions = kwargs.get("position_ids") if cache is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            hidden_states = args[0] if len(args) > 0 else kwargs.get("hidden_states")
            block_states = args[1] if len(args) > 1 else kwargs.get("block_states")
            if (
                len(args) > max_pos_args
                or hidden_states is None
                or block_states is None
                or not hidden_states.is_cuda
                or cache is not None
                or kwargs.get("output_attentions", False)
            ):
                return upstream(self, *args, **kwargs)

            messages = (args[2] if len(args) > 2 else kwargs.get("messages")) if is_loop else None
            attention_mask = kwargs.get("attention_mask")
            relative_distance = kwargs.get("relative_distance")
            conv_mask = kwargs.get("conv_mask")
            cache_offset = kwargs.get("cache_offset", 0)
            extra_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                not in (
                    "hidden_states",
                    "block_states",
                    "messages",
                    "attention_mask",
                    "relative_distance",
                    "conv_mask",
                    "cache",
                    "cache_offset",
                )
            }
            conv_kwargs = {"cache": None, "conv_mask": conv_mask, **extra_kwargs}
            if is_loop:
                conv_kwargs["cache_offset"] = cache_offset

            dtype = hidden_states.dtype
            block_residual = hidden_states

            if is_full:
                if self.attention_input is None:
                    q_h = k_h = v_h = hidden_states
                else:
                    q_h, k_h, v_h = self.attention_input(block_states, hidden_states)
                if messages is not None:
                    q_m, k_m, v_m, mlp_message = messages.unbind(-2)
                    q_in = _message_gate_norm_cast(self.q_message_gate, self.q_input_layernorm, q_h, q_m, dtype)
                    k_in = _message_gate_norm_cast(self.k_message_gate, self.k_input_layernorm, k_h, k_m, dtype)
                    v_in = _message_gate_norm_cast(self.v_message_gate, self.v_input_layernorm, v_h, v_m, dtype)
                else:
                    q_in = _norm_cast(self.q_input_layernorm, q_h, dtype)
                    k_in = _norm_cast(self.k_input_layernorm, k_h, dtype)
                    v_in = _norm_cast(self.v_input_layernorm, v_h, dtype)
                attn_kwargs = {
                    "hidden_states": q_in,
                    "key_hidden_states": k_in,
                    "value_hidden_states": v_in,
                    "attention_mask": attention_mask,
                    "relative_distance": relative_distance,
                    **conv_kwargs,
                }
            else:
                if self.attention_input is not None:
                    hidden_states = self.attention_input(block_states, hidden_states)[0]
                if messages is None:
                    normed = _norm_cast(self.input_layernorm, hidden_states, dtype)
                    attn_kwargs = {
                        "hidden_states": normed,
                        "attention_mask": attention_mask,
                        "relative_distance": relative_distance,
                        **conv_kwargs,
                    }
                    if is_loop:
                        attn_kwargs["key_hidden_states"] = normed
                        attn_kwargs["value_hidden_states"] = normed
                else:
                    q_m, k_m, v_m, mlp_message = messages.unbind(-2)
                    q_in, k_in, v_in = _triple_message_gate_norm_cast(
                        self.q_message_gate,
                        self.k_message_gate,
                        self.v_message_gate,
                        self.input_layernorm,
                        hidden_states,
                        q_m,
                        k_m,
                        v_m,
                        dtype,
                    )
                    attn_kwargs = {
                        "hidden_states": q_in,
                        "key_hidden_states": k_in,
                        "value_hidden_states": v_in,
                        "attention_mask": attention_mask,
                        "relative_distance": relative_distance,
                        **conv_kwargs,
                    }

            hidden_states, _ = self.self_attn(**attn_kwargs)
            hidden_states = self.post_attention_convolution(hidden_states, **conv_kwargs)

            if self.is_block_boundary:
                residual = hidden_states = hidden_states.float()
                hidden_states = _mlp_input_with_extra_block(
                    self.mlp_input, block_states, block_residual, hidden_states
                )
            else:
                residual = hidden_states = fused_add_cast(block_residual, hidden_states, torch.float32)
                hidden_states = self.mlp_input(block_states, hidden_states)[0]
            if messages is not None:
                mlp_in = _message_gate_norm_cast(
                    self.mlp_message_gate, self.post_attention_layernorm, hidden_states, mlp_message, dtype
                )
            else:
                mlp_in = _norm_cast(self.post_attention_layernorm, hidden_states, dtype)
            hidden_states = self.mlp(mlp_in)
            hidden_states = self.post_mlp_convolution(hidden_states, **conv_kwargs)
            return fused_add_cast(residual, hidden_states, dtype)
        finally:
            attention.relative_position_bias.emits_factorized_logits = False
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document; invalidated on mutation and bypassed in
    inference mode."""

    def _build() -> tuple[tuple[int, torch.Tensor], ...]:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        return tuple(taps)

    return cached_on_tensor(position_ids, _CROSSING_TAPS_ATTR, kernel_size, _build)


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if positions_have_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On uncached, unmasked K=4 CUDA rows (unpacked or packed), runs the fused token-major Triton kernel directly,
    masking taps that cross a document start before accumulation; CPU and non-K=4 rows keep the reference path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            hidden_states.is_cuda
            and cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and self.conv_kernel_size == 4
            # A trained low-precision filter receives its gradient through conv1d's native
            # output rounding and residual add. The fused FP32 accumulator is for frozen filters.
            and not _trained_low_precision(self.conv1d.weight)
            and self.conv1d.bias is None
            and self.conv1d.weight.ndim == 3
            and self.conv1d.weight.shape[1] == 1
            and self.conv1d.weight.shape[2] == 4
            and self.conv1d.groups == hidden_states.shape[-1]
            and _has_no_hooks(self.conv1d)
            and _is_plain_tensor(self.conv1d.weight)
        ):
            doc_pos = self.document_positions if taps else None
            return fused_static_short_conv_k4(hidden_states, self.conv1d.weight.squeeze(1), doc_positions=doc_pos)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        if kwargs.get("seq_idx") is not None:
            raise ValueError(
                "Packed Inkling2ShortConvolution does not accept explicit seq_idx alongside document-restarting "
                "position_ids."
            )
        if (
            not _has_no_hooks(self.conv1d)
            or not _is_plain_tensor(self.conv1d.weight)
            or self.conv1d.groups != hidden_states.shape[-1]
        ):
            raise ValueError(
                "Packed Inkling2ShortConvolution fallback requires an unhooked, unsharded depthwise conv1d weight."
            )
        input_dtype = hidden_states.dtype
        kernel_size = self.conv_kernel_size
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask)
        # Select valid prior-doc taps with torch.where so forward outputs isolate prior-doc Inf values without 0*Inf=NaN.
        positions = self.document_positions[0]
        weight = self.conv1d.weight.squeeze(1).float()
        out = torch.zeros_like(residual)
        for lag in range(kernel_size):
            w_lag = weight[:, kernel_size - 1 - lag]
            if lag == 0:
                out = out + context * w_lag
            else:
                valid = (positions[lag:] >= lag).unsqueeze(0).unsqueeze(-1)
                src = torch.where(valid, context[:, :-lag, :], 0.0)
                out[:, lag:, :] = out[:, lag:, :] + src * w_lag
        if self.conv1d.bias is not None:
            out = out + self.conv1d.bias.float()
        out = (out + residual) / math.sqrt(kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On uncached, unmasked K=4 CUDA rows (unpacked or packed), runs the fused Triton kernel directly, masking taps
    that cross a document start before accumulation; CPU and non-K=4 rows keep the reference path."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            hidden_states.is_cuda
            and cache is None
            and conv_mask is None
            and kwargs.get("seq_idx") is None
            and self.conv_kernel_size == 4
            and hidden_states.shape[-1] % self.num_heads == 0
            and (hidden_states.shape[-1] // self.num_heads) <= 256
            and _is_plain_tensor(self.static_weight)
            and not _trained_low_precision(self.static_weight)
        ):
            batch_size, seq_len, _ = hidden_states.shape
            dyn_weights = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, 4)
            doc_pos = self.document_positions if taps else None
            return fused_dynamic_short_conv_k4(
                hidden_states, self.static_weight, dyn_weights, self.num_heads, doc_positions=doc_pos
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        if kwargs.get("seq_idx") is not None:
            raise ValueError(
                "Packed Inkling2DynamicShortConvolution does not accept explicit seq_idx alongside "
                "document-restarting position_ids."
            )
        if not _is_plain_tensor(self.static_weight):
            raise ValueError("Packed Inkling2DynamicShortConvolution fallback requires an unsharded static_weight.")
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = (positions[:, None] >= torch.arange(kernel_size, device=positions.device))[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        windows = torch.where(reach, windows, 0.0)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")
_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "block_states",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "kwargs",
)
_LOOP_DECODER_LAYER_PARAMETERS = (
    "self",
    "hidden_states",
    "block_states",
    "messages",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "cache_offset",
    "kwargs",
)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("UnweightedRMSNorm").forward,
        ("self", "hidden_states"),
        "_unweighted_rms_norm_forward",
    )
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(cls("L2Clip").forward, ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(
        cls("ScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("LogScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("QueryProjection").forward, ("self", "hidden_states", "position_ids"), "_query_projection_forward"
    )
    verify_upstream_parameters(
        cls("KeyValueProjection").forward,
        ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs"),
        "_key_value_projection_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    _record_and_patch(cls("UnweightedRMSNorm"), _unweighted_rms_norm_forward)
    _record_and_patch(cls("GatedOutputProjection"), _gated_output_projection_forward)
    _record_and_patch(cls("L2Clip"), _l2_clip_forward(cls("L2Clip").forward))
    _record_and_patch(cls("ScaledL2Clip"), _scaled_l2_clip_forward(cls("ScaledL2Clip").forward))
    _record_and_patch(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward(cls("LogScaledL2Clip").forward))
    _record_and_patch(cls("QueryProjection"), _query_projection_forward)
    _record_and_patch(cls("KeyValueProjection"), _key_value_projection_forward(cls("KeyValueProjection").forward))
    _record_and_patch(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    _record_and_patch(cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"]))
    _record_and_patch(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    _record_and_patch(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    _record_and_patch(cls("SlidingAttention"), _attention_forward(cls("SlidingAttention").forward, is_full=False))
    _record_and_patch(cls("FullAttention"), _attention_forward(cls("FullAttention").forward, is_full=True))
    for name in decoder_layers:
        layer = cls(name)
        is_loop = "Loop" in name
        is_full = "Full" in name
        verify_upstream_parameters(
            layer.forward,
            _LOOP_DECODER_LAYER_PARAMETERS if is_loop else _DECODER_LAYER_PARAMETERS,
            f"_decoder_layer_forward({prefix}{name})",
        )
        _record_and_patch(
            layer,
            _decoder_layer_forward(layer.forward, is_full=is_full, is_loop=is_loop),
            is_decoder_layer=True,
        )


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        _record_and_patch(message_residual, _message_attention_residual_forward)
        _record_and_patch(message_gate, _message_gate_forward, reference_forward=_reference_message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
