"""Fused CUDA forwards and packed frozen-base projection groups for Qwen3 dense decoder layers, registered via
:func:`apply_qwen3_patches` and :func:`install_packed_qwen3_projections`. Off CUDA or on ineligible modules (DTensor,
hooks, merged/disabled adapters, cached or sliding-window calls), falls back transparently to upstream."""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.lora_linear import (
    advance_lora_philox_step,
    fused_lora_linear_enabled,
    fused_mlp_recompute_gu_lora,
    fused_packed_silu_glu_lora_linear,
    fused_shared_input_lora_packed,
    warm_fused_silu_glu_lora_kernels,
)
from halo.kernels.qwen3 import (
    MAX_QWEN3_RMS_DIM,
    fused_qwen3_packed_qkv_norm_rope,
    fused_qwen3_qk_norm_rope,
    qwen3_kernels_enabled,
    qwen3_residual_add_rms_norm,
    qwen3_rms_norm,
)
from halo.models.attention.backend_setup import ALL_ATTENDED_MEMO_ATTR
from halo.models.attention.selection import is_flash_attn_implementation
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.gradient_checkpointing_plan import RECOMPUTE_GU_ATTR, RECOMPUTE_GU_BYTES_PER_TOK_ATTR
from halo.models.introspection.unwrapping import find_peft_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.lora_fast_linear import extract_fast_lora_params, module_philox_salt
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_qwen3_kernels"
NO_SYNTH_POS_SYNC_ATTR = "_halo_no_synth_pos_sync"
_PACKED_QKV_ATTR = "_halo_packed_qkv"
_PACKED_GU_ATTR = "_halo_packed_gu"
_STOCK_QWEN3_RMS_NORM = modeling_qwen3.Qwen3RMSNorm
_STOCK_QWEN3_MLP = modeling_qwen3.Qwen3MLP
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_FAST_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_PACKED_DTYPES = (torch.bfloat16, torch.float16)
_SILU_GLU = GluCombine.silu()


@dataclass(frozen=True)
class _PackedProjectionGroup:
    """One concatenated frozen base weight aliased back onto its member ``nn.Linear`` layers."""

    weight: torch.Tensor
    packed_version: int
    slices: tuple[tuple[int, int], ...]
    expected_params: tuple[nn.Parameter, ...]
    expected_ptrs: tuple[int, ...]
    expected_versions: tuple[int, ...]


def _is_plain_cuda_tensor(tensor: torch.Tensor | None) -> bool:
    return (
        tensor is not None and tensor.is_cuda and tensor.dtype in _FAST_DTYPES and type(tensor) in _PLAIN_TENSOR_TYPES
    )


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _is_plain_qwen3_norm(module: nn.Module, expected_dtype: torch.dtype) -> bool:
    return (
        type(module) in (_STOCK_QWEN3_RMS_NORM, modeling_qwen3.Qwen3RMSNorm)
        and not _has_hooks(module)
        and getattr(module, "offset", 0.0) == 0.0
        and getattr(module, "casting_mode", "llama") == "llama"
        and hasattr(module, "variance_epsilon")
        and _is_plain_cuda_tensor(module.weight)
        and module.weight.dtype == expected_dtype
    )


def _is_silu_qwen3_mlp(mlp: nn.Module) -> bool:
    silu = getattr(mlp, "_halo_is_silu", None)
    if silu is not None:
        return bool(silu)
    if type(mlp).__name__ == "LigerSwiGLUMLP":
        silu = True
    else:
        act_fn = getattr(mlp, "act_fn", None)
        silu = act_fn is not None and is_silu_activation(act_fn)
    mlp._halo_is_silu = silu
    return silu


def _run_fused_qwen3_mlp(
    mlp: nn.Module,
    x: torch.Tensor,
    *,
    recompute_gu: bool = False,
    seed_tensor: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if not (_is_plain_cuda_tensor(x) and fused_glu_enabled() and _is_silu_qwen3_mlp(mlp)):
        return None
    packed_group: _PackedProjectionGroup | None = getattr(mlp, _PACKED_GU_ATTR, None)
    if packed_group is not None:
        resolved = _resolve_packed_group_call(packed_group, (mlp.gate_proj, mlp.up_proj), x)
        if resolved is not None:
            lora_indices, scalings, dropout_ps, dropout_trainings, salts, lora_weights = resolved
            down_fast = (
                extract_fast_lora_params(mlp.down_proj, x)
                if (type(mlp.down_proj) is PeftLoraLinear and not _has_hooks(mlp.down_proj))
                else None
            )
            if recompute_gu and lora_indices == (0, 1) and down_fast is not None and down_fast[1] is None:
                down_base_w, _, la_d, lb_d, sc_d, dp_d, dt_d = down_fast
                return fused_mlp_recompute_gu_lora(
                    x,
                    packed_group.weight,
                    down_base_w,
                    lora_weights[0],
                    lora_weights[1],
                    lora_weights[2],
                    lora_weights[3],
                    la_d,
                    lb_d,
                    (scalings[0], scalings[1], sc_d),
                    (dropout_ps[0], dropout_ps[1], dp_d),
                    (dropout_trainings[0], dropout_trainings[1], dt_d),
                    (salts[0], salts[1], module_philox_salt(mlp.down_proj)),
                    seed_tensor,
                )
            gu = fused_shared_input_lora_packed(
                x,
                packed_group.weight,
                packed_group.slices,
                lora_indices,
                scalings,
                dropout_ps,
                dropout_trainings,
                salts,
                seed_tensor,
                *lora_weights,
            )
            if down_fast is not None and down_fast[1] is None:
                base_w, _, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training = down_fast
                return fused_packed_silu_glu_lora_linear(
                    gu,
                    base_w,
                    lora_a_w,
                    lora_b_w,
                    scaling,
                    dropout_p,
                    dropout_training,
                    salt=module_philox_salt(mlp.down_proj),
                    seed_tensor=seed_tensor,
                )
            return mlp.down_proj(_SILU_GLU.packed(gu))
    return mlp.down_proj(_SILU_GLU(mlp.gate_proj(x), mlp.up_proj(x)))


def _call_qwen3_mlp(
    mlp: nn.Module,
    x: torch.Tensor,
    *,
    recompute_gu: bool = False,
    seed_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    if type(mlp) in (_STOCK_QWEN3_MLP, modeling_qwen3.Qwen3MLP) and not _has_hooks(mlp):
        fused = _run_fused_qwen3_mlp(mlp, x, recompute_gu=recompute_gu, seed_tensor=seed_tensor)
        if fused is not None:
            return fused
    return mlp(x)


def _extract_frozen_base_linear(module: nn.Module) -> nn.Linear | None:
    if _has_hooks(module):
        return None
    base = module.base_layer if type(module) is PeftLoraLinear else module
    if type(base) is not nn.Linear or _has_hooks(base) or base.bias is not None:
        return None
    w = base.weight
    if w.requires_grad or not w.is_cuda or w.dtype not in _PACKED_DTYPES or type(w) not in _PLAIN_TENSOR_TYPES:
        return None
    return base


def _pack_frozen_group(modules: tuple[nn.Module, ...]) -> _PackedProjectionGroup | None:
    bases: list[nn.Linear] = []
    for mod in modules:
        base = _extract_frozen_base_linear(mod)
        if base is None:
            return None
        bases.append(base)
    first_w = bases[0].weight
    if any(
        b.weight.device != first_w.device or b.weight.dtype != first_w.dtype or b.weight.shape[1] != first_w.shape[1]
        for b in bases[1:]
    ):
        return None

    slices: list[tuple[int, int]] = []
    offset = 0
    for base in bases:
        width = base.weight.shape[0]
        slices.append((offset, offset + width))
        offset += width

    packed = torch.cat([base.weight.detach() for base in bases], dim=0).contiguous()
    expected_params: list[nn.Parameter] = []
    expected_ptrs: list[int] = []
    expected_versions: list[int] = []
    for base, (start, end) in zip(bases, slices, strict=True):
        row_slice = packed[start:end]
        base.weight.data = row_slice
        expected_params.append(base.weight)
        expected_ptrs.append(base.weight.data_ptr())
        expected_versions.append(base.weight._version)

    return _PackedProjectionGroup(
        weight=packed,
        packed_version=packed._version,
        slices=tuple(slices),
        expected_params=tuple(expected_params),
        expected_ptrs=tuple(expected_ptrs),
        expected_versions=tuple(expected_versions),
    )


def _resolve_packed_group_call(
    group: _PackedProjectionGroup, modules: tuple[nn.Module, ...], x: torch.Tensor
) -> (
    tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[bool, ...], tuple[int, ...], list[torch.Tensor]]
    | None
):
    if (
        x.dtype != group.weight.dtype
        or x.device != group.weight.device
        or group.weight._version != group.packed_version
    ):
        return None

    lora_indices: list[int] = []
    scalings: list[float] = []
    dropout_ps: list[float] = []
    dropout_trainings: list[bool] = []
    salts: list[int] = []
    lora_weights: list[torch.Tensor] = []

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
            if (
                base_b is not None
                or base_w is not exp_param
                or base_w.data_ptr() != exp_ptr
                or base_w._version != exp_ver
            ):
                return None
            lora_indices.append(idx)
            scalings.append(scaling)
            dropout_ps.append(dropout_p)
            dropout_trainings.append(dropout_training)
            salts.append(module_philox_salt(mod))
            lora_weights.append(lora_a_w)
            lora_weights.append(lora_b_w)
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

    return (
        tuple(lora_indices),
        tuple(scalings),
        tuple(dropout_ps),
        tuple(dropout_trainings),
        tuple(salts),
        lora_weights,
    )


def install_packed_qwen3_projections(model: nn.Module) -> int:
    """Pack frozen base weights of Qwen3's shared-input projections (``qkv`` and ``gate+up``) into single contiguous
    GEMM matrices aliased back onto their ``nn.Linear`` parameters. Restricted to PEFT LoRA models whose base weights
    stay frozen and are not serialized by adapter ``save_pretrained``. Idempotent."""
    if not qwen3_kernels_enabled() or not fused_lora_linear_enabled():
        return 0
    if find_peft_model(model) is None:
        return 0

    packed_groups = 0
    for module in model.modules():
        if isinstance(module, modeling_qwen3.Qwen3Attention):
            if getattr(module, _PACKED_QKV_ATTR, None) is not None:
                packed_groups += 1
                continue
            group = _pack_frozen_group((module.q_proj, module.k_proj, module.v_proj))
            if group is not None:
                setattr(module, _PACKED_QKV_ATTR, group)
                packed_groups += 1
        elif isinstance(module, (_STOCK_QWEN3_MLP, modeling_qwen3.Qwen3MLP)):
            if getattr(module, _PACKED_GU_ATTR, None) is not None:
                packed_groups += 1
                continue
            group = _pack_frozen_group((module.gate_proj, module.up_proj))
            if group is not None:
                setattr(module, _PACKED_GU_ATTR, group)
                packed_groups += 1

    # Advertise sub-layer recompute_gu activation savings on every Qwen3DecoderLayer whose packed MLP supports it.
    for module in model.modules():
        if type(module) is not modeling_qwen3.Qwen3DecoderLayer:
            continue
        mlp = getattr(module, "mlp", None)
        group = getattr(mlp, _PACKED_GU_ATTR, None) if mlp is not None else None
        if (
            group is not None
            and type(mlp.gate_proj) is PeftLoraLinear
            and type(mlp.up_proj) is PeftLoraLinear
            and type(mlp.down_proj) is PeftLoraLinear
            and _extract_frozen_base_linear(mlp.down_proj) is not None
        ):
            setattr(module, RECOMPUTE_GU_BYTES_PER_TOK_ATTR, group.weight.shape[0] * group.weight.element_size())
            if not hasattr(module, RECOMPUTE_GU_ATTR):
                setattr(module, RECOMPUTE_GU_ATTR, False)

    if packed_groups and is_global_main_process():
        logger.info(f"Packed {packed_groups} shared-input Qwen3 frozen projection group(s)")
    return packed_groups


def _patch_rms_norm() -> None:
    owner = modeling_qwen3.Qwen3RMSNorm
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, ("self", "hidden_states"), "apply_qwen3_patches")

    @functools.wraps(stock)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            _is_plain_cuda_tensor(hidden_states)
            and hidden_states.shape[-1] <= MAX_QWEN3_RMS_DIM
            and _is_plain_cuda_tensor(self.weight)
            and self.weight.dtype == hidden_states.dtype
        ):
            return qwen3_rms_norm(hidden_states, self.weight, self.variance_epsilon)
        return stock(self, hidden_states)

    setattr(forward, _PATCHED_ATTR, True)
    setattr(forward, NO_SYNTH_POS_SYNC_ATTR, True)
    patch_layer_forward(owner, forward)


def _patch_decoder_layer() -> None:
    owner = modeling_qwen3.Qwen3DecoderLayer
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock,
        (
            "self",
            "hidden_states",
            "attention_mask",
            "position_ids",
            "cache",
            "use_cache",
            "position_embeddings",
            "kwargs",
        ),
        "apply_qwen3_patches",
    )

    @takes_legacy_cache_names
    @functools.wraps(stock)
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if not (
            _is_plain_cuda_tensor(hidden_states)
            and hidden_states.shape[-1] <= MAX_QWEN3_RMS_DIM
            and _is_plain_qwen3_norm(self.input_layernorm, hidden_states.dtype)
            and _is_plain_qwen3_norm(self.post_attention_layernorm, hidden_states.dtype)
        ):
            return stock(
                self,
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        residual = hidden_states
        normed = qwen3_rms_norm(hidden_states, self.input_layernorm.weight, self.input_layernorm.variance_epsilon)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        residual, mlp_in = qwen3_residual_add_rms_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon,
        )
        mlp_out = _call_qwen3_mlp(self.mlp, mlp_in, recompute_gu=bool(getattr(self, RECOMPUTE_GU_ATTR, False)))
        return residual + mlp_out

    setattr(forward, _PATCHED_ATTR, True)
    setattr(forward, NO_SYNTH_POS_SYNC_ATTR, True)
    patch_layer_forward(owner, forward)


def _patch_attention() -> None:
    owner = modeling_qwen3.Qwen3Attention
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "apply_qwen3_patches",
    )

    @takes_legacy_cache_names
    @functools.wraps(stock)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        head_dim = self.head_dim
        is_pow2_head_dim = 16 <= head_dim <= 256 and (head_dim & (head_dim - 1)) == 0
        if not (
            cache is None
            and _is_plain_cuda_tensor(hidden_states)
            and hidden_states.ndim == 3
            and is_pow2_head_dim
            and _is_plain_qwen3_norm(self.q_norm, hidden_states.dtype)
            and _is_plain_qwen3_norm(self.k_norm, hidden_states.dtype)
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and position_embeddings is not None
            and _is_plain_cuda_tensor(position_embeddings[0])
            and _is_plain_cuda_tensor(position_embeddings[1])
        ):
            return stock(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        packed_group: _PackedProjectionGroup | None = getattr(self, _PACKED_QKV_ATTR, None)
        resolved = (
            _resolve_packed_group_call(packed_group, (self.q_proj, self.k_proj, self.v_proj), hidden_states)
            if packed_group is not None
            else None
        )
        if resolved is not None:
            lora_indices, scalings, dropout_ps, dropout_trainings, salts, lora_weights = resolved
            qkv = fused_shared_input_lora_packed(
                hidden_states,
                packed_group.weight,
                packed_group.slices,
                lora_indices,
                scalings,
                dropout_ps,
                dropout_trainings,
                salts,
                None,
                *lora_weights,
            )
            dq = packed_group.slices[0][1] - packed_group.slices[0][0]
            dk = packed_group.slices[1][1] - packed_group.slices[1][0]
            query_states, key_states, value_states = fused_qwen3_packed_qkv_norm_rope(
                qkv,
                dq,
                dk,
                self.q_norm.weight,
                self.k_norm.weight,
                position_embeddings,
                head_dim,
                self.q_norm.variance_epsilon,
            )
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)
            query_states, key_states = fused_qwen3_qk_norm_rope(
                q_raw,
                k_raw,
                self.q_norm.weight,
                self.k_norm.weight,
                position_embeddings,
                head_dim,
                self.q_norm.variance_epsilon,
            )
            value_states = v_raw.view(*input_shape, -1, head_dim).transpose(1, 2)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_qwen3.eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    setattr(forward, NO_SYNTH_POS_SYNC_ATTR, True)
    patch_layer_forward(owner, forward)


def _patch_mlp() -> None:
    owner = modeling_qwen3.Qwen3MLP
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, ("self", "x"), "apply_qwen3_patches")

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = _run_fused_qwen3_mlp(self, x)
        if fused is not None:
            return fused
        return stock(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    setattr(forward, NO_SYNTH_POS_SYNC_ATTR, True)
    patch_layer_forward(owner, forward)


def _is_all_attended_flash_mask(attention_mask: torch.Tensor | None) -> bool:
    if attention_mask is None:
        return True
    if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
        memo = getattr(attention_mask, ALL_ATTENDED_MEMO_ATTR, None)
        return memo is not None and memo[0] == attention_mask._version and bool(memo[1])
    return False


def _can_run_fused_residual_chain(
    model: modeling_qwen3.Qwen3Model,
    inputs_embeds: torch.Tensor,
    attention_mask,
    cache,
    use_cache: bool | None,
    kwargs: dict,
) -> bool:
    if (
        use_cache
        or cache is not None
        or model.has_sliding_layers
        or not is_flash_attn_implementation(getattr(model.config, "_attn_implementation", None))
        or not _is_all_attended_flash_mask(attention_mask)
        or not _is_plain_cuda_tensor(inputs_embeds)
        or inputs_embeds.shape[-1] > MAX_QWEN3_RMS_DIM
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("return_dict") is False
        or getattr(model.config, "output_hidden_states", False)
        or getattr(model.config, "output_attentions", False)
        or not _is_plain_qwen3_norm(model.norm, inputs_embeds.dtype)
    ):
        return False
    layers = model.layers[: model.config.num_hidden_layers]
    if not layers:
        return False
    dtype = inputs_embeds.dtype
    for layer in layers:
        if (
            type(layer) is not modeling_qwen3.Qwen3DecoderLayer
            or _has_hooks(layer)
            or not _is_plain_qwen3_norm(layer.input_layernorm, dtype)
            or not _is_plain_qwen3_norm(layer.post_attention_layernorm, dtype)
        ):
            return False
    return True


def _patch_model() -> None:
    """Fuse inter-layer ``residual + mlp_out -> next input_layernorm`` and final ``residual + mlp_out -> self.norm``
    across uncheckpointed layers under flash attention with no padding or output-capture hooks, while calling
    checkpointed prefix layers through their checkpoint wrapper and omitting synthesized ``position_ids`` from
    flash attention."""
    owner = modeling_qwen3.Qwen3Model
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock,
        ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache", "kwargs"),
        "apply_qwen3_patches",
    )

    @takes_legacy_cache_names
    @functools.wraps(stock)
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        # Advance the device-resident LoRA dropout step counter at the top of every training forward (before any
        # fallback branch) so SDPA, padded, sliding-window, and Liger fallbacks never reuse a frozen mask.
        step_seed: torch.Tensor | None = None
        if self.training and torch.is_grad_enabled() and fused_lora_linear_enabled():
            src_tensor = inputs_embeds if inputs_embeds is not None else input_ids
            if isinstance(src_tensor, torch.Tensor) and src_tensor.is_cuda:
                step_seed = advance_lora_philox_step(src_tensor.device)

        if (input_ids is None) == (inputs_embeds is None) or use_cache or cache is not None:
            return stock(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_in = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if not _can_run_fused_residual_chain(self, hidden_in, attention_mask, cache, use_cache, kwargs):
            return stock(
                self,
                input_ids=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=hidden_in,
                use_cache=use_cache,
                **kwargs,
            )

        # Only forward caller-supplied position_ids to flash attention; a synthesized arange(S) has no document splits.
        attn_position_ids = position_ids
        if position_ids is None:
            position_ids = torch.arange(hidden_in.shape[1], device=hidden_in.device).unsqueeze(0)
        position_embeddings = self.rotary_emb(hidden_in, position_ids)

        layers = self.layers[: self.config.num_hidden_layers]
        n_layers = len(layers)
        hidden_states = hidden_in
        normed: torch.Tensor | None = None
        residual: torch.Tensor | None = None

        for i, layer in enumerate(layers):
            if layer.gradient_checkpointing:
                if residual is not None:
                    hidden_states = residual
                    residual = None
                    normed = None
                hidden_states = layer(
                    hidden_states,
                    attention_mask=None,
                    position_embeddings=position_embeddings,
                    position_ids=attn_position_ids,
                    cache=None,
                    use_cache=False,
                    **kwargs,
                )
                continue

            if normed is None:
                residual = hidden_states
                normed = qwen3_rms_norm(residual, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)

            attn_out, _ = layer.self_attn(
                hidden_states=normed,
                attention_mask=None,
                position_ids=attn_position_ids,
                cache=None,
                use_cache=False,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            residual, mlp_in = qwen3_residual_add_rms_norm(
                attn_out,
                residual,
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.variance_epsilon,
            )
            mlp_out = _call_qwen3_mlp(
                layer.mlp,
                mlp_in,
                recompute_gu=bool(getattr(layer, RECOMPUTE_GU_ATTR, False)),
                seed_tensor=step_seed,
            )
            if i + 1 < n_layers:
                next_layer = layers[i + 1]
                if not next_layer.gradient_checkpointing:
                    next_ln = next_layer.input_layernorm
                    residual, normed = qwen3_residual_add_rms_norm(
                        mlp_out, residual, next_ln.weight, next_ln.variance_epsilon
                    )
                else:
                    hidden_states = residual + mlp_out
                    residual = None
                    normed = None
            else:
                _, hidden_states = qwen3_residual_add_rms_norm(
                    mlp_out, residual, self.norm.weight, self.norm.variance_epsilon
                )
                residual = None
                normed = None

        if layers[-1].gradient_checkpointing:
            hidden_states = qwen3_rms_norm(hidden_states, self.norm.weight, self.norm.variance_epsilon)

        return BaseModelOutputWithPast(last_hidden_state=hidden_states, cache=None)

    setattr(forward, _PATCHED_ATTR, True)
    setattr(forward, NO_SYNTH_POS_SYNC_ATTR, True)
    patch_layer_forward(owner, forward)


def _warm_qwen3_kernels(model: nn.Module) -> None:
    """Compile every Qwen3 Triton forward and backward kernel once at post-load finalization."""
    if not qwen3_kernels_enabled():
        return
    sample_layer = next(
        (m for m in model.modules() if isinstance(m, modeling_qwen3.Qwen3DecoderLayer)),
        None,
    )
    if sample_layer is None:
        return
    w = sample_layer.input_layernorm.weight
    if not _is_plain_cuda_tensor(w):
        return

    device, dtype = w.device, w.dtype
    hidden = sample_layer.hidden_size
    if hidden > MAX_QWEN3_RMS_DIM:
        return
    attn = getattr(sample_layer.self_attn, "original_attention", sample_layer.self_attn)
    head_dim = attn.head_dim
    q_proj = getattr(attn.q_proj, "base_layer", attn.q_proj)
    k_proj = getattr(attn.k_proj, "base_layer", attn.k_proj)
    n_q_heads = q_proj.out_features // head_dim
    n_kv_heads = k_proj.out_features // head_dim
    gate_proj = getattr(sample_layer.mlp.gate_proj, "base_layer", sample_layer.mlp.gate_proj)
    inter = getattr(sample_layer.mlp, "intermediate_size", None) or gate_proj.out_features

    with torch.random.fork_rng(devices=[device]):
        seq = 16
        for trainable in (False, True):
            x = torch.randn((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            res = torch.randn((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            nw = torch.ones((hidden,), device=device, dtype=dtype, requires_grad=trainable)
            y = qwen3_rms_norm(x, nw, 1e-6)
            h, pre = qwen3_residual_add_rms_norm(y, res, nw, 1e-6)
            (h.sum() + pre.sum()).backward()
            # Also compile the final-layer variant where dh_res is None.
            x2 = torch.randn((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            res2 = torch.randn((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            _, final_h = qwen3_residual_add_rms_norm(x2, res2, nw, 1e-6)
            final_h.sum().backward()

        q_w = n_q_heads * head_dim
        k_w = n_kv_heads * head_dim
        for trainable in (False, True):
            qw = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=trainable)
            kw = torch.ones((head_dim,), device=device, dtype=dtype, requires_grad=trainable)
            for bsz, cos_bsz in ((1, 1), (2, 1), (2, 2)):
                pe = (
                    torch.ones((cos_bsz, seq, head_dim), device=device, dtype=dtype),
                    torch.zeros((cos_bsz, seq, head_dim), device=device, dtype=dtype),
                )
                qkv = torch.randn((bsz, seq, q_w + k_w + k_w), device=device, dtype=dtype, requires_grad=True)
                qo, ko, vo = fused_qwen3_packed_qkv_norm_rope(qkv, q_w, k_w, qw, kw, pe, head_dim, 1e-6)
                (qo.sum() + ko.sum() + vo.sum()).backward()
                qr = torch.randn((bsz, seq, q_w), device=device, dtype=dtype, requires_grad=True)
                kr = torch.randn((bsz, seq, k_w), device=device, dtype=dtype, requires_grad=True)
                qu, ku = fused_qwen3_qk_norm_rope(qr, kr, qw, kw, pe, head_dim, 1e-6)
                (qu.sum() + ku.sum()).backward()

        if fused_glu_enabled():
            g = torch.randn((1, seq, inter), device=device, dtype=dtype, requires_grad=True)
            u = torch.randn((1, seq, inter), device=device, dtype=dtype, requires_grad=True)
            _SILU_GLU(g, u).sum().backward()
            gu = torch.randn((1, seq, 2 * inter), device=device, dtype=dtype, requires_grad=True)
            _SILU_GLU.packed(gu).sum().backward()
            if fused_lora_linear_enabled() and dtype in _PACKED_DTYPES:
                warm_fused_silu_glu_lora_kernels(device, dtype, inter)


def apply_qwen3_patches() -> None:
    """Install fused CUDA forwards on Qwen3's dense decoder classes and register their warm-up. Idempotent."""
    if not qwen3_kernels_enabled():
        return
    _patch_rms_norm()
    _patch_decoder_layer()
    _patch_attention()
    _patch_mlp()
    _patch_model()
    register_kernel_warmup(_warm_qwen3_kernels)
    if is_global_main_process():
        logger.info("Patched Qwen3 dense decoder onto fused CUDA kernels")
