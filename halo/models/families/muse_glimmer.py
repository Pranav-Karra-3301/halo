"""Fused CUDA forwards and packed frozen-base projection groups for Muse Glimmer's text decoder layers, registered via
:func:`apply_muse_glimmer_patches` and :func:`install_packed_muse_glimmer_projections`. Off CUDA or on ineligible
modules (DTensor, hooks, merged/disabled adapters, cached calls), falls back transparently to upstream."""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.lora_linear import (
    fused_lora_linear_enabled,
    fused_mul_sigmoid_lora_linear,
    fused_packed_silu_glu_lora_linear,
    fused_shared_input_lora_packed,
    warm_fused_activation_lora_kernels,
)
from halo.kernels.muse_glimmer import (
    MAX_CENTERED_RMS_DIM,
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_norm,
    fused_mul_sigmoid,
    fused_qk_norm_rope,
    muse_glimmer_kernels_enabled,
    split_packed_qkvg,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.unwrapping import find_peft_model
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.lora_fast_linear import extract_fast_lora_params
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_PACKED_QKVG_ATTR = "_halo_packed_qkvg"
_PACKED_GU_ATTR = "_halo_packed_gu"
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
        tensor is not None
        and tensor.is_cuda
        and tensor.dtype in _FAST_DTYPES
        and type(tensor) in _PLAIN_TENSOR_TYPES
    )


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _is_plain_centered_norm(module: nn.Module, expected_dtype: torch.dtype) -> bool:
    return (
        type(module) is modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
        and not _has_hooks(module)
        and _is_plain_cuda_tensor(module.weight)
        and module.weight.dtype == expected_dtype
    )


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
        b.weight.device != first_w.device
        or b.weight.dtype != first_w.dtype
        or b.weight.shape[1] != first_w.shape[1]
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
) -> tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...], tuple[bool, ...], list[torch.Tensor]] | None:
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
            if base_b is not None or base_w is not exp_param or base_w.data_ptr() != exp_ptr or base_w._version != exp_ver:
                return None
            lora_indices.append(idx)
            scalings.append(scaling)
            dropout_ps.append(dropout_p)
            dropout_trainings.append(dropout_training)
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

    return tuple(lora_indices), tuple(scalings), tuple(dropout_ps), tuple(dropout_trainings), lora_weights


def install_packed_muse_glimmer_projections(model: nn.Module) -> int:
    """Pack frozen base weights of Muse Glimmer's shared-input projections (``qkv+gate`` and ``gate+up``) into single
    contiguous GEMM matrices aliased back onto their ``nn.Linear`` parameters. Restricted to PEFT LoRA models whose
    base weights stay frozen and are not serialized by adapter ``save_pretrained``. Idempotent."""
    if not muse_glimmer_kernels_enabled() or not fused_lora_linear_enabled():
        return 0
    if find_peft_model(model) is None:
        return 0

    packed_groups = 0
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextAttention):
            if getattr(module, _PACKED_QKVG_ATTR, None) is not None:
                packed_groups += 1
                continue
            # Do not reorder an adapted gate_proj's dropout ahead of non-zero attention_dropout.
            if isinstance(module.gate_proj, PeftLoraLinear) and module.attention_dropout > 0.0:
                continue
            group = _pack_frozen_group((module.q_proj, module.k_proj, module.v_proj, module.gate_proj))
            if group is not None:
                setattr(module, _PACKED_QKVG_ATTR, group)
                packed_groups += 1
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP):
            if getattr(module, _PACKED_GU_ATTR, None) is not None:
                packed_groups += 1
                continue
            group = _pack_frozen_group((module.gate_proj, module.up_proj))
            if group is not None:
                setattr(module, _PACKED_GU_ATTR, group)
                packed_groups += 1

    if packed_groups and is_global_main_process():
        logger.info(f"Packed {packed_groups} shared-input Muse Glimmer frozen projection group(s)")
    return packed_groups


def _patch_centered_rms_norm() -> None:
    owner = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, ("self", "x"), "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            _is_plain_cuda_tensor(x)
            and x.shape[-1] <= MAX_CENTERED_RMS_DIM
            and _is_plain_cuda_tensor(self.weight)
            and self.weight.dtype == x.dtype
        ):
            return centered_rms_norm(x, self.weight, self.eps)
        return stock(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)


def _patch_text_decoder_layer() -> None:
    owner = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "apply_muse_glimmer_patches",
    )

    @takes_legacy_cache_names
    @functools.wraps(stock)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        if not (
            _is_plain_cuda_tensor(hidden_states)
            and hidden_states.shape[-1] <= MAX_CENTERED_RMS_DIM
            and _is_plain_centered_norm(self.input_layernorm, hidden_states.dtype)
            and _is_plain_centered_norm(self.post_attention_layernorm, hidden_states.dtype)
            and _is_plain_centered_norm(self.pre_feedforward_layernorm, hidden_states.dtype)
            and _is_plain_centered_norm(self.post_feedforward_layernorm, hidden_states.dtype)
        ):
            return stock(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        residual = hidden_states
        normed = centered_rms_norm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        residual, mlp_in = centered_rms_norm_residual_add_norm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.weight,
            self.pre_feedforward_layernorm.eps,
        )
        mlp_out = self.mlp(mlp_in)
        return centered_rms_norm_residual_add(
            mlp_out,
            residual,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)


def _patch_text_attention() -> None:
    owner = modeling_muse_glimmer.MuseGlimmerTextAttention
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(
        stock,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
        "apply_muse_glimmer_patches",
    )

    @takes_legacy_cache_names
    @functools.wraps(stock)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        head_dim = self.head_dim
        is_pow2_head_dim = head_dim >= 16 and head_dim <= 256 and (head_dim & (head_dim - 1)) == 0
        if not (
            cache is None
            and _is_plain_cuda_tensor(hidden_states)
            and hidden_states.ndim == 3
            and is_pow2_head_dim
            and type(self.qk_norm) is modeling_muse_glimmer.MuseGlimmerRMSNorm
            and not self.qk_norm.with_scale
            and not _has_hooks(self.qk_norm)
            and (
                position_embeddings is None
                or (
                    _is_plain_cuda_tensor(position_embeddings[0])
                    and _is_plain_cuda_tensor(position_embeddings[1])
                )
            )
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
        packed_group: _PackedProjectionGroup | None = getattr(self, _PACKED_QKVG_ATTR, None)
        resolved = (
            _resolve_packed_group_call(
                packed_group, (self.q_proj, self.k_proj, self.v_proj, self.gate_proj), hidden_states
            )
            if packed_group is not None
            else None
        )
        if resolved is not None:
            lora_indices, scalings, dropout_ps, dropout_trainings, lora_weights = resolved
            qkvg = fused_shared_input_lora_packed(
                hidden_states,
                packed_group.weight,
                packed_group.slices,
                lora_indices,
                scalings,
                dropout_ps,
                dropout_trainings,
                *lora_weights,
            )
            dq = packed_group.slices[0][1] - packed_group.slices[0][0]
            dk = packed_group.slices[1][1] - packed_group.slices[1][0]
            dv = packed_group.slices[2][1] - packed_group.slices[2][0]
            q_raw, k_raw, v_raw, gate = split_packed_qkvg(qkvg, dq, dk, dv)
        else:
            q_raw = self.q_proj(hidden_states)
            k_raw = self.k_proj(hidden_states)
            v_raw = self.v_proj(hidden_states)
            gate = None

        query_states, key_states = fused_qk_norm_rope(
            q_raw, k_raw, position_embeddings, head_dim, self.qk_norm.eps, self.qk_scale_factor
        )
        value_states = v_raw.view(*input_shape, -1, head_dim).transpose(1, 2)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1)
        if gate is None:
            gate = self.gate_proj(hidden_states)
        o_fast = (
            extract_fast_lora_params(self.o_proj, attn_output)
            if (
                fused_lora_linear_enabled()
                and type(self.o_proj) is PeftLoraLinear
                and not _has_hooks(self.o_proj)
            )
            else None
        )
        if o_fast is not None and o_fast[1] is None:
            base_w, _, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training = o_fast
            attn_output = fused_mul_sigmoid_lora_linear(
                attn_output, gate, base_w, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training
            )
        else:
            attn_output = fused_mul_sigmoid(attn_output, gate)
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)


def _patch_text_mlp() -> None:
    owner = modeling_muse_glimmer.MuseGlimmerTextMLP
    stock = owner.forward
    if getattr(stock, _PATCHED_ATTR, False):
        return
    verify_upstream_parameters(stock, ("self", "x"), "apply_muse_glimmer_patches")

    @functools.wraps(stock)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_plain_cuda_tensor(x) and fused_glu_enabled():
            silu = getattr(self, "_halo_is_silu", None)
            if silu is None:
                silu = is_silu_activation(self.act_fn)
                self._halo_is_silu = silu
            if silu:
                packed_group: _PackedProjectionGroup | None = getattr(self, _PACKED_GU_ATTR, None)
                if packed_group is not None:
                    resolved = _resolve_packed_group_call(packed_group, (self.gate_proj, self.up_proj), x)
                    if resolved is not None:
                        lora_indices, scalings, dropout_ps, dropout_trainings, lora_weights = resolved
                        gu = fused_shared_input_lora_packed(
                            x,
                            packed_group.weight,
                            packed_group.slices,
                            lora_indices,
                            scalings,
                            dropout_ps,
                            dropout_trainings,
                            *lora_weights,
                        )
                        down_fast = (
                            extract_fast_lora_params(self.down_proj, gu)
                            if (type(self.down_proj) is PeftLoraLinear and not _has_hooks(self.down_proj))
                            else None
                        )
                        if down_fast is not None and down_fast[1] is None:
                            base_w, _, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training = down_fast
                            return fused_packed_silu_glu_lora_linear(
                                gu, base_w, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training
                            )
                        return self.down_proj(_SILU_GLU.packed(gu))
                return self.down_proj(_SILU_GLU(self.gate_proj(x), self.up_proj(x)))
        return stock(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)


def _warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile every Muse Glimmer Triton forward and backward kernel once at post-load finalization."""
    if not muse_glimmer_kernels_enabled():
        return
    sample_layer = next(
        (m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer)),
        None,
    )
    if sample_layer is None:
        return
    w = sample_layer.input_layernorm.weight
    if not _is_plain_cuda_tensor(w):
        return

    device, dtype = w.device, w.dtype
    hidden = sample_layer.hidden_size
    if hidden > MAX_CENTERED_RMS_DIM:
        return
    attn = getattr(sample_layer.self_attn, "original_attention", sample_layer.self_attn)
    head_dim = attn.head_dim
    q_proj = getattr(attn.q_proj, "base_layer", attn.q_proj)
    k_proj = getattr(attn.k_proj, "base_layer", attn.k_proj)
    n_q_heads = q_proj.out_features // head_dim
    n_kv_heads = k_proj.out_features // head_dim
    inter = sample_layer.mlp.intermediate_size

    with torch.random.fork_rng(devices=[device]):
        seq = 16
        # Warm both frozen-weight and trainable-weight norm backward paths.
        for trainable in (False, True):
            x = torch.randn((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            res = torch.randn((1, seq, hidden), device=device, dtype=dtype, requires_grad=True)
            nw1 = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=trainable)
            nw2 = torch.zeros((hidden,), device=device, dtype=dtype, requires_grad=trainable)
            y = centered_rms_norm(x, nw1, 1e-5)
            h, pre = centered_rms_norm_residual_add_norm(y, res, nw1, 1e-8, nw2, 1e-5)
            out = centered_rms_norm_residual_add(pre, h, nw2, 1e-8)
            out.sum().backward()

        # Warm RoPE (per-batch and broadcast cos/sin) and NoPE QK-norm kernels (both contiguous and row-strided).
        q_w = n_q_heads * head_dim
        k_w = n_kv_heads * head_dim
        for bsz, cos_bsz in ((1, 1), (1, 0), (2, 1), (2, 2)):
            qkvg = torch.randn((bsz, seq, q_w + k_w + k_w + q_w), device=device, dtype=dtype, requires_grad=True)
            q, k, _, g_strided = split_packed_qkvg(qkvg, q_w, k_w, k_w)
            pe = (
                (
                    torch.ones((cos_bsz, seq, head_dim), device=device, dtype=dtype),
                    torch.zeros((cos_bsz, seq, head_dim), device=device, dtype=dtype),
                )
                if cos_bsz > 0
                else None
            )
            qo, ko = fused_qk_norm_rope(q, k, pe, head_dim, 1e-5, float(attn.qk_scale_factor))
            ao = torch.randn((bsz, seq, q_w), device=device, dtype=dtype, requires_grad=True)
            gated = fused_mul_sigmoid(ao, g_strided)
            (qo.sum() + ko.sum() + gated.sum()).backward()

        # Warm contiguous attention output gate and both split/packed SwiGLU combines at the model's exact widths.
        ag = torch.randn((1, seq, q_w), device=device, dtype=dtype, requires_grad=True)
        ao = torch.randn((1, seq, q_w), device=device, dtype=dtype, requires_grad=True)
        fused_mul_sigmoid(ao, ag).sum().backward()

        if fused_glu_enabled():
            g = torch.randn((1, seq, inter), device=device, dtype=dtype, requires_grad=True)
            u = torch.randn((1, seq, inter), device=device, dtype=dtype, requires_grad=True)
            _SILU_GLU(g, u).sum().backward()
            gu = torch.randn((1, seq, 2 * inter), device=device, dtype=dtype, requires_grad=True)
            _SILU_GLU.packed(gu).sum().backward()
            if fused_lora_linear_enabled() and dtype in _PACKED_DTYPES:
                warm_fused_activation_lora_kernels(device, dtype, inter, q_w)


def apply_muse_glimmer_patches() -> None:
    """Install fused CUDA forwards on Muse Glimmer's text decoder classes and register their warm-up. Idempotent."""
    if not muse_glimmer_kernels_enabled():
        return
    _patch_centered_rms_norm()
    _patch_text_decoder_layer()
    _patch_text_attention()
    _patch_text_mlp()
    register_kernel_warmup(_warm_muse_glimmer_kernels)
    if is_global_main_process():
        logger.info("Patched Muse Glimmer text decoder onto fused CUDA kernels")
