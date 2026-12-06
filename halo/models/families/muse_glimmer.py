"""Fused CUDA forwards for Muse Glimmer's text decoder layers, registered via :func:`apply_muse_glimmer_patches` and
warmed at post-load finalization. Off CUDA, on fp64, or on hooked/DTensor/cached calls, falls back to upstream."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, fused_glu_enabled, is_silu_activation
from halo.kernels.muse_glimmer import (
    MAX_CENTERED_RMS_DIM,
    centered_rms_norm,
    centered_rms_norm_residual_add,
    centered_rms_norm_residual_add_norm,
    fused_mul_sigmoid,
    fused_qk_norm_rope,
    muse_glimmer_kernels_enabled,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_kernels"
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_FAST_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SILU_GLU = GluCombine.silu()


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
        q_raw = self.q_proj(hidden_states)
        k_raw = self.k_proj(hidden_states)
        v_raw = self.v_proj(hidden_states)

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
        gate = self.gate_proj(hidden_states)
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

        # Warm RoPE (per-batch and broadcast cos/sin) and NoPE QK-norm kernels.
        for bsz, cos_bsz in ((1, 1), (1, 0), (2, 1), (2, 2)):
            q = torch.randn((bsz, seq, n_q_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
            k = torch.randn((bsz, seq, n_kv_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
            pe = (
                (
                    torch.ones((cos_bsz, seq, head_dim), device=device, dtype=dtype),
                    torch.zeros((cos_bsz, seq, head_dim), device=device, dtype=dtype),
                )
                if cos_bsz > 0
                else None
            )
            qo, ko = fused_qk_norm_rope(q, k, pe, head_dim, 1e-5, float(attn.qk_scale_factor))
            (qo.sum() + ko.sum()).backward()

        # Warm attention output gate and SwiGLU combine at the model's exact widths.
        ag = torch.randn((1, seq, n_q_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
        ao = torch.randn((1, seq, n_q_heads * head_dim), device=device, dtype=dtype, requires_grad=True)
        fused_mul_sigmoid(ao, ag).sum().backward()

        if fused_glu_enabled():
            g = torch.randn((1, seq, inter), device=device, dtype=dtype, requires_grad=True)
            u = torch.randn((1, seq, inter), device=device, dtype=dtype, requires_grad=True)
            _SILU_GLU(g, u).sum().backward()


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
