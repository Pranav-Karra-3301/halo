"""The ``inkling2_relative_flex`` attention: Inkling 2's relative logits and query-conditioned sinks on compiled
FlexAttention with one block mask per row and forward. On Blackwell CUDA, unpadded single-document full-attention rows
longer than ``rel_extent`` split the near window on FlexAttention and the bias-free far causal pass on FA4
(``flash_attn.cute``), combined under one exact fp32 softmax normalizer with the sinks. KV-cache decode runs eager."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.attention_residual import warm_attention_residual_kernels
from halo.kernels.attention_sink import (
    combine_near_far_sinks_and_transpose,
    scale_attention_sinks_and_transpose,
    warm_attention_sink_kernels,
)
from halo.kernels.frozen_head_loss import warm_frozen_head_loss_kernels
from halo.kernels.inkling2_gates import warm_inkling2_gate_kernels
from halo.kernels.inkling2_rel_attn import (
    factorized_rel_attn_near,
    factorized_rel_attn_with_sink,
    supports_factorized_rel_attn,
    warm_inkling2_rel_attn_kernels,
)
from halo.kernels.l2_clip import warm_l2_clip_kernels
from halo.kernels.short_convolution import warm_short_convolution_kernels
from halo.models.attention.fa4_entry_points import load_fa4_func
from halo.models.attention.layout import positions_restart
from halo.models.attention.tensor_memo import cached_on_tensor
from halo.models.introspection.config_access import text_config

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_SHARED_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_shared_block_masks"
_RESTARTS_ATTR = "_inkling2_restarts"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)
_SLIDING_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
)

# Forward and backward tiles of the 16-bit head_dim-128 kernels: BLOCK_M=64, BLOCK_N=128 with num_stages=2 raises
# SM occupancy without exceeding SM100's 227 KiB shared memory per block, while keeping the 32x64 / 64x32 backward
# tiles that fit captured-bias gradients. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {
    "BLOCK_M": 64,
    "BLOCK_N": 128,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_stages": 2,
}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs row by row, and a
# shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1
# Pinned FA4 4.0.0b37's dedicated Blackwell 256-wide backward rejects dLSE, so only widths 64 and 128 use Near+Far FA4.
_FA4_HEAD_DIMS = (64, 128)


# Installed by ``halo.models.attention.selection`` (owner of ``FLASH_ATTENTION_DETERMINISTIC``); fails safe when unset.
_fa4_deterministic_predicate: Callable[[], bool] | None = None


def register_fa4_determinism_check(predicate: Callable[[], bool]) -> None:
    """Register the canonical flash-attention determinism reader for Near+Far FA4 gating."""
    global _fa4_deterministic_predicate
    _fa4_deterministic_predicate = predicate


def _fa4_far_supported(device: torch.device, dtype: torch.dtype, head_dim: int) -> bool:
    """True when the Blackwell FA4 far pass is safe: SM100+, 16-bit, head_dim in (64, 128), and non-deterministic."""
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16) or head_dim not in _FA4_HEAD_DIMS:
        return False
    if torch.cuda.get_device_capability(device)[0] < 10:
        return False
    if torch.are_deterministic_algorithms_enabled():
        return False
    return _fa4_deterministic_predicate is not None and not _fa4_deterministic_predicate()


def _flex_attention_batched(*args, **kwargs):
    """Distinct Python code object so Dynamo tracks batched ``B > 1`` graphs in their own cache budget."""
    return flex_attention(*args, **kwargs)


def _flex_attention_window(*args, **kwargs):
    """Distinct Python code object so in-window ``B == 1`` graphs keep their own Dynamo cache budget."""
    return flex_attention(*args, **kwargs)


def _flex_attention_window_batched(*args, **kwargs):
    """Distinct Python code object so in-window ``B > 1`` graphs keep their own Dynamo cache budget."""
    return flex_attention(*args, **kwargs)


# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph. Separate helpers keep single/batched and
# full/in-window caches well below Dynamo's cache limit.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
_compiled_flex_batched = torch.compile(_flex_attention_batched, dynamic=True)
_compiled_flex_window = torch.compile(_flex_attention_window, dynamic=True)
_compiled_flex_window_batched = torch.compile(_flex_attention_window_batched, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class FactorizedRelativeBias(NamedTuple):
    """Unmaterialized ``[B, H, Q, d_rel]`` states and ``[d_rel, rel_extent]`` projection for fused Triton attention."""

    states: torch.Tensor
    proj: torch.Tensor


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def positions_have_restart(position_ids: torch.Tensor) -> bool:
    """Cached per-tensor restart check, invalidated on in-place mutation and bypassed in inference mode."""
    return cached_on_tensor(position_ids, _RESTARTS_ATTR, None, lambda: positions_restart(position_ids))


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _row_block_masks(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> list[BlockMask]:
    """One mask per batch row, each over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length``
    reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""

    def _build() -> list[BlockMask]:
        first = _first_keys(position_ids, window, batch, length)
        if padding_mask is None:
            valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
        else:
            valid = padding_mask.bool().to(torch.int32)
        if length < _MIN_ROW_LENGTH:
            tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
            first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
            valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
        # Each row's bounds as tensors of their own: the compiled graph guards on the batch size of a view's base.
        return [
            _row_block_mask(row_first.clone(), row_valid.clone())
            for row_first, row_valid in zip(first, valid, strict=True)
        ]

    return cached_on_tensor(
        position_ids, _BLOCK_MASKS_ATTR, (window, batch, length), _build, extra_tensors=(padding_mask,)
    )


def _shared_block_mask(position_ids: torch.Tensor, window: int | None, length: int) -> BlockMask:
    """One ``B=None`` block mask broadcast across every row of an unpadded batch sharing a ``[1, seq]``
    ``position_ids``."""

    def _build() -> BlockMask:
        first = _first_keys(position_ids, window, 1, length)[0]
        if length < _MIN_ROW_LENGTH:
            tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
            first = torch.cat([first, tail], dim=-1)
        eff_len = first.shape[0]
        first = first.clone()

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx <= q_idx) & (kv_idx >= first[q_idx])

        with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
            return _compiled_block_mask(mask_mod, B=None, H=None, Q_LEN=eff_len, KV_LEN=eff_len, device=first.device)

    return cached_on_tensor(position_ids, _SHARED_BLOCK_MASKS_ATTR, (window, length), _build)


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[B, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _relative_score_mod_in_window(position_bias: torch.Tensor):
    """Adds the ``[B, heads, q_len, rel_extent]`` entry directly when every valid key lies within ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        return score + position_bias[b, h, q_idx, torch.clamp(q_idx - kv_idx, 0, extent - 1)]

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def _run_flex_pass(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    position_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float,
    enable_gqa: bool,
    kernel_options: dict | None,
    *,
    batch: int,
    length: int,
    use_batched: bool,
    in_window: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    mod_builder = _relative_score_mod_in_window if in_window else _relative_score_mod
    single_fn = _compiled_flex_window if (in_window and query.is_cuda) else _compiled_flex
    batched_fn = _compiled_flex_window_batched if in_window else _compiled_flex_batched

    if batch == 1:
        (block_mask,) = _row_block_masks(position_ids, attention_mask, window, 1, length)
        out, aux = single_fn(
            query,
            key,
            value,
            score_mod=mod_builder(position_bias),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=enable_gqa,
            return_aux=AuxRequest(lse=True),
            kernel_options=kernel_options,
        )
        return out, aux.lse
    if use_batched:
        block_mask = _shared_block_mask(position_ids, window, length)
        out, aux = batched_fn(
            query,
            key,
            value,
            score_mod=mod_builder(position_bias),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=enable_gqa,
            return_aux=AuxRequest(lse=True),
            kernel_options=kernel_options,
        )
        return out, aux.lse

    block_masks = _row_block_masks(position_ids, attention_mask, window, batch, length)
    outputs, normalizers = [], []
    # One split per tensor instead of per-row ``t[row:row+1]`` avoids O(batch^2) SliceBackward0 zero-fills.
    for q_row, k_row, v_row, b_row, block_mask in zip(
        query.split(1, dim=0),
        key.split(1, dim=0),
        value.split(1, dim=0),
        position_bias.split(1, dim=0),
        block_masks,
        strict=True,
    ):
        row_out, aux = single_fn(
            q_row,
            k_row,
            v_row,
            score_mod=mod_builder(b_row),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=enable_gqa,
            return_aux=AuxRequest(lse=True),
            kernel_options=kernel_options,
        )
        outputs.append(row_out)
        normalizers.append(aux.lse)
    return torch.cat(outputs, dim=0), torch.cat(normalizers, dim=0)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | FactorizedRelativeBias | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits or a :class:`FactorizedRelativeBias`, ``sinks`` ``[B, H, Q, 1]``,
    ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. On CUDA single-document unpadded rows with a factorized bias,
    sliding/in-window layers and Blackwell Near+Far FA4 near passes run the fused rank-``d_rel`` Triton FlashAttention
    kernel directly without materializing ``[B, H, Q, rel_extent]`` in HBM.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, head_dim = query.shape
    factorized_bias = position_bias if isinstance(position_bias, FactorizedRelativeBias) else None
    if key.shape[2] != length:
        dense_bias = factorized_bias.states @ factorized_bias.proj if factorized_bias is not None else position_bias
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=dense_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    if factorized_bias is not None:
        extent = factorized_bias.proj.shape[-1]
    else:
        extent = position_bias.shape[-1]
        if position_bias.shape != (batch, query.shape[1], length, extent):
            raise ValueError(
                f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
                f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
            )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")

    # Fast path: factorized rank-d_rel Triton FlashAttention (avoids materializing [B, H, Q, rel_extent] in HBM).
    if (
        factorized_bias is not None
        and attention_mask is None
        and position_ids.shape[0] == 1
        and not positions_have_restart(position_ids)
        and supports_factorized_rel_attn(query, key, value, factorized_bias.states, factorized_bias.proj, extent)
    ):
        if sliding_window == extent or (sliding_window is None and length <= extent):
            with torch.autocast(query.device.type, enabled=False):
                return (
                    factorized_rel_attn_with_sink(
                        query, key, value, factorized_bias.states, factorized_bias.proj, sinks, scaling, extent
                    ),
                    None,
                )
        if (
            sliding_window is None
            and length > extent
            and _fa4_far_supported(query.device, query.dtype, head_dim)
            and (fa4_fn := load_fa4_func()) is not None
        ):
            with torch.autocast(query.device.type, enabled=False):
                out_near, lse_near = factorized_rel_attn_near(
                    query, key, value, factorized_bias.states, factorized_bias.proj, scaling, extent
                )
                q_far = query[:, :, extent:, :].transpose(1, 2).contiguous()
                k_far = key[:, :, :-extent, :].transpose(1, 2).contiguous()
                v_far = value[:, :, :-extent, :].transpose(1, 2).contiguous()
                out_far, lse_far = fa4_fn(q_far, k_far, v_far, softmax_scale=scaling, causal=True, return_lse=True)
            return combine_near_far_sinks_and_transpose(out_near, lse_near, out_far, lse_far, sinks, extent), None

    if factorized_bias is not None:
        position_bias = factorized_bias.states @ factorized_bias.proj

    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        position_bias = torch.nn.functional.pad(position_bias.contiguous(), (0, 0, 0, padding))
    else:
        # The compiled graph guards on strides, and contiguous [B, H, Q, extent] avoids strided dBias copies.
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        position_bias = position_bias.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    # Custom 64x128 tiles exceed Blackwell's 232 KB shared-memory limit at head_dim=256 (328 KB); let Inductor auto-tile
    # wider heads while keeping 64x128 for Inkling 2's 128-wide attention layers.
    kernel_options = None if (query.dtype == torch.float32 or head_dim > 128) else _KERNEL_OPTIONS
    enable_gqa = key.shape[1] != query.shape[1]
    use_batched = query.is_cuda and batch > 1 and attention_mask is None and position_ids.shape[0] == 1

    fa4_fn = (
        load_fa4_func()
        if (
            sliding_window is None
            and padding == 0
            and length > extent
            and _fa4_far_supported(query.device, query.dtype, head_dim)
            and attention_mask is None
            and position_ids.shape[0] == 1
            and not positions_have_restart(position_ids)
        )
        else None
    )

    if fa4_fn is not None:
        with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
            out_near, lse_near = _run_flex_pass(
                query,
                key,
                value,
                position_bias,
                position_ids,
                None,
                extent,
                scaling,
                enable_gqa,
                kernel_options,
                batch=batch,
                length=length,
                use_batched=use_batched,
                in_window=True,
            )
            q_far = query[:, :, extent:, :].transpose(1, 2).contiguous()
            k_far = key[:, :, :-extent, :].transpose(1, 2).contiguous()
            v_far = value[:, :, :-extent, :].transpose(1, 2).contiguous()
            out_far, lse_far = fa4_fn(q_far, k_far, v_far, softmax_scale=scaling, causal=True, return_lse=True)
        return combine_near_far_sinks_and_transpose(out_near, lse_near, out_far, lse_far, sinks, extent), None

    in_window = query.is_cuda and ((sliding_window is not None and sliding_window <= extent) or length <= extent)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out, lse = _run_flex_pass(
            query,
            key,
            value,
            position_bias,
            position_ids,
            attention_mask,
            sliding_window,
            scaling,
            enable_gqa,
            kernel_options,
            batch=batch,
            length=length,
            use_batched=use_batched,
            in_window=in_window,
        )
    if padding:
        out = out[:, :, :length]
        lse = lse[:, :, :length]
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    return scale_attention_sinks_and_transpose(out, lse, sinks), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _all_attention_calls(model: torch.nn.Module, *, flex_only: bool) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES)
        and (not flex_only or module.config._attn_implementation == INKLING2_RELATIVE_FLEX)
    }


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return _all_attention_calls(model, flex_only=True)


def _warmup_windows(model: torch.nn.Module) -> dict[_WarmupCall, set[int | None]]:
    windows: dict[_WarmupCall, set[int | None]] = {}
    for module in model.modules():
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX:
            call = _WarmupCall(
                module.num_heads, module.num_key_value_heads, module.head_dim, module.rel_extent, module.scaling
            )
            windows.setdefault(call, set()).add(
                module.rel_extent if isinstance(module, _SLIDING_ATTENTION_CLASSES) else None
            )
    return windows


def _warm_inkling2_layer_kernels(
    model: torch.nn.Module, all_calls: set[_WarmupCall], *, dtype: torch.dtype, device: torch.device
) -> None:
    """Warm non-attention Inkling 2 CUDA kernels whenever Inkling 2 layers exist, independent of attention backend."""
    if device.type != "cuda" or not all_calls:
        return
    cfg = text_config(getattr(model, "config", None))
    hidden = getattr(cfg, "hidden_size", None)
    if isinstance(hidden, int) and hidden > 0:
        num_layers = getattr(cfg, "num_hidden_layers", 0)
        block_layers = getattr(cfg, "n_layers_per_attn_res_block", 0)
        max_blocks = max(10, (num_layers // block_layers) + 1) if (num_layers and block_layers) else 16
        warm_attention_residual_kernels(device, dtype, hidden, max_blocks=max_blocks)
        warm_inkling2_gate_kernels(device, dtype, hidden)
        d_rel = getattr(cfg, "d_rel", 16)
        for call in sorted(all_calls, key=str):
            warm_short_convolution_kernels(device, dtype, hidden, call.kv_heads, call.head_dim)
            warm_l2_clip_kernels(device, dtype, call.head_dim, d_rel, call.heads, call.kv_heads)
        vocab = getattr(cfg, "unpadded_vocab_size", getattr(cfg, "vocab_size", 0))
        softcap = getattr(cfg, "final_logit_softcapping", None)
        if isinstance(vocab, int) and vocab > 0:
            warm_frozen_head_loss_kernels(device, dtype, hidden, vocab, softcap)


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph, FlexAttention and FA4 Near+Far graphs per attention signature, and Inkling 2's
    non-attention Triton kernels so no rank compiles one mid-run. Rank-local; the caller fences it."""
    all_calls = _all_attention_calls(model, flex_only=False)
    calls = _all_attention_calls(model, flex_only=True)
    if not all_calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    _warm_inkling2_layer_kernels(model, all_calls, dtype=dtype, device=device)
    if not calls:
        return
    call_windows = _warmup_windows(model)
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for records_grad in (True, False):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                None,
                call.scaling,
                position_bias=zeros(1, call.heads, seq, call.extent),
                sinks=zeros(1, seq, call.heads, 1).transpose(1, 2),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
        if device.type == "cuda":
            warm_attention_sink_kernels(device, dtype, call.head_dim)
            cfg = text_config(getattr(model, "config", None))
            d_rel = getattr(cfg, "d_rel", 16)
            warm_inkling2_rel_attn_kernels(
                device,
                dtype,
                heads=call.heads,
                kv_heads=call.kv_heads,
                head_dim=call.head_dim,
                d_rel=d_rel,
                window=call.extent,
                include_near=(None in call_windows.get(call, {None})),
            )
            # Warm tile-aligned B=1 and tile-aligned & ragged B=2 graphs (training & forward-only), covering both
            # sliding in-window FlexAttention and full Near+Far FA4 on unpacked rows.
            for win in sorted(call_windows.get(call, {None}), key=lambda v: -1 if v is None else v):
                warm_shapes = ((1, 2 * span), (2, 2 * span), (2, 2 * span + 3))
                if win is None and call.extent + 1 >= _MIN_ROW_LENGTH:
                    warm_shapes = ((1, call.extent + 1), (2, call.extent + 1), *warm_shapes)
                for warm_batch, warm_seq in warm_shapes:
                    warm_pos = torch.arange(warm_seq, device=device).unsqueeze(0)
                    for records_grad in (True, False):

                        def wzeros(*shape, records_grad=records_grad) -> torch.Tensor:
                            return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                        out, _ = inkling2_relative_flex_attention(
                            None,
                            wzeros(warm_batch, call.heads, warm_seq, call.head_dim),
                            wzeros(warm_batch, call.kv_heads, warm_seq, call.head_dim),
                            wzeros(warm_batch, call.kv_heads, warm_seq, call.head_dim),
                            None,
                            call.scaling,
                            sliding_window=win,
                            position_bias=wzeros(warm_batch, call.heads, warm_seq, call.extent),
                            sinks=wzeros(warm_batch, warm_seq, call.heads, 1).transpose(1, 2),
                            position_ids=warm_pos,
                        )
                        if records_grad:
                            out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
