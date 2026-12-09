"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import resolve_softcapped_glu_mul
from halo.kernels.router_topk import (
    fused_sigmoid_topk_router,
    supports_fused_sigmoid_topk_router,
    warm_router_topk_kernels,
)
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused single-launch sigmoid-biased top-k router on CUDA when ungrouped, non-replay, and unsharded; falls
        back cleanly to the base path otherwise."""
        if (
            flat.is_cuda
            and self.n_group == 1
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and not isinstance(self.gate, FSDPModule)
            and not (
                self.gate._forward_hooks
                or self.gate._forward_pre_hooks
                or self.gate._backward_hooks
                or self.gate._backward_pre_hooks
            )
        ):
            weight = self.gate.weight
            if not isinstance(weight, DTensor):
                target = self._native_balancing_target()
                if target is None and self._native_balancing_attr and not self._native_slot_absence_is_legal():
                    return super()._route_hidden_states(flat, **kwargs)
                native_bias = getattr(*target) if target is not None else None
                transient_bias = self._transient_balancing_bias(flat)
                if native_bias is not None and transient_bias is not None:
                    bias = native_bias + transient_bias
                else:
                    bias = native_bias if native_bias is not None else transient_bias
                if (bias is None or not isinstance(bias, DTensor)) and supports_fused_sigmoid_topk_router(
                    flat, weight, self.top_k, bias
                ):
                    return fused_sigmoid_topk_router(
                        flat,
                        weight,
                        bias,
                        self.top_k,
                        self.routed_scaling_factor,
                        self._TOPK_WEIGHT_NORM_EPS,
                    )
        return super()._route_hidden_states(flat, **kwargs)

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        was_warmed = self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if not was_warmed and self._expert_kernels_warmed and device.type == "cuda":
            warm_router_topk_kernels(device, dtype, hidden, self.num_experts, top_k)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine: fused through ``GluCombine`` where the
        expert-kernel warmup covers it (grouped GEMM or ``ep_size > 1``), else the bound eager ``forward``."""
        self.act_fn = experts.act_fn
        fused = resolve_softcapped_glu_mul(experts.act_fn) if (self._use_grouped_mm or self.ep_size > 1) else None
        self._fused_glu_mul = fused if fused is not None else experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
