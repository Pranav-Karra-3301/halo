#!/usr/bin/env python
"""CPU unit tests for the Muse Glimmer optimization stack: prefix adaptive checkpointing math and callback,
head-chunk sizing, CPU fallbacks for Muse Glimmer family patches and fused LoRA linear, and AdamWBF16 caching."""

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import masking_utils

from halo.callbacks.gradient_checkpointing_plan import AdaptiveSingleGpuCheckpointingCallback
from halo.kernels.head_cross_entropy import DEFAULT_HEAD_CHUNK_ROWS, resolve_head_chunk_rows
from halo.models.attention.backend_setup import ALL_ATTENDED_MEMO_ATTR, patch_transformers_packed_sequence_probe
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, install_packed_muse_glimmer_projections
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_prefix_checkpointing_policy,
    predict_prefix_peak,
    resolve_prefix_checkpoint_count,
    scale_step_memory_to_max_tokens,
)
from halo.models.lora_fast_linear import install_fused_lora_linear
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.sft import _extract_cpu_batch_meta
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def _step_mem(**overrides) -> StepMemory:
    base = {
        "peak": 1000,
        "head_phase_peak": 900,
        "backward_peak": 950,
        "layer_recompute_bytes": 110,
        "layer_input_bytes": 10,
        "reserved_peak": 1000,
        "non_torch_bytes": 0,
    }
    return StepMemory(**{**base, **overrides})


def test_prefix_checkpointing_math_and_layer_flags():
    step = _step_mem()
    num_layers = 8
    # Full checkpointing (M=8) matches baseline peak; zero checkpointing (M=0) adds 8 * 100 to head phase.
    assert predict_prefix_peak(step, num_layers, num_layers) == 1000
    assert predict_prefix_peak(step, num_layers, 0) == 1700
    # Monotonic: fewer checkpointed layers never decreases predicted peak.
    peaks = [predict_prefix_peak(step, num_layers, m) for m in range(num_layers + 1)]
    assert peaks == sorted(peaks, reverse=True)
    # Tight budget selects exact layer count M rather than coarsening to every_n_layers.
    m, predicted = resolve_prefix_checkpoint_count(step, num_layers, budget_bytes=1350)
    assert m == 4 and predicted <= 1350
    assert predict_prefix_peak(step, num_layers, 3) > 1350

    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    model.gradient_checkpointing_enable()
    num_text_layers = model.config.text_config.num_hidden_layers
    assert apply_prefix_checkpointing_policy(model, 3) == 3
    flags = [layer.gradient_checkpointing for layer in model.model.language_model.layers]
    assert flags == [i < 3 for i in range(num_text_layers)]


def test_scale_step_memory_scales_dynamic_delta_only():
    step = _step_mem(peak=600, head_phase_peak=580, backward_peak=600, layer_recompute_bytes=40, reserved_peak=620)
    # Same or smaller max_tokens returns step unchanged.
    assert scale_step_memory_to_max_tokens(step, base_allocated_bytes=500, measured_tokens=1024, max_tokens=1024) == step
    # 2x tokens scales only the dynamic delta above base_allocated_bytes (500), never the fixed model weights.
    scaled = scale_step_memory_to_max_tokens(step, base_allocated_bytes=500, measured_tokens=1024, max_tokens=2048)
    assert scaled is not None
    assert scaled.peak == 700
    assert scaled.head_phase_peak == 660
    assert scaled.backward_peak == 700
    assert scaled.layer_recompute_bytes == 80
    assert scaled.reserved_peak == 740
    # Refuses extreme (>4x) extrapolation.
    assert scale_step_memory_to_max_tokens(step, base_allocated_bytes=500, measured_tokens=256, max_tokens=4096) is None


def test_adaptive_callback_skips_relaxation_when_multimodal_seen():
    cb = AdaptiveSingleGpuCheckpointingCallback(num_layers=4, max_tokens=1024, total_device_bytes=10**12)
    cb.mark_multimodal()
    cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=0), None, model=None)
    cb.on_step_begin(SimpleNamespace(), SimpleNamespace(global_step=1), None, model=None)
    assert cb._probe is None


def test_adaptive_callback_restores_checkpointing_on_midrun_multimodal():
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float()
    model.gradient_checkpointing_enable()
    num_text_layers = model.config.text_config.num_hidden_layers
    apply_prefix_checkpointing_policy(model, 1)
    cb = AdaptiveSingleGpuCheckpointingCallback(num_layers=num_text_layers, max_tokens=1024, total_device_bytes=10**12)
    cb.checkpointed_layers = 1
    cb.mark_multimodal(model)
    assert cb.checkpointed_layers == num_text_layers
    assert all(layer.gradient_checkpointing for layer in model.model.language_model.layers)


def test_resolve_head_chunk_rows_respects_vocab_budget():
    assert resolve_head_chunk_rows(1024, 202048) == 1024
    assert resolve_head_chunk_rows(4096, 202048) == DEFAULT_HEAD_CHUNK_ROWS
    assert resolve_head_chunk_rows(32768, 202048) == DEFAULT_HEAD_CHUNK_ROWS
    assert resolve_head_chunk_rows(16384, 2_000_000) <= 512


def test_muse_glimmer_patches_and_fused_lora_fall_back_bitwise_on_cpu():
    torch.manual_seed(0)
    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).float().train()
    candidate = copy.deepcopy(base)
    apply_muse_glimmer_patches()
    apply_muse_glimmer_patches()  # idempotent

    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj", "gate_proj"])
    peft_base = get_peft_model(base, lora_cfg)
    peft_cand = get_peft_model(candidate, lora_cfg)
    peft_cand.load_state_dict(peft_base.state_dict())
    assert install_fused_lora_linear(peft_cand) > 0
    assert install_fused_lora_linear(peft_cand) > 0  # idempotent
    # Packed base weights are CUDA-only; CPU call stays a no-op.
    assert install_packed_muse_glimmer_projections(peft_cand) == 0

    ids = torch.randint(0, base.config.text_config.vocab_size, (2, 12), generator=torch.Generator().manual_seed(7))
    loss_ref = peft_base(input_ids=ids, labels=ids, use_cache=False).loss
    loss_ref.backward()
    loss_cand = peft_cand(input_ids=ids, labels=ids, use_cache=False).loss
    loss_cand.backward()

    assert torch.equal(loss_cand, loss_ref)
    checked = 0
    for (name, p_ref), (_, p_cand) in zip(peft_base.named_parameters(), peft_cand.named_parameters(), strict=True):
        if not p_ref.requires_grad:
            continue
        if p_ref.grad is None:
            assert p_cand.grad is None, name
        else:
            assert torch.equal(p_cand.grad, p_ref.grad), name
            checked += 1
    assert checked > 0


def test_adamw_bf16_cpu_step_with_cached_param_indices():
    torch.manual_seed(0)
    layer = nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    opt = AdamWBF16(
        [{"params": [layer.weight], "param_names": ["layer.weight"], "weight_decay": 0.01}],
        lr=1e-3,
        use_triton=False,
    )
    before = layer.weight.detach().clone()
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    layer(x).sum().backward()
    opt.step()
    assert not torch.equal(layer.weight.detach(), before)
    assert opt._static_plan is None

    # Step-skip rollback must preserve weights, keep _static_plan cleared, and allow a clean next step.
    saved = layer.weight.detach().clone()
    opt.zero_grad()
    layer(x).sum().backward()
    opt.skip_next_step_if(torch.tensor(True))
    opt.step()
    opt.settle_step(skipped=True)
    assert torch.equal(layer.weight.detach(), saved)
    assert opt._static_plan is None

    opt.step()
    assert not torch.equal(layer.weight.detach(), saved)


def test_extract_cpu_batch_meta_all_attended_and_valid_indices():
    batch_b1 = {
        "attention_mask": torch.ones((1, 6), dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 5, 6, -100, 7]], dtype=torch.long),
    }
    all_att, valid_idx, shifted_len = _extract_cpu_batch_meta(batch_b1)
    assert all_att is True
    assert shifted_len == 5
    assert valid_idx is not None and valid_idx.tolist() == [1, 2, 4]

    batch_b2 = {
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.long),
        "labels": torch.tensor([[1, 2, -100, 3], [4, 5, -100, -100]], dtype=torch.long),
    }
    all_att2, valid_idx2, shifted_len2 = _extract_cpu_batch_meta(batch_b2)
    assert all_att2 is False
    assert shifted_len2 == 8
    # Row 0 shifted: [2, -100, 3, -100] -> valid [0, 2]; Row 1 shifted: [5, -100, -100, -100] -> valid [4].
    assert valid_idx2 is not None and valid_idx2.tolist() == [0, 2, 4]


def test_flash_attention_mask_all_attended_memo():
    patch_transformers_packed_sequence_probe()
    cfg = SimpleNamespace(_attn_implementation="flash_attention_4")
    embeds = torch.zeros((2, 8, 16))
    patched = masking_utils._preprocess_mask_arguments

    all_ones = torch.ones((2, 8), dtype=torch.long)
    setattr(all_ones, ALL_ATTENDED_MEMO_ATTR, (all_ones._version, True))
    res_all_ones = patched(cfg, embeds, all_ones, None, torch.arange(8).unsqueeze(0), 0)
    assert res_all_ones[1] is None  # attention_mask reduced to None

    padded = torch.ones((2, 8), dtype=torch.long)
    padded[1, -1] = 0
    setattr(padded, ALL_ATTENDED_MEMO_ATTR, (padded._version, False))
    res_padded = patched(cfg, embeds, padded, None, torch.arange(8).unsqueeze(0), 0)
    assert res_padded[1] is not None  # padded mask preserved

    # Mutating a previously all-ones mask invalidates its memo via _version.
    all_ones[0, -1] = 0
    res_mutated = patched(cfg, embeds, all_ones, None, torch.arange(8).unsqueeze(0), 0)
    assert res_mutated[1] is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
