"""CPU tests for single-GPU Qwen3 LoRA SFT optimizations: adaptive GC budgeting, CUDA graph input/hook guards,
CPU batch metadata extraction, and AdamWBF16 stochastic-rounding seed helpers."""

import pytest
import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.gradient_checkpointing_plan import AdaptiveSingleGpuCheckpointingCallback, MemoryReader
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_linear import _derive_counter_init
from halo.models.cuda_graph_backbone import (
    _MAX_CAPTURE_TOKENS,
    BackboneCudaGraphRunner,
    _has_active_dropout,
    _has_blocking_hooks,
    _has_checkpointed_layer,
    _is_eligible_backbone_inputs,
)
from halo.models.families.qwen3 import _is_silu_qwen3_mlp
from halo.models.gradient_checkpointing_plan import (
    RECOMPUTE_GU_ATTR,
    RECOMPUTE_GU_BYTES_PER_TOK_ATTR,
    StepMemory,
    adaptive_single_gpu_budget_bytes,
    apply_prefix_checkpointing_policy,
    apply_two_tier_checkpointing_policy,
    predict_prefix_peak,
    predict_two_tier_peak,
    recompute_gu_bytes_per_token,
    resolve_prefix_checkpoint_count,
    resolve_two_tier_checkpoint_plan,
    scale_step_memory_to_max_tokens,
)
from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_from_mix, sr_seed_pair, sr_step_mix
from halo.trainers.single_gpu_sft import extract_cpu_batch_meta, is_uniform_causal_batch_cpu


class _DummyLayer(GradientCheckpointingLayer):
    def __init__(self, checkpointed: bool = True):
        super().__init__()
        self.gradient_checkpointing = checkpointed


class _DummyBackbone(nn.Module):
    def __init__(self, num_layers: int = 4, checkpointed: bool = True):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([_DummyLayer(checkpointed) for _ in range(num_layers)])


def test_prefix_checkpointing_budget_and_policy():
    gib = 2**30
    measured = StepMemory(
        peak=16 * gib,
        head_phase_peak=15 * gib,
        backward_peak=16 * gib,
        layer_recompute_bytes=1 * gib,
        layer_input_bytes=64 * 1024**2,
        reserved_peak=18 * gib,
        non_torch_bytes=1 * gib,
    )
    total = 178 * gib
    budget = adaptive_single_gpu_budget_bytes(measured, total)
    assert budget > 100 * gib

    ckpt_count, pred = resolve_prefix_checkpoint_count(measured, num_layers=36, budget_bytes=budget)
    assert ckpt_count == 0
    assert pred == predict_prefix_peak(measured, 36, 0)
    assert pred <= budget

    # Tight budget forces prefix layers to stay checkpointed.
    tight_count, tight_pred = resolve_prefix_checkpoint_count(measured, num_layers=36, budget_bytes=25 * gib)
    assert 0 < tight_count < 36
    assert tight_pred <= 25 * gib

    model = _DummyBackbone(num_layers=6, checkpointed=True)
    apply_prefix_checkpointing_policy(model, 2)
    assert [layer.gradient_checkpointing for layer in model.layers] == [True, True, False, False, False, False]


def test_scale_step_memory_to_max_tokens():
    gib = 2**30
    measured = StepMemory(
        peak=14 * gib,
        head_phase_peak=13 * gib,
        backward_peak=14 * gib,
        layer_recompute_bytes=200 * 1024**2,
        layer_input_bytes=16 * 1024**2,
        reserved_peak=15 * gib,
        non_torch_bytes=512 * 1024**2,
    )
    scaled = scale_step_memory_to_max_tokens(
        measured, base_allocated_bytes=10 * gib, measured_tokens=2048, max_tokens=4096
    )
    assert scaled is not None
    assert scaled.layer_recompute_bytes == 400 * 1024**2
    assert scaled.peak == 18 * gib
    assert (
        scale_step_memory_to_max_tokens(measured, base_allocated_bytes=10 * gib, measured_tokens=0, max_tokens=4096)
        is None
    )


def test_adaptive_callback_multimodal_reverts_checkpointing():
    model = _DummyBackbone(num_layers=4, checkpointed=True)
    apply_prefix_checkpointing_policy(model, 0)
    assert not any(layer.gradient_checkpointing for layer in model.layers)

    reader = MemoryReader(lambda: 0, lambda: 0, lambda: 0, lambda: None, lambda: 0)
    cb = AdaptiveSingleGpuCheckpointingCallback(
        num_layers=4, max_tokens=4096, total_device_bytes=178 * 2**30, reader=reader
    )
    cb.checkpointed_layers = 0
    cb.mark_multimodal(model)
    assert cb.checkpointed_layers == 4
    assert all(layer.gradient_checkpointing for layer in model.layers)


def test_cuda_graph_runner_guards():
    backbone = _DummyBackbone(num_layers=2, checkpointed=False)
    assert not _has_checkpointed_layer(backbone)
    backbone.layers[0].gradient_checkpointing = True
    assert _has_checkpointed_layer(backbone)
    backbone.layers[0].gradient_checkpointing = False

    # PEFT's make_inputs_require_grad hook on embed_tokens is permitted.
    def make_inputs_require_grad(module, args, output):
        return output

    h_embed = backbone.embed_tokens.register_forward_hook(make_inputs_require_grad)
    assert not _has_blocking_hooks(backbone)
    h_embed.remove()

    # Any other forward hook blocks CUDA graph capture.
    h_other = backbone.layers[0].register_forward_hook(lambda m, i, o: o)
    assert _has_blocking_hooks(backbone)
    h_other.remove()

    # Active training-mode dropout disables CUDA graph capture; p=0 or eval dropout is allowed.
    assert not _has_active_dropout(backbone)
    backbone.drop = nn.Dropout(p=0.05)
    backbone.train()
    assert _has_active_dropout(backbone)
    backbone.eval()
    assert not _has_active_dropout(backbone)
    backbone.train()
    backbone.drop = nn.Dropout(p=0.0)
    assert not _has_active_dropout(backbone)

    # CPU input_ids, position_ids, use_cache=True, and non-all-attended masks are rejected.
    cpu_ids = torch.zeros((1, 8), dtype=torch.long)
    assert _is_eligible_backbone_inputs({"input_ids": cpu_ids, "use_cache": False}, all_attended=True) is None
    assert _is_eligible_backbone_inputs({"input_ids": cpu_ids, "position_ids": cpu_ids}, all_attended=True) is None
    assert _is_eligible_backbone_inputs({"input_ids": cpu_ids, "use_cache": True}, all_attended=True) is None
    assert (
        _is_eligible_backbone_inputs(
            {"input_ids": cpu_ids, "attention_mask": torch.ones_like(cpu_ids)}, all_attended=False
        )
        is None
    )

    runner = BackboneCudaGraphRunner()
    assert (
        runner.maybe_forward(
            backbone, {"input_ids": cpu_ids}, all_attended=True, gc_settled=False, autocast_factory=lambda: None
        )
        is None
    )


def test_sr_seed_from_mix_matches_sr_seed_pair():
    key = 0xB165EED
    for step in (1, 2, 17, 100):
        step_mix = sr_step_mix(key, step)
        for name in (
            "model.layers.0.self_attn.q_proj.lora_A.default.weight",
            "model.layers.35.mlp.down_proj.lora_B.default.weight",
        ):
            idx = sr_param_index(name)
            assert sr_seed_from_mix(step_mix, idx) == sr_seed_pair(key, step, idx)[0]


def test_extract_cpu_batch_meta():
    labels_b1 = torch.tensor([[LABEL_IGNORE_INDEX, 10, LABEL_IGNORE_INDEX, 20, 30]])
    ids_b1 = torch.tensor([[1, 2, 3, 4, 5]])
    mask_all = torch.ones_like(labels_b1)
    cu_one_doc = torch.tensor([0, 5], dtype=torch.int32)
    all_att, uniform_causal, valid_idx, shifted_len = extract_cpu_batch_meta(
        {
            "input_ids": ids_b1,
            "attention_mask": mask_all,
            "labels": labels_b1,
            "cu_seq_lens_q": cu_one_doc,
            "cu_seq_lens_k": cu_one_doc,
            "max_length_q": 5,
            "max_length_k": 5,
        }
    )
    assert all_att is True
    assert uniform_causal is True
    assert shifted_len == 4
    assert valid_idx.tolist() == [0, 2, 3]

    # Multi-document packed varlen must NOT be treated as uniform causal.
    cu_two_doc = torch.tensor([0, 2, 5], dtype=torch.int32)
    assert (
        is_uniform_causal_batch_cpu(
            {
                "input_ids": ids_b1,
                "attention_mask": mask_all,
                "cu_seq_lens_q": cu_two_doc,
                "cu_seq_lens_k": cu_two_doc,
                "max_length_q": 3,
                "max_length_k": 3,
            },
            True,
        )
        is False
    )

    # Restarting position_ids or explicit seq_idx must NOT be treated as uniform causal.
    assert (
        is_uniform_causal_batch_cpu(
            {"input_ids": ids_b1, "attention_mask": mask_all, "position_ids": torch.tensor([[0, 1, 0, 1, 2]])}, True
        )
        is False
    )
    assert (
        is_uniform_causal_batch_cpu(
            {"input_ids": ids_b1, "attention_mask": mask_all, "seq_idx": torch.zeros_like(ids_b1, dtype=torch.int32)},
            True,
        )
        is False
    )

    mask_pad = torch.tensor([[1, 1, 1, 0, 0]])
    labels_b2 = torch.tensor([[1, 2, LABEL_IGNORE_INDEX, 4], [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, 5, 6]])
    all_att2, uniform_causal2, valid_idx2, shifted_len2 = extract_cpu_batch_meta(
        {"input_ids": ids_b1, "attention_mask": mask_pad, "labels": labels_b2}
    )
    assert all_att2 is False
    assert uniform_causal2 is False
    assert shifted_len2 == 8
    # Row 0 shifted: [2, -100, 4, -100] -> indices 0, 2; Row 1 shifted: [-100, 5, 6, -100] -> indices 5, 6.
    assert valid_idx2.tolist() == [0, 2, 5, 6]


def test_qwen3_mlp_silu_detection_handles_liger_swiglu():
    class LigerSwiGLUMLP(nn.Module):
        pass

    class CustomGeluMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.act_fn = nn.GELU()

    assert _is_silu_qwen3_mlp(LigerSwiGLUMLP()) is True
    assert _is_silu_qwen3_mlp(CustomGeluMLP()) is False


def test_two_tier_recompute_gu_plan_and_policy():
    gib = 2**30
    # Matches Qwen3-4B at 65,536 tokens on 178.4 GiB B200.
    measured = StepMemory(
        peak=30 * gib,
        head_phase_peak=25 * gib,
        backward_peak=31 * gib,
        layer_recompute_bytes=int(5.68 * gib),
        layer_input_bytes=int(0.3125 * gib),
        reserved_peak=32 * gib,
        non_torch_bytes=1 * gib,
    )
    gu_saved = int(2.375 * gib)
    budget_b200 = int(151 * gib)
    full_ckpt, recompute_gu, pred = resolve_two_tier_checkpoint_plan(measured, 36, budget_b200, gu_saved)
    assert full_ckpt == 0
    assert 0 < recompute_gu < 36
    assert pred == predict_two_tier_peak(measured, 36, full_ckpt, recompute_gu, gu_saved)
    assert pred <= budget_b200

    # Tighter 80 GiB GPU falls back to leading full-GC + trailing recompute_gu.
    full_tight, gu_tight, pred_tight = resolve_two_tier_checkpoint_plan(measured, 36, 70 * gib, gu_saved)
    assert full_tight > 0
    assert full_tight + gu_tight == 36
    assert pred_tight <= 70 * gib

    model = _DummyBackbone(num_layers=6, checkpointed=True)
    for layer in model.layers:
        setattr(layer, RECOMPUTE_GU_BYTES_PER_TOK_ATTR, 38912)
    assert recompute_gu_bytes_per_token(model) == 38912

    fc, rg = apply_two_tier_checkpointing_policy(model, 1, 3)
    assert (fc, rg) == (1, 3)
    assert [layer.gradient_checkpointing for layer in model.layers] == [True, False, False, False, False, False]
    assert [getattr(layer, RECOMPUTE_GU_ATTR) for layer in model.layers] == [False, True, True, True, False, False]
    assert _has_checkpointed_layer(model) is True

    apply_two_tier_checkpointing_policy(model, 0, 0)
    assert _has_checkpointed_layer(model) is False

    # Budget tiers: 0.88 on <=96 GiB GPUs vs 0.90 on >=140 GiB GPUs.
    b80 = adaptive_single_gpu_budget_bytes(measured, 80 * gib)
    b178 = adaptive_single_gpu_budget_bytes(measured, 178 * gib)
    assert b80 < int(80 * gib * 0.88)
    assert b178 > int(178 * gib * 0.80)
    # Recompute-GU backward workspace (1.5 * gu_saved) is reflected when unckpt == 0.
    pred_all_gu = predict_two_tier_peak(measured, 36, 0, 36, gu_saved)
    gu_delta = measured.layer_recompute_bytes - gu_saved - measured.layer_input_bytes
    expected_bwd = measured.backward_peak + 36 * gu_delta - measured.layer_recompute_bytes + (3 * gu_saved) // 2
    assert pred_all_gu >= expected_bwd
    # CUDA graph capture cap stays at 4096 tokens (1k-4k launch-bound regime; skips 8k-16k pool bloat).
    assert _MAX_CAPTURE_TOKENS == 4096
    # Counter seed derivation never mutates CPU RNG state.
    torch.manual_seed(42)
    rng_before = torch.get_rng_state().clone()
    assert _derive_counter_init(torch.initial_seed()) == _derive_counter_init(torch.initial_seed())
    assert torch.equal(rng_before, torch.get_rng_state())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
