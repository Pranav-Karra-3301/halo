"""CPU tests for loop-aware single-GPU adaptive gradient checkpointing and CPU batch metadata extraction."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.gradient_checkpointing_plan import AdaptiveSingleGpuCheckpointingCallback, MemoryReader
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    StepMemory,
    apply_call_prefix_checkpointing_policy,
    apply_two_tier_checkpointing_policy,
    has_active_sublayer_checkpointing,
    predict_call_prefix_peak,
    predict_two_tier_peak,
    resolve_call_prefix_checkpoint_count,
    resolve_two_tier_checkpoint_counts,
    restore_call_prefix_checkpointing_policy,
    scale_step_memory_to_max_tokens,
)
from halo.trainers.sft import _extract_cpu_batch_meta


class _DummyLoopedLayer(GradientCheckpointingLayer):
    def __init__(self, hidden: int):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + 0.1 * torch.tanh(self.proj(hidden_states))


class _DummyLoopedBackbone(nn.Module):
    """6 physical layers invoked 10 times: layers 0..1 once, layers 2..3 looped 3 times, layers 4..5 once."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.layers = nn.ModuleList([_DummyLoopedLayer(hidden) for _ in range(6)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:2]:
            x = layer(x)
        for _ in range(3):
            for layer in self.layers[2:4]:
                x = layer(x)
        for layer in self.layers[4:]:
            x = layer(x)
        return x


class _DummyLoopedModel(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.model = _DummyLoopedBackbone(hidden)
        self.config = SimpleNamespace(model_type="inkling2_loop")

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs=None, every_n_layers=None, offload=False
    ) -> None:
        gc_fn = partial(checkpoint, **(gradient_checkpointing_kwargs or {}))
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = gc_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _FakeClockReader:
    """Synthetic MemoryReader giving deterministic non-zero allocation deltas per recomputed layer call."""

    def __init__(self, base: int = 40 * 2**30, per_call: int = 2 * 2**30):
        self._base = base
        self._peak = base + per_call
        self._per_call = per_call
        self._armed = False
        self._in_recompute = False

    def reader(self) -> MemoryReader:
        def allocated() -> int:
            if not self._armed:
                return self._base
            # Each recompute reads allocated() before and after function(); return base before, base+per_call after.
            if self._in_recompute:
                self._in_recompute = False
                return self._base + self._per_call
            self._in_recompute = True
            return self._base

        def peak() -> int:
            return self._peak

        def reserved_peak() -> int:
            return int(self._peak * 1.02)

        def reset_peak() -> None:
            self._armed = True
            self._in_recompute = False

        return MemoryReader(allocated, peak, reserved_peak, reset_peak, lambda: 2 * 2**30)


def test_call_prefix_policy_budget_and_scaling():
    gib = 2**30
    step = StepMemory(
        peak=70 * gib,
        head_phase_peak=65 * gib,
        backward_peak=70 * gib,
        layer_recompute_bytes=3 * gib,
        layer_input_bytes=0,
        reserved_peak=72 * gib,
        non_torch_bytes=2 * gib,
    )
    # 10 calls with heterogeneous activation sizes (full calls cost 3 GiB, sliding calls cost 2 GiB).
    call_recompute = (2 * gib, 3 * gib, 2 * gib, 3 * gib, 2 * gib, 3 * gib, 2 * gib, 3 * gib, 2 * gib, 3 * gib)
    call_input = (0,) * 10
    assert predict_call_prefix_peak(step, call_recompute, call_input, 10) == 70 * gib
    assert predict_call_prefix_peak(step, call_recompute, call_input, 0) == 92 * gib

    m_count, predicted = resolve_call_prefix_checkpoint_count(step, call_recompute, call_input, 80 * gib)
    assert 0 < m_count < 10
    assert predicted <= 80 * gib

    scaled = scale_step_memory_to_max_tokens(
        step,
        base_allocated_bytes=50 * gib,
        measured_tokens=4096,
        max_tokens=8192,
        call_recompute_bytes=call_recompute,
    )
    assert scaled is not None
    scaled_step, scaled_calls = scaled
    assert scaled_step.peak == 90 * gib
    assert scaled_calls == tuple(2 * c for c in call_recompute)
    assert (
        scale_step_memory_to_max_tokens(
            step, base_allocated_bytes=50 * gib, measured_tokens=1024, max_tokens=16384, call_recompute_bytes=call_recompute
        )
        is None
    )


def test_looped_partial_relaxation_matches_full_gc_and_backs_off():
    torch.manual_seed(7)
    model_ref = _DummyLoopedModel(16)
    model_opt = _DummyLoopedModel(16)
    model_opt.load_state_dict(model_ref.state_dict())

    enable_scoped_gradient_checkpointing(model_ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(model_opt, gradient_checkpointing_kwargs={"use_reentrant": True})

    x_base = torch.randn(2, 8, 16)
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = model_ref(x_ref)
    y_ref.sum().backward()

    # Step 2 probe records exact 10-call looped sequence (0, 1, 2, 3, 2, 3, 2, 3, 4, 5) and relaxes a straddling cut.
    fake = _FakeClockReader(base=40 * 2**30, per_call=2 * 2**30)
    cb = AdaptiveSingleGpuCheckpointingCallback(
        num_layers=6, max_tokens=16, total_device_bytes=68 * 2**30, reader=fake.reader()
    )
    args = SimpleNamespace()
    state = SimpleNamespace(global_step=1)
    control = SimpleNamespace()

    # Step 1: untouched
    cb.on_step_begin(args, state, control, model=model_opt)
    cb.on_step_end(args, state, control, model=model_opt)
    assert cb.checkpointed_calls is None

    # Step 2: measured
    state.global_step = 2
    cb.on_step_begin(args, state, control, model=model_opt)
    x2 = x_base.clone().requires_grad_(True)
    model_opt(x2).sum().backward()
    cb.on_pre_optimizer_step(args, state, control)
    cb.on_step_end(args, state, control, model=model_opt)

    assert cb.call_layer_indices == (0, 1, 2, 3, 2, 3, 2, 3, 4, 5)
    assert cb.total_calls == 10
    assert cb.checkpointed_calls is not None and cb.checkpointed_calls < 10

    # Test a straddling cut M=5 (layer 2 checkpoints passes 0 & 1, relaxes pass 2; layer 3 checkpoints pass 0, relaxes 1 & 2).
    apply_call_prefix_checkpointing_policy(model_opt, 5, cb.call_layer_indices)
    model_opt.zero_grad(set_to_none=True)
    x3 = x_base.clone().requires_grad_(True)
    y_opt = model_opt(x3)
    y_opt.sum().backward()

    torch.testing.assert_close(y_opt, y_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x3.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(model_opt.named_parameters(), model_ref.named_parameters(), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-6, atol=1e-6)

    # Full relaxation M=0 turns every layer's flag off cleanly.
    apply_call_prefix_checkpointing_policy(model_opt, 0, cb.call_layer_indices)
    assert not any(layer.gradient_checkpointing for layer in model_opt.model.layers)

    # OOM backoff restores full checkpointing on all layers.
    cb.checkpointed_calls = 0
    assert cb.backoff_after_oom(model_opt)
    assert cb.checkpointed_calls == 10
    assert all(layer.gradient_checkpointing for layer in model_opt.model.layers)
    restore_call_prefix_checkpointing_policy(model_opt)


def test_extract_cpu_batch_meta():
    labels = torch.tensor([[-100, 5, 6, -100], [1, -100, 9, 10]], dtype=torch.long)
    mask_all = torch.ones((2, 4), dtype=torch.long)
    ids = torch.arange(8, dtype=torch.long).view(2, 4)
    all_att, seq_pos, valid_idx, shifted_len = _extract_cpu_batch_meta(
        {"input_ids": ids, "attention_mask": mask_all, "labels": labels}
    )
    assert all_att is True
    assert seq_pos is True
    assert shifted_len == 6
    assert valid_idx.tolist() == [0, 1, 4, 5]

    mask_pad = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.long)
    pos_packed = torch.tensor([[0, 1, 0, 1]], dtype=torch.long)
    all_att2, seq_pos2, _, _ = _extract_cpu_batch_meta(
        {"input_ids": ids[:1], "attention_mask": mask_pad[:1], "position_ids": pos_packed}
    )
    assert all_att2 is False
    assert seq_pos2 is False


class _DummyLoopedAttnMlpLayer(GradientCheckpointingLayer):
    """Layer with separate attention-like and MLP submodules to test two-tier ``moe_only`` checkpointing."""

    def __init__(self, hidden: int):
        super().__init__()
        self.attn = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * 2, bias=False), nn.SiLU(), nn.Linear(hidden * 2, hidden, bias=False))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states + 0.1 * torch.tanh(self.attn(hidden_states))
        return h + 0.1 * self.mlp(h)


class _DummyLoopedAttnMlpModel(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.model = _DummyLoopedBackbone(hidden)
        self.model.layers = nn.ModuleList([_DummyLoopedAttnMlpLayer(hidden) for _ in range(6)])
        self.config = SimpleNamespace(model_type="inkling2_loop")

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs=None, every_n_layers=None, offload=False
    ) -> None:
        gc_fn = partial(checkpoint, **(gradient_checkpointing_kwargs or {}))
        for layer in self.model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = gc_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def test_two_tier_policy_resolution_and_straddling_loop_parity():
    gib = 2**30
    step = StepMemory(
        peak=62 * gib,
        head_phase_peak=60 * gib,
        backward_peak=62 * gib,
        layer_recompute_bytes=3 * gib,
        layer_input_bytes=0,
        reserved_peak=63 * gib,
        non_torch_bytes=2 * gib,
    )
    # 10 calls: each full call holds 3 GiB, of which 2 GiB is MLP (only 1 GiB attention!).
    call_full = (3 * gib,) * 10
    call_mlp = (2 * gib,) * 10
    call_inp = (0,) * 10
    call_mlp_io = (0,) * 10
    assert predict_two_tier_peak(step, call_full, call_mlp, call_inp, call_mlp_io, 10, 0) == 62 * gib
    assert predict_two_tier_peak(step, call_full, call_mlp, call_inp, call_mlp_io, 0, 10) == 71 * gib
    assert predict_two_tier_peak(step, call_full, call_mlp, call_inp, call_mlp_io, 0, 0) == 90 * gib

    # Budget 66 GiB: cannot fit all 10 moe_only (71 GiB), so Stage 1 picks minimal full_calls > 0 + trailing moe_only.
    full_c, moe_c, pred = resolve_two_tier_checkpoint_counts(step, call_full, call_mlp, call_inp, call_mlp_io, 66 * gib)
    assert full_c > 0 and moe_c > 0 and full_c + moe_c == 10 and pred <= 66 * gib

    # Budget 78 GiB: fits full_calls == 0 and relaxes several trailing calls from moe_only -> none!
    full_c2, moe_c2, pred2 = resolve_two_tier_checkpoint_counts(step, call_full, call_mlp, call_inp, call_mlp_io, 78 * gib)
    assert full_c2 == 0 and 0 < moe_c2 < 10 and pred2 <= 78 * gib

    # Budget 100 GiB: fits full=0, moe_only=0 (completely uncheckpointed -> CUDA Graph eligible!).
    full_c3, moe_c3, pred3 = resolve_two_tier_checkpoint_counts(step, call_full, call_mlp, call_inp, call_mlp_io, 100 * gib)
    assert (full_c3, moe_c3) == (0, 0) and pred3 <= 100 * gib

    # Gradient parity on a looped model straddling ALL THREE tiers: calls 0..2 full, 3..6 moe_only, 7..9 none
    # (layer 2 runs full on pass 0, moe_only on pass 1, none on pass 2; layer 3 runs moe_only on 0 & 1, none on 2!).
    torch.manual_seed(11)
    model_ref = _DummyLoopedAttnMlpModel(16)
    model_opt = _DummyLoopedAttnMlpModel(16)
    model_opt.load_state_dict(model_ref.state_dict())
    enable_scoped_gradient_checkpointing(model_ref, gradient_checkpointing_kwargs={"use_reentrant": True})
    enable_scoped_gradient_checkpointing(model_opt, gradient_checkpointing_kwargs={"use_reentrant": True})

    x_base = torch.randn(2, 8, 16)
    x_ref = x_base.clone().requires_grad_(True)
    y_ref = model_ref(x_ref)
    y_ref.sum().backward()

    call_indices = (0, 1, 2, 3, 2, 3, 2, 3, 4, 5)
    apply_two_tier_checkpointing_policy(model_opt, 3, 4, call_indices)
    assert has_active_sublayer_checkpointing(model_opt)

    x_opt = x_base.clone().requires_grad_(True)
    y_opt = model_opt(x_opt)
    y_opt.sum().backward()
    torch.testing.assert_close(y_opt, y_ref, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_opt.grad, x_ref.grad, rtol=1e-6, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(model_opt.named_parameters(), model_ref.named_parameters(), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-6, atol=1e-6)

    # Second step verifies cursor reset works across steps, and (0, 0) removes all sublayer hooks cleanly.
    model_opt.zero_grad(set_to_none=True)
    x_opt2 = x_base.clone().requires_grad_(True)
    model_opt(x_opt2).sum().backward()
    torch.testing.assert_close(x_opt2.grad, x_ref.grad, rtol=1e-6, atol=1e-6)

    apply_two_tier_checkpointing_policy(model_opt, 0, 0, call_indices)
    assert not has_active_sublayer_checkpointing(model_opt)
    assert not any(layer.gradient_checkpointing for layer in model_opt.model.layers)
    restore_call_prefix_checkpointing_policy(model_opt)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
