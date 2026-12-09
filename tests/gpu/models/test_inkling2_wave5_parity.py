#!/usr/bin/env python
"""GPU parity and microbenchmark suite for Inkling-2-Mini Wave 5A optimizations:
1. Exact fp64 oracle parity of fused factorized rank-d_rel Triton FlashAttention (sliding/in-window with fused sinks
   AND Near-window with non-zero grad_lse for Blackwell Near+Far FA4 splits, including ragged seq_len and seq > window).
2. End-to-end tiny Inkling-2-Mini looped LoRA + EP1 + factorized attention + Near+Far FA4 + two-tier moe_only GC
   (with StepMemoryProbe measurement & expert load counter parity) + paired CUDA Graph capture & replay parity.
3. Exact-shape B200 microbenchmark (H_q=24, H_kv=8, D=128, d_rel=16, W=1024 at 1024x1, 1024x16, 16384x1) comparing
   Wave 5A factorized Triton attention against Wave 4.1 materialized FlexAttention + sink."""

from __future__ import annotations

import copy
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, StepMemoryProbe
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.frozen_head_loss import frozen_head_chunked_ce
from halo.kernels.inkling2_rel_attn import (
    factorized_rel_attn_near,
    factorized_rel_attn_with_sink,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    FactorizedRelativeBias,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.backbone_graph import BackboneGraphRunner
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_packing import install_packed_inkling2_projections
from halo.models.gradient_checkpointing import counts_toward_expert_load, enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import (
    apply_two_tier_checkpointing_policy,
    has_active_sublayer_checkpointing,
    restore_call_prefix_checkpointing_policy,
)
from halo.models.lora_fast_linear import install_fused_lora_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def _fp64_reference_rel_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor | None,
    scaling: float,
    window: int,
    *,
    transpose_out: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 causal sliding/near attention with rank-d_rel relative bias and optional query sink."""
    qf, kf, vf, relf, projf = (t.double() for t in (q, k, v, rel, proj))
    b, h_q, s, _ = qf.shape
    h_kv = kf.shape[1]
    gqa = h_q // h_kv
    kf = kf.repeat_interleave(gqa, dim=1)
    vf = vf.repeat_interleave(gqa, dim=1)

    idx = torch.arange(s, device=q.device)
    dist = idx[:, None] - idx[None, :]
    valid = (dist >= 0) & (dist < window)
    bias_dense = torch.matmul(relf, projf)  # [B, H, S, W]
    dist_clamped = dist.clamp(0, window - 1)
    bias_mat = bias_dense[:, :, idx[:, None], dist_clamped]  # [B, H, S, S]

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scaling + bias_mat
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))
    if sinks is not None:
        sf = sinks.double()  # [B, H, S, 1]
        scores_aug = torch.cat([scores, sf], dim=-1)
        lse = torch.logsumexp(scores_aug, dim=-1)
        probs = torch.softmax(scores_aug, dim=-1)[..., :-1]
    else:
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf)
    if transpose_out:
        out = out.transpose(1, 2).contiguous()
    return out, lse


def check_factorized_rel_attn_with_sink_oracle() -> None:
    """Verify out, dQ, dK, dV, dRel, dProj, dSink against an exact fp64 oracle across sliding, ragged, and in-window."""
    cases = [
        ("sliding_aligned", 2, 6, 2, 256, 128, 16, 128, True),
        ("sliding_no_dproj", 2, 6, 2, 256, 128, 16, 128, False),
        ("sliding_ragged", 1, 6, 2, 193, 128, 16, 128, True),
        ("in_window_exact", 1, 6, 2, 128, 128, 16, 128, True),
        ("sliding_w1024_gt_w", 1, 6, 2, 1280, 128, 16, 1024, False),
    ]
    for idx, (label, b, h_q, h_kv, s, d, d_rel, win, train_proj) in enumerate(cases):
        g = torch.Generator(device=DEV).manual_seed(700 + idx)
        scale = 1.0 / math.sqrt(d)
        q0 = torch.randn((b, h_q, s, d), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
        k0 = torch.randn((b, h_kv, s, d), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
        v0 = torch.randn((b, h_kv, s, d), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
        r0 = torch.randn((b, h_q, s, d_rel), device=DEV, dtype=torch.bfloat16, generator=g) * 0.4
        p0 = torch.randn((d_rel, win), device=DEV, dtype=torch.bfloat16, generator=g) * 0.3
        s0 = torch.randn((b, h_q, s, 1), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
        do = torch.randn((b, s, h_q, d), device=DEV, dtype=torch.bfloat16, generator=g)

        qt, kt, vt, rt, st = (t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
        pt = p0.clone().requires_grad_(train_proj)
        out_t = factorized_rel_attn_with_sink(qt, kt, vt, rt, pt, st, scale, win)
        out_t.backward(do)

        qr, kr, vr, rr, sr = (t.clone().double().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
        pr = p0.clone().double().requires_grad_(train_proj)
        out_r, _ = _fp64_reference_rel_attn(qr, kr, vr, rr, pr, sr, scale, win, transpose_out=True)
        out_r.backward(do.double())

        checks = [
            ("out", out_t, out_r, 2e-2),
            ("dQ", qt.grad, qr.grad, 3e-2),
            ("dK", kt.grad, kr.grad, 3e-2),
            ("dV", vt.grad, vr.grad, 3e-2),
            ("dRel", rt.grad, rr.grad, 3e-2),
            ("dSink", st.grad, sr.grad, 3e-2),
        ]
        if train_proj:
            checks.append(("dProj", pt.grad, pr.grad, 4e-2))
        else:
            assert pt.grad is None
        summary = []
        for name, got, ref, tol in checks:
            diff = (got.double() - ref).abs()
            max_abs = diff.max().item()
            rel_l2 = diff.norm().item() / (ref.norm().item() + 1e-8)
            assert torch.isfinite(got).all(), f"{label}:{name} has non-finite values"
            assert rel_l2 < tol, f"{label}:{name} rel_l2={rel_l2:.5f} max_abs={max_abs:.5f}"
            summary.append(f"{name}={rel_l2:.4f}")
        log(f"  [{label}] rel_l2: {', '.join(summary)}")


def check_factorized_rel_attn_near_oracle() -> None:
    """Verify Near-window kernel with non-zero grad_lse at S=1536 > W=1024 (exercises rows with empty first KV tile!)."""
    g = torch.Generator(device=DEV).manual_seed(801)
    b, h_q, h_kv, s, d, d_rel, win = 1, 6, 2, 1536, 128, 16, 1024
    scale = 1.0 / math.sqrt(d)
    q0 = torch.randn((b, h_q, s, d), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
    k0 = torch.randn((b, h_kv, s, d), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
    v0 = torch.randn((b, h_kv, s, d), device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
    r0 = torch.randn((b, h_q, s, d_rel), device=DEV, dtype=torch.bfloat16, generator=g) * 0.4
    p0 = torch.randn((d_rel, win), device=DEV, dtype=torch.bfloat16, generator=g) * 0.3
    do = torch.randn((b, h_q, s, d), device=DEV, dtype=torch.bfloat16, generator=g)
    dlse = torch.randn((b, h_q, s), device=DEV, dtype=torch.float32, generator=g) * 0.3

    qt, kt, vt, rt, pt = (t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0))
    out_t, lse_t = factorized_rel_attn_near(qt, kt, vt, rt, pt, scale, win)
    torch.autograd.backward((out_t, lse_t), (do, dlse))

    qr, kr, vr, rr, pr = (t.clone().double().requires_grad_(True) for t in (q0, k0, v0, r0, p0))
    out_r, lse_r = _fp64_reference_rel_attn(qr, kr, vr, rr, pr, None, scale, win, transpose_out=False)
    torch.autograd.backward((out_r, lse_r), (do.double(), dlse.double()))

    for name, got, ref, tol in (
        ("out", out_t, out_r, 2e-2),
        ("lse", lse_t, lse_r, 5e-3),
        ("dQ", qt.grad, qr.grad, 3e-2),
        ("dK", kt.grad, kr.grad, 3e-2),
        ("dV", vt.grad, vr.grad, 3e-2),
        ("dRel", rt.grad, rr.grad, 3e-2),
        ("dProj", pt.grad, pr.grad, 4e-2),
    ):
        assert torch.isfinite(got).all(), f"near:{name} has non-finite values"
        rel_l2 = (got.double() - ref).norm().item() / (ref.norm().item() + 1e-8)
        assert rel_l2 < tol, f"near:{name} rel_l2={rel_l2:.5f}"
    log(
        f"  [near_1536_w1024_dlse] lse_max_abs={(lse_t.double() - lse_r).abs().max().item():.5f}, "
        f"dQ_rel={(qt.grad.double() - qr.grad).norm().item() / qr.grad.norm().item():.4f}, "
        f"dRel_rel={(rt.grad.double() - rr.grad).norm().item() / rr.grad.norm().item():.4f}"
    )


def _wrap_inkling_ep1(model: nn.Module) -> None:
    ep_cfg = EPConfig(
        ep_size=1,
        stage_world_size=1,
        nvlink_domain_size=1,
        use_grouped_gemm=True,
        fp32_router=False,
        fp32_experts=False,
        experts_fsdp_managed=False,
    )
    ep_cfg.finalize_expert_assignment(model.model.layers[0].mlp.experts.num_experts)
    for layer in model.model.layers:
        layer.mlp = EPInkling2LoopMoELayer(layer.mlp, ep_cfg)


def check_end_to_end_wave5a_and_two_tier_gc() -> None:
    """Tiny Inkling-2-Mini looped LoRA + EP1: factorized attention + two-tier moe_only GC + CUDA Graph parity."""
    register_inkling2_relative_flex()
    apply_inkling2_patches()

    overrides = {
        "hidden_size": 256,
        "intermediate_size": 256,
        "moe_intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_hidden_layers": 6,
        "loop_layer_index_start": 2,
        "loop_layer_index_end": 4,
        "loop_num_passes": 3,
        "n_layers_per_attn_res_block": 2,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "sliding_window": 128,
        "rel_extent": 128,
        "d_rel": 16,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 1024,
    }
    torch.manual_seed(42)
    base_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides=overrides).to(
        DEV, dtype=torch.bfloat16
    )
    excite_messages(base_model)
    base_model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    _wrap_inkling_ep1(base_model)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    peft_w5 = get_peft_model(base_model, lora_cfg).to(dtype=torch.bfloat16)
    g = torch.Generator(device=DEV).manual_seed(909)
    with torch.no_grad():
        for name, param in peft_w5.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05, generator=g)

    peft_ref = copy.deepcopy(peft_w5)
    install_fused_lora_linear(peft_w5)
    install_packed_inkling2_projections(peft_w5)
    install_fused_lora_linear(peft_ref)
    install_packed_inkling2_projections(peft_ref)

    seq_len = 256  # > rel_extent=128 -> exercises BOTH factorized sliding AND factorized Near + FA4 Far!
    input_ids = torch.randint(0, 1024, (1, seq_len), device=DEV, generator=g)
    labels = input_ids.clone()
    labels[:, :32] = -100
    valid_idx = torch.nonzero(labels[:, 1:].reshape(-1) != -100, as_tuple=False).reshape(-1)
    head_w = peft_w5.base_model.model.lm_head.weight.detach()

    # 0. Direct isolated self_attn parity (sliding AND full Near+Far FA4) with zero MoE router noise!
    pos_256 = torch.arange(seq_len, device=DEV).unsqueeze(0)
    rel_dist = torch.zeros((), dtype=torch.long, device=DEV).expand(seq_len, seq_len)
    for layer_idx in (0, 1):
        attn_w5 = peft_w5.base_model.model.model.layers[layer_idx].self_attn
        attn_ref = peft_ref.base_model.model.model.layers[layer_idx].self_attn
        is_full_layer = attn_w5.sliding_window is None
        kind = "full_near_far_fa4" if is_full_layer else "sliding"
        h_in0 = torch.randn((1, seq_len, 256), device=DEV, dtype=torch.bfloat16, generator=g)
        dy_attn = torch.randn((1, seq_len, 256), device=DEV, dtype=torch.bfloat16, generator=g)
        for mod in (attn_w5, attn_ref):
            mod.relative_position_bias.emits_compact_logits = True
            mod.relative_position_bias.emits_factorized_logits = True
            mod.k_proj.sconv.document_positions = pos_256
            mod.v_proj.sconv.document_positions = pos_256
        h_a = h_in0.clone().requires_grad_(True)
        h_b = h_in0.clone().requires_grad_(True)
        peft_w5.zero_grad(set_to_none=True)
        peft_ref.zero_grad(set_to_none=True)
        os.environ["HALO_FACTORIZED_REL_ATTN"] = "1"
        kw_a = {"hidden_states": h_a, "relative_distance": rel_dist, "position_ids": pos_256, "attention_mask": None}
        kw_b = {"hidden_states": h_b, "relative_distance": rel_dist, "position_ids": pos_256, "attention_mask": None}
        if is_full_layer:
            kw_a["key_hidden_states"] = h_a
            kw_a["value_hidden_states"] = h_a
            kw_b["key_hidden_states"] = h_b
            kw_b["value_hidden_states"] = h_b
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_a, _ = attn_w5(**kw_a)
        y_a.backward(dy_attn)
        os.environ["HALO_FACTORIZED_REL_ATTN"] = "0"
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_b, _ = attn_ref(**kw_b)
        y_b.backward(dy_attn)
        os.environ["HALO_FACTORIZED_REL_ATTN"] = "1"
        y_cos = F.cosine_similarity(y_a.float().reshape(1, -1), y_b.float().reshape(1, -1)).item()
        dx_cos = F.cosine_similarity(h_a.grad.float().reshape(1, -1), h_b.grad.float().reshape(1, -1)).item()
        lora_cos = min(
            F.cosine_similarity(pa.grad.float().reshape(1, -1), pb.grad.float().reshape(1, -1)).item()
            for (_, pa), (_, pb) in zip(attn_w5.named_parameters(), attn_ref.named_parameters(), strict=True)
            if pa.requires_grad
        )
        log(f"  isolated layer{layer_idx} ({kind}) self_attn: out_cos={y_cos:.6f}, dx_cos={dx_cos:.6f}, min_lora_cos={lora_cos:.6f}")
        assert y_cos > 0.9999, f"layer{layer_idx} ({kind}) out_cos={y_cos}"
        assert dx_cos > 0.9995, f"layer{layer_idx} ({kind}) dx_cos={dx_cos}"
        assert lora_cos > 0.999, f"layer{layer_idx} ({kind}) min_lora_cos={lora_cos}"
        del y_a, y_b, h_a, h_b, kw_a, kw_b
        peft_w5.zero_grad(set_to_none=True)
        peft_ref.zero_grad(set_to_none=True)

    # 1. End-to-end Wave 5A vs Wave 4.1 (checking router tie-flip count via expert_load_counter).
    for m in (peft_w5, peft_ref):
        for mod in m.modules():
            if hasattr(mod, "expert_load_counter") and isinstance(mod.expert_load_counter, torch.Tensor):
                mod.expert_load_counter.zero_()
    os.environ["HALO_FACTORIZED_REL_ATTN"] = "1"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_w5 = peft_w5.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_w5, _, _ = frozen_head_chunked_ce(
            h_w5[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_w5.backward()
    loss_w5_val = loss_w5.item()
    grads_w5 = {n: p.grad.detach().clone() for n, p in peft_w5.named_parameters() if p.requires_grad}
    del h_w5, loss_w5

    os.environ["HALO_FACTORIZED_REL_ATTN"] = "0"
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_ref = peft_ref.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_ref, _, _ = frozen_head_chunked_ce(
                h_ref[:, :-1, :].reshape(-1, 256),
                head_w,
                labels[:, 1:].reshape(-1),
                return_entropy=True,
                valid_idx=valid_idx,
            )
        loss_ref.backward()
        loss_ref_val = loss_ref.item()
        grads_ref = {n: p.grad.detach().clone() for n, p in peft_ref.named_parameters() if p.requires_grad}
    finally:
        os.environ["HALO_FACTORIZED_REL_ATTN"] = "1"

    cos_by_name = {
        n: F.cosine_similarity(grads_w5[n].float().reshape(1, -1), grads_ref[n].float().reshape(1, -1)).item()
        for n in grads_w5
    }
    worst_name, min_cos = min(cos_by_name.items(), key=lambda kv: kv[1])
    sorted_cos = sorted(cos_by_name.values())
    median_cos = sorted_cos[len(sorted_cos) // 2]
    log(
        f"  end-to-end Wave5A vs Wave4.1: loss={loss_w5_val:.6f} vs {loss_ref_val:.6f}, "
        f"median_cos={median_cos:.5f}, min_cos={min_cos:.5f} ({worst_name})"
    )
    assert abs(loss_w5_val - loss_ref_val) < 1e-2, f"loss diff {abs(loss_w5_val - loss_ref_val)}"
    assert median_cos > 0.95, f"median grad cos too low: {median_cos:.5f}"
    del h_ref, loss_ref, grads_ref, peft_ref

    # 2. Measure StepMemoryProbe (verify MLP recompute bytes are recorded!) and test two-tier moe_only GC parity!
    peft_w5.enable_input_require_grads()
    enable_scoped_gradient_checkpointing(peft_w5, gradient_checkpointing_kwargs={"use_reentrant": True})
    peft_w5.zero_grad(set_to_none=True)
    probe = StepMemoryProbe(peft_w5, CUDA_MEMORY)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_p = peft_w5.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_p, _, _ = frozen_head_chunked_ce(
            h_p[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_p.backward()
    probe.mark_backward_end()
    reading = probe.close()
    assert reading is not None
    assert len(probe.call_layer_indices) == 10
    assert any(b > 0 for b in probe.call_mlp_recompute_bytes), f"expected MLP bytes, got {probe.call_mlp_recompute_bytes}"
    log(
        f"  StepMemoryProbe: max_full={max(probe.call_recompute_bytes) / 1e6:.2f} MB, "
        f"max_mlp={max(probe.call_mlp_recompute_bytes) / 1e6:.2f} MB"
    )
    del h_p, loss_p

    # Apply two-tier policy: full=2, moe_only=5, none=3 (straddles looped layers 2..3 across moe_only & none!).
    call_seq = probe.call_layer_indices
    apply_two_tier_checkpointing_policy(peft_w5, 2, 5, call_seq)
    assert has_active_sublayer_checkpointing(peft_w5)
    # Count how many times counts_toward_expert_load() is True inside each layer's MLP (must equal forward pass count,
    # never double-counted during full or moe_only recompute!).
    counted_passes = [0] * len(peft_w5.base_model.model.model.layers)
    hooks = []
    for li, layer in enumerate(peft_w5.base_model.model.model.layers):
        def _count_hook(_mod, _args, _li=li):
            if counts_toward_expert_load():
                counted_passes[_li] += 1

        hooks.append(layer.mlp.register_forward_pre_hook(_count_hook))
    peft_w5.zero_grad(set_to_none=True)
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_tt = peft_w5.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            loss_tt, _, _ = frozen_head_chunked_ce(
                h_tt[:, :-1, :].reshape(-1, 256),
                head_w,
                labels[:, 1:].reshape(-1),
                return_entropy=True,
                valid_idx=valid_idx,
            )
        loss_tt.backward()
    finally:
        for h in hooks:
            h.remove()
    assert abs(loss_tt.item() - loss_w5_val) < 3e-3
    tt_cos = min(
        F.cosine_similarity(p.grad.float().reshape(1, -1), grads_w5[n].float().reshape(1, -1)).item()
        for n, p in peft_w5.named_parameters()
        if p.requires_grad
    )
    assert tt_cos > 0.999, f"two-tier GC grad mismatch: min_cos={tt_cos:.6f}"
    expected_passes = [call_seq.count(i) for i in range(len(peft_w5.base_model.model.model.layers))]
    assert counted_passes == expected_passes, f"unexpected expert-load counted passes: {counted_passes} vs {expected_passes}"
    log(
        f"  two-tier GC (2 full, 5 moe_only, 3 none): loss_diff={abs(loss_tt.item() - loss_w5_val):.6f}, "
        f"min_cos={tt_cos:.6f}, counted_passes={counted_passes}"
    )
    del h_tt, loss_tt

    # 3. Verify (0, 0) removes sublayer hooks cleanly and captures Paired CUDA Graph WITH factorized Triton attention!
    apply_two_tier_checkpointing_policy(peft_w5, 0, 0, call_seq)
    assert not has_active_sublayer_checkpointing(peft_w5)
    runner = BackboneGraphRunner()
    backbone = peft_w5.base_model.model.model
    ids_step2 = torch.randint(0, 1024, (1, seq_len), device=DEV, generator=g)

    peft_w5.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_e = backbone(input_ids=ids_step2, use_cache=False).last_hidden_state
        loss_e, _, _ = frozen_head_chunked_ce(
            h_e[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_e.backward()
    loss_e_val = loss_e.item()
    grads_e = {n: p.grad.detach().clone() for n, p in peft_w5.named_parameters() if p.requires_grad}
    del h_e, loss_e

    for step_idx, ids_in in enumerate((input_ids, input_ids, ids_step2)):
        peft_w5.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = runner.run(
                backbone,
                peft_w5,
                {"input_ids": ids_in, "use_cache": False},
                all_attended=True,
                sequential_positions=True,
                gc_settled=True,
            )
            loss_g, _, _ = frozen_head_chunked_ce(
                out.last_hidden_state[:, :-1, :].reshape(-1, 256),
                head_w,
                labels[:, 1:].reshape(-1),
                return_entropy=True,
                valid_idx=valid_idx,
            )
        loss_g.backward()
        if step_idx == 2:
            assert len(runner._captured) == 1, "expected Paired CUDA Graph to capture with factorized Triton attention"
            assert abs(loss_g.item() - loss_e_val) < 1e-3, f"graph loss {loss_g.item()} vs eager {loss_e_val}"
            g_cos = min(
                F.cosine_similarity(p.grad.float().reshape(1, -1), grads_e[n].float().reshape(1, -1)).item()
                for n, p in peft_w5.named_parameters()
                if p.requires_grad
            )
            assert g_cos > 0.995, f"graph grad mismatch: min_cos={g_cos:.6f}"
            log(f"  Paired CUDA Graph + factorized Triton attn: loss_diff={abs(loss_g.item() - loss_e_val):.6f}, min_cos={g_cos:.6f}")
        del out, loss_g

    restore_call_prefix_checkpointing_policy(peft_w5)


def check_b200_exact_shape_microbench() -> None:
    """Microbenchmark Inkling-2-Mini's real attention shape (H_q=24, H_kv=8, D=128, d_rel=16, W=1024):
    compare Wave 5A factorized Triton attention vs Wave 4.1 materialized FlexAttention + sink."""
    register_inkling2_relative_flex()
    h_q, h_kv, d, d_rel, win = 24, 8, 128, 16, 1024
    scale = 1.0 / math.sqrt(d)
    shapes = [
        ("1024x1_sliding", 1, 1024, win),
        ("1024x16_sliding", 16, 1024, win),
        ("16384x1_sliding", 1, 16384, win),
        ("16384x1_full", 1, 16384, None),
    ]
    for label, b, s, sw in shapes:
        g = torch.Generator(device=DEV).manual_seed(1234)
        q = torch.randn((b, h_q, s, d), device=DEV, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        k = torch.randn((b, h_kv, s, d), device=DEV, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        v = torch.randn((b, h_kv, s, d), device=DEV, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        rel = torch.randn((b, h_q, s, d_rel), device=DEV, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        proj = torch.randn((d_rel, win), device=DEV, dtype=torch.bfloat16, generator=g)  # frozen in LoRA SFT
        sinks = torch.randn((b, h_q, s, 1), device=DEV, dtype=torch.bfloat16, generator=g).requires_grad_(True)
        pos = torch.arange(s, device=DEV).unsqueeze(0)
        do = torch.randn((b, s, h_q, d), device=DEV, dtype=torch.bfloat16, generator=g)

        def measure(fn, iters: int = 8):
            for _ in range(3):
                for t in (q, k, v, rel, sinks):
                    t.grad = None
                out = fn()
                out.backward(do)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t2 = torch.cuda.Event(enable_timing=True)
            fwd_ms = 0.0
            bwd_ms = 0.0
            for _ in range(iters):
                for t in (q, k, v, rel, sinks):
                    t.grad = None
                t0.record()
                out = fn()
                t1.record()
                out.backward(do)
                t2.record()
                torch.cuda.synchronize()
                fwd_ms += t0.elapsed_time(t1)
                bwd_ms += t1.elapsed_time(t2)
            fwd_ms /= iters
            bwd_ms /= iters
            delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
            return fwd_ms, bwd_ms, fwd_ms + bwd_ms, delta_mb

        def run_wave4_fwd():
            os.environ["HALO_FACTORIZED_REL_ATTN"] = "0"
            bias = rel @ proj
            out, _ = inkling2_relative_flex_attention(
                None, q, k, v, None, scale, sliding_window=sw, position_bias=bias, sinks=sinks, position_ids=pos
            )
            return out

        def run_wave5_fwd():
            os.environ["HALO_FACTORIZED_REL_ATTN"] = "1"
            out, _ = inkling2_relative_flex_attention(
                None,
                q,
                k,
                v,
                None,
                scale,
                sliding_window=sw,
                position_bias=FactorizedRelativeBias(rel, proj),
                sinks=sinks,
                position_ids=pos,
            )
            return out

        w4_f, w4_b, w4_ms, w4_mb = measure(run_wave4_fwd)
        w5_f, w5_b, w5_ms, w5_mb = measure(run_wave5_fwd)
        os.environ["HALO_FACTORIZED_REL_ATTN"] = "1"
        log(
            f"  [MICROBENCH {label}] Wave4_Flex={w4_ms:.3f}ms ({w4_f:.2f}+{w4_b:.2f}, {w4_mb:.1f} MiB) vs "
            f"Wave5_Triton={w5_ms:.3f}ms ({w5_f:.2f}+{w5_b:.2f}, {w5_mb:.1f} MiB) -> "
            f"{w4_ms / w5_ms:.2f}x speed, -{w4_mb - w5_mb:.1f} MiB"
        )


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave5_parity", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "factorized_rel_attn_with_sink_oracle", check_factorized_rel_attn_with_sink_oracle)
    record_check(checks, "factorized_rel_attn_near_oracle", check_factorized_rel_attn_near_oracle)
    record_check(checks, "end_to_end_wave5a_and_two_tier_gc", check_end_to_end_wave5a_and_two_tier_gc)
    if not os.environ.get("SKIP_MICROBENCH"):
        record_check(checks, "b200_exact_shape_microbench", check_b200_exact_shape_microbench)
    return {"checks": checks}


if __name__ == "__main__":
    run()
