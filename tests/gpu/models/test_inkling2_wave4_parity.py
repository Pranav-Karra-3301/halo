#!/usr/bin/env python
"""GPU parity suite for Inkling-2-Mini Wave 4 optimizations: fast addmm_ LoRA and packed projections, fused message
gate + RMSNorm + cast (single and 3-way QKV), token-centric MoE unpermute backward, fused sigmoid top-k router,
loop-aware adaptive GC relaxation, precomputed valid_idx frozen-head CE, and paired fwd+bwd CUDA Graph backbone."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.frozen_head_loss import frozen_head_chunked_ce
from halo.kernels.inkling2_gates import (
    fused_dual_rms_norm_cat,
    fused_message_gate_norm_cast,
    fused_message_mix,
    fused_rms_norm_cast,
    fused_triple_dual_rms_norm_cat,
    fused_triple_message_gate_norm_cast,
)
from halo.kernels.lora_linear import (
    fused_lora_linear,
    fused_mul_sigmoid_lora_linear,
    fused_shared_input_lora_packed,
)
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from halo.kernels.router_topk import fused_sigmoid_topk_router
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    register_inkling2_relative_flex,
)
from halo.models.backbone_graph import BackboneGraphRunner
from halo.models.families.inkling2 import apply_inkling2_patches, unpatched_inkling2_forwards
from halo.models.families.inkling2_packing import install_packed_inkling2_projections
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import apply_call_prefix_checkpointing_policy
from halo.models.lora_fast_linear import install_fused_lora_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"


def check_fast_lora_and_packed_linear() -> None:
    g = torch.Generator(device=DEV).manual_seed(101)
    for dropout_p in (0.0, 0.05):
        x = torch.randn(2, 128, 256, device=DEV, dtype=torch.bfloat16, generator=g)
        w0 = torch.randn(192, 256, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
        w1 = torch.randn(64, 256, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
        a0 = torch.randn(16, 256, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
        b0 = torch.randn(192, 16, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
        dy = torch.randn(2, 128, 256, device=DEV, dtype=torch.bfloat16, generator=g)

        # Single fused_lora_linear vs eager (for dropout_p == 0.0 exact math; for 0.05 exact RNG seed match).
        x_f, a_f, b_f = x.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        x_e, a_e, b_e = x.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        torch.cuda.manual_seed(77)
        y_f = fused_lora_linear(x_f, w0, None, a_f, b_f, 2.0, dropout_p, True)
        y_f.backward(dy[..., :192])
        torch.cuda.manual_seed(77)
        xd = F.dropout(x_e, p=dropout_p, training=True) if dropout_p > 0.0 else x_e
        y_e = F.linear(x_e, w0) + 2.0 * F.linear(F.linear(xd, a_e), b_e)
        y_e.backward(dy[..., :192])
        torch.testing.assert_close(y_f, y_e, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(x_f.grad, x_e.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(a_f.grad, a_e.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(b_f.grad, b_e.grad, rtol=3e-2, atol=3e-2)

        # Packed shared-input (1 LoRA branch + 1 frozen branch) + fused_mul_sigmoid_lora_linear.
        w_pack = torch.cat([w0, w1], dim=0).contiguous()
        xp, ap, bp = x.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        torch.cuda.manual_seed(88)
        yp = fused_shared_input_lora_packed(
            xp, w_pack, ((0, 192), (192, 256)), (0,), (2.0,), (dropout_p,), (True,), ap, bp
        )
        yp.backward(dy)
        xr, ar, br = x.clone().requires_grad_(True), a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        torch.cuda.manual_seed(88)
        xrd = F.dropout(xr, p=dropout_p, training=True) if dropout_p > 0.0 else xr
        yr = torch.cat([F.linear(xr, w0) + 2.0 * F.linear(F.linear(xrd, ar), br), F.linear(xr, w1)], dim=-1)
        yr.backward(dy)
        torch.testing.assert_close(yp, yr, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(xp.grad, xr.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(ap.grad, ar.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(bp.grad, br.grad, rtol=3e-2, atol=3e-2)

    # fused_mul_sigmoid_lora_linear on row-strided gate view
    ao = torch.randn(2, 64, 192, device=DEV, dtype=torch.bfloat16, generator=g)
    g_full = torch.randn(2, 64, 384, device=DEV, dtype=torch.bfloat16, generator=g)
    wo = torch.randn(256, 192, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    lo_a = torch.randn(16, 192, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    lo_b = torch.randn(256, 16, device=DEV, dtype=torch.bfloat16, generator=g) * 0.1
    dyo = torch.randn(2, 64, 256, device=DEV, dtype=torch.bfloat16, generator=g)
    a1, g1, la1, lb1 = (
        ao.clone().requires_grad_(True),
        g_full.clone().requires_grad_(True),
        lo_a.clone().requires_grad_(True),
        lo_b.clone().requires_grad_(True),
    )
    y1 = fused_mul_sigmoid_lora_linear(a1, g1[..., 64:256], wo, la1, lb1, 2.0, 0.0, True)
    y1.backward(dyo)
    a2, g2, la2, lb2 = (
        ao.clone().requires_grad_(True),
        g_full.clone().requires_grad_(True),
        lo_a.clone().requires_grad_(True),
        lo_b.clone().requires_grad_(True),
    )
    gated = (a2.float() * torch.sigmoid(g2[..., 64:256].float())).to(torch.bfloat16)
    y2 = F.linear(gated, wo) + 2.0 * F.linear(F.linear(gated, la2), lb2)
    y2.backward(dyo)
    torch.testing.assert_close(y1, y2, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(a1.grad, a2.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(g1.grad, g2.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(la1.grad, la2.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(lb1.grad, lb2.grad, rtol=3e-2, atol=3e-2)


def check_fused_message_gate_norm_cast() -> None:
    g = torch.Generator(device=DEV).manual_seed(202)
    hidden = 2304
    for fm_dtype in (torch.bfloat16, torch.float32):
        h = torch.randn(2, 64, hidden, device=DEV, dtype=torch.float32, generator=g)
        mq = torch.randn(2, 64, hidden, device=DEV, dtype=torch.float32, generator=g)
        mk = torch.randn(2, 64, hidden, device=DEV, dtype=torch.float32, generator=g)
        mv = torch.randn(2, 64, hidden, device=DEV, dtype=torch.float32, generator=g)
        zq = torch.randn(2, 64, 64, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
        zk = torch.randn(2, 64, 64, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
        zv = torch.randn(2, 64, 64, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
        wq = torch.randn(2 * hidden, 64, device=DEV, dtype=fm_dtype, generator=g) * 0.2
        wk = torch.randn(2 * hidden, 64, device=DEV, dtype=fm_dtype, generator=g) * 0.2
        wv = torch.randn(2 * hidden, 64, device=DEV, dtype=fm_dtype, generator=g) * 0.2
        nw = torch.randn(hidden, device=DEV, dtype=torch.bfloat16, generator=g)
        dy_q = torch.randn(2, 64, hidden, device=DEV, dtype=torch.bfloat16, generator=g)
        dy_k = torch.randn(2, 64, hidden, device=DEV, dtype=torch.bfloat16, generator=g)
        dy_v = torch.randn(2, 64, hidden, device=DEV, dtype=torch.bfloat16, generator=g)

        # Single fused_message_gate_norm_cast
        h1, m1, z1 = h.clone().requires_grad_(True), mq.clone().requires_grad_(True), zq.clone().requires_grad_(True)
        y1 = fused_message_gate_norm_cast(h1, m1, z1, wq, nw, 1e-6, torch.bfloat16)
        y1.backward(dy_q)

        h2, m2, z2 = h.clone().requires_grad_(True), mq.clone().requires_grad_(True), zq.clone().requires_grad_(True)
        fg = F.linear(z2.to(fm_dtype), wq)
        y2 = fused_rms_norm_cast(fused_message_mix(h2, m2, fg[..., :hidden], fg[..., hidden:]), nw, 1e-6, torch.bfloat16)
        y2.backward(dy_q)
        torch.testing.assert_close(y1, y2, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(h1.grad, h2.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(m1.grad, m2.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(z1.grad, z2.grad, rtol=3e-2, atol=3e-2)

        # Triple dual RMSNorm+cat
        ht1, qt1, kt1, vt1 = (t.clone().requires_grad_(True) for t in (h, mq, mk, mv))
        cq1, ck1, cv1 = fused_triple_dual_rms_norm_cat(ht1, qt1, kt1, vt1, 1e-6, torch.bfloat16)
        (cq1.sum() + ck1.sum() * 0.5 + cv1.sum() * 0.25).backward()

        ht2, qt2, kt2, vt2 = (t.clone().requires_grad_(True) for t in (h, mq, mk, mv))
        cq2 = fused_dual_rms_norm_cat(ht2, qt2, 1e-6, torch.bfloat16)
        ck2 = fused_dual_rms_norm_cat(ht2, kt2, 1e-6, torch.bfloat16)
        cv2 = fused_dual_rms_norm_cat(ht2, vt2, 1e-6, torch.bfloat16)
        (cq2.sum() + ck2.sum() * 0.5 + cv2.sum() * 0.25).backward()
        torch.testing.assert_close(cq1, cq2, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ck1, ck2, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(cv1, cv2, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ht1.grad, ht2.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(qt1.grad, qt2.grad, rtol=2e-2, atol=2e-2)

        # Triple message_gate_norm_cast
        h3, mq3, mk3, mv3, zq3, zk3, zv3 = (t.clone().requires_grad_(True) for t in (h, mq, mk, mv, zq, zk, zv))
        oq3, ok3, ov3 = fused_triple_message_gate_norm_cast(
            h3, mq3, mk3, mv3, zq3, zk3, zv3, wq, wk, wv, nw, 1e-6, torch.bfloat16
        )
        torch.autograd.backward((oq3, ok3, ov3), (dy_q, dy_k, dy_v))

        h4, mq4, mk4, mv4, zq4, zk4, zv4 = (t.clone().requires_grad_(True) for t in (h, mq, mk, mv, zq, zk, zv))
        oq4 = fused_message_gate_norm_cast(h4, mq4, zq4, wq, nw, 1e-6, torch.bfloat16)
        ok4 = fused_message_gate_norm_cast(h4, mk4, zk4, wk, nw, 1e-6, torch.bfloat16)
        ov4 = fused_message_gate_norm_cast(h4, mv4, zv4, wv, nw, 1e-6, torch.bfloat16)
        torch.autograd.backward((oq4, ok4, ov4), (dy_q, dy_k, dy_v))

        torch.testing.assert_close(oq3, oq4, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ok3, ok4, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(ov3, ov4, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(h3.grad, h4.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(zq3.grad, zq4.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(zk3.grad, zk4.grad, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(zv3.grad, zv4.grad, rtol=2e-2, atol=2e-2)


def check_token_centric_unpermute_bwd() -> None:
    g = torch.Generator(device=DEV).manual_seed(303)
    n_tokens, top_k, hidden = 129, 8, 2304
    for keep_frac in (1.0, 0.7):
        raw_tok = torch.arange(n_tokens, device=DEV).repeat_interleave(top_k)
        perm = torch.randperm(raw_tok.numel(), device=DEV, generator=g)
        n_sorted = int(raw_tok.numel() * keep_frac)
        sorted_tok = raw_tok[perm[:n_sorted]].contiguous()
        inv_map = build_inv_map(sorted_tok, n_tokens, top_k)

        exp_out = torch.randn(n_sorted, hidden, device=DEV, dtype=torch.bfloat16, generator=g)
        weights = torch.rand(n_sorted, device=DEV, dtype=torch.bfloat16, generator=g)
        grad_out = torch.randn(n_tokens, hidden, device=DEV, dtype=torch.bfloat16, generator=g)

        for w_grad in (True, False):
            eo1 = exp_out.clone().requires_grad_(True)
            w1 = weights.clone().requires_grad_(w_grad)
            y1 = MoEWeightedUnpermute.apply(eo1, w1, sorted_tok, inv_map)
            y1.backward(grad_out)

            # Eager reference
            eo2 = exp_out.clone().requires_grad_(True)
            w2 = weights.clone().requires_grad_(w_grad)
            pad = eo2.new_zeros(1, hidden)
            wpad = w2.new_zeros(1)
            y2 = (torch.cat([eo2, pad], 0)[inv_map].float() * torch.cat([w2, wpad], 0)[inv_map].float().unsqueeze(-1)).sum(1).to(torch.bfloat16)
            y2.backward(grad_out)

            torch.testing.assert_close(y1, y2, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(eo1.grad, eo2.grad, rtol=2e-2, atol=2e-2)
            if w_grad:
                torch.testing.assert_close(w1.grad, w2.grad, rtol=3e-2, atol=5e-2)


def check_fused_sigmoid_topk_router() -> None:
    g = torch.Generator(device=DEV).manual_seed(404)
    n_tokens, hidden, num_experts, top_k = 257, 2304, 128, 8
    for w_dtype in (torch.bfloat16, torch.float32):
        for has_bias in (False, True):
            for w_grad in (False, True):
                x = torch.randn(n_tokens, hidden, device=DEV, dtype=torch.bfloat16, generator=g) * 0.3
                w = torch.randn(num_experts, hidden, device=DEV, dtype=w_dtype, generator=g) * 0.1
                bias = torch.randn(num_experts, device=DEV, dtype=torch.float32, generator=g) * 0.05 if has_bias else None
                gw = torch.randn(n_tokens, top_k, device=DEV, dtype=torch.float32, generator=g)

                x1, w1 = x.clone().requires_grad_(True), w.clone().requires_grad_(w_grad)
                idx1, wt1 = fused_sigmoid_topk_router(x1, w1, bias, top_k, 2.5)
                wt1.backward(gw)

                x2, w2 = x.clone().requires_grad_(True), w.clone().requires_grad_(w_grad)
                logits = F.linear(x2.float(), w2.float())
                scores = logits.sigmoid()
                select = scores if bias is None else scores + bias
                idx2 = torch.topk(select, k=top_k, dim=-1, sorted=False).indices
                # Match sorted-descending order by aligning on sorted expert indices before comparing weights/grads.
                wt2 = scores.gather(1, idx2)
                wt2 = wt2 / (wt2.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
                # Compare top-k sets; remap gw to idx2 order if unsorted topk permuted slots within a row.
                s1, o1 = idx1.sort(dim=-1)
                s2, o2 = idx2.sort(dim=-1)
                match_frac = (s1 == s2).all(dim=-1).float().mean().item()
                assert match_frac > 0.99, f"router top-k set mismatch: {match_frac:.4f}"
                # Re-run reference backward with idx1 so gradients compare 1-to-1 on identical selected experts.
                x3, w3 = x.clone().requires_grad_(True), w.clone().requires_grad_(w_grad)
                sc3 = F.linear(x3.float(), w3.float()).sigmoid()
                wt3 = sc3.gather(1, idx1)
                wt3 = wt3 / (wt3.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
                wt3.backward(gw)

                torch.testing.assert_close(wt1, wt3, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(x1.grad, x3.grad, rtol=2e-2, atol=2e-2)
                if w_grad:
                    torch.testing.assert_close(w1.grad, w3.grad, rtol=2e-2, atol=2e-2)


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


def check_end_to_end_lora_packed_gc_and_cuda_graph() -> None:
    """Build a realistic Inkling-2-Mini LoRA + EP1 + FlexAttention/FA4 model, verify packed projections & fused
    message gates & fused router match unpatched upstream, verify partial & zero GC relaxation, and verify paired
    fwd+bwd CUDA Graph capture + replay (including Near+Far FA4 at S=1280 > rel_extent=1024)."""
    apply_inkling2_patches()
    register_inkling2_relative_flex()

    overrides = {
        "hidden_size": 256,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 6,
        "layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3},
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "sliding_window_size": 128,
        "rel_extent": 128,
        "d_rel": 16,
        "n_routed_experts": 16,
        "num_experts_per_tok": 4,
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
    peft_opt = get_peft_model(base_model, lora_cfg)
    # Give lora_B non-zero init so LoRA paths actually contribute to outputs & grads.
    g = torch.Generator(device=DEV).manual_seed(505)
    with torch.no_grad():
        for name, param in peft_opt.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05, generator=g)

    peft_ref = copy.deepcopy(peft_opt)

    install_fused_lora_linear(peft_opt)
    packed_count = install_packed_inkling2_projections(peft_opt)
    assert packed_count > 0, "expected Inkling 2 packed projection groups to install"

    # 1. Parity at S=256 (exceeds rel_extent=128 -> exercises Near+Far FA4 on full layers + sliding FlexAttention!)
    seq_len = 256
    input_ids = torch.randint(0, 1024, (1, seq_len), device=DEV, generator=g)
    labels = input_ids.clone()
    labels[:, :32] = -100
    valid_idx = torch.nonzero(labels[:, 1:].reshape(-1) != -100, as_tuple=False).reshape(-1)
    head_w = peft_opt.base_model.model.lm_head.weight.detach()

    peft_opt.train()
    peft_ref.train()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_opt = peft_opt.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_opt, preds_opt, ent_opt = frozen_head_chunked_ce(
            h_opt[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_opt.backward()
    loss_opt_val = loss_opt.item()
    grads_opt = {n: p.grad.detach().clone() for n, p in peft_opt.named_parameters() if p.requires_grad}

    # Check precomputed valid_idx matches un-hinted frozen_head_chunked_ce bit-for-bit.
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss_nh, preds_nh, ent_nh = frozen_head_chunked_ce(
            h_opt.detach()[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True
        )
    assert torch.equal(loss_opt.detach(), loss_nh)
    assert torch.equal(preds_opt, preds_nh)
    assert torch.equal(ent_opt, ent_nh)
    del h_opt, loss_opt, preds_opt, ent_opt, loss_nh, preds_nh, ent_nh

    # Compare against non-packed stock-PEFT reference using the same FlexAttention/FA4 backend (tight parity)
    # and verify unpatched eager matches within BF16 attention tolerance.
    peft_ref.config._attn_implementation = INKLING2_RELATIVE_FLEX
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_ref = peft_ref.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_ref, _, _ = frozen_head_chunked_ce(
            h_ref[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True
        )
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in peft_ref.named_parameters() if p.requires_grad}

    with torch.no_grad(), unpatched_inkling2_forwards(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_eager_unp = peft_ref.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_unp, _, _ = frozen_head_chunked_ce(
            h_eager_unp[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True
        )

    log(
        f"  end-to-end LoRA loss: opt={loss_opt_val:.6f}, ref_w3={loss_ref.item():.6f}, "
        f"unpatched_eager={loss_unp.item():.6f}"
    )
    assert abs(loss_opt_val - loss_ref.item()) < 3e-3
    assert abs(loss_opt_val - loss_unp.item()) < 1.5e-2
    assert grads_opt.keys() == grads_ref.keys() and len(grads_opt) > 0
    max_rel_err = 0.0
    min_cos = 1.0
    for name in grads_opt:
        a = grads_opt[name].float().reshape(-1)
        b = grads_ref[name].float().reshape(-1)
        rel_err = (a - b).norm().item() / (b.norm().item() + 1e-6)
        cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        max_rel_err = max(max_rel_err, rel_err)
        min_cos = min(min_cos, cos)
        assert cos > 0.985, f"LoRA grad {name} cos={cos:.5f} rel_l2={rel_err:.4f}"
    log(f"  LoRA grads vs Wave 3: min_cos={min_cos:.5f}, max_rel_l2={max_rel_err:.4f}")
    del h_ref, loss_ref, h_eager_unp, loss_unp, grads_ref, grads_opt, peft_ref

    # 2. Loop-aware partial GC (straddling loop pass cut M=5 out of 10 calls) + full uncheckpointed M=0.
    peft_opt.enable_input_require_grads()
    enable_scoped_gradient_checkpointing(peft_opt, gradient_checkpointing_kwargs={"use_reentrant": True})
    call_seq = (0, 1, 2, 3, 2, 3, 2, 3, 4, 5)
    apply_call_prefix_checkpointing_policy(peft_opt, 5, call_seq)
    peft_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_gc = peft_opt.base_model.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        loss_gc, _, _ = frozen_head_chunked_ce(
            h_gc[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_gc.backward()
    assert abs(loss_gc.item() - loss_opt_val) < 5e-3
    del h_gc, loss_gc

    # Relax to M=0 (all uncheckpointed) and verify paired fwd+bwd CUDA Graph capture + 2 replays!
    apply_call_prefix_checkpointing_policy(peft_opt, 0, call_seq)
    runner = BackboneGraphRunner()
    backbone = peft_opt.base_model.model.model
    ids_step1 = input_ids
    ids_step2 = torch.randint(0, 1024, (1, seq_len), device=DEV, generator=g)

    # Eager reference on ids_step2
    peft_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_eager2 = backbone(input_ids=ids_step2, use_cache=False).last_hidden_state
        loss_eager2, _, _ = frozen_head_chunked_ce(
            h_eager2[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_eager2.backward()
    loss_eager2_val = loss_eager2.item()
    grads_eager2 = {n: p.grad.detach().clone() for n, p in peft_opt.named_parameters() if p.requires_grad}
    del h_eager2, loss_eager2

    # Warmup step (eager through runner)
    peft_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_w = runner.run(
            backbone, peft_opt, {"input_ids": ids_step1, "use_cache": False}, all_attended=True, sequential_positions=True, gc_settled=True
        )
        loss_w, _, _ = frozen_head_chunked_ce(
            out_w.last_hidden_state[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_w.backward()
    del out_w, loss_w
    assert len(runner._captured) == 0

    # Capture step on ids_step1
    peft_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_c1 = runner.run(
            backbone, peft_opt, {"input_ids": ids_step1, "use_cache": False}, all_attended=True, sequential_positions=True, gc_settled=True
        )
        loss_c1, _, _ = frozen_head_chunked_ce(
            out_c1.last_hidden_state[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_c1.backward()
    del out_c1, loss_c1
    assert len(runner._captured) == 1, "expected CUDA Graph backbone capture to succeed"

    # Replay step on DIFFERENT input_ids (ids_step2) — verifies graph replay reads new input_ids & matches eager!
    peft_opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_c2 = runner.run(
            backbone, peft_opt, {"input_ids": ids_step2, "use_cache": False}, all_attended=True, sequential_positions=True, gc_settled=True
        )
        loss_c2, _, _ = frozen_head_chunked_ce(
            out_c2.last_hidden_state[:, :-1, :].reshape(-1, 256), head_w, labels[:, 1:].reshape(-1), return_entropy=True, valid_idx=valid_idx
        )
    loss_c2.backward()
    grads_graph2 = {n: p.grad.detach().clone() for n, p in peft_opt.named_parameters() if p.requires_grad}

    log(f"  CUDA Graph replay loss: graph={loss_c2.item():.6f}, eager={loss_eager2_val:.6f}")
    assert abs(loss_c2.item() - loss_eager2_val) < 2e-3
    for name in grads_graph2:
        rel_err = (grads_graph2[name].float() - grads_eager2[name].float()).norm().item() / (
            grads_eager2[name].float().norm().item() + 1e-6
        )
        assert rel_err < 2e-2, f"CUDA Graph grad {name} rel_l2={rel_err:.4f}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_wave4_parity", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fast_lora_and_packed_linear", check_fast_lora_and_packed_linear)
    record_check(checks, "fused_message_gate_norm_cast", check_fused_message_gate_norm_cast)
    record_check(checks, "token_centric_unpermute_bwd", check_token_centric_unpermute_bwd)
    record_check(checks, "fused_sigmoid_topk_router", check_fused_sigmoid_topk_router)
    record_check(checks, "end_to_end_lora_packed_gc_and_cuda_graph", check_end_to_end_lora_packed_gc_and_cuda_graph)
    return {"checks": checks}


if __name__ == "__main__":
    run()
