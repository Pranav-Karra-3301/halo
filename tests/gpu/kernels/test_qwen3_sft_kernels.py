#!/usr/bin/env python
"""Fused Qwen3 SFT CUDA kernels match stock PyTorch references, forward and backward, including deterministic mode,
stateless dropout counter hygiene, and in-place recompute_gu memory reuse."""

import math

import torch
import torch.nn.functional as F

from halo.kernels.head_cross_entropy import fused_chunked_head_ce_sum
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lora_linear import (
    _get_philox_counter,
    advance_lora_philox_step,
    fused_lora_linear,
    fused_mlp_recompute_gu_lora,
    fused_packed_silu_glu_lora_linear,
    fused_shared_input_lora_packed,
    philox_dropout,
    philox_dropout_add_,
    philox_dropout_add_multi_,
)
from halo.kernels.qwen3 import fused_qwen3_packed_qkv_norm_rope, qwen3_residual_add_rms_norm
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err


def _stock_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.float().pow(2).mean(-1, keepdim=True)
    return (w.float() * (x.float() * torch.rsqrt(var + eps)).to(x.dtype).float()).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _stock_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [B or 1, 1, S, D]
    return ((x * cos).to(x.dtype) + (_rotate_half(x) * sin).to(x.dtype)).to(x.dtype)


def test_fused_lora_linear_parity_and_mixed_dy():
    device = torch.device("cuda")
    torch.manual_seed(7)
    x = torch.randn((2, 32, 128), device=device, dtype=torch.bfloat16)
    w = torch.randn((256, 128), device=device, dtype=torch.bfloat16) * 0.02
    la = torch.randn((16, 128), device=device, dtype=torch.bfloat16) * 0.05
    lb = torch.randn((256, 16), device=device, dtype=torch.bfloat16) * 0.05
    dy = torch.randn((2, 32, 256), device=device, dtype=torch.bfloat16)

    x_ref, la_ref, lb_ref = (t.clone().requires_grad_(True) for t in (x, la, lb))
    out_ref = F.linear(x_ref, w) + F.linear(F.linear(x_ref, la_ref), lb_ref) * 2.0
    out_ref.backward(dy)

    x_f, la_f, lb_f = (t.clone().requires_grad_(True) for t in (x, la, lb))
    out_f = fused_lora_linear(x_f, w, None, la_f, lb_f, 2.0, 0.0, True, salt=1)
    out_f.backward(dy.float())  # Verify mixed fp32 dy backward cast works cleanly.

    assert max_abs_rel_err(out_f, out_ref) < 2e-2
    assert max_abs_rel_err(x_f.grad, x_ref.grad) < 2e-2
    assert max_abs_rel_err(la_f.grad, la_ref.grad) < 2e-2
    assert max_abs_rel_err(lb_f.grad, lb_ref.grad) < 2e-2


def test_stateless_dropout_rng_hygiene_and_fused_multi_add():
    device = torch.device("cuda")
    torch.manual_seed(1234)
    cpu_state_before = torch.get_rng_state().clone()
    s1 = advance_lora_philox_step(device)
    s2 = advance_lora_philox_step(device)
    assert torch.equal(cpu_state_before, torch.get_rng_state()), "counter init mutated global CPU RNG state"

    ones = torch.ones((2048, 256), device=device, dtype=torch.bfloat16)
    d1 = philox_dropout(ones, s1, 1, 0.05)
    d2 = philox_dropout(ones, s2, 1, 0.05)
    keep = (d1 != 0).float().mean().item()
    assert 0.945 <= keep <= 0.955, f"keep rate out of range: {keep}"
    assert not torch.equal(d1, d2), "consecutive steps reused identical dropout masks"

    # Changing seed re-keys to a distinct stream, and restoring the original seed replays d1 bit-identically.
    torch.manual_seed(5678)
    s1_other = advance_lora_philox_step(device)
    assert not torch.equal(philox_dropout(ones, s1_other, 1, 0.05), d1)
    torch.manual_seed(1234)
    s1_repeat = advance_lora_philox_step(device)
    assert torch.equal(philox_dropout(ones, s1_repeat, 1, 0.05), d1)

    # Verify fused 2-branch and 3-branch dropout-add match sequential philox_dropout_add_ bit-identically.
    base = torch.randn((512, 128), device=device, dtype=torch.bfloat16)
    srcs = [torch.randn_like(base) for _ in range(3)]
    for k in (2, 3):
        dst_seq = base.clone()
        dst_fused = base.clone()
        items = [(srcs[i], i + 10, 0.05) for i in range(k)]
        for src, salt, dp in items:
            philox_dropout_add_(dst_seq, src, s1_other, salt, dp)
        philox_dropout_add_multi_(dst_fused, items, s1_other)
        assert torch.equal(dst_seq, dst_fused), f"fused {k}-branch dropout-add diverged from sequential"


def test_recompute_gu_bit_exact_with_and_without_dropout():
    device = torch.device("cuda")
    torch.manual_seed(99)
    H, inter, r, n = 256, 512, 16, 64
    for dropout_p in (0.0, 0.05):
        seed = advance_lora_philox_step(device) if dropout_p > 0 else None
        x_ref = torch.randn((2, n // 2, H), device=device, dtype=torch.bfloat16, requires_grad=True)
        x_rg = x_ref.detach().clone().requires_grad_(True)
        w_gu = torch.randn((2 * inter, H), device=device, dtype=torch.bfloat16) * 0.02
        w_d = torch.randn((H, inter), device=device, dtype=torch.bfloat16) * 0.02
        la_g = (torch.randn((r, H), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        lb_g = (torch.randn((inter, r), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        la_u = (torch.randn((r, H), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        lb_u = (torch.randn((inter, r), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        la_d = (torch.randn((r, inter), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        lb_d = (torch.randn((H, r), device=device, dtype=torch.bfloat16) * 0.05).requires_grad_(True)
        clones = tuple(t.detach().clone().requires_grad_(True) for t in (la_g, lb_g, la_u, lb_u, la_d, lb_d))
        dy = torch.randn((2, n // 2, H), device=device, dtype=torch.bfloat16)

        gu_ref = fused_shared_input_lora_packed(
            x_ref,
            w_gu,
            ((0, inter), (inter, 2 * inter)),
            (0, 1),
            (2.0, 2.0),
            (dropout_p, dropout_p),
            (True, True),
            (11, 12),
            seed,
            la_g,
            lb_g,
            la_u,
            lb_u,
        )
        out_ref = fused_packed_silu_glu_lora_linear(
            gu_ref, w_d, la_d, lb_d, 2.0, dropout_p, True, salt=13, seed_tensor=seed
        )
        out_ref.backward(dy)

        out_rg = fused_mlp_recompute_gu_lora(
            x_rg,
            w_gu,
            w_d,
            *clones,
            (2.0, 2.0, 2.0),
            (dropout_p, dropout_p, dropout_p),
            (True, True, True),
            (11, 12, 13),
            seed,
        )
        out_rg.backward(dy)

        assert torch.equal(out_ref, out_rg), f"recompute_gu forward diff at p={dropout_p}"
        for ref_t, rg_t in zip((x_ref, la_g, lb_g, la_u, lb_u, la_d, lb_d), (x_rg, *clones), strict=True):
            assert torch.equal(ref_t.grad, rg_t.grad), f"recompute_gu grad diff at p={dropout_p}"


def test_qwen3_packed_qkv_norm_rope_and_determinism():
    device = torch.device("cuda")
    torch.manual_seed(17)
    bsz, seq, n_q, n_kv, hd = 2, 37, 8, 2, 128
    dq, dk = n_q * hd, n_kv * hd
    eps = 1e-6

    qkv = torch.randn((bsz, seq, dq + 2 * dk), device=device, dtype=torch.bfloat16)
    qw = torch.randn((hd,), device=device, dtype=torch.bfloat16)
    kw = torch.randn((hd,), device=device, dtype=torch.bfloat16)
    angles = torch.randn((1, seq, hd), device=device, dtype=torch.bfloat16)
    cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
    gq = torch.randn((bsz, n_q, seq, hd), device=device, dtype=torch.bfloat16)
    gk = torch.randn((bsz, n_kv, seq, hd), device=device, dtype=torch.bfloat16)
    gv = torch.randn((bsz, n_kv, seq, hd), device=device, dtype=torch.bfloat16)

    qkv_ref, qw_ref, kw_ref = (t.clone().requires_grad_(True) for t in (qkv, qw, kw))
    q_r = _stock_rms_norm(qkv_ref[..., :dq].view(bsz, seq, n_q, hd), qw_ref, eps).transpose(1, 2)
    k_r = _stock_rms_norm(qkv_ref[..., dq : dq + dk].view(bsz, seq, n_kv, hd), kw_ref, eps).transpose(1, 2)
    v_r = qkv_ref[..., dq + dk :].view(bsz, seq, n_kv, hd).transpose(1, 2)
    q_r = _stock_rope(q_r, cos.unsqueeze(1), sin.unsqueeze(1))
    k_r = _stock_rope(k_r, cos.unsqueeze(1), sin.unsqueeze(1))
    (q_r * gq).sum().add((k_r * gk).sum()).add((v_r * gv).sum()).backward()

    for det in (False, True):
        prev = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(det)
        try:
            qkv_f, qw_f, kw_f = (t.clone().requires_grad_(True) for t in (qkv, qw, kw))
            qf, kf, vf = fused_qwen3_packed_qkv_norm_rope(qkv_f, dq, dk, qw_f, kw_f, (cos, sin), hd, eps)
            (qf * gq).sum().add((kf * gk).sum()).add((vf * gv).sum()).backward()
        finally:
            torch.use_deterministic_algorithms(prev)
        assert max_abs_rel_err(qf, q_r) < 2e-2
        assert max_abs_rel_err(kf, k_r) < 2e-2
        assert torch.equal(vf, v_r)
        assert max_abs_rel_err(qkv_f.grad, qkv_ref.grad) < 3e-2
        assert max_abs_rel_err(qw_f.grad, qw_ref.grad) < 3e-2
        assert max_abs_rel_err(kw_f.grad, kw_ref.grad) < 3e-2


def test_qwen3_residual_add_rms_norm_parity():
    device = torch.device("cuda")
    torch.manual_seed(23)
    x = torch.randn((2, 33, 2560), device=device, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    w = torch.randn((2560,), device=device, dtype=torch.bfloat16)
    dh = torch.randn_like(x)
    dn = torch.randn_like(x)

    x_r, res_r, w_r = (t.clone().requires_grad_(True) for t in (x, res, w))
    h_r = (res_r + x_r).to(torch.bfloat16)
    n_r = _stock_rms_norm(h_r, w_r, 1e-6)
    (h_r * dh + n_r * dn).sum().backward()

    x_f, res_f, w_f = (t.clone().requires_grad_(True) for t in (x, res, w))
    h_f, n_f = qwen3_residual_add_rms_norm(x_f, res_f, w_f, 1e-6)
    (h_f * dh + n_f * dn).sum().backward()

    assert torch.equal(h_f, h_r)
    assert max_abs_rel_err(n_f, n_r) < 2e-2
    assert max_abs_rel_err(x_f.grad, x_r.grad) < 3e-2
    assert max_abs_rel_err(res_f.grad, res_r.grad) < 3e-2
    assert max_abs_rel_err(w_f.grad, w_r.grad) < 3e-2


def test_fused_chunked_head_ce_parity():
    device = torch.device("cuda")
    torch.manual_seed(31)
    n_rows, hidden, vocab = 96, 256, 4096
    h = torch.randn((n_rows, hidden), device=device, dtype=torch.bfloat16)
    w = torch.randn((vocab, hidden), device=device, dtype=torch.bfloat16) * 0.02
    targets = torch.randint(0, vocab, (n_rows,), device=device, dtype=torch.long)
    targets[::3] = LABEL_IGNORE_INDEX
    valid_idx = torch.nonzero(targets != LABEL_IGNORE_INDEX, as_tuple=False).reshape(-1)
    n_valid = int(valid_idx.numel())

    h_ref = h.clone().requires_grad_(True)
    logits = F.linear(h_ref, w).float()
    loss_ref = F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum") / n_valid
    loss_ref.backward()
    valid_logits = logits[valid_idx]
    acc_ref = (valid_logits.argmax(dim=-1) == targets[valid_idx]).float().sum().item()
    probs = F.softmax(valid_logits, dim=-1)
    ent_ref = -(probs * F.log_softmax(valid_logits, dim=-1)).sum().item()

    h_f = h.clone().requires_grad_(True)
    loss_sum, correct_sum, ent_sum = fused_chunked_head_ce_sum(
        h_f, w, None, targets, valid_indices=valid_idx, frozen_head=True, compute_accuracy=True, compute_entropy=True
    )
    (loss_sum / n_valid).backward()

    assert math.isclose(loss_sum.item() / n_valid, loss_ref.item(), rel_tol=1e-3, abs_tol=1e-3)
    assert math.isclose(correct_sum.item(), acc_ref, abs_tol=1.0)
    assert math.isclose(ent_sum.item(), ent_ref, rel_tol=1e-2, abs_tol=1e-1)
    assert max_abs_rel_err(h_f.grad, h_ref.grad) < 3e-2
    assert _get_philox_counter(device).dtype == torch.int64


@gpu_test_main(exact_world_size=1, prefix="qwen3_sft_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fused_lora_linear_parity_and_mixed_dy", test_fused_lora_linear_parity_and_mixed_dy)
    record_check(
        checks,
        "stateless_dropout_rng_hygiene_and_fused_multi_add",
        test_stateless_dropout_rng_hygiene_and_fused_multi_add,
    )
    record_check(
        checks,
        "recompute_gu_bit_exact_with_and_without_dropout",
        test_recompute_gu_bit_exact_with_and_without_dropout,
    )
    record_check(checks, "qwen3_packed_qkv_norm_rope_and_determinism", test_qwen3_packed_qkv_norm_rope_and_determinism)
    record_check(checks, "qwen3_residual_add_rms_norm_parity", test_qwen3_residual_add_rms_norm_parity)
    record_check(checks, "fused_chunked_head_ce_parity", test_fused_chunked_head_ce_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
