#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's matmul forward matches upstream's residual, which
transformers 5.24 runs as the eager attention, and peaks no higher in its forward and backward."""

import copy
import math
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels import frozen_head_loss as fhl
from halo.kernels.attention_residual import _eager_attention_residual, fused_attention_residual
from halo.kernels.attention_sink import (
    _attention_sink_transpose_bwd_kernel,
    _attention_sink_transpose_fwd_kernel,
    combine_near_far_sinks_and_transpose,
    scale_attention_sinks_and_transpose,
    warm_attention_sink_kernels,
)
from halo.kernels.frozen_head_loss import frozen_head_chunked_ce
from halo.kernels.inkling2_gates import (
    fused_add_cast,
    fused_dual_rms_norm_cat,
    fused_message_mix,
    fused_rms_norm_cast,
    fused_sigmoid_mul,
)
from halo.kernels.l2_clip import fused_l2_clip, fused_unweighted_rms_norm_bhld
from halo.kernels.short_convolution import fused_dynamic_short_conv_k4, fused_static_short_conv_k4
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
    unpatched_inkling2_forwards,
    upstream_decoder_layer_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def check_strided_and_message_attention_residuals() -> None:
    g = torch.Generator(device=DEV).manual_seed(11)
    for m_b in (0, 1, 4):
        for q_count in (1, 3, 4):
            for q_grad in (False, True):
                fb = torch.randn(2, 131, m_b + 2, 2304, device=DEV, dtype=torch.bfloat16, generator=g)
                p0 = torch.randn(2, 131, 2304, device=DEV, dtype=torch.float32, generator=g)
                q0 = torch.randn(q_count, 2304, device=DEV, dtype=torch.float32, generator=g)
                dy = torch.randn(2, 131, q_count, 2304, device=DEV, dtype=torch.float32, generator=g)

                fbf, pf, qf = (
                    fb.clone().requires_grad_(True),
                    p0.clone().requires_grad_(True),
                    q0.clone().requires_grad_(q_grad),
                )
                bin_f = (
                    fbf[..., 2:, :]
                    if m_b > 0
                    else torch.empty(2, 131, 0, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                )
                yf = fused_attention_residual(bin_f, pf, qf, 1e-6)
                yf.backward(dy)

                fbe, pe, qe = (
                    fb.clone().requires_grad_(True),
                    p0.clone().requires_grad_(True),
                    q0.clone().requires_grad_(q_grad),
                )
                bin_e = (
                    fbe[..., 2:, :]
                    if m_b > 0
                    else torch.empty(2, 131, 0, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                )
                ye = _eager_attention_residual(bin_e, pe, qe, 1e-6)
                ye.backward(dy)

                torch.testing.assert_close(yf, ye, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(pf.grad, pe.grad, rtol=1e-4, atol=1e-4)
                if m_b > 0:
                    torch.testing.assert_close(fbf.grad, fbe.grad, rtol=2e-2, atol=2e-2)
                if q_grad:
                    torch.testing.assert_close(qf.grad, qe.grad, rtol=2e-3, atol=2e-3)


def check_attention_sink_and_frozen_head_ce() -> None:
    g = torch.Generator(device=DEV).manual_seed(17)
    # Verify one compile per sink kernel serves both warm-up and real Mini transposed sink strides (H=24, L=1024).
    for k in (_attention_sink_transpose_fwd_kernel, _attention_sink_transpose_bwd_kernel):
        k.device_caches.clear()
    warm_attention_sink_kernels(torch.device(DEV), torch.bfloat16, 128)
    dev_idx = torch.cuda.current_device()
    fwd_before = len(_attention_sink_transpose_fwd_kernel.device_caches[dev_idx][0])
    bwd_before = len(_attention_sink_transpose_bwd_kernel.device_caches[dev_idx][0])
    o_real = torch.randn(2, 24, 1024, 128, device=DEV, dtype=torch.bfloat16, generator=g, requires_grad=True)
    l_real = torch.randn(2, 24, 1024, device=DEV, dtype=torch.float32, generator=g, requires_grad=True)
    s_real = (
        torch.randn(2, 1024, 24, 1, device=DEV, dtype=torch.bfloat16, generator=g).transpose(1, 2).requires_grad_()
    )
    scale_attention_sinks_and_transpose(o_real, l_real, s_real).sum().backward()
    assert len(_attention_sink_transpose_fwd_kernel.device_caches[dev_idx][0]) == fwd_before, (
        "attention_sink fwd recompiled on real shape"
    )
    assert len(_attention_sink_transpose_bwd_kernel.device_caches[dev_idx][0]) == bwd_before, (
        "attention_sink bwd recompiled on real shape"
    )

    out0 = torch.randn(2, 24, 97, 128, device=DEV, dtype=torch.bfloat16, generator=g)
    lse0 = torch.randn(2, 24, 97, device=DEV, dtype=torch.float32, generator=g)
    lse0[1, :, :5] = float("-inf")
    sinks0 = torch.randn(2, 97, 24, 1, device=DEV, dtype=torch.bfloat16, generator=g).transpose(1, 2)
    dy = torch.randn(2, 97, 24, 128, device=DEV, dtype=torch.bfloat16, generator=g)

    of, lf, sf = (t.clone().requires_grad_(True) for t in (out0, lse0, sinks0))
    yf = scale_attention_sinks_and_transpose(of, lf, sf)
    yf.backward(dy)

    oe, le, se = (t.clone().requires_grad_(True) for t in (out0, lse0, sinks0))
    share = torch.where(le == float("-inf"), 0.0, torch.sigmoid(le - se.squeeze(-1).float()))
    ye = (oe.float() * share.unsqueeze(-1)).to(oe.dtype).transpose(1, 2).contiguous()
    ye.backward(dy)
    torch.testing.assert_close(yf, ye, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(of.grad, oe.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(lf.grad, le.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(sf.grad, se.grad, rtol=2e-2, atol=2e-2)

    # Near+Far+Sink combine: exact online-softmax normalizer over out_near [B,H,Q,D] + out_far [B,Q-off,H,D] + sinks.
    far_off = 32
    ofar0 = torch.randn(2, 97 - far_off, 24, 128, device=DEV, dtype=torch.bfloat16, generator=g)
    lfar0 = torch.randn(2, 24, 97 - far_off, device=DEV, dtype=torch.float32, generator=g)
    on_f, ln_f, of_f, lf_f, sn_f = (t.clone().requires_grad_(True) for t in (out0, lse0, ofar0, lfar0, sinks0))
    ynf_f = combine_near_far_sinks_and_transpose(on_f, ln_f, of_f, lf_f, sn_f, far_off)
    ynf_f.backward(dy)
    on_e, ln_e, of_e, lf_e, sn_e = (t.clone().requires_grad_(True) for t in (out0, lse0, ofar0, lfar0, sinks0))
    lf_pad = torch.full_like(ln_e, float("-inf"))
    lf_pad[:, :, far_off:] = lf_e
    of_pad = torch.zeros_like(on_e)
    of_pad[:, :, far_off:] = of_e.transpose(1, 2)
    m_tot = torch.maximum(torch.maximum(ln_e, lf_pad), sn_e.squeeze(-1).float())
    en = torch.where(ln_e == float("-inf"), torch.zeros_like(ln_e), torch.exp(ln_e - m_tot))
    ef = torch.where(lf_pad == float("-inf"), torch.zeros_like(lf_pad), torch.exp(lf_pad - m_tot))
    es = torch.exp(sn_e.squeeze(-1).float() - m_tot)
    inv_z = 1.0 / (en + ef + es)
    ynf_e = (on_e.float() * (en * inv_z).unsqueeze(-1) + of_pad.float() * (ef * inv_z).unsqueeze(-1)).to(out0.dtype)
    ynf_e = ynf_e.transpose(1, 2).contiguous()
    ynf_e.backward(dy)
    torch.testing.assert_close(ynf_f, ynf_e, rtol=2e-2, atol=2e-2)
    for got_g, ref_g in (
        (on_f.grad, on_e.grad),
        (ln_f.grad, ln_e.grad),
        (of_f.grad, of_e.grad),
        (lf_f.grad, lf_e.grad),
        (sn_f.grad, sn_e.grad),
    ):
        torch.testing.assert_close(got_g, ref_g, rtol=2e-2, atol=2e-2)

    # Exercise multi-chunk path (n_rows=600 > 256) with tight gradient tolerances that reject zero gradients.
    orig_max_chunk = fhl._MAX_CHUNK_ROWS
    try:
        fhl._MAX_CHUNK_ROWS = 256
        for reduction in ("mean", "sum"):
            for softcap in (30.0, None):
                h0 = torch.randn(600, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
                w0 = torch.randn(8192, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.05
                t0 = torch.randint(0, 8192, (600,), device=DEV, generator=g)
                t0[::4] = -100
                hf = h0.clone().requires_grad_(True)
                loss_f, preds_f, ent_f = frozen_head_chunked_ce(
                    hf, w0, t0, softcap=softcap, reduction=reduction, return_entropy=True
                )
                loss_f.backward()
                he = h0.clone().requires_grad_(True)
                logits = F.linear(he, w0).float()
                if softcap is not None:
                    logits = torch.tanh(logits / softcap) * softcap
                loss_e = F.cross_entropy(logits, t0, ignore_index=-100, reduction=reduction)
                loss_e.backward()
                valid = t0 != -100
                probs_e = torch.softmax(logits[valid], dim=-1)
                ent_e = -(probs_e * torch.log_softmax(logits[valid], dim=-1)).sum(-1).mean()
                torch.testing.assert_close(loss_f, loss_e, rtol=1e-3, atol=1e-3)
                torch.testing.assert_close(ent_f, ent_e, rtol=2e-3, atol=2e-3)
                assert hf.grad.abs().max().item() > 1e-4, "expected non-trivial hidden gradient"
                grad_atol = 1e-4 if reduction == "mean" else 2e-2
                torch.testing.assert_close(hf.grad, he.grad, rtol=2e-2, atol=grad_atol)
                assert torch.equal(preds_f[valid], logits.argmax(-1)[valid])
                assert (preds_f[~valid] == -1).all()
    finally:
        fhl._MAX_CHUNK_ROWS = orig_max_chunk

    # Release-scale 200,058-vocab test with unequal-count microbatches accumulating onto ONE shared parameter
    # with the joint supervised-token denominator, plus fp32 reference bound.
    vocab_full = 200058
    x_mb1 = torch.randn(192, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.3
    x_mb2 = torch.randn(192, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.3
    w_proj0 = torch.randn(2304, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.02
    w_big = torch.randn(vocab_full, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.03
    t_big1 = torch.randint(0, vocab_full, (192,), device=DEV, generator=g)
    t_big1[::5] = -100
    t_big2 = torch.randint(0, vocab_full, (192,), device=DEV, generator=g)
    t_big2[::2] = -100
    n_valid_joint = int((t_big1 != -100).sum().item() + (t_big2 != -100).sum().item())
    loss_scale = 1.0 / float(n_valid_joint)

    wp_fp32 = w_proj0.float().detach().requires_grad_(True)
    l1_fp32 = torch.tanh(F.linear(F.linear(x_mb1.float(), wp_fp32), w_big.float()) / 30.0) * 30.0
    l2_fp32 = torch.tanh(F.linear(F.linear(x_mb2.float(), wp_fp32), w_big.float()) / 30.0) * 30.0
    (
        (
            F.cross_entropy(l1_fp32, t_big1, ignore_index=-100, reduction="sum")
            + F.cross_entropy(l2_fp32, t_big2, ignore_index=-100, reduction="sum")
        )
        * loss_scale
    ).backward()

    wp_base = w_proj0.clone().requires_grad_(True)
    for xb, tb in ((x_mb1, t_big1), (x_mb2, t_big2)):
        l_base = torch.tanh(F.linear(F.linear(xb, wp_base), w_big).float() / 30.0) * 30.0
        (F.cross_entropy(l_base, tb, ignore_index=-100, reduction="sum") * loss_scale).backward()

    wp_fused = w_proj0.clone().requires_grad_(True)
    ent_fu = None
    for xb, tb in ((x_mb1, t_big1), (x_mb2, t_big2)):
        loss_fu, _, ent_fu = frozen_head_chunked_ce(
            F.linear(xb, wp_fused), w_big, tb, softcap=30.0, reduction="sum", return_entropy=True
        )
        (loss_fu * loss_scale).backward()

    base_err = (wp_base.grad.float() - wp_fp32.grad).norm().item() / wp_fp32.grad.norm().item()
    fused_err = (wp_fused.grad.float() - wp_fp32.grad).norm().item() / wp_fp32.grad.norm().item()
    log(f"  200k-vocab unequal-mb shared-param grad vs fp32: base={base_err:.2e}, fused={fused_err:.2e}")
    assert fused_err <= max(base_err * 1.15, 5e-3), (
        f"fused 200k CE shared-param error {fused_err:.2e} exceeded base {base_err:.2e}"
    )
    valid_big2 = t_big2 != -100
    p_ref = torch.softmax(l2_fp32[valid_big2], dim=-1)
    ent_ref = -(p_ref * torch.log_softmax(l2_fp32[valid_big2], dim=-1)).sum(-1).mean()
    torch.testing.assert_close(ent_fu, ent_ref, rtol=2e-3, atol=2e-3)

    # Large-offset uncapped fp32 logits must stay free of catastrophic cancellation (loss == entropy == ln 2),
    # a leading all--inf vocab tile followed by finite logits must not produce NaN, and bf16/fp16 autocast
    # contracts must match stock F.linear (nonzero grad oracle + fp16 autocast rejection on both fp32 and bf16).
    h_large = torch.ones((1, 1), device=DEV, dtype=torch.float32, requires_grad=True)
    w_large = torch.tensor([[16777216.0], [16777216.0]], device=DEV, dtype=torch.float32)
    t_large = torch.zeros((1,), device=DEV, dtype=torch.long)
    loss_l, _, ent_l = frozen_head_chunked_ce(h_large, w_large, t_large, softcap=None, return_entropy=True)
    loss_l.backward()
    ln2 = torch.tensor(math.log(2.0), device=DEV, dtype=torch.float32)
    torch.testing.assert_close(loss_l, ln2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ent_l, ln2, rtol=1e-5, atol=1e-5)
    assert torch.isfinite(h_large.grad).all()

    w_inf = torch.full((4100, 1), float("-inf"), device=DEV, dtype=torch.float32)
    w_inf[4098, 0] = 1.0
    w_inf[4099, 0] = 1.0
    t_inf = torch.tensor([4098], device=DEV, dtype=torch.long)
    loss_inf, _, ent_inf = frozen_head_chunked_ce(
        torch.ones((1, 1), device=DEV, dtype=torch.float32), w_inf, t_inf, softcap=None, return_entropy=True
    )
    torch.testing.assert_close(loss_inf, ln2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ent_inf, ln2, rtol=1e-5, atol=1e-5)

    for w_pair in ([[1.001], [1.002]], [[1.0], [2.0]]):
        h_ac = torch.ones((1, 1), device=DEV, dtype=torch.float32, requires_grad=True)
        h_ref = torch.ones((1, 1), device=DEV, dtype=torch.float32, requires_grad=True)
        w_ac = torch.tensor(w_pair, device=DEV, dtype=torch.float32)
        t_ac = torch.zeros((1,), device=DEV, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_ac, _, _ = frozen_head_chunked_ce(h_ac, w_ac, t_ac, softcap=None, return_entropy=True)
            loss_ac.backward()
            ref_loss = F.cross_entropy(F.linear(h_ref, w_ac).float(), t_ac)
            ref_loss.backward()
        torch.testing.assert_close(loss_ac, ref_loss, rtol=1e-4, atol=1e-4)
        assert h_ac.grad.dtype == torch.float32
        torch.testing.assert_close(h_ac.grad, h_ref.grad, rtol=2e-2, atol=2e-2)

    for op_dtype in (torch.float32, torch.bfloat16):
        with torch.autocast("cuda", dtype=torch.float16):
            try:
                frozen_head_chunked_ce(
                    torch.ones((1, 1), device=DEV, dtype=op_dtype),
                    torch.ones((2, 1), device=DEV, dtype=op_dtype),
                    torch.zeros((1,), device=DEV, dtype=torch.long),
                )
                raise AssertionError(f"expected ValueError for fp16 autocast with {op_dtype} operands")
            except ValueError:
                pass

    h_ign = torch.randn(16, 2304, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    loss_ign, _ = frozen_head_chunked_ce(
        h_ign, w0, torch.full((16,), -100, device=DEV, dtype=torch.long), softcap=30.0
    )
    loss_ign.backward()
    assert loss_ign.item() == 0.0 and torch.isfinite(h_ign.grad).all() and h_ign.grad.abs().max().item() == 0.0

    # Out-of-range non-ignore target must produce NaN rather than a silently wrong finite loss.
    bad_t = torch.tensor([0, 999999], device=DEV, dtype=torch.long)
    bad_loss, _ = frozen_head_chunked_ce(h_ign[:2].detach(), w0, bad_t, softcap=30.0)
    assert torch.isnan(bad_loss), f"expected NaN on out-of-range target, got {bad_loss.item()}"

    # Non-target NaN logit and wholly -inf rows must both match F.cross_entropy (NaN loss, NaN entropy, all-NaN dHidden).
    for row_logits in ([[1.0], [float("nan")], [2.0]], [[float("-inf")], [float("-inf")], [float("-inf")]]):
        h_nan = torch.ones((1, 1), device=DEV, dtype=torch.float32, requires_grad=True)
        w_nan = torch.tensor(row_logits, device=DEV, dtype=torch.float32)
        t_nan = torch.zeros((1,), device=DEV, dtype=torch.long)
        loss_nan, _, ent_nan = frozen_head_chunked_ce(h_nan, w_nan, t_nan, softcap=None, return_entropy=True)
        loss_nan.backward()
        assert torch.isnan(loss_nan) and torch.isnan(ent_nan) and torch.isnan(h_nan.grad).all(), (
            f"nonfinite row {row_logits} must produce NaN loss/ent/grad: loss={loss_nan.item()}, ent={ent_nan.item()}"
        )

    # Invalid dtype (fp16), non-integer targets (float), and shape mismatch raise ValueError.
    for bad_call in (
        lambda: frozen_head_chunked_ce(h_ign[:2].half(), w0.half(), bad_t[:2]),
        lambda: frozen_head_chunked_ce(h_ign[:2], w0, bad_t[:1]),
        lambda: frozen_head_chunked_ce(h_ign[:1], w0, torch.tensor([1.5], device=DEV, dtype=torch.float32)),
    ):
        try:
            bad_call()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def check_inkling2_fused_layer_kernels() -> None:
    g = torch.Generator(device=DEV).manual_seed(23)
    for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
        for w_grad in (False, True):
            x0 = torch.randn(2, 95, 2304, device=DEV, dtype=dtype, generator=g)
            w0 = torch.randn(2304, 4, device=DEV, dtype=dtype, generator=g) * 0.2
            dy = torch.randn(2, 95, 2304, device=DEV, dtype=dtype, generator=g)
            xf, wf = x0.clone().requires_grad_(True), w0.clone().requires_grad_(w_grad)
            fused_static_short_conv_k4(xf, wf).backward(dy)
            xe, we = x0.clone().requires_grad_(True), w0.clone().requires_grad_(w_grad)
            out_e = F.conv1d(xe.float().transpose(1, 2), we.float().unsqueeze(1), padding=3, groups=2304)[..., :95]
            ((out_e.transpose(1, 2) + xe.float()) / math.sqrt(5.0)).to(dtype).backward(dy)
            torch.testing.assert_close(xf.grad, xe.grad, rtol=tol, atol=tol)
            if w_grad:
                torch.testing.assert_close(
                    wf.grad,
                    we.grad,
                    rtol=5e-2 if dtype == torch.bfloat16 else 1e-4,
                    atol=5e-2 if dtype == torch.bfloat16 else 1e-4,
                )

            xd0 = torch.randn(2, 95, 1024, device=DEV, dtype=dtype, generator=g)
            ws0 = torch.randn(4, 1024, device=DEV, dtype=dtype, generator=g) * 0.2
            wd0 = torch.randn(2, 95, 8, 4, device=DEV, dtype=dtype, generator=g) * 0.2
            dyd = torch.randn(2, 95, 1024, device=DEV, dtype=dtype, generator=g)
            xdf, wsf, wdf = (
                xd0.clone().requires_grad_(True),
                ws0.clone().requires_grad_(w_grad),
                wd0.clone().requires_grad_(True),
            )
            fused_dynamic_short_conv_k4(xdf, wsf, wdf, 8).backward(dyd)
            xde, wse, wde = (
                xd0.clone().requires_grad_(True),
                ws0.clone().requires_grad_(w_grad),
                wd0.clone().requires_grad_(True),
            )
            weights = wse.float().T.view(8, 128, 4) + wde.float().view(2, 95, 8, 1, 4)
            wins = (
                F.pad(xde.float().transpose(1, 2), (3, 0))
                .unfold(-1, 4, 1)
                .flip(-1)
                .transpose(1, 2)
                .reshape(2, 95, 8, 128, 4)
            )
            (((wins * weights).sum(-1).reshape(2, 95, 1024) + xde.float()) / 3.0).to(dtype).backward(dyd)
            torch.testing.assert_close(xdf.grad, xde.grad, rtol=tol, atol=tol)
            torch.testing.assert_close(wdf.grad, wde.grad, rtol=tol, atol=tol)
            if w_grad:
                torch.testing.assert_close(
                    wsf.grad,
                    wse.grad,
                    rtol=5e-2 if dtype == torch.bfloat16 else 1e-4,
                    atol=5e-2 if dtype == torch.bfloat16 else 1e-4,
                )

        # L2Clip + BHLD transpose + value RMSNorm BHLD (verifying trainable scale.grad too!)
        xl0 = torch.randn(2, 65, 24, 128, device=DEV, dtype=dtype, generator=g) * 5.0
        sc0 = torch.randn(24, 128, device=DEV, dtype=dtype, generator=g) * 0.2 + 1.0
        tau0 = 1.0 + 0.1 * torch.linspace(0.0, 2.0, 65, device=DEV).unsqueeze(0)
        dyl = torch.randn(2, 24, 65, 128, device=DEV, dtype=dtype, generator=g)
        xlf, scf = xl0.clone().requires_grad_(True), sc0.clone().requires_grad_(True)
        ylf = fused_l2_clip(xlf, 22.6274, scale=scf, tau=tau0, transpose_out=True)
        assert ylf.is_contiguous() and ylf.shape == (2, 24, 65, 128)
        ylf.backward(dyl)
        xle, sce = xl0.clone().requires_grad_(True), sc0.clone().requires_grad_(True)
        v = xle.float() * sce.float()
        yle = (v * (22.6274 / (torch.linalg.vector_norm(v, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(dtype)
        yle = (yle.float() * tau0[..., None, None]).to(dtype).transpose(1, 2)
        yle.backward(dyl)
        torch.testing.assert_close(ylf, yle, rtol=tol, atol=tol)
        torch.testing.assert_close(xlf.grad, xle.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(
            scf.grad,
            sce.grad,
            rtol=5e-2 if dtype == torch.bfloat16 else 1e-4,
            atol=5e-2 if dtype == torch.bfloat16 else 1e-4,
        )

        xv0 = torch.randn(2, 65, 8, 128, device=DEV, dtype=dtype, generator=g)
        dyv = torch.randn(2, 8, 65, 128, device=DEV, dtype=dtype, generator=g)
        xvf, xve = xv0.clone().requires_grad_(True), xv0.clone().requires_grad_(True)
        yvf = fused_unweighted_rms_norm_bhld(xvf, 1e-6)
        assert yvf.is_contiguous() and yvf.shape == (2, 8, 65, 128)
        yvf.backward(dyv)
        F.rms_norm(xve, (128,), None, 1e-6).transpose(1, 2).backward(dyv)
        torch.testing.assert_close(xvf.grad, xve.grad, rtol=tol, atol=tol)

    # Gate kernels, weighted RMSNorm+cast and residual adds
    h0 = torch.randn(2, 77, 2304, device=DEV, dtype=torch.float32, generator=g)
    m0 = torch.randn(2, 77, 4, 2304, device=DEV, dtype=torch.float32, generator=g)
    fl0 = torch.randn(2, 77, 2304, device=DEV, dtype=torch.bfloat16, generator=g)
    ml0 = torch.randn(2, 77, 2304, device=DEV, dtype=torch.bfloat16, generator=g)
    rw0 = torch.randn(2304, device=DEV, dtype=torch.bfloat16, generator=g) + 1.0
    dy_bf = torch.randn(2, 77, 2304, device=DEV, dtype=torch.bfloat16, generator=g)

    xf, gf = fl0.clone().requires_grad_(True), ml0.clone().requires_grad_(True)
    fused_sigmoid_mul(xf, gf).backward(dy_bf)
    xe, ge = fl0.clone().requires_grad_(True), ml0.clone().requires_grad_(True)
    (xe.float() * torch.sigmoid(ge.float())).to(torch.bfloat16).backward(dy_bf)
    torch.testing.assert_close(xf.grad, xe.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(gf.grad, ge.grad, rtol=2e-2, atol=2e-2)

    dy_cat = torch.randn(2, 77, 4608, device=DEV, dtype=torch.bfloat16, generator=g)
    hf, mf = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
    fused_dual_rms_norm_cat(hf, mf.unbind(-2)[2], 1e-6, torch.bfloat16).backward(dy_cat)
    he, me = h0.clone().requires_grad_(True), m0.clone().requires_grad_(True)
    nh = he * torch.rsqrt(he.square().mean(-1, keepdim=True) + 1e-6)
    nm = me.unbind(-2)[2] * torch.rsqrt(me.unbind(-2)[2].square().mean(-1, keepdim=True) + 1e-6)
    torch.cat([nh, nm], dim=-1).to(torch.bfloat16).backward(dy_cat)
    torch.testing.assert_close(hf.grad, he.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(mf.grad, me.grad, rtol=2e-2, atol=2e-2)

    hf, mf, flf, mlf = (t.clone().requires_grad_(True) for t in (h0, m0, fl0, ml0))
    fused_message_mix(hf, mf.unbind(-2)[1], flf, mlf).backward(h0)
    he, me, fle, mle = (t.clone().requires_grad_(True) for t in (h0, m0, fl0, ml0))
    ((1.0 - torch.tanh(fle.float())) * he + torch.tanh(mle.float()) * me.unbind(-2)[1]).backward(h0)
    torch.testing.assert_close(hf.grad, he.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(flf.grad, fle.grad, rtol=2e-2, atol=2e-2)

    rxf, rwf = h0.clone().requires_grad_(True), rw0.clone().requires_grad_(True)
    fused_rms_norm_cast(rxf, rwf, 1e-6, torch.bfloat16).backward(dy_bf)
    rxe, rwe = h0.clone().requires_grad_(True), rw0.clone().requires_grad_(True)
    (rwe.float() * rxe * torch.rsqrt(rxe.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).backward(dy_bf)
    torch.testing.assert_close(rxf.grad, rxe.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(rwf.grad, rwe.grad, rtol=5e-2, atol=5e-2)

    af, bf = h0.clone().requires_grad_(True), fl0.clone().requires_grad_(True)
    fused_add_cast(af, bf, torch.bfloat16).backward(dy_bf)
    ae, be = h0.clone().requires_grad_(True), fl0.clone().requires_grad_(True)
    (ae.float() + be.float()).to(torch.bfloat16).backward(dy_bf)
    torch.testing.assert_close(af.grad, ae.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(bf.grad, be.grad, rtol=2e-2, atol=2e-2)

    # Packed multi-document K=4 short-convolution isolation: perturbing doc 1 leaves doc 2 bit-identical (fwd & bwd).
    split = 43
    packed_pos = torch.cat([torch.arange(split), torch.arange(95 - split)]).to(DEV).unsqueeze(0)
    xs_a = torch.randn(1, 95, 2304, device=DEV, dtype=torch.bfloat16, generator=g)
    xs_b = xs_a.clone()
    xs_b[:, :split] += 10.0
    ws_s = torch.randn(2304, 4, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
    dy_p = torch.randn(1, 95, 2304, device=DEV, dtype=torch.bfloat16, generator=g)
    dy_p[:, :split] = 0.0
    xa, xb = xs_a.clone().requires_grad_(True), xs_b.clone().requires_grad_(True)
    ya = fused_static_short_conv_k4(xa, ws_s, doc_positions=packed_pos)
    yb = fused_static_short_conv_k4(xb, ws_s, doc_positions=packed_pos)
    ya.backward(dy_p)
    yb.backward(dy_p)
    assert torch.equal(ya[:, split:], yb[:, split:]), "packed static K=4 conv leaked across document boundary in fwd"
    assert torch.equal(xa.grad[:, split:], xb.grad[:, split:]), "packed static K=4 conv leaked in bwd"
    assert xa.grad[:, :split].abs().max().item() == 0.0, "packed static K=4 conv leaked grad into prior document"

    xd_a = torch.randn(1, 95, 1024, device=DEV, dtype=torch.bfloat16, generator=g)
    xd_b = xd_a.clone()
    xd_b[:, :split] += 10.0
    ws_d = torch.randn(4, 1024, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
    wd_d = torch.randn(1, 95, 8, 4, device=DEV, dtype=torch.bfloat16, generator=g) * 0.2
    dy_dp = torch.randn(1, 95, 1024, device=DEV, dtype=torch.bfloat16, generator=g)
    dy_dp[:, :split] = 0.0
    xda, wda = xd_a.clone().requires_grad_(True), wd_d.clone().requires_grad_(True)
    xdb, wdb = xd_b.clone().requires_grad_(True), wd_d.clone().requires_grad_(True)
    yda = fused_dynamic_short_conv_k4(xda, ws_d, wda, 8, doc_positions=packed_pos)
    ydb = fused_dynamic_short_conv_k4(xdb, ws_d, wdb, 8, doc_positions=packed_pos)
    yda.backward(dy_dp)
    ydb.backward(dy_dp)
    assert torch.equal(yda[:, split:], ydb[:, split:]), (
        "packed dynamic K=4 conv leaked across document boundary in fwd"
    )
    assert torch.equal(xda.grad[:, split:], xdb.grad[:, split:]), "packed dynamic K=4 conv leaked in bwd"
    assert torch.equal(wda.grad[:, split:], wdb.grad[:, split:]), "packed dynamic K=4 conv leaked dwd across boundary"
    assert xda.grad[:, :split].abs().max().item() == 0.0, "packed dynamic K=4 conv leaked grad into prior document"

    # L2-clip boundary equality (threshold == norm + eps) and sub-epsilon (0 < norm < eps) derivative parity.
    for val, thr in ((1.0, 1.0 + 1e-6), (5e-7, 1e-6)):
        x_edge = torch.tensor([[[[val]]]], device=DEV, dtype=torch.float32, requires_grad=True)
        x_ref = x_edge.detach().clone().requires_grad_(True)
        fused_l2_clip(x_edge, thr).sum().backward()
        ref_n = torch.linalg.vector_norm(x_ref, dim=-1, keepdim=True)
        (x_ref * (thr / (ref_n + 1e-6)).clamp(max=1.0)).sum().backward()
        torch.testing.assert_close(x_edge.grad, x_ref.grad, rtol=1e-5, atol=1e-5)

    # Native bf16 static-conv cancellation witness: compare fused fp32 accumulation against both exact fp64 and pinned
    # Transformers 5.24's stock path (one shared x.float() cast feeding bf16 F.conv1d and fp32 residual add before
    # 5^-0.5 scaling and bf16 cast). Fused forward matches exact fp64 (0.000873464) to the nearest bf16 value
    # (0.0008735657, 0 ULP) and fused last-input dx matches exact fp64 (0.0), whereas stock bf16 conv1d cancels
    # forward to 0.0 and leaves dx = -5.1975e-5 from the bf16-vs-fp32 residual backward rounding mismatch.
    x_can_f = torch.tensor([[[0.0], [0.0], [1.0], [1.0]]], device=DEV, dtype=torch.bfloat16, requires_grad=True)
    w_can_f = torch.tensor([[0.0, 0.0, 1.0 / 512.0, -1.0]], device=DEV, dtype=torch.bfloat16, requires_grad=True)
    y_can_f = fused_static_short_conv_k4(x_can_f, w_can_f)
    y_can_f[0, 3, 0].backward()

    x_can_s = x_can_f.detach().clone().requires_grad_(True)
    w_can_s = w_can_f.detach().clone().requires_grad_(True)
    x_can_s_fp32 = x_can_s.float()
    y_conv_s = F.conv1d(x_can_s_fp32.to(w_can_s.dtype).transpose(1, 2), w_can_s.unsqueeze(1), padding=3, groups=1)[
        :, :, :4
    ].transpose(1, 2)
    y_can_s = ((y_conv_s.float() + x_can_s_fp32) * (5.0**-0.5)).to(torch.bfloat16)
    y_can_s[0, 3, 0].backward()

    y_can_fp64_bf16 = torch.tensor((1.0 / 512.0) / math.sqrt(5.0), device=DEV, dtype=torch.bfloat16)
    assert torch.equal(y_can_f[0, 3, 0], y_can_fp64_bf16), (
        f"fused static conv cancellation={y_can_f[0, 3, 0].item()} vs exact nearest bf16={y_can_fp64_bf16.item()}"
    )
    assert y_can_s[0, 3, 0].item() == 0.0, (
        f"expected stock bf16 conv cancellation to 0.0, got {y_can_s[0, 3, 0].item()}"
    )
    assert abs(y_can_f[0, 3, 0].float().item() - y_can_s[0, 3, 0].float().item()) < 1e-3
    assert x_can_f.grad[0, 3, 0].item() == 0.0
    assert abs(x_can_s.grad[0, 3, 0].float().item() - (-5.197525e-5)) < 1e-6, (
        f"expected stock bf16/fp32 residual dx ~ -5.1975e-5, got {x_can_s.grad[0, 3, 0].float().item()}"
    )
    assert abs(x_can_f.grad[0, 3, 0].float().item() - x_can_s.grad[0, 3, 0].float().item()) < 1e-4
    assert torch.allclose(w_can_f.grad.float(), w_can_s.grad.float(), atol=2e-3, rtol=2e-3)

    # Pre-masked packed static & dynamic conv fallbacks isolate prior-document Inf values in forward outputs (no NaN).
    apply_inkling2_patches()
    tiny_model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(DEV, dtype=torch.bfloat16)
    excite_messages(tiny_model)
    conv_mod = tiny_model.model.layers[0].post_attention_convolution
    h_dim = tiny_model.config.hidden_size
    c_pos = torch.cat([torch.arange(8, device=DEV), torch.arange(8, device=DEV)]).unsqueeze(0)
    c_mask = torch.ones(1, 16, device=DEV, dtype=torch.bfloat16)
    c_a = torch.randn(1, 16, h_dim, device=DEV, dtype=torch.bfloat16, generator=g) * 1e-2
    for poison in (1e4, float("inf")):
        c_b = c_a.clone()
        c_b[:, :8] = poison
        conv_mod.document_positions = c_pos
        try:
            out_ca = conv_mod(c_a, conv_mask=c_mask)
            out_cb = conv_mod(c_b, conv_mask=c_mask)
        finally:
            conv_mod.document_positions = None
        assert torch.equal(out_ca[:, 8:], out_cb[:, 8:]), f"packed static conv fallback leaked {poison} into doc 2"

    dyn_mod = next(
        layer.self_attn.k_proj.sconv
        for layer in tiny_model.model.layers
        if hasattr(layer.self_attn.k_proj.sconv, "weight_proj")
    )
    kv_dim = dyn_mod.static_weight.shape[1]
    d_a = torch.randn(1, 16, kv_dim, device=DEV, dtype=torch.bfloat16, generator=g) * 1e-2
    d_b = d_a.clone()
    d_b[:, :8] = float("inf")
    d_in = torch.randn(1, 16, h_dim, device=DEV, dtype=torch.bfloat16, generator=g)
    dyn_mod.document_positions = c_pos
    try:
        out_da = dyn_mod(d_a, d_in, conv_mask=c_mask)
        out_db = dyn_mod(d_b, d_in, conv_mask=c_mask)
    finally:
        dyn_mod.document_positions = None
    assert torch.equal(out_da[:, 8:], out_db[:, 8:]), "packed dynamic conv fallback leaked Inf into doc 2"


def check_patched_decoder_layers_match_upstream() -> None:
    """Every patched Inkling 2 and Inkling-2-Mini decoder layer class (2 text + 4 loop) matches an independent
    unpatched upstream layer (decoder body and all child modules restored to pure PyTorch) on outputs, input gradients,
    and parameter gradients on bf16 CUDA."""
    apply_inkling2_patches()
    g = torch.Generator(device=DEV).manual_seed(37)
    specs = (
        ("inkling2_text", {}, {"Inkling2SlidingDecoderLayer", "Inkling2FullDecoderLayer"}),
        # Pinned Transformers 5.24 Inkling2Loop uses "hybrid_sliding" and "hybrid" so all 4 classes instantiate.
        (
            "inkling2_loop_text",
            {
                "num_hidden_layers": 6,
                "layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
                "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 2},
            },
            {
                "Inkling2LoopSlidingDecoderLayer",
                "Inkling2LoopFullDecoderLayer",
                "Inkling2LoopSlidingLoopDecoderLayer",
                "Inkling2LoopFullLoopDecoderLayer",
            },
        ),
    )
    for family, overrides, expected_class_names in specs:
        m = tiny_family_model(TINY_MOE_FAMILIES[family], overrides=overrides).to(DEV, dtype=torch.bfloat16)
        excite_messages(m)
        m.config._attn_implementation = "eager"
        instantiated = {type(layer).__name__ for layer in m.model.layers}
        assert instantiated == expected_class_names, (
            f"expected exact decoder classes {sorted(expected_class_names)} for {family}, got {sorted(instantiated)}"
        )
        pos = torch.arange(24, device=DEV).unsqueeze(0)
        rel = torch.arange(24, device=DEV)[:, None] - torch.arange(24, device=DEV)[None, :]
        seen_classes = set()
        for layer in m.model.layers:
            cls = type(layer)
            if cls in seen_classes or upstream_decoder_layer_forward(cls) is None:
                continue
            seen_classes.add(cls)
            h_in = torch.randn(2, 24, m.config.hidden_size, device=DEV, dtype=torch.bfloat16, generator=g)
            b_in = torch.randn(2, 24, 2, m.config.hidden_size, device=DEV, dtype=torch.bfloat16, generator=g)
            dy_l = torch.randn_like(h_in)
            is_loop = "LoopDecoderLayer" in cls.__name__
            m_in = (
                torch.randn(2, 24, 4, m.config.hidden_size, device=DEV, dtype=torch.float32, generator=g)
                if is_loop
                else None
            )
            kw = {"relative_distance": rel, "position_ids": pos}

            layer_ref = copy.deepcopy(layer)
            layer.zero_grad(set_to_none=True)
            h_p, b_p = h_in.clone().requires_grad_(True), b_in.clone().requires_grad_(True)
            if is_loop:
                m_p = m_in.clone().requires_grad_(True)
                out_p = layer(h_p, b_p, m_p, **kw)
            else:
                out_p = layer(h_p, b_p, **kw)
            out_p.backward(dy_l)
            p_grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.grad is not None}

            layer_ref.zero_grad(set_to_none=True)
            h_u, b_u = h_in.clone().requires_grad_(True), b_in.clone().requires_grad_(True)
            with unpatched_inkling2_forwards():
                if is_loop:
                    m_u = m_in.clone().requires_grad_(True)
                    out_u = layer_ref(h_u, b_u, m_u, **kw)
                else:
                    out_u = layer_ref(h_u, b_u, **kw)
                out_u.backward(dy_l)
            u_grads = {n: p.grad.detach().clone() for n, p in layer_ref.named_parameters() if p.grad is not None}

            torch.testing.assert_close(out_p, out_u, rtol=3e-2, atol=3e-2)
            torch.testing.assert_close(h_p.grad, h_u.grad, rtol=5e-2, atol=5e-2)
            torch.testing.assert_close(b_p.grad, b_u.grad, rtol=5e-2, atol=5e-2)
            if is_loop:
                torch.testing.assert_close(m_p.grad, m_u.grad, rtol=5e-2, atol=5e-2)
            assert p_grads.keys() == u_grads.keys()
            for pname in p_grads:
                rel_g = (p_grads[pname].float() - u_grads[pname].float()).norm().item() / (
                    u_grads[pname].float().norm().item() + 1e-6
                )
                assert rel_g < 5e-2, f"{cls.__name__} param {pname} grad rel_l2={rel_g:.4f}"
        assert {c.__name__ for c in seen_classes} == expected_class_names, (
            f"expected {sorted(expected_class_names)} for {family}, got {sorted(c.__name__ for c in seen_classes)}"
        )


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    record_check(checks, "strided_and_message_residuals", check_strided_and_message_attention_residuals)
    record_check(checks, "attention_sink_and_frozen_head_ce", check_attention_sink_and_frozen_head_ce)
    record_check(checks, "inkling2_fused_layer_kernels", check_inkling2_fused_layer_kernels)
    record_check(checks, "patched_decoder_layers_match_upstream", check_patched_decoder_layers_match_upstream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
