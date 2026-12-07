#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's matmul forward matches upstream's residual, which
transformers 5.24 runs as the eager attention, and peaks no higher in its forward and backward."""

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
from halo.models.families.inkling2 import UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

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

    # Exercise multi-chunk path (n_rows=600 > 256) with tight gradient tolerances that reject zero gradients.
    orig_max_chunk = fhl._MAX_CHUNK_ROWS
    try:
        fhl._MAX_CHUNK_ROWS = 256
        for reduction in ("mean", "sum"):
            for softcap in (30.0, None):
                h0 = torch.randn(600, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.5
                w0 = torch.randn(8192, 2304, device=DEV, dtype=torch.bfloat16, generator=g) * 0.05
                t0 = torch.randint(0, 8192, (600,), device=DEV, generator=g)
                t0[::7] = -100
                hf = h0.clone().requires_grad_(True)
                loss_f, preds_f = frozen_head_chunked_ce(hf, w0, t0, softcap=softcap, reduction=reduction)
                loss_f.backward()
                he = h0.clone().requires_grad_(True)
                logits = F.linear(he, w0).float()
                if softcap is not None:
                    logits = torch.tanh(logits / softcap) * softcap
                loss_e = F.cross_entropy(logits, t0, ignore_index=-100, reduction=reduction)
                loss_e.backward()
                torch.testing.assert_close(loss_f, loss_e, rtol=1e-3, atol=1e-3)
                assert hf.grad.abs().max().item() > 1e-4, "expected non-trivial hidden gradient"
                grad_atol = 1e-4 if reduction == "mean" else 2e-2
                torch.testing.assert_close(hf.grad, he.grad, rtol=2e-2, atol=grad_atol)
                valid = t0 != -100
                assert torch.equal(preds_f[valid], logits.argmax(-1)[valid])
                assert (preds_f[~valid] == -1).all()
    finally:
        fhl._MAX_CHUNK_ROWS = orig_max_chunk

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

    # Invalid dtype (fp16) and shape mismatch raise ValueError.
    for bad_call in (
        lambda: frozen_head_chunked_ce(h_ign[:2].half(), w0.half(), bad_t[:2]),
        lambda: frozen_head_chunked_ce(h_ign[:2], w0, bad_t[:1]),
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

        # L2Clip + BHLD transpose + value RMSNorm BHLD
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


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    record_check(checks, "strided_and_message_residuals", check_strided_and_message_attention_residuals)
    record_check(checks, "attention_sink_and_frozen_head_ce", check_attention_sink_and_frozen_head_ce)
    record_check(checks, "inkling2_fused_layer_kernels", check_inkling2_fused_layer_kernels)
    return {"checks": checks}


if __name__ == "__main__":
    run()
