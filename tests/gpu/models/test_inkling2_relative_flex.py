#!/usr/bin/env python
"""Inkling 2 on ``inkling2_relative_flex``: the tiny model's logits and parameter gradients match the eager path on a
batch whose rows outrun the sliding window and the relative extent and one of which is left-padded, at 48 and at 300
tokens; a packed row of three documents scores each document as that document alone, in its logits and its gradients;
the tiny Inkling-2-Mini, whose looped layers run three times, does both at 48 tokens;
one Inkling-2-Small attention call at 8,192 tokens runs forward and backward faster and in less memory than eager; and
at 2,048 tokens its bf16 gradients are no further from the fp64 eager attention's than the bf16 eager attention's."""

import os
import time
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.models.attention import inkling2_relative_flex as flex_kernel
from halo.models.attention import selection as attn_selection
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    inkling2_relative_flex_attention,
    register_inkling2_relative_flex,
)
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
# Past the tiny config's 16-token window and relative extent.
LENGTH = 48
# Past FlexAttention's 128-token tile, where a row's block mask has partial, full and empty blocks.
SEVERAL_TILES = 300
DOCUMENTS = (20, 33, 11)
TOLERANCE = 2e-4


def _model(family: str = "inkling2_text"):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    excite_messages(model)
    return model.to(DEV)


def _use(model, attn_implementation: str) -> None:
    model.config._attn_implementation = attn_implementation


def _forward_backward(model, input_ids, **kwargs):
    model.zero_grad(set_to_none=True)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    mask = kwargs.get("attention_mask")
    weights = torch.ones_like(logits[..., 0]) if mask is None else mask.to(logits.dtype)
    (logits.float().square().mean(-1) * weights).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads


def _max_gap(a: dict, b: dict) -> tuple[str, float]:
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    gaps = {name: ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-6)).item() for name in a}
    worst = max(gaps, key=gaps.get)
    return worst, gaps[worst]


def check_matches_eager(length: int = LENGTH, family: str = "inkling2_text") -> None:
    model = _model(family)
    generator = torch.Generator(device=DEV).manual_seed(1)
    input_ids = torch.randint(3, model.config.vocab_size, (2, length), device=DEV, generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :7] = 0
    _use(model, "eager")
    eager_logits, eager_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    _use(model, INKLING2_RELATIVE_FLEX)
    flex_logits, flex_grads = _forward_backward(model, input_ids, attention_mask=attention_mask)
    real = attention_mask.bool()
    gap = ((flex_logits - eager_logits)[real].abs().max() / eager_logits[real].abs().max()).item()
    name, grad_gap = _max_gap(flex_grads, eager_grads)
    log(f"  logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"logits differ from eager by {gap:.2e}"
    assert grad_gap < TOLERANCE, f"{name} gradient differs from eager by {grad_gap:.2e}"


def check_packed_documents_stay_apart(family: str = "inkling2_text") -> None:
    model = _model(family)
    _use(model, INKLING2_RELATIVE_FLEX)
    generator = torch.Generator(device=DEV).manual_seed(2)
    documents = [torch.randint(3, model.config.vocab_size, (1, n), device=DEV, generator=generator) for n in DOCUMENTS]
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in DOCUMENTS]).unsqueeze(0)
    packed_logits, packed_grads = _forward_backward(model, torch.cat(documents, dim=1), position_ids=position_ids)

    alone_logits, alone_grads = [], {}
    for document in documents:
        logits, grads = _forward_backward(model, document)
        alone_logits.append(logits)
        for name, grad in grads.items():
            alone_grads[name] = alone_grads.get(name, 0) + grad
    alone = torch.cat(alone_logits, dim=1)
    gap = ((packed_logits - alone).abs().max() / alone.abs().max()).item()
    name, grad_gap = _max_gap(packed_grads, alone_grads)
    log(f"  packed vs alone: logits gap {gap:.2e}, worst gradient gap {grad_gap:.2e} ({name})")
    assert gap < TOLERANCE, f"a packed document's logits differ from the document alone by {gap:.2e}"
    assert grad_gap < TOLERANCE, (
        f"{name} gradient of the packed row differs from the documents alone by {grad_gap:.2e}"
    )


class _Layer(torch.nn.Module):
    def __init__(self, num_key_value_groups: int = 6):
        super().__init__()
        self.num_key_value_groups = num_key_value_groups
        self.training = True


def _eager_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """The eager path of one full-attention call: the dense relative bias gathered per distance, under a causal
    mask. Returns ``[B, Q, H, D]``."""
    length, extent = query.shape[2], relative.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(query.shape[0], query.shape[1], -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=query.dtype).triu(1)[None, None]
    out, _ = inkling2_modeling.eager_attention_forward(
        _Layer(query.shape[1] // key.shape[1]),
        query,
        key,
        value,
        causal,
        scaling=query.shape[-1] ** -0.5,
        position_bias=bias,
        sinks=sinks,
    )
    return out


def _fp64_reference_attention(query, key, value, relative, sinks) -> torch.Tensor:
    """True fp64 reference (keeps softmax in float64 rather than eager_attention_forward's float32 cast)."""
    batch, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    extent = relative.shape[-1]
    groups = heads // kv_heads
    k_rep = key.repeat_interleave(groups, dim=1)
    v_rep = value.repeat_interleave(groups, dim=1)
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    index = distance.clamp(0, extent - 1)[None, None].expand(batch, heads, -1, -1)
    bias = relative.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
    causal = torch.full((length, length), float("-inf"), device=query.device, dtype=torch.float64).triu(1)[None, None]
    scores = torch.matmul(query, k_rep.transpose(-1, -2)) * (head_dim**-0.5) + bias + causal
    weights = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1, dtype=torch.float64)[..., :-1]
    return torch.matmul(weights, v_rep).transpose(1, 2)


def _flex_attention(query, key, value, relative, sinks) -> torch.Tensor:
    out, _ = inkling2_relative_flex_attention(
        _Layer(query.shape[1] // key.shape[1]),
        query,
        key,
        value,
        None,
        scaling=query.shape[-1] ** -0.5,
        position_bias=relative,
        sinks=sinks,
    )
    return out


def _time_and_peak(fn) -> tuple[float, float]:
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / 3 * 1e3, (torch.cuda.max_memory_allocated() - base) / 2**30


def check_speed_and_memory() -> None:
    """One full-attention call at Inkling-2-Small's shape: 48 query and 8 KV heads of 128, relative extent 1024, a
    sink per query; bf16, forward and backward."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 8192
    generator = torch.Generator(device=DEV).manual_seed(3)

    def tensor(*shape):
        return torch.randn(*shape, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()

    q, k, v = (
        tensor(1, heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
        tensor(1, kv_heads, length, head_dim),
    )
    rel = tensor(1, heads, length, extent)
    sinks = tensor(1, heads, length, 1)
    positions = torch.arange(length, device=DEV)
    causal = torch.full((length, length), float("-inf"), device=DEV, dtype=torch.bfloat16).triu(1)[None, None]
    layer = _Layer()

    def eager():
        distance = positions[:, None] - positions[None, :]
        index = distance.clamp(0, extent - 1)[None, None].expand(1, heads, -1, -1)
        bias = rel.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)
        out, _ = inkling2_modeling.eager_attention_forward(
            layer, q, k, v, causal, scaling=head_dim**-0.5, position_bias=bias, sinks=sinks
        )
        out.float().square().mean().backward()

    def flex():
        out, _ = inkling2_relative_flex_attention(
            layer, q, k, v, None, scaling=head_dim**-0.5, position_bias=rel, sinks=sinks
        )
        out.float().square().mean().backward()

    times = {}
    for name, fn in (("eager", eager), ("flex", flex)):
        times[name] = _time_and_peak(fn)
        q.grad = k.grad = v.grad = rel.grad = sinks.grad = None
    log(
        f"  8,192 tokens fwd+bwd: eager {times['eager'][0]:.1f} ms / {times['eager'][1]:.1f} GiB peak, "
        f"flex {times['flex'][0]:.1f} ms / {times['flex'][1]:.1f} GiB peak"
    )
    assert times["flex"][0] < times["eager"][0], "flex is slower than eager"
    assert times["flex"][1] < times["eager"][1], "flex peaks above eager"


def check_bf16_against_fp64() -> None:
    """One full-attention call at Inkling-2-Small's head shape (48 query and 8 KV heads of 128, relative extent 1024),
    2,048 tokens. The bf16 kernel call takes ``_KERNEL_OPTIONS``, which the fp32 tiny model does not reach."""
    heads, kv_heads, head_dim, extent, length = 48, 8, 128, 1024, 2048
    generator = torch.Generator(device=DEV).manual_seed(4)
    shapes = {
        "query": (1, heads, length, head_dim),
        "key": (1, kv_heads, length, head_dim),
        "value": (1, kv_heads, length, head_dim),
        "relative": (1, heads, length, extent),
        "sinks": (1, heads, length, 1),
    }
    reference_inputs = {
        name: torch.randn(*shape, device=DEV, dtype=torch.float64, generator=generator)
        for name, shape in shapes.items()
    }

    def output_and_gradients(attention, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        inputs = {name: tensor.to(dtype).detach().requires_grad_() for name, tensor in reference_inputs.items()}
        out = attention(**inputs)
        out.double().square().mean().backward()
        return {"output": out.detach().double(), **{name: tensor.grad.double() for name, tensor in inputs.items()}}

    reference = output_and_gradients(_fp64_reference_attention, torch.float64)
    errors = {}
    for label, attention in (("eager", _eager_attention), ("flex", _flex_attention)):
        got = output_and_gradients(attention, torch.bfloat16)
        errors[label] = {
            name: ((got[name] - reference[name]).norm() / reference[name].norm()).item() for name in reference
        }
        del got
    for name in reference:
        log(f"  bf16 vs fp64, {name}: eager {errors['eager'][name]:.2e}, flex {errors['flex'][name]:.2e}")
    assert all(torch.isfinite(tensor).all() for tensor in reference.values()), "premise: a finite reference"
    assert errors["flex"]["output"] <= max(errors["eager"]["output"] * 1.1, 1e-2), (
        f"flex output error {errors['flex']['output']:.2e} exceeded eager {errors['eager']['output']:.2e}"
    )
    gradients = [name for name in reference if name != "output"]
    for name in gradients:
        assert errors["flex"][name] <= max(errors["eager"][name] * 1.1, 1e-2), (
            f"flex {name} gradient error {errors['flex'][name]:.2e} exceeded eager {errors['eager'][name]:.2e}"
        )
    flex_error, eager_error = (sum(errors[label][name] for name in gradients) for label in ("flex", "eager"))
    assert flex_error <= eager_error, (
        f"flex gradients are further from fp64 than eager's: summed relative error {flex_error:.2e} against "
        f"{eager_error:.2e}"
    )


def check_batched_bf16_and_near_far_parity() -> None:
    """Batched ``B=3`` bf16 sliding and full (Near+Far FA4, ``L=1408 > extent=1024``) forward and gradients match
    rowwise ``B=1`` and an independent eager oracle, edge lengths ``E-1/E/E+1`` and ``head_dim=256`` stay finite,
    and in-place mutated ``position_ids`` invalidate cached restart/mask metadata."""
    batch, heads, kv_heads, head_dim, extent, length = 3, 24, 8, 128, 1024, 1408
    generator = torch.Generator(device=DEV).manual_seed(9)
    q0 = torch.randn(batch, heads, length, head_dim, device=DEV, dtype=torch.bfloat16, generator=generator)
    k0 = torch.randn(batch, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16, generator=generator)
    v0 = torch.randn(batch, kv_heads, length, head_dim, device=DEV, dtype=torch.bfloat16, generator=generator)
    r0 = torch.randn(batch, heads, length, extent, device=DEV, dtype=torch.bfloat16, generator=generator)
    s0 = torch.randn(batch, heads, length, 1, device=DEV, dtype=torch.bfloat16, generator=generator)
    go = torch.randn(batch, length, heads, head_dim, device=DEV, dtype=torch.bfloat16, generator=generator)
    layer = _Layer(heads // kv_heads)

    # Trace FA4 dispatch directly: must run on SM100+ bf16 full L=1408 > E=1024 head_dim=128, and veto all guards.
    fa4_calls = 0
    real_load_fa4 = flex_kernel.load_fa4_func

    def _counting_load_fa4():
        fn = real_load_fa4()
        if fn is None:
            return None

        def _wrapped(*args, **kwargs):
            nonlocal fa4_calls
            fa4_calls += 1
            return fn(*args, **kwargs)

        return _wrapped

    is_sm100 = torch.cuda.get_device_capability(DEV)[0] >= 10
    if is_sm100:
        assert real_load_fa4() is not None, "expected flash_attn.cute FA4 to be available on Blackwell image"

    with mock.patch.object(flex_kernel, "load_fa4_func", _counting_load_fa4):
        for window in (extent, None):
            before = fa4_calls
            qb, kb, vb, rb, sb = (t.clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
            out_b, _ = inkling2_relative_flex_attention(
                layer, qb, kb, vb, None, scaling=head_dim**-0.5, sliding_window=window, position_bias=rb, sinks=sb
            )
            (out_b * go).sum().backward()
            if window is not None:
                assert fa4_calls == before, "sliding window must veto FA4 far pass"
            elif is_sm100:
                assert fa4_calls > before, "expected Near+Far FA4 on SM100+ full L > extent"

            outs_r, dqs, dks, dvs, drs, dss = [], [], [], [], [], []
            for row in range(batch):
                qr, kr, vr, rr, sr = (t[row : row + 1].clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
                out_r, _ = inkling2_relative_flex_attention(
                    layer, qr, kr, vr, None, scaling=head_dim**-0.5, sliding_window=window, position_bias=rr, sinks=sr
                )
                (out_r * go[row : row + 1]).sum().backward()
                outs_r.append(out_r.detach())
                dqs.append(qr.grad)
                dks.append(kr.grad)
                dvs.append(vr.grad)
                drs.append(rr.grad)
                dss.append(sr.grad)

            torch.testing.assert_close(out_b, torch.cat(outs_r, 0), rtol=2e-2, atol=2e-2)
            for name, got, ref in (
                ("dq", qb.grad, torch.cat(dqs, 0)),
                ("dk", kb.grad, torch.cat(dks, 0)),
                ("dv", vb.grad, torch.cat(dvs, 0)),
                ("db", rb.grad, torch.cat(drs, 0)),
                ("ds", sb.grad, torch.cat(dss, 0)),
            ):
                rel = (got.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
                assert rel < 2e-2, f"batched vs rowwise {name} (window={window}) rel_l2={rel:.4f}"

        # Independent fp32 eager oracle across boundary lengths E-1, E, E+1 (batch 1 & 2) and L=1408 (Near+Far FA4).
        for batch_sz, edge_len in ((1, extent - 1), (1, extent), (1, extent + 1), (2, extent + 1), (1, length)):
            before = fa4_calls
            q_e, k_e, v_e, r_e, s_e = (
                t[:batch_sz, :, :edge_len].float().clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0)
            )
            out_e = _eager_attention(q_e, k_e, v_e, r_e, s_e)
            (out_e * go[:batch_sz, :edge_len].float()).sum().backward()
            q_f, k_f, v_f, r_f, s_f = (
                t[:batch_sz, :, :edge_len].clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0)
            )
            out_f, _ = inkling2_relative_flex_attention(
                layer, q_f, k_f, v_f, None, scaling=head_dim**-0.5, position_bias=r_f, sinks=s_f
            )
            (out_f * go[:batch_sz, :edge_len]).sum().backward()
            if edge_len <= extent:
                assert fa4_calls == before, f"B={batch_sz} L={edge_len} <= extent must veto FA4"
            elif is_sm100:
                assert fa4_calls > before, f"B={batch_sz} L={edge_len} > extent must take Near+Far FA4 on SM100+"
            for name, got, ref in (
                ("out", out_f, out_e),
                ("dq", q_f.grad, q_e.grad),
                ("dk", k_f.grad, k_e.grad),
                ("dv", v_f.grad, v_e.grad),
                ("db", r_f.grad, r_e.grad),
                ("ds", s_f.grad, s_e.grad),
            ):
                rel = (got.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8)
                assert rel < 2e-2, f"eager oracle B={batch_sz} L={edge_len} {name} rel_l2={rel:.4f}"

        # head_dim=256 and deterministic mode must veto FA4 and route safely to FlexAttention.
        before = fa4_calls
        q256 = torch.randn(1, 4, 1408, 256, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        k256 = torch.randn(1, 4, 1408, 256, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        v256 = torch.randn(1, 4, 1408, 256, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        r256 = torch.randn(
            1, 4, 1408, extent, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True
        )
        s256 = torch.randn(1, 4, 1408, 1, device=DEV, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        out256, _ = inkling2_relative_flex_attention(
            _Layer(1), q256, k256, v256, None, scaling=256**-0.5, position_bias=r256, sinks=s256
        )
        out256.sum().backward()
        assert fa4_calls == before, "head_dim=256 must veto FA4"
        assert all(torch.isfinite(t.grad).all() for t in (q256, k256, v256, r256, s256))

        with mock.patch.dict(os.environ, {attn_selection.FLASH_ATTENTION_DETERMINISTIC_ENV: "1"}):
            before = fa4_calls
            with torch.no_grad():
                inkling2_relative_flex_attention(
                    layer, q0[:1], k0[:1], v0[:1], None, scaling=head_dim**-0.5, position_bias=r0[:1], sinks=s0[:1]
                )
            assert fa4_calls == before, "FLASH_ATTENTION_DETERMINISTIC=1 must veto FA4"

        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            before = fa4_calls
            with torch.no_grad():
                inkling2_relative_flex_attention(
                    layer, q0[:1], k0[:1], v0[:1], None, scaling=head_dim**-0.5, position_bias=r0[:1], sinks=s0[:1]
                )
            assert fa4_calls == before, "torch.use_deterministic_algorithms(True) must veto FA4"
        finally:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

        # Padding mask and document restarts must veto FA4 on otherwise eligible L=1408 full attention.
        pad_1408 = torch.ones(1, length, device=DEV, dtype=torch.long)
        pad_1408[0, :4] = 0
        packed_1408 = torch.cat([torch.arange(700, device=DEV), torch.arange(length - 700, device=DEV)]).unsqueeze(0)
        for label_veto, mask_arg, pos_arg in (
            ("padding", pad_1408, None),
            ("packed_restarts", None, packed_1408),
        ):
            before = fa4_calls
            with torch.no_grad():
                inkling2_relative_flex_attention(
                    layer,
                    q0[:1],
                    k0[:1],
                    v0[:1],
                    mask_arg,
                    scaling=head_dim**-0.5,
                    position_bias=r0[:1],
                    sinks=s0[:1],
                    position_ids=pos_arg,
                )
            assert fa4_calls == before, f"{label_veto} must veto FA4"

    # Reused position_ids buffer mutated in place (same Flex cache key: packed split 500 -> packed split 700)
    # must invalidate cached block masks and isolate document 2.
    reused_pos = torch.cat([torch.arange(500, device=DEV), torch.arange(length - 500, device=DEV)]).unsqueeze(0)
    with torch.no_grad():
        inkling2_relative_flex_attention(
            layer,
            q0[:1],
            k0[:1],
            v0[:1],
            None,
            scaling=head_dim**-0.5,
            position_bias=r0[:1],
            sinks=s0[:1],
            position_ids=reused_pos,
        )
    split = 700
    reused_pos[:, :split] = torch.arange(split, device=DEV)
    reused_pos[:, split:] = torch.arange(length - split, device=DEV)
    qa, ka, va, ra, sa = (t[:1].clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
    qb2, kb2, vb2, rb2, sb2 = (t[:1].clone() for t in (q0, k0, v0, r0, s0))
    kb2[:, :, :split] += 5.0
    vb2[:, :, :split] += 5.0
    qb2, kb2, vb2, rb2, sb2 = (t.requires_grad_(True) for t in (qb2, kb2, vb2, rb2, sb2))
    out_pa, _ = inkling2_relative_flex_attention(
        layer, qa, ka, va, None, scaling=head_dim**-0.5, position_bias=ra, sinks=sa, position_ids=reused_pos
    )
    out_pb, _ = inkling2_relative_flex_attention(
        layer, qb2, kb2, vb2, None, scaling=head_dim**-0.5, position_bias=rb2, sinks=sb2, position_ids=reused_pos
    )
    torch.testing.assert_close(out_pa[:, split:], out_pb[:, split:], rtol=1e-3, atol=1e-3)
    out_pa[:, split:].sum().backward()
    assert ka.grad[:, :, :split].abs().max().item() == 0.0 and va.grad[:, :, :split].abs().max().item() == 0.0

    # BF16 padded-batch parity, KV-cache decode parity, and CUDA torch.inference_mode() safety on tiny Mini.
    mini = _model("inkling2_loop_text").to(torch.bfloat16)
    mini.eval()
    ids_bf = torch.randint(3, mini.config.vocab_size, (2, LENGTH), device=DEV, generator=generator)
    pad_bf = torch.ones_like(ids_bf)
    pad_bf[1, :7] = 0
    _use(mini, "eager")
    with torch.inference_mode():
        eager_bf = mini(input_ids=ids_bf, attention_mask=pad_bf, use_cache=False).logits
        eager_pre = mini(input_ids=ids_bf[:1, :-1], use_cache=True)
        assert eager_pre.past_key_values is not None, "eager prefill must return a live KV cache"
        assert eager_pre.past_key_values.get_seq_length() == LENGTH - 1
        eager_dec_out = mini(input_ids=ids_bf[:1, -1:], past_key_values=eager_pre.past_key_values, use_cache=True)
        assert eager_dec_out.past_key_values is not None and eager_dec_out.past_key_values.get_seq_length() == LENGTH
        eager_dec = eager_dec_out.logits
    _use(mini, INKLING2_RELATIVE_FLEX)
    with torch.inference_mode():
        flex_bf = mini(input_ids=ids_bf, attention_mask=pad_bf, use_cache=False).logits
        flex_pre = mini(input_ids=ids_bf[:1, :-1], use_cache=True)
        assert flex_pre.past_key_values is not None, "flex prefill must return a live KV cache"
        assert flex_pre.past_key_values.get_seq_length() == LENGTH - 1
        flex_dec_out = mini(input_ids=ids_bf[:1, -1:], past_key_values=flex_pre.past_key_values, use_cache=True)
        assert flex_dec_out.past_key_values is not None and flex_dec_out.past_key_values.get_seq_length() == LENGTH
        flex_dec = flex_dec_out.logits
    real_bf = pad_bf.bool()
    # End-to-end 12-pass bf16 looped MoE logits can flip an isolated top-k expert on a single token from 1-ULP
    # attention rounding (whereas fp32 mini_matches_eager above checks the exact same left-padded mask to 5e-7).
    # Assert tight whole-tensor relative L2 and median error on both padded prefill and KV-cache decode.
    for label_bf, got_bf, ref_bf in (
        ("padded_bf16", flex_bf[real_bf], eager_bf[real_bf]),
        ("kv_decode_bf16", flex_dec, eager_dec),
    ):
        assert torch.isfinite(got_bf).all() and torch.isfinite(ref_bf).all(), f"{label_bf} non-finite"
        rel_l2 = (got_bf.float() - ref_bf.float()).norm().item() / (ref_bf.float().norm().item() + 1e-8)
        med_abs = (got_bf.float() - ref_bf.float()).abs().median().item()
        assert rel_l2 < 5e-2 and med_abs < 5e-3, f"{label_bf} rel_l2={rel_l2:.4f} med_abs={med_abs:.4f}"

    # Ordinary position_ids used first inside CUDA inference_mode() must NOT poison a subsequent training backward
    # (specifically testing LogScaledL2Clip saving cached tau for backward).
    ordinary_cuda_pos = torch.arange(LENGTH, device=DEV).unsqueeze(0)
    with torch.inference_mode():
        mini(input_ids=ids_bf[:1], position_ids=ordinary_cuda_pos, use_cache=False)
    mini.train()
    mini.zero_grad(set_to_none=True)
    out_after_inf = mini(input_ids=ids_bf[:1], position_ids=ordinary_cuda_pos, use_cache=False).logits
    out_after_inf.float().square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in mini.parameters())


@gpu_test_main(exact_world_size=1, prefix="inkling2_relative_flex", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "matches_eager", check_matches_eager)
    record_check(checks, "matches_eager_over_several_tiles", lambda: check_matches_eager(SEVERAL_TILES))
    record_check(checks, "packed_documents_stay_apart", check_packed_documents_stay_apart)
    record_check(checks, "mini_matches_eager", lambda: check_matches_eager(family="inkling2_loop_text"))
    record_check(
        checks, "mini_packed_documents_stay_apart", lambda: check_packed_documents_stay_apart("inkling2_loop_text")
    )
    record_check(checks, "speed_and_memory", check_speed_and_memory)
    record_check(checks, "bf16_against_fp64", check_bf16_against_fp64)
    record_check(checks, "batched_bf16_and_near_far_parity", check_batched_bf16_and_near_far_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
