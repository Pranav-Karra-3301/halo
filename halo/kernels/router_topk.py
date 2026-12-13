"""Fused Triton sigmoid-biased top-k router (Inkling 2 / DeepSeek-V3 style) that computes fp32 router logits directly
from bf16 hidden states, selects top-k in registers with zero ``[N, E]`` materialization, and runs a sparse top-k
backward directly to ``x.dtype`` without upcasting ``[N, H]`` to fp32."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_MAX_FUSED_EXPERTS = 256
_MAX_FUSED_TOP_K = 16


@triton.jit(do_not_specialize=["n_tokens", "hidden", "stride_xm", "stride_we"])
def _sigmoid_topk_router_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_idx_ptr,
    out_weights_ptr,
    out_scores_ptr,
    n_tokens,
    hidden,
    num_experts,
    stride_xm,
    stride_we,
    scale,
    norm_eps,
    HAS_BIAS: tl.constexpr,
    USE_TF32: tl.constexpr,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    E_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    mask_m = offs_m < n_tokens
    offs_e = tl.arange(0, E_PAD).to(tl.int64)
    mask_e = offs_e < num_experts

    acc = tl.zeros((BLOCK_M, E_PAD), dtype=tl.float32)
    for k0 in range(0, hidden, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K).to(tl.int64)
        mask_k = offs_k < hidden
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_e[:, None] * stride_we + offs_k[None, :],
            mask=mask_e[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        if USE_TF32:
            acc = tl.dot(x, tl.trans(w), acc=acc, input_precision="tf32")
        else:
            acc = tl.dot(x, tl.trans(w), acc=acc, input_precision="ieee")

    scores = tl.sigmoid(acc)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        biased = tl.where(mask_e[None, :], scores + bias[None, :], float("-inf"))
    else:
        biased = tl.where(mask_e[None, :], scores, float("-inf"))

    offs_slot = tl.arange(0, K_PAD)
    mask_slot = offs_slot < TOP_K
    idx_arr = tl.zeros((BLOCK_M, K_PAD), dtype=tl.int32)
    s_arr = tl.zeros((BLOCK_M, K_PAD), dtype=tl.float32)

    for slot in tl.static_range(TOP_K):
        best = tl.argmax(biased, axis=1).to(tl.int32)
        is_best = offs_e[None, :] == best[:, None]
        s_best = tl.sum(tl.where(is_best, scores, 0.0), axis=1)
        biased = tl.where(is_best, float("-inf"), biased)
        is_slot = offs_slot[None, :] == slot
        idx_arr = tl.where(is_slot, best[:, None], idx_arr)
        s_arr = tl.where(is_slot, s_best[:, None], s_arr)

    s_sum = tl.sum(tl.where(mask_slot[None, :], s_arr, 0.0), axis=1) + norm_eps
    w_arr = (s_arr / s_sum[:, None]) * scale

    out_mask = mask_m[:, None] & mask_slot[None, :]
    out_off = offs_m[:, None] * TOP_K + offs_slot[None, :]
    tl.store(out_idx_ptr + out_off, idx_arr.to(tl.int64), mask=out_mask)
    tl.store(out_weights_ptr + out_off, w_arr, mask=out_mask)
    tl.store(out_scores_ptr + out_off, s_arr, mask=out_mask)


@triton.jit(do_not_specialize=["n_tokens", "hidden", "stride_we"])
def _sigmoid_topk_router_bwd_dx_kernel(
    grad_weights_ptr,
    topk_idx_ptr,
    topk_scores_ptr,
    w_ptr,
    dx_ptr,
    n_tokens,
    hidden,
    stride_we,
    scale,
    norm_eps,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)
    if n >= n_tokens:
        return
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask_h = offs_h < hidden

    offs_slot = tl.arange(0, K_PAD)
    mask_slot = offs_slot < TOP_K
    slot_base = n * TOP_K
    s = tl.load(topk_scores_ptr + slot_base + offs_slot, mask=mask_slot, other=0.0).to(tl.float32)
    gw = tl.load(grad_weights_ptr + slot_base + offs_slot, mask=mask_slot, other=0.0).to(tl.float32) * scale

    inv_sum = 1.0 / (tl.sum(s, axis=0) + norm_eps)
    dot = tl.sum(gw * s, axis=0)
    ds = inv_sum * (gw - dot * inv_sum)
    dlogits = tl.where(mask_slot, ds * s * (1.0 - s), 0.0)

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        expert = tl.load(topk_idx_ptr + slot_base + k).to(tl.int64)
        dl = tl.sum(tl.where(offs_slot == k, dlogits, 0.0), axis=0)
        w_row = tl.load(w_ptr + expert * stride_we + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        acc += dl * w_row

    tl.store(dx_ptr + n * hidden + offs_h, acc, mask=mask_h)


class _FusedSigmoidTopKRouter(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        routed_scaling_factor: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        hidden = orig_shape[-1]
        n_tokens = x.numel() // hidden
        x2d = x.reshape(n_tokens, hidden)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        w_c = weight if weight.stride(-1) == 1 else weight.contiguous()
        num_experts = w_c.shape[0]
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias and not bias.is_contiguous() else bias

        topk_indices = torch.empty((n_tokens, top_k), device=x2d.device, dtype=torch.long)
        topk_weights = torch.empty((n_tokens, top_k), device=x2d.device, dtype=torch.float32)
        topk_scores = torch.empty((n_tokens, top_k), device=x2d.device, dtype=torch.float32)

        if n_tokens > 0:
            e_pad = max(16, triton.next_power_of_2(num_experts))
            k_pad = max(2, triton.next_power_of_2(top_k))
            block_m = 32
            block_k = 64
            # BF16 (7-bit mantissa) and FP16 (10-bit mantissa) embed exactly into TF32 (10-bit); for FP32 router
            # weights, mirror cuBLAS allow_tf32 so we never fall back to slow non-tensor-core IEEE tl.dot.
            use_tf32 = x2d.dtype in (torch.bfloat16, torch.float16) and (
                w_c.dtype in (torch.bfloat16, torch.float16) or bool(torch.backends.cuda.matmul.allow_tf32)
            )
            _sigmoid_topk_router_fwd_kernel[(triton.cdiv(n_tokens, block_m),)](
                x2d,
                w_c,
                bias_c if has_bias else w_c,
                topk_indices,
                topk_weights,
                topk_scores,
                n_tokens,
                hidden,
                num_experts,
                x2d.stride(0),
                w_c.stride(0),
                float(routed_scaling_factor),
                float(norm_eps),
                HAS_BIAS=has_bias,
                USE_TF32=use_tf32,
                TOP_K=top_k,
                K_PAD=k_pad,
                E_PAD=e_pad,
                BLOCK_M=block_m,
                BLOCK_K=block_k,
                num_warps=4,
            )

        ctx.save_for_backward(topk_indices, topk_scores, w_c, x2d if weight.requires_grad else None)
        ctx.meta = (orig_shape, x2d.dtype, top_k, float(routed_scaling_factor), float(norm_eps))
        ctx.mark_non_differentiable(topk_indices)
        return topk_indices, topk_weights

    @staticmethod
    def backward(ctx, _grad_indices, grad_weights: torch.Tensor):
        topk_indices, topk_scores, w_c, saved_x = ctx.saved_tensors
        orig_shape, x_dtype, top_k, scale, norm_eps = ctx.meta
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        n_tokens = topk_indices.shape[0]
        num_experts, hidden = w_c.shape

        if grad_weights is None or (not need_dx and not need_dw):
            return None, None, None, None, None, None

        gw = grad_weights if grad_weights.is_contiguous() else grad_weights.contiguous()
        dx = None
        if need_dx:
            dx2d = torch.empty((n_tokens, hidden), device=w_c.device, dtype=x_dtype)
            if n_tokens > 0:
                block_h = 512 if hidden >= 512 else max(64, triton.next_power_of_2(hidden))
                k_pad = max(2, triton.next_power_of_2(top_k))
                _sigmoid_topk_router_bwd_dx_kernel[(n_tokens, triton.cdiv(hidden, block_h))](
                    gw,
                    topk_indices,
                    topk_scores,
                    w_c,
                    dx2d,
                    n_tokens,
                    hidden,
                    w_c.stride(0),
                    scale,
                    norm_eps,
                    TOP_K=top_k,
                    K_PAD=k_pad,
                    BLOCK_H=block_h,
                    num_warps=4,
                )
            dx = dx2d.view(orig_shape)

        dw = None
        if need_dw:
            if n_tokens == 0:
                dw = torch.zeros_like(w_c)
            else:
                gw_s = gw.float() * scale
                inv_sum = 1.0 / (topk_scores.sum(dim=-1, keepdim=True) + norm_eps)
                dot = (gw_s * topk_scores).sum(dim=-1, keepdim=True)
                ds = inv_sum * (gw_s - dot * inv_sum)
                dlogits_k = ds * topk_scores * (1.0 - topk_scores)
                dlogits = torch.zeros((n_tokens, num_experts), device=w_c.device, dtype=torch.float32)
                dlogits.scatter_add_(1, topk_indices, dlogits_k)
                dw = torch.mm(dlogits.t(), saved_x.float()).to(w_c.dtype)

        return dx, dw, None, None, None, None


def supports_fused_sigmoid_topk_router(
    x: torch.Tensor, weight: torch.Tensor, top_k: int, bias: torch.Tensor | None = None
) -> bool:
    """True when :func:`fused_sigmoid_topk_router` can serve this router call on CUDA."""
    num_experts = weight.shape[0]
    weight_tf32_fast = weight.dtype in (torch.bfloat16, torch.float16) or (
        weight.dtype == torch.float32 and bool(torch.backends.cuda.matmul.allow_tf32)
    )
    return (
        x.is_cuda
        and weight.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight_tf32_fast
        and 1 <= top_k <= _MAX_FUSED_TOP_K
        and top_k <= num_experts <= _MAX_FUSED_EXPERTS
        and (bias is None or (bias.is_cuda and bias.ndim == 1 and bias.shape[0] == num_experts))
    )


def fused_sigmoid_topk_router(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    top_k: int,
    routed_scaling_factor: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``sigmoid(x @ W^T) -> biased top-k -> unbiased renorm * scale`` returning ``(topk_indices, topk_weights)``."""
    if supports_fused_sigmoid_topk_router(x, weight, top_k, bias):
        return _FusedSigmoidTopKRouter.apply(x, weight, bias, int(top_k), float(routed_scaling_factor), float(norm_eps))
    logits = F.linear(x.float().reshape(-1, x.shape[-1]), weight.float())
    scores = logits.sigmoid()
    select = scores if bias is None else scores + bias
    topk_indices = torch.topk(select, k=top_k, dim=-1, sorted=False).indices
    topk_weights = scores.gather(1, topk_indices)
    topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + norm_eps)
    return topk_indices, topk_weights * routed_scaling_factor


def warm_router_topk_kernels(
    device: torch.device, dtype: torch.dtype, hidden: int, num_experts: int, top_k: int
) -> None:
    """Compile fused sigmoid top-k router forward and backward kernels at load."""
    if device.type != "cuda" or num_experts > _MAX_FUSED_EXPERTS or top_k > _MAX_FUSED_TOP_K:
        return
    w_dtypes = (dtype,) if dtype == torch.float32 else (dtype, torch.float32)
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        for w_dtype in w_dtypes:
            x = torch.zeros((4, hidden), device=device, dtype=dtype, requires_grad=True)
            w = torch.zeros((num_experts, hidden), device=device, dtype=w_dtype, requires_grad=False)
            bias = torch.zeros((num_experts,), device=device, dtype=torch.float32)
            for b in (None, bias):
                _, weights = fused_sigmoid_topk_router(x, w, b, top_k, 1.0)
                torch.autograd.grad(weights.sum(), (x,))
