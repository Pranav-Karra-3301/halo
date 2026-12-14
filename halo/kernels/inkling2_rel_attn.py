"""Fused factorized rank-``d_rel`` relative-bias sliding/near FlashAttention in Triton for Inkling 2 / Inkling-2-Mini.
Forward uses per-CTA scratch for the relative bias. Backward projects the relative states once and shares
the windowed projection between dQ and dK/dV. Supports query sinks, token-major output and ``grad_lse``."""

from __future__ import annotations

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.jit_cache import ensure_fa4_kernel_cache_env

logger = logging.getLogger(__name__)

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
_MAX_WINDOW = 1024
_MAX_D_REL = 32
_SUPPORTED_HEAD_DIMS = (64, 128)
_BLOCK_M = 64
_BLOCK_N = 128
_KV_BLOCK_M = 64
_KV_BLOCK_N = 128

# Persistent per-(device, stream) L2-resident scratch buffers reused across eager attention calls; captured CUDA Graphs
# always allocate graph-pool-owned scratch so concurrent streams and graphs never race on shared writable memory.
_MAX_BIAS_SCRATCH_ENTRIES = 16
_bias_scratch_cache: dict[tuple[int, int, torch.dtype, int, int], torch.Tensor] = {}
_num_slots_cache: dict[int, int] = {}


def factorized_rel_attn_enabled() -> bool:
    return env_flag("HALO_FACTORIZED_REL_ATTN", True)


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _num_slots(device: torch.device) -> int:
    idx = _device_index(device)
    cached = _num_slots_cache.get(idx)
    if cached is None:
        props = torch.cuda.get_device_properties(idx)
        cached = max(1, int(props.multi_processor_count) * 2)
        _num_slots_cache[idx] = cached
    return cached


def _get_bias_scratch(device: torch.device, dtype: torch.dtype, num_slots: int, elems_per_slot: int) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((num_slots, elems_per_slot), device=device, dtype=dtype)
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (_device_index(device), stream_id, dtype, num_slots, elems_per_slot)
    buf = _bias_scratch_cache.get(key)
    if buf is not None:
        return buf
    if len(_bias_scratch_cache) >= _MAX_BIAS_SCRATCH_ENTRIES:
        _bias_scratch_cache.clear()
    buf = torch.empty((num_slots, elems_per_slot), device=device, dtype=dtype)
    _bias_scratch_cache[key] = buf
    return buf


@triton.jit
def _rel_attn_fwd_step(
    query, keys, offs_n, m_i, l_i, acc, WINDOW: tl.constexpr, ALIGNED: tl.constexpr, INTERIOR: tl.constexpr
):
    """One original online-softmax update. Only complete interior key tiles can skip the distance mask."""
    q, offs_m, offs_d, bias_rows, seq_len, scale_log2 = query
    k_ptr, v_ptr, stride_ks, stride_vs = keys
    k_addr = k_ptr + offs_n[:, None] * stride_ks + offs_d[None, :]
    k = tl.load(k_addr) if ALIGNED else tl.load(k_addr, mask=(offs_n < seq_len)[:, None], other=0.0)
    qk_log2 = tl.dot(q, tl.trans(k)) * scale_log2
    dist = offs_m[:, None] - offs_n[None, :]
    if INTERIOR:
        bias_ij = tl.load(bias_rows + dist).to(tl.float32)
        s_log2 = qk_log2 + bias_ij * _LOG2E
    else:
        valid = (dist >= 0) & (dist < WINDOW)
        if not ALIGNED:
            valid = (offs_m < seq_len)[:, None] & (offs_n < seq_len)[None, :] & valid
        bias_ij = tl.load(bias_rows + dist, mask=valid, other=0.0).to(tl.float32)
        s_log2 = tl.where(valid, qk_log2 + bias_ij * _LOG2E, float("-inf"))

    m_new = tl.maximum(m_i, tl.max(s_log2, axis=1))
    alpha = tl.where(m_new > float("-inf"), tl.math.exp2(m_i - m_new), 1.0)
    if INTERIOR:
        p = tl.math.exp2(s_log2 - m_new[:, None])
    else:
        p = tl.math.exp2(tl.where(valid, s_log2 - m_new[:, None], float("-inf")))
    l_i = l_i * alpha + tl.sum(p, axis=1)
    v_addr = v_ptr + offs_n[:, None] * stride_vs + offs_d[None, :]
    v = tl.load(v_addr) if ALIGNED else tl.load(v_addr, mask=(offs_n < seq_len)[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit(do_not_specialize=["seq_len", "batch_size", "total_tiles"])
def _rel_attn_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    proj_ptr,
    sink_ptr,
    out_ptr,
    lse_ptr,
    scratch_ptr,
    batch_size,
    seq_len,
    total_tiles,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_rb,
    stride_rh,
    stride_rs,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_ob,
    stride_oh,
    stride_os,
    scale,
    H_Q: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    W_TILE: tl.constexpr,
    FUSE_SINK: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ALIGNED: tl.constexpr,
):
    slot = tl.program_id(0)
    if slot >= total_tiles:
        return

    slot64 = slot.to(tl.int64)
    bh_total = batch_size * H_Q
    offs_local_m = tl.arange(0, BLOCK_M)
    offs_local_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, D_REL_PAD)
    mask_r = offs_r < D_REL
    offs_wt = tl.arange(0, W_TILE)
    scratch_base = slot64 * (BLOCK_M * WINDOW)
    scale_log2 = scale * _LOG2E

    for work_id in range(slot, total_tiles, NUM_SLOTS):
        m_tile = work_id // bh_total
        bh = work_id - m_tile * bh_total
        if ALIGNED:
            # Run the widest causal windows first to shorten the last wave.
            m_tile = seq_len // BLOCK_M - 1 - m_tile
        b = (bh // H_Q).to(tl.int64)
        h = (bh - (bh // H_Q) * H_Q).to(tl.int64)
        h_kv = h // GQA
        bh64 = bh.to(tl.int64)
        m0 = m_tile * BLOCK_M
        offs_m = m0 + offs_local_m
        mask_m = offs_m < seq_len

        # Step 1: compute [BLOCK_M, WINDOW] relative bias into L2-resident scratch[slot].
        rel_base = b * stride_rb + h * stride_rh
        rel_q = tl.load(
            rel_ptr + rel_base + offs_m[:, None] * stride_rs + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        max_w = tl.minimum(m0 + BLOCK_M, WINDOW)
        for d0 in range(0, WINDOW, W_TILE):
            if d0 < max_w:
                cols = d0 + offs_wt
                mask_c = cols < WINDOW
                p_tile = tl.load(
                    proj_ptr + offs_r[:, None] * WINDOW + cols[None, :],
                    mask=mask_r[:, None] & mask_c[None, :],
                    other=0.0,
                )
                b_tile = tl.dot(rel_q, p_tile).to(scratch_ptr.dtype.element_ty)
                tl.store(
                    scratch_ptr + scratch_base + offs_local_m[:, None] * WINDOW + cols[None, :],
                    b_tile,
                    mask=mask_c[None, :],
                )
        tl.debug_barrier()

        # Step 2: tiled FlashAttention over causal window [max(0, m0 - W + 1), min(seq_len, m0 + BLOCK_M)).
        q_base = b * stride_qb + h * stride_qh
        q = tl.load(
            q_ptr + q_base + offs_m[:, None] * stride_qs + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )

        if FUSE_SINK:
            sink_base = b * stride_sb + h * stride_sh
            sink_q = tl.load(sink_ptr + sink_base + offs_m * stride_ss, mask=mask_m, other=0.0).to(tl.float32)
            m_i = sink_q * _LOG2E
            l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        else:
            m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
            l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        k_base = b * stride_kb + h_kv * stride_kh
        v_base = b * stride_vb + h_kv * stride_vh

        bias_rows = scratch_ptr + scratch_base + offs_local_m[:, None] * WINDOW
        query = (q, offs_m, offs_d, bias_rows, seq_len, scale_log2)
        keys = (k_ptr + k_base, v_ptr + v_base, stride_ks, stride_vs)
        if ALIGNED:
            # Every query tile lies inside one key tile. Only that tile and the one
            # WINDOW keys earlier need masks. Keep increasing key order within each row.
            tl.static_assert(BLOCK_N % BLOCK_M == 0)
            tl.static_assert(WINDOW % BLOCK_N == 0)
            anchor = m0 // BLOCK_N * BLOCK_N
            if anchor >= WINDOW:
                m_i, l_i, acc = _rel_attn_fwd_step(
                    query, keys, anchor - WINDOW + offs_local_n, m_i, l_i, acc, WINDOW, True, False
                )
            for n0 in range(tl.maximum(0, anchor - WINDOW + BLOCK_N), anchor, BLOCK_N):
                m_i, l_i, acc = _rel_attn_fwd_step(query, keys, n0 + offs_local_n, m_i, l_i, acc, WINDOW, True, True)
            m_i, l_i, acc = _rel_attn_fwd_step(query, keys, anchor + offs_local_n, m_i, l_i, acc, WINDOW, True, False)
        else:
            k_min = tl.maximum(m0 - (WINDOW - 1), 0)
            kv_start = (k_min // BLOCK_N) * BLOCK_N
            kv_end = tl.minimum(seq_len, m0 + BLOCK_M)
            for n0 in range(kv_start, kv_end, BLOCK_N):
                m_i, l_i, acc = _rel_attn_fwd_step(query, keys, n0 + offs_local_n, m_i, l_i, acc, WINDOW, False, False)

        out = acc / l_i[:, None]
        lse = m_i * _LN2 + tl.log(l_i)
        out_base = b * stride_ob + h * stride_oh
        tl.store(
            out_ptr + out_base + offs_m[:, None] * stride_os + offs_d[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.store(lse_ptr + bh64 * seq_len + offs_m, lse, mask=mask_m)
        tl.debug_barrier()


@triton.jit(do_not_specialize=["seq_len", "batch_size", "total_tiles"])
def _rel_attn_bwd_dq_drel_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_ptr,
    proj_ptr,
    sink_ptr,
    out_ptr,
    lse_ptr,
    do_ptr,
    dlse_ptr,
    dq_ptr,
    drel_ptr,
    dsink_ptr,
    dproj_partial_ptr,
    delta_ptr,
    scratch_ptr,
    bias_ptr,
    batch_size,
    seq_len,
    total_tiles,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_rb,
    stride_rh,
    stride_rs,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_ob,
    stride_oh,
    stride_os,
    stride_dob,
    stride_doh,
    stride_dos,
    scale,
    H_Q: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_REL: tl.constexpr,
    D_REL_PAD: tl.constexpr,
    WINDOW: tl.constexpr,
    W_TILE: tl.constexpr,
    FUSE_SINK: tl.constexpr,
    HAS_DLSE: tl.constexpr,
    NEED_DPROJ: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    slot = tl.program_id(0)
    if slot >= total_tiles:
        return

    slot64 = slot.to(tl.int64)
    bh_total = batch_size * H_Q
    offs_local_m = tl.arange(0, BLOCK_M)
    offs_local_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, D_REL_PAD)
    mask_r = offs_r < D_REL
    offs_wt = tl.arange(0, W_TILE)
    scratch_base = slot64 * (BLOCK_M * WINDOW)
    scale_log2 = scale * _LOG2E

    for work_id in range(slot, total_tiles, NUM_SLOTS):
        m_tile = work_id // bh_total
        bh = work_id - m_tile * bh_total
        b = (bh // H_Q).to(tl.int64)
        h = (bh - (bh // H_Q) * H_Q).to(tl.int64)
        h_kv = h // GQA
        bh64 = bh.to(tl.int64)
        m0 = m_tile * BLOCK_M
        offs_m = m0 + offs_local_m
        mask_m = offs_m < seq_len

        # Keep the relative states for dProj. Both backward kernels read the same bias.
        rel_base = b * stride_rb + h * stride_rh
        rel_q = tl.load(
            rel_ptr + rel_base + offs_m[:, None] * stride_rs + offs_r[None, :],
            mask=mask_m[:, None] & mask_r[None, :],
            other=0.0,
        )
        max_w = tl.minimum(m0 + BLOCK_M, WINDOW)
        q_base = b * stride_qb + h * stride_qh
        q = tl.load(
            q_ptr + q_base + offs_m[:, None] * stride_qs + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        out_base = b * stride_ob + h * stride_oh
        o = tl.load(
            out_ptr + out_base + offs_m[:, None] * stride_os + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        do_base = b * stride_dob + h * stride_doh
        do = tl.load(
            do_ptr + do_base + offs_m[:, None] * stride_dos + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        lse = tl.load(lse_ptr + bh64 * seq_len + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        lse_log2 = lse * _LOG2E
        delta_o = tl.sum(do.to(tl.float32) * o, axis=1)
        if HAS_DLSE:
            dlse = tl.load(dlse_ptr + bh64 * seq_len + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            delta_eff = delta_o - dlse
        else:
            delta_eff = delta_o
        tl.store(delta_ptr + bh64 * seq_len + offs_m, delta_eff, mask=mask_m)

        if FUSE_SINK:
            sink_base = b * stride_sb + h * stride_sh
            sink_q = tl.load(sink_ptr + sink_base + offs_m * stride_ss, mask=mask_m, other=0.0).to(tl.float32)
            dsink = -delta_o * tl.math.exp2((sink_q - lse) * _LOG2E)
            tl.store(dsink_ptr + bh64 * seq_len + offs_m, dsink.to(dsink_ptr.dtype.element_ty), mask=mask_m)

        # Step 2: accumulate dQ and write dS for the relative projection gradient.
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        k_min = tl.maximum(m0 - (WINDOW - 1), 0)
        kv_start = (k_min // BLOCK_N) * BLOCK_N
        kv_end = tl.minimum(seq_len, m0 + BLOCK_M)
        k_base = b * stride_kb + h_kv * stride_kh
        v_base = b * stride_vb + h_kv * stride_vh

        for n0 in range(kv_start, kv_end, BLOCK_N):
            offs_n = n0 + offs_local_n
            mask_n = offs_n < seq_len
            k = tl.load(
                k_ptr + k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            v = tl.load(
                v_ptr + v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            qk_log2 = tl.dot(q, tl.trans(k)) * scale_log2
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (dist >= 0) & (dist < WINDOW)
            bias_ij = tl.load(
                bias_ptr + (bh64 * seq_len + offs_m[:, None]) * WINDOW + dist,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            p = tl.math.exp2(tl.where(valid, qk_log2 + bias_ij * _LOG2E - lse_log2[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(valid, p * (dp - delta_eff[:, None]), 0.0)
            dq += tl.dot(ds.to(k.dtype), k)
            tl.store(
                scratch_ptr + scratch_base + offs_local_m[:, None] * WINDOW + dist,
                ds.to(scratch_ptr.dtype.element_ty),
                mask=valid,
            )

        tl.store(
            dq_ptr + bh64 * (seq_len * HEAD_DIM) + offs_m[:, None] * HEAD_DIM + offs_d[None, :],
            (dq * scale).to(dq_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.debug_barrier()

        # Step 3: contract dS [BLOCK_M, WINDOW] @ proj^T [WINDOW, D_REL] -> dRel (and optional dProj_partial[slot]).
        drel = tl.zeros([BLOCK_M, D_REL_PAD], dtype=tl.float32)
        dproj_slot_base = slot64 * (D_REL * WINDOW)
        for d0 in range(0, WINDOW, W_TILE):
            if d0 < max_w:
                cols = d0 + offs_wt
                mask_c = cols < WINDOW
                valid_d = mask_m[:, None] & mask_c[None, :] & (cols[None, :] <= offs_m[:, None])
                ds_tile = tl.load(
                    scratch_ptr + scratch_base + offs_local_m[:, None] * WINDOW + cols[None, :],
                    mask=valid_d,
                    other=0.0,
                )
                p_tile = tl.load(
                    proj_ptr + offs_r[:, None] * WINDOW + cols[None, :],
                    mask=mask_r[:, None] & mask_c[None, :],
                    other=0.0,
                )
                drel += tl.dot(ds_tile, tl.trans(p_tile))
                if NEED_DPROJ:
                    dp_tile = tl.dot(tl.trans(rel_q), ds_tile)
                    dp_ptrs = dproj_partial_ptr + dproj_slot_base + offs_r[:, None] * WINDOW + cols[None, :]
                    dp_mask = mask_r[:, None] & mask_c[None, :]
                    prev = tl.load(dp_ptrs, mask=dp_mask, other=0.0)
                    tl.store(dp_ptrs, prev + dp_tile, mask=dp_mask)

        tl.store(
            drel_ptr + bh64 * (seq_len * D_REL) + offs_m[:, None] * D_REL + offs_r[None, :],
            drel.to(drel_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_r[None, :],
        )
        tl.debug_barrier()


@triton.jit(do_not_specialize=["seq_len", "batch_size", "total_kv_tiles"])
def _rel_attn_bwd_dk_dv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    lse_ptr,
    delta_ptr,
    do_ptr,
    dk_ptr,
    dv_ptr,
    bias_ptr,
    batch_size,
    seq_len,
    total_kv_tiles,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dob,
    stride_doh,
    stride_dos,
    scale,
    H_Q: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Query-head-parallel dK/dV backward (one CTA per ``(b, h_q, n_tile)`` with ``BLOCK_N=128``)."""
    slot = tl.program_id(0)
    if slot >= total_kv_tiles:
        return

    bh_total = batch_size * H_Q
    offs_local_m = tl.arange(0, BLOCK_M)
    offs_local_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    scale_log2 = scale * _LOG2E

    work_id = slot
    n_tile = work_id // bh_total
    bh = work_id - n_tile * bh_total
    b = (bh // H_Q).to(tl.int64)
    h = (bh - (bh // H_Q) * H_Q).to(tl.int64)
    h_kv = h // GQA
    bh64 = bh.to(tl.int64)
    n0 = n_tile * BLOCK_N
    offs_n = n0 + offs_local_n
    mask_n = offs_n < seq_len

    k_base = b * stride_kb + h_kv * stride_kh
    v_base = b * stride_vb + h_kv * stride_vh
    k = tl.load(
        k_ptr + k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )
    v = tl.load(
        v_ptr + v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    q_base = b * stride_qb + h * stride_qh
    do_base = b * stride_dob + h * stride_doh
    m_end = tl.minimum(seq_len, n0 + BLOCK_N + WINDOW - 1)

    for m0 in range(n0, m_end, BLOCK_M):
        offs_m = m0 + offs_local_m
        mask_m = offs_m < seq_len
        q = tl.load(
            q_ptr + q_base + offs_m[:, None] * stride_qs + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        do = tl.load(
            do_ptr + do_base + offs_m[:, None] * stride_dos + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        lse_log2 = tl.load(lse_ptr + bh64 * seq_len + offs_m, mask=mask_m, other=0.0).to(tl.float32) * _LOG2E
        delta_eff = tl.load(delta_ptr + bh64 * seq_len + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        qk_log2 = tl.dot(q, tl.trans(k)) * scale_log2
        dp = tl.dot(do, tl.trans(v))

        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & mask_n[None, :] & (dist >= 0) & (dist < WINDOW)
        bias_ij = tl.load(
            bias_ptr + (bh64 * seq_len + offs_m[:, None]) * WINDOW + dist,
            mask=valid,
            other=0.0,
        ).to(tl.float32)

        p = tl.math.exp2(tl.where(valid, qk_log2 + bias_ij * _LOG2E - lse_log2[:, None], float("-inf")))
        ds = tl.where(valid, p * (dp - delta_eff[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

    tl.store(
        dk_ptr + bh64 * (seq_len * HEAD_DIM) + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
        (dk * scale).to(dk_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )
    tl.store(
        dv_ptr + bh64 * (seq_len * HEAD_DIM) + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
        dv.to(dv_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )


@triton.jit(do_not_specialize=["seq_len", "batch_size", "total_kv_tiles"])
def _rel_attn_bwd_dk_dv_gqa_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    lse_ptr,
    delta_ptr,
    do_ptr,
    dk_ptr,
    dv_ptr,
    bias_ptr,
    batch_size,
    seq_len,
    total_kv_tiles,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dob,
    stride_doh,
    stride_dos,
    scale,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """KV-head-centric GQA dK/dV backward: loads K and V once across all GQA query heads, avoiding
    redundant KV HBM reads, 3x temporary dK/dV buffers, and the post-pass GQA reduction kernel."""
    slot = tl.program_id(0)
    if slot >= total_kv_tiles:
        return

    bh_kv_total = batch_size * H_KV
    offs_local_m = tl.arange(0, BLOCK_M)
    offs_local_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    scale_log2 = scale * _LOG2E

    work_id = slot
    n_tile = work_id // bh_kv_total
    bh_kv = work_id - n_tile * bh_kv_total
    b = (bh_kv // H_KV).to(tl.int64)
    h_kv = (bh_kv - (bh_kv // H_KV) * H_KV).to(tl.int64)
    bh_kv64 = bh_kv.to(tl.int64)
    n0 = n_tile * BLOCK_N
    offs_n = n0 + offs_local_n
    mask_n = offs_n < seq_len

    k_base = b * stride_kb + h_kv * stride_kh
    v_base = b * stride_vb + h_kv * stride_vh
    k = tl.load(
        k_ptr + k_base + offs_n[:, None] * stride_ks + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )
    v = tl.load(
        v_ptr + v_base + offs_n[:, None] * stride_vs + offs_d[None, :],
        mask=mask_n[:, None],
        other=0.0,
    )
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    m_end = tl.minimum(seq_len, n0 + BLOCK_N + WINDOW - 1)

    # A single loop exposes independent grouped-query work to the compiler while
    # preserving the original tile-major accumulation order.
    tile_count = tl.cdiv(m_end - n0, BLOCK_M)
    for work in range(0, tile_count * GQA):
        m0 = n0 + (work // GQA) * BLOCK_M
        g = work % GQA
        offs_m = m0 + offs_local_m
        mask_m = offs_m < seq_len
        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & mask_n[None, :] & (dist >= 0) & (dist < WINDOW)

        h = h_kv * GQA + g
        bh_q64 = bh_kv64 * GQA + g
        q_base = b * stride_qb + h * stride_qh
        do_base = b * stride_dob + h * stride_doh
        q = tl.load(
            q_ptr + q_base + offs_m[:, None] * stride_qs + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        do = tl.load(
            do_ptr + do_base + offs_m[:, None] * stride_dos + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        lse_log2 = tl.load(lse_ptr + bh_q64 * seq_len + offs_m, mask=mask_m, other=0.0).to(tl.float32) * _LOG2E
        delta_eff = tl.load(delta_ptr + bh_q64 * seq_len + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        qk_log2 = tl.dot(q, tl.trans(k)) * scale_log2
        dp = tl.dot(do, tl.trans(v))

        bias_ij = tl.load(
            bias_ptr + (bh_q64 * seq_len + offs_m[:, None]) * WINDOW + dist,
            mask=valid,
            other=0.0,
        ).to(tl.float32)

        p = tl.math.exp2(tl.where(valid, qk_log2 + bias_ij * _LOG2E - lse_log2[:, None], float("-inf")))
        ds = tl.where(valid, p * (dp - delta_eff[:, None]), 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)

    tl.store(
        dk_ptr + bh_kv64 * (seq_len * HEAD_DIM) + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
        (dk * scale).to(dk_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )
    tl.store(
        dv_ptr + bh_kv64 * (seq_len * HEAD_DIM) + offs_n[:, None] * HEAD_DIM + offs_d[None, :],
        dv.to(dv_ptr.dtype.element_ty),
        mask=mask_n[:, None],
    )


@triton.jit(do_not_specialize=["seq_len", "n_s_tiles"])
def _gqa_reduce_dk_dv_kernel(
    dk_q_ptr,
    dv_q_ptr,
    dk_ptr,
    dv_ptr,
    seq_len,
    n_s_tiles,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Deterministic atomic-free fp32 reduction of per-query-head ``(dK_q, dV_q)`` into ``(dK, dV)``."""
    pid = tl.program_id(0).to(tl.int64)
    bh_kv = pid // n_s_tiles
    s_tile = pid - bh_kv * n_s_tiles
    offs_s = (s_tile * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    mask_s = offs_s < seq_len
    offs_d = tl.arange(0, HEAD_DIM)
    bh_q_base = bh_kv * GQA

    acc_k = tl.zeros([BLOCK_S, HEAD_DIM], dtype=tl.float32)
    acc_v = tl.zeros([BLOCK_S, HEAD_DIM], dtype=tl.float32)
    for g in tl.static_range(GQA):
        base = ((bh_q_base + g) * seq_len + offs_s[:, None]) * HEAD_DIM + offs_d[None, :]
        acc_k += tl.load(dk_q_ptr + base, mask=mask_s[:, None], other=0.0).to(tl.float32)
        acc_v += tl.load(dv_q_ptr + base, mask=mask_s[:, None], other=0.0).to(tl.float32)

    out_base = (bh_kv * seq_len + offs_s[:, None]) * HEAD_DIM + offs_d[None, :]
    tl.store(dk_ptr + out_base, acc_k.to(dk_ptr.dtype.element_ty), mask=mask_s[:, None])
    tl.store(dv_ptr + out_base, acc_v.to(dv_ptr.dtype.element_ty), mask=mask_s[:, None])


def supports_factorized_rel_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    window: int,
) -> bool:
    """True when the factorized rank-``d_rel`` Triton FlashAttention kernel can serve this call on CUDA."""
    if not factorized_rel_attn_enabled():
        return False
    if (
        not query.is_cuda
        or query.dtype not in (torch.bfloat16, torch.float16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or rel_states.dtype != query.dtype
        or proj.dtype != query.dtype
    ):
        return False
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or rel_states.ndim != 4 or proj.ndim != 2:
        return False
    batch, h_q, seq_len, head_dim = query.shape
    h_kv = key.shape[1]
    d_rel, extent = proj.shape
    return (
        head_dim in _SUPPORTED_HEAD_DIMS
        and h_kv > 0
        and h_q % h_kv == 0
        and 1 <= d_rel <= _MAX_D_REL
        and rel_states.shape == (batch, h_q, seq_len, d_rel)
        and window == extent
        and 64 <= extent <= _MAX_WINDOW
        and extent % 64 == 0
    )


@functools.lru_cache(maxsize=1)
def _load_fa4_backward():
    ensure_fa4_kernel_cache_env()
    try:
        from halo.kernels.inkling2_fa4 import backward  # noqa: PLC0415 — optional Blackwell dependency
    except ImportError as exc:
        logger.warning("FlashAttention-4 backward unavailable, keeping Triton relative attention (%s)", exc)
        return None
    return backward


def _supports_fa4_backward(q, k, v, window):
    # The auxiliary gradient has one writer per relative position. With partial
    # tiles, FA4 wraps auxiliary indices on padding and that contract no longer
    # holds. Require complete two-CTA tiles and enough KV work to fill the device.
    batch, heads, length, width = q.shape
    return (
        q.dtype == torch.bfloat16
        and width == 128
        and length % 256 == 0
        and 0 < window <= length
        and window & (window - 1) == 0
        and k.shape == v.shape == (batch, k.shape[1], length, width)
        and batch * heads * length * max(window, width) < 2**31
        and torch.cuda.get_device_capability(q.device) == (10, 0)
        and batch * k.shape[1] * (length // 128) >= _num_slots(q.device) // 2
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.compiler.is_compiling()
    )


class _FactorizedRelAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_states: torch.Tensor,
        proj: torch.Tensor,
        sinks: torch.Tensor | None,
        scaling: float,
        window: int,
        transpose_out: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = query if query.stride(-1) == 1 else query.contiguous()
        k = key if key.stride(-1) == 1 else key.contiguous()
        v = value if value.stride(-1) == 1 else value.contiguous()
        rel = rel_states if rel_states.stride(-1) == 1 else rel_states.contiguous()
        p_mat = proj if proj.is_contiguous() else proj.contiguous()
        fuse_sink = sinks is not None
        s_t = sinks.squeeze(-1) if fuse_sink else q
        if fuse_sink and s_t.stride(-1) != 1:
            s_t = s_t.contiguous()

        batch, h_q, seq_len, head_dim = q.shape
        h_kv = k.shape[1]
        gqa = h_q // h_kv
        d_rel = p_mat.shape[0]
        d_rel_pad = max(16, triton.next_power_of_2(d_rel))
        w_tile = 128 if window >= 128 else 64

        out = (
            torch.empty((batch, seq_len, h_q, head_dim), device=q.device, dtype=q.dtype)
            if transpose_out
            else torch.empty((batch, h_q, seq_len, head_dim), device=q.device, dtype=q.dtype)
        )
        lse = torch.empty((batch, h_q, seq_len), device=q.device, dtype=torch.float32)

        if batch * seq_len > 0:
            num_slots = _num_slots(q.device)
            block_n = _BLOCK_N if window >= 128 else 64
            elems_per_slot = _BLOCK_M * window
            scratch = _get_bias_scratch(q.device, q.dtype, num_slots, elems_per_slot)
            n_m_tiles = triton.cdiv(seq_len, _BLOCK_M)
            total_tiles = batch * h_q * n_m_tiles
            # Four or more query tiles per SM amortize the persistent launch. Complete
            # key tiles and an integral number of them per window remove all tail checks.
            aligned = (
                q.dtype == torch.bfloat16
                and head_dim == 128
                and d_rel <= 16
                and window >= _BLOCK_N
                and window % _BLOCK_N == 0
                and seq_len % _BLOCK_N == 0
                and total_tiles >= 2 * num_slots
                and torch.cuda.get_device_capability(q.device) == (10, 0)
            )
            grid_size = min(total_tiles, num_slots)
            stride_ob = out.stride(0)
            stride_oh = out.stride(2) if transpose_out else out.stride(1)
            stride_os = out.stride(1) if transpose_out else out.stride(2)
            _rel_attn_fwd_kernel[(grid_size,)](
                q,
                k,
                v,
                rel,
                p_mat,
                s_t,
                out,
                lse,
                scratch,
                batch,
                seq_len,
                total_tiles,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                rel.stride(0),
                rel.stride(1),
                rel.stride(2),
                s_t.stride(0) if fuse_sink else 0,
                s_t.stride(1) if fuse_sink else 0,
                s_t.stride(2) if fuse_sink else 0,
                stride_ob,
                stride_oh,
                stride_os,
                float(scaling),
                H_Q=h_q,
                GQA=gqa,
                HEAD_DIM=head_dim,
                D_REL=d_rel,
                D_REL_PAD=d_rel_pad,
                WINDOW=window,
                W_TILE=w_tile,
                FUSE_SINK=fuse_sink,
                NUM_SLOTS=num_slots,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=block_n,
                ALIGNED=aligned,
                num_warps=8,
                num_stages=2,
            )

        ctx.save_for_backward(q, k, v, rel, p_mat, s_t if fuse_sink else None, out, lse)
        ctx.meta = (float(scaling), int(window), bool(fuse_sink), bool(transpose_out))
        return out, lse

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, grad_lse: torch.Tensor | None):
        q, k, v, rel, p_mat, s_t, out, lse = ctx.saved_tensors
        scaling, window, fuse_sink, transpose_out = ctx.meta
        batch, h_q, seq_len, head_dim = q.shape
        h_kv = k.shape[1]
        gqa = h_q // h_kv
        d_rel = p_mat.shape[0]
        d_rel_pad = max(16, triton.next_power_of_2(d_rel))
        w_tile = 128 if window >= 128 else 64

        do = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        has_dlse = (not fuse_sink) and (grad_lse is not None)
        dlse = (grad_lse.contiguous() if not grad_lse.is_contiguous() else grad_lse) if has_dlse else lse

        need_dq, need_dk, need_dv, need_drel, need_dproj, need_dsink = ctx.needs_input_grad[:6]
        if (
            not need_dproj
            and fuse_sink == transpose_out
            # The flat sink derivative assumes contiguous head and batch strides as well.
            and (not fuse_sink or s_t.is_contiguous())
            and _supports_fa4_backward(q, k, v, window)
            and (fa4_backward := _load_fa4_backward()) is not None
        ):
            return fa4_backward(
                q,
                k,
                v,
                rel,
                p_mat,
                s_t,
                out,
                lse,
                do,
                dlse if has_dlse else None,
                scaling,
                window,
                ctx.needs_input_grad,
            )
        dq = torch.empty((batch, h_q, seq_len, head_dim), device=q.device, dtype=q.dtype)
        drel = torch.empty((batch, h_q, seq_len, d_rel), device=q.device, dtype=rel.dtype)
        dsink = (
            torch.empty((batch, h_q, seq_len, 1), device=q.device, dtype=s_t.dtype)
            if (fuse_sink and need_dsink)
            else lse
        )
        delta = torch.empty((batch, h_q, seq_len), device=q.device, dtype=torch.float32)

        num_slots = _num_slots(q.device)
        n_m_tiles = triton.cdiv(seq_len, _BLOCK_M) if batch * seq_len > 0 else 0
        total_tiles = batch * h_q * n_m_tiles
        grid_m = min(total_tiles, num_slots) if total_tiles > 0 else 1
        dproj_partial = (
            torch.zeros((grid_m, d_rel, window), device=q.device, dtype=torch.float32) if need_dproj else lse
        )

        dq_block_n = _BLOCK_N if window >= 128 else 64
        kv_block_m = _KV_BLOCK_M
        kv_block_n = _KV_BLOCK_N if window >= 128 else 64
        elems_per_slot = _BLOCK_M * window
        scratch = _get_bias_scratch(q.device, q.dtype, num_slots, elems_per_slot) if batch * seq_len > 0 else lse

        if batch * seq_len > 0:
            # Store only the relative window, never an S x S matrix. Its lifetime ends at
            # the last dK/dV read. No projected bias survives to the next layer.
            with torch.amp.autocast("cuda", enabled=False):
                bias = rel.reshape(-1, d_rel) @ p_mat
            stride_ob = out.stride(0)
            stride_oh = out.stride(2) if transpose_out else out.stride(1)
            stride_os = out.stride(1) if transpose_out else out.stride(2)
            stride_dob = do.stride(0)
            stride_doh = do.stride(2) if transpose_out else do.stride(1)
            stride_dos = do.stride(1) if transpose_out else do.stride(2)
            _rel_attn_bwd_dq_drel_kernel[(grid_m,)](
                q,
                k,
                v,
                rel,
                p_mat,
                s_t if fuse_sink else q,
                out,
                lse,
                do,
                dlse,
                dq,
                drel,
                dsink,
                dproj_partial,
                delta,
                scratch,
                bias,
                batch,
                seq_len,
                total_tiles,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                rel.stride(0),
                rel.stride(1),
                rel.stride(2),
                s_t.stride(0) if fuse_sink else 0,
                s_t.stride(1) if fuse_sink else 0,
                s_t.stride(2) if fuse_sink else 0,
                stride_ob,
                stride_oh,
                stride_os,
                stride_dob,
                stride_doh,
                stride_dos,
                float(scaling),
                H_Q=h_q,
                GQA=gqa,
                HEAD_DIM=head_dim,
                D_REL=d_rel,
                D_REL_PAD=d_rel_pad,
                WINDOW=window,
                W_TILE=w_tile,
                FUSE_SINK=fuse_sink and need_dsink,
                HAS_DLSE=has_dlse,
                NEED_DPROJ=need_dproj,
                NUM_SLOTS=num_slots,
                BLOCK_M=_BLOCK_M,
                BLOCK_N=dq_block_n,
                num_warps=8,
                num_stages=2,
            )

        dk = (
            torch.empty((batch, h_kv, seq_len, head_dim), device=q.device, dtype=k.dtype)
            if (need_dk or need_dv)
            else None
        )
        dv = (
            torch.empty((batch, h_kv, seq_len, head_dim), device=q.device, dtype=v.dtype)
            if (need_dk or need_dv)
            else None
        )
        if (need_dk or need_dv) and batch * seq_len > 0:
            n_n_tiles = triton.cdiv(seq_len, kv_block_n)
            stride_dob = do.stride(0)
            stride_doh = do.stride(2) if transpose_out else do.stride(1)
            stride_dos = do.stride(1) if transpose_out else do.stride(2)
            total_kv_gqa_tiles = batch * h_kv * n_n_tiles
            use_gqa_fused = gqa > 1 and total_kv_gqa_tiles >= max(1, num_slots // 2)
            if use_gqa_fused:
                grid_kv = total_kv_gqa_tiles
                _rel_attn_bwd_dk_dv_gqa_kernel[(grid_kv,)](
                    q,
                    k,
                    v,
                    lse,
                    delta,
                    do,
                    dk,
                    dv,
                    bias,
                    batch,
                    seq_len,
                    total_kv_gqa_tiles,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    stride_dob,
                    stride_doh,
                    stride_dos,
                    float(scaling),
                    H_KV=h_kv,
                    GQA=gqa,
                    HEAD_DIM=head_dim,
                    WINDOW=window,
                    BLOCK_M=kv_block_m,
                    BLOCK_N=kv_block_n,
                    num_warps=8 if kv_block_n >= 128 else 4,
                    num_stages=2,
                )
            else:
                total_kv_tiles = batch * h_q * n_n_tiles
                grid_kv = total_kv_tiles
                dk_out = (
                    torch.empty((batch, h_q, seq_len, head_dim), device=q.device, dtype=k.dtype) if gqa > 1 else dk
                )
                dv_out = (
                    torch.empty((batch, h_q, seq_len, head_dim), device=q.device, dtype=v.dtype) if gqa > 1 else dv
                )
                _rel_attn_bwd_dk_dv_kernel[(grid_kv,)](
                    q,
                    k,
                    v,
                    lse,
                    delta,
                    do,
                    dk_out,
                    dv_out,
                    bias,
                    batch,
                    seq_len,
                    total_kv_tiles,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    stride_dob,
                    stride_doh,
                    stride_dos,
                    float(scaling),
                    H_Q=h_q,
                    GQA=gqa,
                    HEAD_DIM=head_dim,
                    WINDOW=window,
                    BLOCK_M=kv_block_m,
                    BLOCK_N=kv_block_n,
                    num_warps=8 if kv_block_n >= 128 else 4,
                    num_stages=2,
                )
                if gqa > 1:
                    block_s = 32 if head_dim <= 128 else 16
                    n_s_tiles = triton.cdiv(seq_len, block_s)
                    _gqa_reduce_dk_dv_kernel[(batch * h_kv * n_s_tiles,)](
                        dk_out,
                        dv_out,
                        dk,
                        dv,
                        seq_len,
                        n_s_tiles,
                        GQA=gqa,
                        HEAD_DIM=head_dim,
                        BLOCK_S=block_s,
                        num_warps=8,
                    )
                    del dk_out, dv_out

        dproj = dproj_partial.sum(dim=0).to(p_mat.dtype) if need_dproj else None
        return (
            dq if need_dq else None,
            dk if need_dk else None,
            dv if need_dv else None,
            drel if need_drel else None,
            dproj,
            dsink.transpose(1, 2).contiguous().transpose(1, 2) if (fuse_sink and need_dsink) else None,
            None,
            None,
            None,
        )


def factorized_rel_attn_with_sink(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int,
) -> torch.Tensor:
    """Sliding/in-window relative-bias FlashAttention with fused query sinks, returning token-major ``[B, S, H, D]``."""
    out, _ = _FactorizedRelAttnFn.apply(query, key, value, rel_states, proj, sinks, scaling, window, True)
    return out


def factorized_rel_attn_near(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    scaling: float,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Near-window relative-bias FlashAttention without sinks for Near+Far FA4 split, returning ``([B, H, S, D], LSE)``."""
    return _FactorizedRelAttnFn.apply(query, key, value, rel_states, proj, None, scaling, window, False)


def warm_inkling2_rel_attn_kernels(
    device: torch.device,
    dtype: torch.dtype,
    *,
    heads: int,
    kv_heads: int,
    head_dim: int,
    d_rel: int,
    window: int,
    include_near: bool = True,
) -> None:
    """Compile factorized relative-bias attention forward/backward kernels for this layer signature."""
    if (
        not factorized_rel_attn_enabled()
        or device.type != "cuda"
        or dtype not in (torch.bfloat16, torch.float16)
        or head_dim not in _SUPPORTED_HEAD_DIMS
        or window > _MAX_WINDOW
        or window < 64
        or window % 64 != 0
        or d_rel > _MAX_D_REL
    ):
        return
    seq = max(128, min(window, 256))
    with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        q = torch.zeros((1, heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((1, kv_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
        v = torch.zeros((1, kv_heads, seq, head_dim), device=device, dtype=dtype, requires_grad=True)
        rel = torch.zeros((1, heads, seq, d_rel), device=device, dtype=dtype, requires_grad=True)
        proj = torch.zeros((d_rel, window), device=device, dtype=dtype, requires_grad=False)
        sinks = torch.zeros((1, heads, seq, 1), device=device, dtype=dtype, requires_grad=True)
        scale = math.sqrt(1.0 / head_dim)
        out = factorized_rel_attn_with_sink(q, k, v, rel, proj, sinks, scale, window)
        torch.autograd.grad(out.sum(), (q, k, v, rel, sinks))
        if include_near:
            out_n, lse_n = factorized_rel_attn_near(q, k, v, rel, proj, scale, window)
            torch.autograd.grad(out_n.sum() + lse_n.sum(), (q, k, v, rel))
        if head_dim == 128 and dtype == torch.bfloat16 and torch.cuda.get_device_capability(device) == (10, 0):
            slots = _num_slots(device)
            # In 128-row units, cover both the KV backward and the query forward wave thresholds.
            tile_count = max(triton.cdiv(slots // 2, kv_heads), triton.cdiv(slots, heads))
            aligned = max(triton.cdiv(window, 256), triton.cdiv(tile_count, 2)) * 256
            q_w = q.new_zeros((1, heads, aligned, head_dim), requires_grad=True)
            k_w = k.new_zeros((1, kv_heads, aligned, head_dim), requires_grad=True)
            v_w = torch.zeros_like(k_w, requires_grad=True)
            rel_w = q.new_zeros((1, heads, aligned, d_rel), requires_grad=True)
            sinks_w = q.new_zeros((1, heads, aligned, 1), requires_grad=True)
            if _supports_fa4_backward(q_w, k_w, v_w, window) or (window % _BLOCK_N == 0 and d_rel <= 16):
                y = factorized_rel_attn_with_sink(q_w, k_w, v_w, rel_w, proj, sinks_w, scale, window)
                torch.autograd.grad(y.sum(), (q_w, k_w, v_w, rel_w, sinks_w))
                if include_near:
                    y, local_lse = factorized_rel_attn_near(q_w, k_w, v_w, rel_w, proj, scale, window)
                    torch.autograd.grad(y.sum() + local_lse.sum(), (q_w, k_w, v_w, rel_w))
        # Also warm the KV-head GQA-fused backward kernel when GQA > 1 so saturated shapes never JIT mid-graph.
        if heads > kv_heads:
            kv_block_n = _KV_BLOCK_N if window >= 128 else 64
            kv_block_m = _KV_BLOCK_M
            scratch = torch.zeros((1, heads, seq, window), device=device, dtype=dtype)
            lse_w = torch.zeros((1, heads, seq), device=device, dtype=torch.float32)
            delta_w = torch.zeros((1, heads, seq), device=device, dtype=torch.float32)
            do_t = torch.zeros((1, seq, heads, head_dim), device=device, dtype=dtype)
            dk_w = torch.empty_like(k)
            dv_w = torch.empty_like(v)
            n_n_tiles = triton.cdiv(seq, kv_block_n)
            for do_arg, doh, dos in (
                (do_t, do_t.stride(2), do_t.stride(1)),
                (q, q.stride(1), q.stride(2)),
            ):
                _rel_attn_bwd_dk_dv_gqa_kernel[(kv_heads * n_n_tiles,)](
                    q,
                    k,
                    v,
                    lse_w,
                    delta_w,
                    do_arg,
                    dk_w,
                    dv_w,
                    scratch,
                    1,
                    seq,
                    kv_heads * n_n_tiles,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    k.stride(0),
                    k.stride(1),
                    k.stride(2),
                    v.stride(0),
                    v.stride(1),
                    v.stride(2),
                    do_arg.stride(0),
                    doh,
                    dos,
                    float(scale),
                    H_KV=kv_heads,
                    GQA=heads // kv_heads,
                    HEAD_DIM=head_dim,
                    WINDOW=window,
                    BLOCK_M=kv_block_m,
                    BLOCK_N=kv_block_n,
                    num_warps=8 if kv_block_n >= 128 else 4,
                    num_stages=2,
                )
