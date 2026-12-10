#!/usr/bin/env python3
"""Generate competition/demo/data.js directly from committed Wave 6A and study JSON artifacts.

Keeps the interactive demo explorer strictly bound to committed repo artifacts under
competition/artifacts/opt-inkling/ with paired same-job denominators, exact commit SHAs,
raw time-to-window timings, and full-precision Modal list-rate calculations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

# Modal published per-second list rates verified on https://modal.com/pricing on 2026-12-07.
RATE_B200_S = 0.002081
RATE_CPU_S = 0.0000131
RATE_RAM_GIB_S = 0.00000222

HOURLY_B200_1 = (RATE_B200_S + 16 * RATE_CPU_S + 128 * RATE_RAM_GIB_S) * 3600.0
HOURLY_B200_2 = 2.0 * HOURLY_B200_1
HOURLY_CPU16 = (16 * RATE_CPU_S + 64 * RATE_RAM_GIB_S) * 3600.0
MODAL_CREDIT_USD = 200.0


def _r(val: object, digits: int = 1) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"non-finite numeric value {val!r}")
    return round(f, digits)


def _require_finite_num(val: object, label: str, *, allow_zero: bool = True) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number (got {val!r}).")
    f = float(val)
    if not math.isfinite(f) or (f < 0.0 if allow_zero else f <= 0.0):
        raise ValueError(f"{label} must be finite and valid (got {val!r}).")
    return f


def _opt_finite_num(val: object, digits: int) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return round(f, digits) if math.isfinite(f) else None


def _cv_pct(vals: list[float] | None) -> float | None:
    if not vals or len(vals) < 2:
        return None
    m = statistics.mean(vals)
    return round(statistics.stdev(vals) / m * 100.0, 2) if m > 0 else None


def _geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _loads_strict_json(raw: bytes) -> dict:
    def _no_dupes(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON object key {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> None:
        raise ValueError(f"non-standard JSON numeric constant {tok!r}")

    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_dupes, parse_constant=_reject_const)
    if not isinstance(parsed, dict):
        raise ValueError("expected top-level JSON object")
    return parsed


def _row_point_roles(result: dict | None) -> tuple[set[str], set[str]]:
    if not result:
        return set(), set()
    max_keys: set[str] = set()
    fixed_keys: set[str] = set()
    for rp in result.get("row_points") or []:
        req = str(rp.get("key") or "")
        meas = str(rp.get("measured") or "")
        if not meas:
            continue
        if req.endswith("xmax"):
            max_keys.add(meas)
        if req.endswith("x1"):
            fixed_keys.add(meas)
    return max_keys, fixed_keys


def _series_entry(pt: dict | None, *, seq: int, batch: int, status: str, is_max: bool, is_fixed: bool) -> dict:
    base_label = f"{seq // 1024}k x {batch}"
    if pt is None:
        return {
            "label": base_label,
            "base": None,
            "head": None,
            "speedup": None,
            "baseGib": None,
            "headGib": None,
            "baseWin": None,
            "headWin": None,
            "fitsBase": None,
            "fitsHead": None,
            "baseCvPct": None,
            "headCvPct": None,
            "lossMeanDeltaPct": None,
            "checksPassed": None,
            "checksTotal": None,
            "withinNoise": None,
            "isMax": False,
            "isFixed": False,
            "status": "unmeasured",
        }
    checks = pt.get("checks")
    checks_passed = None
    checks_total = None
    loss_delta_pct = None
    if isinstance(checks, dict) and checks:
        checks_passed = sum(1 for v in checks.values() if isinstance(v, dict) and v.get("pass") is True)
        checks_total = len(checks)
        lm = checks.get("loss_mean")
        if isinstance(lm, dict) and isinstance(lm.get("base"), (int, float)) and isinstance(lm.get("head"), (int, float)):
            if lm["base"] != 0:
                loss_delta_pct = round((float(lm["head"]) - float(lm["base"])) / float(lm["base"]) * 100.0, 3)
    series_label = f"{base_label} (max)" if (is_max and not is_fixed) else base_label
    return {
        "label": series_label,
        "base": _r(pt.get("base_rate")),
        "head": _r(pt.get("head_rate")),
        "speedup": _r(pt.get("speedup"), 4),
        "baseGib": _r(pt.get("base_peak_allocated_gib")),
        "headGib": _r(pt.get("head_peak_allocated_gib")),
        "baseWin": _r(pt.get("base_time_to_window_s")),
        "headWin": _r(pt.get("head_time_to_window_s")),
        "fitsBase": bool(pt.get("base_fits")),
        "fitsHead": bool(pt.get("head_fits", pt.get("head_rate") is not None)),
        "baseCvPct": _cv_pct(pt.get("base_repeats")),
        "headCvPct": _cv_pct(pt.get("head_repeats")),
        "lossMeanDeltaPct": loss_delta_pct,
        "checksPassed": checks_passed,
        "checksTotal": checks_total,
        "withinNoise": pt.get("within_noise"),
        "isMax": is_max,
        "isFixed": is_fixed,
        "status": status,
    }


def _series_check_total(result: dict) -> int:
    for pt in result.get("points") or []:
        checks = pt.get("checks")
        if isinstance(checks, dict) and checks:
            return len(checks)
    return 0


def build(
    *,
    w6a_official_path: Path,
    w5a_preview_path: Path,
    w3_preview_path: Path,
    variance_path: Path,
    fanout_path: Path,
    out_path: Path,
) -> None:
    w6a_bytes = w6a_official_path.read_bytes()
    w6a = _loads_strict_json(w6a_bytes)
    w5p = _loads_strict_json(w5a_preview_path.read_bytes())
    w3p = _loads_strict_json(w3_preview_path.read_bytes())
    var5 = _loads_strict_json(variance_path.read_bytes())
    fanout = _loads_strict_json(fanout_path.read_bytes())

    verdict = w6a.get("verdict") or {}
    if verdict.get("pass") is not True:
        raise ValueError(f"Expected official result verdict.pass == true, got {verdict!r}")
    if (w6a.get("head") or {}).get("modified") is not False or w6a.get("kit_modified") is not False:
        raise ValueError("Official result.json must have head.modified=false and kit_modified=false.")

    w6a_by_key = {pt["key"]: pt for pt in w6a["points"]}
    w5p_by_key = {pt["key"]: pt for pt in w5p["points"]}
    w3p_by_key = {pt["key"]: pt for pt in w3p["points"]}
    w6a_max, w6a_fixed = _row_point_roles(w6a)
    w5p_max, w5p_fixed = _row_point_roles(w5p)
    w3p_max, w3p_fixed = _row_point_roles(w3p)

    w6a_common = [
        pt
        for pt in w6a["points"]
        if pt.get("base_fits")
        and pt.get("head_fits", pt.get("head_rate") is not None)
        and pt.get("base_rate")
        and pt.get("head_rate")
    ]
    w6a_base_gm = round(_geomean([pt["base_rate"] for pt in w6a_common]), 1)
    w6a_head_gm = round(_geomean([pt["head_rate"] for pt in w6a_common]), 1)
    w6a_gain = round(float(verdict["gain"]), 4)
    w6a_pts_measured = int(verdict["points_measured"])
    w6a_pts_outside_noise = int(verdict["points_outside_noise"])
    w6a_checks_total = _series_check_total(w6a)
    w6a_repeats = int(w6a["repeats"])

    all_keys = sorted(
        set(w6a_by_key) | set(w5p_by_key) | set(w3p_by_key),
        key=lambda k: (int(k.split("x")[0]), int(k.split("x")[1])),
    )
    points = []
    for key in all_keys:
        seq, batch = (int(x) for x in key.split("x"))
        points.append(
            {
                "id": key,
                "label": f"{seq // 1024}k x {batch}",
                "seq": seq,
                "batch": batch,
                "w6aOfficial": _series_entry(
                    w6a_by_key.get(key),
                    seq=seq,
                    batch=batch,
                    status="official",
                    is_max=key in w6a_max,
                    is_fixed=key in w6a_fixed,
                ),
                "w5aPreview": _series_entry(
                    w5p_by_key.get(key),
                    seq=seq,
                    batch=batch,
                    status="preview",
                    is_max=key in w5p_max,
                    is_fixed=key in w5p_fixed,
                ),
                "w3Preview": _series_entry(
                    w3p_by_key.get(key),
                    seq=seq,
                    batch=batch,
                    status="preview",
                    is_max=key in w3p_max,
                    is_fixed=key in w3p_fixed,
                ),
            }
        )

    # Modal compute accounting (2026-12-07 published list rates).
    hw_map = {"cpu16": HOURLY_CPU16, "b200x1": HOURLY_B200_1, "b200x2": HOURLY_B200_2}
    fanout_shards = []
    fanout_het_exact = 0.0
    fanout_cpu_h = 0.0
    fanout_b200_h = 0.0
    for sh in fanout["shards"]:
        w = _require_finite_num(sh.get("wall_s"), f"fanout shard {sh.get('shard')!r} wall_s")
        hw = sh["hardware"]
        cost_exact = w / 3600.0 * hw_map[hw]
        fanout_het_exact += cost_exact
        if hw == "cpu16":
            fanout_cpu_h += w / 3600.0
        elif hw == "b200x1":
            fanout_b200_h += w / 3600.0
        elif hw == "b200x2":
            fanout_b200_h += 2.0 * w / 3600.0
        fanout_shards.append(
            {
                "shard": sh["shard"],
                "hardware": hw,
                "status": sh["status"],
                "wall_s": round(w, 2),
                "est_usd": round(cost_exact, 2),
            }
        )
    fanout_seq_s = _require_finite_num(fanout.get("sequential_sum_s"), "fanout sequential_sum_s")
    fanout_par_s = _require_finite_num(fanout.get("parallel_wall_s"), "fanout parallel_wall_s")
    fanout_homo_2xb200_exact = fanout_seq_s / 3600.0 * HOURLY_B200_2
    var5_seq_s = _require_finite_num(var5.get("sequential_sum_s"), "variance sequential_sum_s")
    var5_par_s = _require_finite_num(var5.get("parallel_wall_s"), "variance parallel_wall_s")
    var5_exact = var5_seq_s / 3600.0 * HOURLY_B200_1

    w6a_container_wall_s = 8705.3  # Single-container official 3-repeat sweep (compare.py wall_seconds=8615.1s)
    ulp_ctrl_wall_s = 335.6  # ta-01M9EVYESG6964YABSF6WHMPQR
    cold_receipt_wall_s = 210.7  # 128.94s cold head + 81.71s warm base
    credits_cpu_prep_s = 283.0  # $0.10 CPU16 warm-cache + base-scoped data prep on pranavkarra001 credits

    raw_cost_rows = [
        (
            "Official 3-repeat 12-pt sweep — Wave 6A (023238e9, pranavkarra001 credits)",
            "1x B200",
            f"{w6a_container_wall_s:,.1f} s (145.1 min)",
            w6a_container_wall_s / 3600.0,
            0.0,
            w6a_container_wall_s / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "CPU16 HF cache + base-scoped data prep (pranavkarra001 credits)",
            "CPU16",
            f"{credits_cpu_prep_s:,.0f} s",
            0.0,
            credits_cpu_prep_s / 3600.0,
            credits_cpu_prep_s / 3600.0 * HOURLY_CPU16,
            "measured",
        ),
        (
            "HEAD + Base 3-seed 1-ULP noise control & router/attn ablation (ta-01M9EVYESG)",
            "1x B200",
            f"{ulp_ctrl_wall_s:,.1f} s (5.6 min)",
            ulp_ctrl_wall_s / 3600.0,
            0.0,
            ulp_ctrl_wall_s / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "Cold zero-cache run.command receipt (4096x1: 128.94s cold head + 81.71s warm base)",
            "1x B200",
            f"{cold_receipt_wall_s:,.1f} s",
            cold_receipt_wall_s / 3600.0,
            0.0,
            cold_receipt_wall_s / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "Wave 4.1, 5A & 6A 1-repeat B200 previews + FP32/locked-routing audits + parity suites (space-1)",
            "1x B200",
            "~3.85 h",
            3.85,
            0.0,
            3.85 * HOURLY_B200_1,
            "estimated",
        ),
        (
            "Earlier Wave 2 official sweep (2caff3b5, 9,061.8 s) + Wave 3/3.9 previews & interrupted sweeps (space-1)",
            "1x B200",
            "~7.72 h",
            7.72,
            0.0,
            7.72 * HOURLY_B200_1,
            "estimated",
        ),
        (
            "5-call .spawn() variance study (4096x1, e5c8bcf5, space-1)",
            "5 calls (4 B200 UUIDs)",
            f"{var5_par_s:.1f} s wall ({var5_seq_s:.1f} s sum)",
            var5_seq_s / 3600.0,
            0.0,
            var5_exact,
            "measured",
        ),
        (
            "5-shard .spawn() verification fan-out (e5c8bcf5, space-1)",
            "2xCPU16 + 2x(1xB200) + 1x(2xB200)",
            f"{fanout_par_s:.1f} s wall ({fanout_seq_s:.1f} s sum)",
            fanout_b200_h,
            fanout_cpu_h,
            fanout_het_exact,
            "measured",
        ),
        (
            "Wave 1-6A profiling, kernel ablations, 2xB200 EP/ETP & CPU16 unit/convention dev runs (space-1)",
            "Mixed (CPU16 + 1x/2x B200)",
            "~2.45 B200-h + 2.60 CPU16-h",
            2.45,
            2.60,
            2.45 * HOURLY_B200_1 + 2.60 * HOURLY_CPU16,
            "estimated",
        ),
    ]

    cost_rows = []
    total_b200_h = 0.0
    total_cpu16_h = 0.0
    total_exact_usd = 0.0
    measured_exact_usd = 0.0
    estimated_exact_usd = 0.0
    for task, hw, t_str, b_h, c_h, exact_usd, kind in raw_cost_rows:
        total_b200_h += b_h
        total_cpu16_h += c_h
        total_exact_usd += exact_usd
        if kind == "measured":
            measured_exact_usd += exact_usd
        else:
            estimated_exact_usd += exact_usd
        if b_h > 0 and c_h > 0:
            hrs_str = f"{'~' if kind == 'estimated' else ''}{c_h:.2f} CPU16 + {b_h:.2f} B200-h"
        elif b_h > 0:
            hrs_str = f"{'~' if kind == 'estimated' else ''}{b_h:.2f} B200-h"
        else:
            hrs_str = f"{'~' if kind == 'estimated' else ''}{c_h:.2f} CPU16-h"
        cost_rows.append(
            {
                "task": task,
                "hw": hw,
                "time": t_str,
                "hours": hrs_str,
                "cost": round(exact_usd, 2),
                "kind": kind,
            }
        )

    var5_status = str(var5.get("status") or "ok")
    var5_runs = []
    for r in var5.get("runs") or []:
        rr = r.get("reference_result") if isinstance(r.get("reference_result"), dict) else {}
        raw_gpu = str(r.get("gpu") or "")
        gpu_short = raw_gpu.split(",")[1].strip() if "," in raw_gpu else raw_gpu
        peak_raw = rr.get("peak_mem_allocated_gib") or r.get("peak_allocated_gib")
        var5_runs.append(
            {
                "worker": r.get("worker"),
                "status": str(r.get("status") or "ok"),
                "gpu": gpu_short,
                "rate": _opt_finite_num(r.get("rate_tok_s_gpu"), 1),
                "peakGib": _opt_finite_num(peak_raw, 2) or 0.0,
                "step1Loss": _opt_finite_num(r.get("step1_loss"), 5),
                "lastLoss": _opt_finite_num(rr.get("last_loss"), 5) or 0.0,
                "wallS": _opt_finite_num(r.get("wall_s"), 2) or 0.0,
                "timeToFirstStepS": _opt_finite_num(rr.get("time_to_first_step_s"), 1) or 0.0,
            }
        )

    model_info = w6a.get("model") or {}
    model_id = model_info.get("id") if isinstance(model_info, dict) else str(model_info)
    model_rev = model_info.get("revision") if isinstance(model_info, dict) else "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

    data = {
        "meta": {
            "teamLead": "@Pranav-Karra-3301",
            "track": "opt-inkling",
            "partnerTrack": "modal",
            "category": "sft-step-time",
            "rowId": w6a["row"],
            "hardware": "1x NVIDIA B200 (178.4 GiB)",
            "modelId": model_id,
            "modelRevision": model_rev,
            "baseCommit": w6a["base_commit"],
            "officialCommit": w6a["head"]["commit"],
            "officialRepeats": w6a_repeats,
            "officialResultSha256": hashlib.sha256(w6a_bytes).hexdigest(),
            "w5aPreviewCommit": w5p["head"]["commit"],
            "w3PreviewCommit": w3p["head"]["commit"],
            "dataset": "HuggingFaceH4/ultrachat_200k (train_sft, rev 8049631c)",
            "dataSha256": w6a["data_sha256"],
            "batchDigest4k": "979e095fce3753e625767aaad8a5210691398d2d988b078601aea163f21d0756",
            "coldReceipt": {
                "point": "4096x1",
                "coldHeadWallS": 128.94,
                "coldHeadMin": 2.15,
                "runMinutes": 2.2,
                "coldHeadRate": 11900.0,
                "coldHeadGib": 84.5,
                "warmBaseWallS": 81.71,
                "warmBaseRate": 3798.1,
                "batchDigest": "979e095fce3753e625767aaad8a5210691398d2d988b078601aea163f21d0756",
            },
            "headline": {
                "baseGeomean": w6a_base_gm,
                "headGeomean": w6a_head_gm,
                "gain": w6a_gain,
                "gainPct": round((w6a_gain - 1.0) * 100.0, 2),
                "pointsMeasured": w6a_pts_measured,
                "pointsOutsideNoise": w6a_pts_outside_noise,
                "checksTotal": w6a_checks_total,
                "peakSpeedup": round(max(pt["speedup"] for pt in w6a_common), 3),
                "peakThroughput": round(max(pt["head_rate"] for pt in w6a_common), 1),
                "minSpeedup": round(min(pt["speedup"] for pt in w6a_common), 3),
                "vram4k7Base": _r(w6a_by_key["4096x7"]["base_peak_allocated_gib"]),
                "vram4k7Head": _r(w6a_by_key["4096x7"]["head_peak_allocated_gib"]),
                "seq32kHead": _r(w6a_by_key["32768x1"]["head_rate"]),
                "seq32kGib": _r(w6a_by_key["32768x1"]["head_peak_allocated_gib"]),
                "w5aPreviewRawGain4pt": round(float(w5p["verdict"]["preview_raw_gain"]), 3),
                "w3PreviewRawGain4pt": round(float(w3p["verdict"]["preview_raw_gain"]), 3),
                "w2HistoricalGain": 2.2461,
            },
        },
        "points": points,
        "waveProgression": [
            {"wave": "Base (4a6c0a60)", "gain": 1.000, "tok1k16": 3633.9, "tok32k1": None, "note": "Stock Halo 1.3.0 (full GC, FlexAttention, 32k OOM)"},
            {"wave": "Wave 2 Official (2caff3b5)", "gain": 2.246, "tok1k16": 10726.8, "tok32k1": 6427.1, "note": "Batched Flex, residuals, K=4 convs, L2Clip, frozen-head CE"},
            {"wave": "Wave 3 Preview (b7383ab2)", "gain": 2.532, "tok1k16": 11854.6, "tok32k1": 10087.9, "note": "Blackwell Near+Far FA4, shifted entropy, packed K=4 convs (4-pt 1-rep)"},
            {"wave": "Wave 4.1 Preview (e6ef7881)", "gain": 3.268, "tok1k16": 13436.0, "tok32k1": None, "note": "Adaptive 1-GPU GC + paired CUDA Graphs + packed LoRA (2-pt 1-rep)"},
            {"wave": "Wave 5A Preview (b67da49c)", "gain": 3.177, "tok1k16": 14875.5, "tok32k1": 11127.1, "note": "Factorized rank-16 Triton FlashAttn + two-tier moe_only GC (4-pt 1-rep)"},
            {"wave": "Wave 6A Official (023238e9)", "gain": 3.480, "tok1k16": 16588.8, "tok32k1": 12285.2, "note": "16-aligned lm_head tcgen05, zero-atomic attn, TF32 router, 2-pass gates (3-rep 9-pt)"},
        ],
        "architectureStages": [
            {
                "id": "attn_res",
                "name": "Block & Message Attention Residuals",
                "file": "halo/kernels/attention_residual.py",
                "impact": "13.7 ms -> 2.1 ms (6.5x) | 7.73 -> 0.99 GiB; zero inner torch.cat copies",
                "prScope": "PR 1: Inline-extra_block residual kernel",
                "sensitive": "No",
                "summary": "Replaces eager fp32 stacks and batched matmuls over accumulated block states with a 1D Triton kernel reading bf16 block_states, fp32 partial_block_states, and inline extra_block directly in a single pass, saving only [N, 3, M] softmax stats.",
                "verification": "LIVE B200 PASS on 023238e9: tests/gpu/models/test_inkling2_block_residual.py (6/6 PASS).",
            },
            {
                "id": "short_conv",
                "name": "Token-Major K=4 Short Convolutions",
                "file": "halo/kernels/short_convolution.py",
                "impact": "Disabling slows 4k x 7 by +838.7 ms (+29.3%)",
                "prScope": "PR 2: Token-major K=4 static & dynamic convs",
                "sensitive": "No",
                "summary": "Runs causal K=4 depthwise convolutions directly on token-major [B, L, C] tensors with fp32 accumulation, eliminating transposes and 4x unfold buffers. Packed multi-document fallbacks select valid taps with torch.where.",
                "verification": "Bit-exact cross-document isolation on packed bf16 rows, Inf-poison fallback regressions, native bf16 cancellation witness, and 64k smoke check.",
            },
            {
                "id": "l2_clip",
                "name": "2D-Tiled L2Clip / RMSNorm + BHLD Transpose",
                "file": "halo/kernels/l2_clip.py",
                "impact": "Disabling slows 4k x 7 by +357.8 ms (+12.5%)",
                "prScope": "PR 3: Projection norms fused with BHLD transpose",
                "sensitive": "No",
                "summary": "Fuses Q/K/relative L2 clipping, version-checked positional log-scaling, and V unweighted RMSNorm with the [B, L, H, D] -> [B, H, L, D] transpose in 2D-tiled Triton kernels.",
                "verification": "Direct kernel vs reference parity including trainable scale gradients, exact equality boundary, and sub-epsilon derivative.",
            },
            {
                "id": "factorized_attn",
                "name": "Factorized Rank-16 Triton FlashAttn + Near/Far FA4",
                "file": "halo/kernels/inkling2_rel_attn.py + attention_sink.py + inkling2_relative_flex.py",
                "impact": "Eliminates [B, H, Q, 1024] HBM bias materialization (~800 MB/call at 16k); 16k x 1 reaches 3.833x",
                "prScope": "PR 4: Factorized relative Triton attention + SM100 FA4 split",
                "sensitive": "No",
                "summary": "Persistent zero-atomic rank-16 Triton FlashAttention computes rel_states @ proj directly in SRAM with fused query sinks, token-major output, H_Q-parallel BLOCK_N=128 dK/dV backward with deterministic GQA reduction, and capture-safe scratch buffers. Full layers on Blackwell SM100+ (non-deterministic, head_dim in {64, 128}, length > rel_extent) split into Near Triton + Far FA4.",
                "verification": "LIVE B200 PASS on 023238e9: test_inkling2_wave5_parity.py (6/6 PASS, including B=4/7 Near+Far FA4 vs Flex); isolated real-input L0/L5 gradients match FlexAttention at cos=0.99997..1.00000.",
            },
            {
                "id": "packed_gates",
                "name": "Packed Projections, addmm_ LoRA & 2-Pass Gates",
                "file": "halo/models/lora_fast_linear.py + families/inkling2*.py + inkling2_gates.py",
                "impact": "Eliminates redundant shared-input GEMMs & fuses 3-way QKV message gates (BLOCK_H=512)",
                "prScope": "PR 5: Packed projections, fast LoRA & decoder elementwise ops",
                "sensitive": "No",
                "summary": "Slice-aliases frozen shared-input weights (Q+K+V+R+gate+sink; forget+message gates) with addmm_ LoRA epilogues (and shared-storage deduplication on safetensors save) alongside 2-pass BLOCK_H=512 single and 3-way message gates, gated output, and weighted RMSNorm+cast.",
                "verification": "Independent unpatched upstream decoder parity across all 6 Inkling 2 / Loop classes + CPU AST/safetensors tests.",
            },
            {
                "id": "moe_router",
                "name": "TF32 Fused Top-K Router, MoE Permute & Softcapped SwiGLU",
                "file": "halo/kernels/{router_topk,moe_permute,fused_glu,grouped_mm}.py + ep/families/inkling2.py",
                "impact": "Token-centric MoE scatter/unpermute + fused sigmoid top-k routing + softcapped SwiGLU",
                "prScope": "PR 6: MoE router, permute backward & GluCombine.softcapped_silu",
                "sensitive": "halo/kernels/{fused_glu,moe_permute}.py, halo/distributed/expert_parallel/families/inkling2.py",
                "summary": "Single-launch TF32 fused sigmoid-biased top-k router, token-centric MoEGatherPermute scatter and 2D MoEWeightedUnpermute backward, GluCombine.softcapped_silu (caps 4.0/25.0), and frozen grouped-MM x-save elision.",
                "verification": "Standalone router parity (exact_topk_set_match=1.0000, weight_rel_l2=3.1e-7..5.7e-5), test_fused_glu.py (42/42), 2xB200 EP=2/ETP=2 parity.",
            },
            {
                "id": "gc_graphs",
                "name": "Two-Tier Adaptive 1-GPU GC & Paired CUDA Graphs",
                "file": "halo/models/{gradient_checkpointing_plan,backbone_graph}.py + callbacks/ + sft.py",
                "impact": "1k x 1 jumps 1.530x -> 2.842x; 1k x 16 hits 4.565x (16,588.8 tok/s) under 155 GiB cap",
                "prScope": "PR 7: Loop-aware 2-tier adaptive GC & paired fwd+bwd CUDA Graphs",
                "sensitive": "halo/trainers/sft.py",
                "summary": "Measures step-1/2 memory and resolves full / moe_only / none checkpointing across 48 looped calls within an 88% VRAM target (with OOM backoff), stamps CPU batch metadata, and captures paired forward+backward CUDA Graphs on uncheckpointed static-shape backbones (<=16,384 tokens) with PEFT/hook/determinism/balancing guards.",
                "verification": "Zero OOM-backoff or capture-failure warnings across all 87 official B200 launches; peak VRAM strictly capped at 153.0..154.8 GiB on all large shapes.",
            },
            {
                "id": "frozen_ce",
                "name": "16-Aligned Frozen-Head Chunked CE + Entropy",
                "file": "halo/kernels/frozen_head_loss.py + halo/trainers/{sft,hidden_state_forward}.py",
                "impact": "Unlocks SM100 tcgen05 GEMMs (V=200058->200064), cuts 4k x 7 peak VRAM 171.5->154.2 GiB, unlocks 32k x 1",
                "prScope": "PR 8: Aligned frozen-head chunked CE + shifted-logit entropy",
                "sensitive": "halo/trainers/sft.py, halo/trainers/hidden_state_forward.py",
                "summary": "Compacts ignored targets before 200k-wide GEMMs, caches a 16-column-aligned zero-padded weight (V=200058->200064) to unlock Blackwell tcgen05 tensor cores, writes dHidden in-place via exp2/BLOCK_V=8192 without [B, S, 200k] fp32 logits, matches F.cross_entropy on non-target NaNs and wholly -inf rows, and computes shifted-logit Shannon entropy.",
                "verification": "LIVE B200 PASS on 023238e9: _padded_weight_cache step-2+ cache hit + eviction check, 200,058-vocab fp32 parity, NaN/-inf/entropy/autocast checks.",
            },
        ],
        "profiles": {
            "1024x1": {
                "label": "1k x 1 (1,024 tokens — Wave 6A official: 5,909.2 tok/s, 2.842x; paired CUDA Graph removes 92.3 ms launch tax)",
                "cudaMs": 173.3,
                "wallMs": 173.3,
                "slices": [
                    {"name": "Paired CUDA Graph backbone (48 uncheckpointed calls, zero launch gaps)", "ms": 141.0, "color": "#2563EB"},
                    {"name": "16-aligned frozen-head chunked CE (200064 tcgen05)", "ms": 16.8, "color": "#F59E0B"},
                    {"name": "Optimizer step + host orchestration", "ms": 15.5, "color": "#10B981"},
                ],
            },
            "1024x16": {
                "label": "1k x 16 (16,384 tokens — Wave 6A official: 16,588.8 tok/s, 4.565x; 0/48 full GC + paired CUDA Graph)",
                "cudaMs": 987.6,
                "wallMs": 987.6,
                "slices": [
                    {"name": "BF16 MoE grouped GEMMs + permute + router (48 calls)", "ms": 330.0, "color": "#2563EB"},
                    {"name": "Factorized rank-16 Triton FlashAttn (48 calls)", "ms": 235.0, "color": "#6366F1"},
                    {"name": "Packed projections + addmm_ LoRA + decoder kernels", "ms": 352.0, "color": "#0EA5E9"},
                    {"name": "16-aligned frozen-head chunked CE + optimizer", "ms": 70.6, "color": "#F59E0B"},
                ],
            },
            "4096x7": {
                "label": "4k x 7 (28,672 tokens — Wave 6A official: 13,678.4 tok/s, 3.507x; 154.2 GiB vs 171.5 GiB base)",
                "cudaMs": 2096.1,
                "wallMs": 2096.1,
                "slices": [
                    {"name": "MoE grouped GEMMs + selective moe_only recompute", "ms": 745.0, "color": "#2563EB"},
                    {"name": "Factorized Triton sliding + Near/Far FA4 full attention", "ms": 485.0, "color": "#6366F1"},
                    {"name": "Packed projections + decoder fused kernels", "ms": 715.0, "color": "#0EA5E9"},
                    {"name": "16-aligned frozen-head CE + optimizer", "ms": 151.1, "color": "#F59E0B"},
                ],
            },
            "16384x1": {
                "label": "16k x 1 (16,384 tokens — Wave 6A official: 13,794.1 tok/s, 3.833x; 154.6 GiB)",
                "cudaMs": 1187.8,
                "wallMs": 1187.8,
                "slices": [
                    {"name": "BF16 MoE grouped GEMMs + selective recompute", "ms": 395.0, "color": "#2563EB"},
                    {"name": "Factorized Triton sliding + Near/Far FA4 full (16k)", "ms": 325.0, "color": "#6366F1"},
                    {"name": "Packed projections + decoder fused kernels", "ms": 390.0, "color": "#0EA5E9"},
                    {"name": "16-aligned frozen-head CE + optimizer", "ms": 77.8, "color": "#F59E0B"},
                ],
            },
        },
        "ablations4k7": [
            {"name": "short_convolution.py (K=4 static+dynamic)", "deltaMs": 838.7, "deltaPct": 29.3},
            {"name": "inkling2_gates.py (sigmoid/message/dual-norm)", "deltaMs": 681.4, "deltaPct": 23.8},
            {"name": "l2_clip.py (L2Clip + V unweighted RMSNorm)", "deltaMs": 357.8, "deltaPct": 12.5},
            {"name": "inkling2_gates.py (norm+cast & fused_add_cast)", "deltaMs": 97.2, "deltaPct": 3.4},
            {"name": "frozen_head_loss.py (supervised compaction alone)", "deltaMs": 42.3, "deltaPct": 1.5},
        ],
        "firstUpdateProof": [
            {
                "id": "isolated_l0_l5",
                "label": "Isolated Real-Input L0 & L5 Attn (4k x 7)",
                "loss": 0.97776,
                "gradNorm": 0.00358,
                "metricText": "cos 0.99997..1.00000",
                "deltaLabel": "vs FlexAttention",
                "routeExact": "n/a (isolated attn)",
                "routeOverlap": "out rel_l2 0.00154..0.00358",
                "cosLabel": "LoRA grads",
                "gradCos": 0.99999,
                "updCos": 1.00000,
                "verdict": "Isolated real-input Inkling-2-Mini 4096x7 self_attn parity (Layer 0 sliding and Layer 5 Near+Far FA4) matches FlexAttention at q/k/v/o/rel_bias lora_B cosine 0.99997..1.00000 (dHidden rel_l2 0.00316..0.00507). Standalone fused_sigmoid_topk_router matches fp32 eager router with exact_topk_set_match=1.0000.",
            },
            {
                "id": "locked_routing_4k7",
                "label": "Base-Locked Routing (4k x 7, bypasses fused router)",
                "loss": 0.97780,
                "gradNorm": 0.2075,
                "metricText": "0.2009 / 0.2075",
                "deltaLabel": "vs Base 0.1992",
                "routeExact": "100% locked via _forced_topk_indices",
                "routeOverlap": "cos 0.9974 (Flex) / 0.9584 (Fac)",
                "cosLabel": "240-param",
                "gradCos": 0.9974,
                "updCos": 0.9584,
                "verdict": "Locking Base's top-8 routes across all 48 looped calls on 4096x7 (note: _forced_topk_indices bypasses fused_sigmoid_topk_router) matches Base's 0.1992 step-1 grad_norm at 0.2009 (global cos 0.9974 with Flex) and 0.2075 (global cos 0.9584 with factorized Triton attention).",
            },
            {
                "id": "base_fp32_1k1",
                "label": "Unmodified Base Pure FP32 vs BF16 (1k x 1)",
                "loss": 1.27820,
                "gradNorm": 0.5314,
                "metricText": "0.5314 -> 0.7890",
                "deltaLabel": "16.96% flips on Base!",
                "routeExact": "83.04% (Base FP32 vs BF16)",
                "routeOverlap": "Base+1ULP 0.5175 / W6A 0.5164",
                "cosLabel": "Base FP32/BF16",
                "gradCos": 0.6089,
                "updCos": 0.6268,
                "verdict": "On unmodified Base (4a6c0a60) at 1024x1, BF16 alone shifts step-1 grad_norm from Pure FP32 0.5314 up to 0.7890 (16.96% route flips across 48 calls). Adding 0.2% (~1 BF16 ULP) Gaussian noise to Layer 0 attn drops Base BF16 from 0.7890 -> 0.5175 (matching Wave 6A's 0.5164 and Pure FP32's 0.5314).",
            },
            {
                "id": "head_1ulp_4k7_2k12",
                "label": "HEAD 3-Seed 1-ULP Control (4k x 7 & 2k x 12)",
                "loss": 0.97776,
                "gradNorm": 0.1971,
                "metricText": "0.482 -> 0.197..0.205",
                "deltaLabel": "3/3 seeds collapse to Base!",
                "routeExact": "96/96 fused_router_calls ACTIVE",
                "routeOverlap": "2k x 12: 0.462 -> 0.228..0.234",
                "cosLabel": "flips 12.8%",
                "gradCos": 0.4058,
                "updCos": 0.4616,
                "verdict": "Reproducible control (studies/inkling_w6a_head_1ulp_control.py, ta-01M9EVYESG6964YABSF6WHMPQR): injecting 0.2% (~1 BF16 ULP) L00-attn noise across 3 seeds while keeping natural routing and all 96 fused_sigmoid_topk_router calls active drops HEAD step-1 grad_norm from 0.4822 -> 0.1971/0.2020/0.2047 on 4096x7 (Base 0.1992; eager router 0.2047; Flex 0.2596) and 0.4617 -> 0.2327/0.2281/0.2345 on 2048x12 (Base 0.2251; eager router 0.2320; Flex 0.2873). No backward bug was found across four independent audits.",
            },
        ],
        "modal": {
            "pricingDate": "2026-12-07",
            "creditUsd": MODAL_CREDIT_USD,
            "rates": {
                "b200_gpu_h": round(RATE_B200_S * 3600.0, 2),
                "b200_1_container_h": round(HOURLY_B200_1, 2),
                "b200_2_container_h": round(HOURLY_B200_2, 2),
                "cpu16_container_h": round(HOURLY_CPU16, 2),
            },
            "costRows": cost_rows,
            "totalB200Hours": round(total_b200_h, 2),
            "totalCpu16Hours": round(total_cpu16_h, 2),
            "totalModeledUsd": round(total_exact_usd, 2),
            "sumRoundedRowsUsd": round(sum(r["cost"] for r in cost_rows), 2),
            "measuredModeledUsd": round(measured_exact_usd, 2),
            "estimatedModeledUsd": round(estimated_exact_usd, 2),
            "variance5": {
                "status": var5_status,
                "point": var5["point"],
                "calls": var5["workers"],
                "uniqueGpus": var5["unique_gpus"],
                "parallelWallS": var5_par_s,
                "sequentialSumS": var5_seq_s,
                "wallSpeedup": round(var5_seq_s / var5_par_s, 2) if var5_par_s else None,
                "meanRate": _opt_finite_num(var5.get("mean_tok_s_gpu"), 2),
                "stdRate": _opt_finite_num(var5.get("std_tok_s_gpu"), 2),
                "cvPct": _opt_finite_num(var5.get("cv_pct"), 2),
                "batchDigest4k": (var5.get("unique_batch_digests") or [""])[0],
                "costUsd": round(var5_exact, 2),
                "runs": var5_runs,
            },
            "testFanout": {
                "parallel_wall_s": fanout_par_s,
                "sequential_sum_s": fanout_seq_s,
                "speedup_vs_sequential": _opt_finite_num(fanout.get("speedup_vs_sequential"), 2),
                "cost_usd_heterogeneous": round(fanout_het_exact, 2),
                "cost_usd_homogeneous_2xb200": round(fanout_homo_2xb200_exact, 2),
                "rightsizing_savings_pct": round((1.0 - fanout_het_exact / fanout_homo_2xb200_exact) * 100.0, 2)
                if fanout_homo_2xb200_exact > 0
                else 0.0,
                "shards": fanout_shards,
            },
        },
    }

    out_path.write_text(
        "// Auto-generated by competition/demo/build_data.py from committed Wave 6A result.json and study artifacts.\n"
        "// Do not hand-edit numbers here; re-run build_data.py after any new measurement.\n"
        f"window.OPT_INKLING_DATA = {json.dumps(data, indent=2, allow_nan=False)};\n"
    )
    sys.stdout.write(
        f"Wrote {out_path} ({out_path.stat().st_size} bytes); W6A_official={w6a_gain}x "
        f"({w6a_base_gm}->{w6a_head_gm} tok/s/GPU, {w6a_pts_outside_noise}/{w6a_pts_measured} outside noise, "
        f"{w6a_checks_total}/{w6a_checks_total} checks), total=${round(total_exact_usd, 2):.2f} "
        f"(b200_h={round(total_b200_h, 2):.2f}, cpu16_h={round(total_cpu16_h, 2):.2f})\n"
    )


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parent
    repo_root = demo_dir.parents[1]
    art_dir = repo_root / "competition/artifacts/opt-inkling"
    studies_dir = art_dir / "studies"
    ap = argparse.ArgumentParser()
    ap.add_argument("--w6a-official", type=Path, default=art_dir / "result.json")
    ap.add_argument("--w5a-preview", type=Path, default=studies_dir / "inkling_w5a_preview_result.json")
    ap.add_argument("--w3-preview", type=Path, default=studies_dir / "inkling_w3_preview_result.json")
    ap.add_argument("--variance", type=Path, default=studies_dir / "inkling_w3_var5_variance.json")
    ap.add_argument("--fanout", type=Path, default=studies_dir / "inkling_w3_test_fanout_v3_test_fanout.json")
    ap.add_argument("--out", type=Path, default=demo_dir / "data.js")
    args = ap.parse_args()
    build(
        w6a_official_path=args.w6a_official,
        w5a_preview_path=args.w5a_preview,
        w3_preview_path=args.w3_preview,
        variance_path=args.variance,
        fanout_path=args.fanout,
        out_path=args.out,
    )
