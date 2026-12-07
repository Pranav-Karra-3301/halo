#!/usr/bin/env python3
"""Generate competition/demo/data.js directly from raw benchmark and Modal JSON artifacts.

This keeps the interactive demo explorer strictly bound to committed repo artifacts with paired same-job
denominators, exact commit SHAs, raw time-to-window timings, three independent series (Wave 2 official,
Wave 3 preview, Wave 3 official), and full-precision Modal list-rate calculations.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

_FULL_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Modal published per-second list rates verified on https://modal.com/pricing on 2026-12-07.
RATE_B200_S = 0.002081
RATE_CPU_S = 0.0000131
RATE_RAM_GIB_S = 0.00000222

HOURLY_B200_1 = (RATE_B200_S + 16 * RATE_CPU_S + 128 * RATE_RAM_GIB_S) * 3600.0
HOURLY_B200_2 = 2.0 * HOURLY_B200_1
HOURLY_CPU16 = (16 * RATE_CPU_S + 64 * RATE_RAM_GIB_S) * 3600.0
MODAL_CREDIT_USD = 200.0


def _r(val: float | None, digits: int = 1) -> float | None:
    return None if val is None else round(float(val), digits)


def _cv_pct(vals: list[float] | None) -> float | None:
    if not vals or len(vals) < 2:
        return None
    m = statistics.mean(vals)
    return round(statistics.stdev(vals) / m * 100.0, 2) if m > 0 else None


def _geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _changed_kit_files(result: dict) -> list[str]:
    """Mirror ``scripts/benchmarks/reference/judging.py:changed_kit_files``."""
    kit = result.get("kit")
    if not isinstance(kit, dict) or not kit:
        return ["<missing kit hashes>"]
    return [
        path
        for path, sha in kit.items()
        if not isinstance(sha, dict) or "base" not in sha or "head" not in sha or sha["head"] != sha["base"]
    ]


def _result_block_problems(result: dict) -> list[str]:
    """Mirror ``scripts/benchmarks/reference/judging.py:result_block_problems``."""
    verdict = result.get("verdict") or {}
    problems = [f"a check failed: {failure}" for failure in (verdict.get("failed") or [])]
    if not verdict.get("points_measured"):
        problems.append("no point fits on both sides, so there is no gain")
    missing = result.get("points_missing")
    if missing is None:
        problems.append("missing points_missing field")
    elif missing:
        problems.append(f"--points left out {', '.join(missing)}")
    extra = result.get("points_outside_row")
    if extra is None:
        problems.append("missing points_outside_row field")
    elif extra:
        problems.append(f"--points added {', '.join(extra)}, which the row does not have")
    if changed := _changed_kit_files(result):
        problems.append(f"the kit differs from the base commit's copy in {', '.join(changed)}")
    return problems


def _validate_official_result(
    w3o: dict,
    w2: dict,
    *,
    expected_head_sha: str,
    runner_json_path: Path | None,
    local_compare_provenance: bool,
) -> dict:
    """Enforce Halo's kit result-block eligibility, workload/SHA binding, and scored runner provenance."""
    if not _FULL_SHA_RE.match(expected_head_sha):
        raise ValueError(f"--head-sha must be a full 40-hex commit SHA (got {expected_head_sha!r}).")
    for field in ("row", "base_commit", "model", "gpu_name"):
        if w3o.get(field) != w2.get(field):
            raise ValueError(f"--w3-official {field}={w3o.get(field)!r} does not match Wave 2 {w2.get(field)!r}.")
    if problems := _result_block_problems(w3o):
        raise ValueError("--w3-official is not kit-eligible for a result block: " + "; ".join(problems))
    verdict = w3o.get("verdict") or {}
    if verdict.get("pass") is not True:
        raise ValueError("--w3-official requires verdict.pass == true.")
    if verdict.get("preview"):
        raise ValueError("--w3-official cannot be a preview result.")
    repeats = int(w3o.get("repeats") or 0)
    if repeats < 3:
        raise ValueError(f"--w3-official requires repeats >= 3 (got {repeats}).")
    head = w3o.get("head") or {}
    if head.get("modified") is not False:
        raise ValueError("--w3-official requires head.modified == false.")
    if w3o.get("head_changed_during_run") is True:
        raise ValueError("--w3-official requires head_changed_during_run == false.")
    if w3o.get("kit_modified") is not False:
        raise ValueError("--w3-official requires kit_modified == false.")
    w3_sha = str(head.get("commit") or "")
    w2_sha = str((w2.get("head") or {}).get("commit") or "")
    if not _FULL_SHA_RE.match(w3_sha):
        raise ValueError(f"--w3-official head.commit must be a 40-hex SHA (got {w3_sha!r}).")
    if w3_sha == w2_sha:
        raise ValueError(f"--w3-official head.commit {w3_sha!r} duplicates Wave 2 official ({w2_sha!r}).")
    if w3_sha != expected_head_sha:
        raise ValueError(
            f"--w3-official head.commit {w3_sha!r} does not match expected --head-sha {expected_head_sha!r}."
        )

    w2_logical_keys = [rp["key"] for rp in (w2.get("row_points") or [])]
    w3_row_points = w3o.get("row_points") or []
    w3_logical_keys = [rp["key"] for rp in w3_row_points]
    if w3_logical_keys != w2_logical_keys:
        raise ValueError(
            f"--w3-official row_points {w3_logical_keys!r} do not match required logical row {w2_logical_keys!r}."
        )
    by_key = {pt["key"]: pt for pt in (w3o.get("points") or [])}
    for rp in w3_row_points:
        measured = rp.get("measured")
        if measured not in by_key:
            raise ValueError(f"--w3-official row_point {rp['key']!r} references missing measured point {measured!r}.")

    for pt in by_key.values():
        if pt.get("fit_problems"):
            raise ValueError(f"--w3-official point {pt['key']!r} has fit_problems: {pt['fit_problems']!r}.")
        if pt.get("base_fits") and pt.get("head_fits", pt.get("head_rate") is not None):
            checks = pt.get("checks")
            if not isinstance(checks, dict) or not checks:
                raise ValueError(f"--w3-official common-fit point {pt['key']!r} is missing its checks dict.")
            failed_checks = [k for k, v in checks.items() if not isinstance(v, dict) or v.get("pass") is not True]
            if failed_checks:
                raise ValueError(f"--w3-official point {pt['key']!r} has failing check(s): {failed_checks}.")

    if runner_json_path is not None:
        if not runner_json_path.is_file():
            raise FileNotFoundError(f"--w3-runner-json not found: {runner_json_path}")
        meta = json.loads(runner_json_path.read_text())
        if meta.get("action") != "compare" or meta.get("status") != "ok":
            raise ValueError(
                f"runner.json must record action='compare' and status='ok' "
                f"(got action={meta.get('action')!r}, status={meta.get('status')!r})."
            )
        if meta.get("diagnostic") is True or meta.get("cross_container_resume") is True:
            raise ValueError(
                "runner.json marks a diagnostic/cross-container resume run, not a scored single-host run."
            )
        if meta.get("fresh_result") is not True:
            raise ValueError("runner.json requires fresh_result == true.")
        if meta.get("delivery_mode") not in ("bundle", "repo"):
            raise ValueError(
                f"runner.json delivery_mode={meta.get('delivery_mode')!r} is not clean ('bundle'/'repo')."
            )
        if meta.get("head_sha") != expected_head_sha:
            raise ValueError(
                f"runner.json head_sha={meta.get('head_sha')!r} does not match expected {expected_head_sha!r}."
            )
        if meta.get("base_commit") != w2.get("base_commit") or meta.get("row_id") != w2.get("row"):
            raise ValueError("runner.json base_commit or row_id does not match the Wave 2 reference row.")
        return {
            "source": "modal_runner_json",
            "deliveryMode": meta["delivery_mode"],
            "modalTaskId": meta.get("modal_task_id", ""),
            "runnerSha256": meta.get("runner_sha256", ""),
        }
    if local_compare_provenance:
        return {"source": "local_compare", "deliveryMode": "local_clean_checkout"}
    raise ValueError(
        "--w3-official requires scored-run provenance: provide --w3-runner-json (or a sibling runner.json from "
        "modal_bench.py), or pass --local-compare-provenance for a direct single-node compare.py run."
    )


def _row_point_roles(result: dict | None) -> tuple[set[str], set[str]]:
    """Return ``(max_keys, fixed_keys)`` derived strictly from this series's own ``row_points``."""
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


def _series_entry(pt: dict | None, *, status: str, is_max: bool, is_fixed: bool) -> dict:
    if pt is None:
        return {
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
            "checksPassed": None,
            "checksTotal": None,
            "withinNoise": None,
            "isMax": False,
            "isFixed": False,
            "status": "unmeasured",
        }
    checks = pt.get("checks")
    if isinstance(checks, dict) and checks:
        checks_passed = sum(1 for v in checks.values() if isinstance(v, dict) and v.get("pass") is True)
        checks_total = len(checks)
    else:
        checks_passed = None
        checks_total = None
    return {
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
    w2_official_path: Path,
    w3_preview_path: Path,
    w3_official_path: Path | None,
    w3_runner_json_path: Path | None,
    local_compare_provenance: bool,
    variance_path: Path,
    fanout_path: Path,
    out_path: Path,
    current_head_sha: str,
) -> None:
    w2 = json.loads(w2_official_path.read_text())
    w3p = json.loads(w3_preview_path.read_text())
    w3o = None
    w3o_provenance = None
    if w3_official_path is not None:
        if not w3_official_path.is_file():
            raise FileNotFoundError(f"--w3-official file not found: {w3_official_path}")
        resolved_runner = w3_runner_json_path
        if resolved_runner is None and not local_compare_provenance:
            sibling = w3_official_path.parent / "runner.json"
            if sibling.is_file():
                resolved_runner = sibling
        w3o = json.loads(w3_official_path.read_text())
        w3o_provenance = _validate_official_result(
            w3o,
            w2,
            expected_head_sha=current_head_sha,
            runner_json_path=resolved_runner,
            local_compare_provenance=local_compare_provenance,
        )
    var5 = json.loads(variance_path.read_text())
    fanout = json.loads(fanout_path.read_text())

    w2_by_key = {pt["key"]: pt for pt in w2["points"]}
    w3p_by_key = {pt["key"]: pt for pt in w3p["points"]}
    w3o_by_key = {pt["key"]: pt for pt in w3o["points"]} if w3o else {}
    w2_max, w2_fixed = _row_point_roles(w2)
    w3p_max, w3p_fixed = _row_point_roles(w3p)
    w3o_max, w3o_fixed = _row_point_roles(w3o)

    w2_base_rates = [pt["base_rate"] for pt in w2["points"] if pt.get("base_fits") and pt.get("base_rate")]
    w2_head_rates = [pt["head_rate"] for pt in w2["points"] if pt.get("base_fits") and pt.get("head_rate")]
    w2_base_gm = round(_geomean(w2_base_rates), 1)
    w2_head_gm = round(_geomean(w2_head_rates), 1)
    w2_gain = round(float(w2["verdict"]["gain"]), 4)
    w2_pts_measured = int(w2["verdict"]["points_measured"])
    w2_pts_outside_noise = int(w2["verdict"]["points_outside_noise"])
    w2_checks_total = _series_check_total(w2)

    w3o_ready = w3o is not None
    if w3o_ready:
        assert w3o is not None
        w3o_base_rates = [pt["base_rate"] for pt in w3o["points"] if pt.get("base_fits") and pt.get("base_rate")]
        w3o_head_rates = [pt["head_rate"] for pt in w3o["points"] if pt.get("base_fits") and pt.get("head_rate")]
        w3o_base_gm = round(_geomean(w3o_base_rates), 1)
        w3o_head_gm = round(_geomean(w3o_head_rates), 1)
        w3o_raw_gm_ratio = round(_geomean(w3o_head_rates) / _geomean(w3o_base_rates), 4)
        w3o_gain = round(float(w3o["verdict"]["gain"]), 4)
        w3o_commit = str(w3o["head"]["commit"])
        w3o_repeats = int(w3o["repeats"])
        w3o_pts_measured = int(w3o["verdict"]["points_measured"])
        w3o_pts_outside_noise = int(w3o["verdict"]["points_outside_noise"])
        w3o_checks_total = _series_check_total(w3o)
    else:
        w3o_base_gm = None
        w3o_head_gm = None
        w3o_raw_gm_ratio = None
        w3o_gain = None
        w3o_commit = None
        w3o_repeats = None
        w3o_pts_measured = None
        w3o_pts_outside_noise = None
        w3o_checks_total = None

    # Build the sorted union of point keys across all three independent series so new max-batch shapes never vanish.
    all_keys = sorted(
        set(w2_by_key) | set(w3p_by_key) | set(w3o_by_key),
        key=lambda k: (int(k.split("x")[0]), int(k.split("x")[1])),
    )
    points = []
    for key in all_keys:
        seq_str, batch_str = key.split("x")
        seq, batch = int(seq_str), int(batch_str)
        label = f"{seq // 1024}k x {batch}" + (" (max)" if batch > 1 else "")
        points.append(
            {
                "id": key,
                "label": label,
                "seq": seq,
                "batch": batch,
                "w2": _series_entry(
                    w2_by_key.get(key), status="official", is_max=key in w2_max, is_fixed=key in w2_fixed
                ),
                "w3Preview": _series_entry(
                    w3p_by_key.get(key), status="preview", is_max=key in w3p_max, is_fixed=key in w3p_fixed
                ),
                "w3Official": _series_entry(
                    w3o_by_key.get(key), status="official", is_max=key in w3o_max, is_fixed=key in w3o_fixed
                ),
            }
        )

    # Recompute exact Modal fan-out and variance costs from 2026-12-07 published list rates at full precision.
    hw_map = {"cpu16": HOURLY_CPU16, "b200x1": HOURLY_B200_1, "b200x2": HOURLY_B200_2}
    fanout_shards = []
    fanout_het_exact = 0.0
    fanout_cpu_h = 0.0
    fanout_b200_h = 0.0
    for sh in fanout["shards"]:
        w = float(sh["wall_s"])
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
    fanout_het_usd = round(fanout_het_exact, 2)
    fanout_homo_2xb200_exact = float(fanout["sequential_sum_s"]) / 3600.0 * HOURLY_B200_2
    fanout_homo_2xb200_usd = round(fanout_homo_2xb200_exact, 2)
    var5_exact = float(var5["sequential_sum_s"]) / 3600.0 * HOURLY_B200_1
    var5_usd = round(var5_exact, 2)

    w2_wall = float(w2["wall_seconds"])
    w3p_wall = float(w3p["wall_seconds"])
    interrupted_w3_wall = 2577.0  # 42m57s before space-1 hit spend cap
    # Recorded warm run.command check in competition/SUBMISSION.md: 135.8s base + 88.7s head = 224.5s.
    warm_smoke_wall = 135.8 + 88.7

    raw_cost_rows = [
        (
            "Official 3-repeat 12-pt sweep (Wave 2, 2caff3b5)",
            "1x B200",
            f"{w2_wall:,.1f} s",
            w2_wall / 3600.0,
            0.0,
            w2_wall / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "Interrupted Wave 3 3-repeat sweep (paused on space-1 cap)",
            "1x B200",
            f"{interrupted_w3_wall:,.1f} s",
            interrupted_w3_wall / 3600.0,
            0.0,
            interrupted_w3_wall / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "5-point 1-repeat preview (Wave 3 dirty snapshot, b7383ab2)",
            "1x B200",
            f"{w3p_wall:,.1f} s",
            w3p_wall / 3600.0,
            0.0,
            w3p_wall / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "Recorded warm run.command pair (4096x1: 135.8s base + 88.7s head)",
            "1x B200",
            f"{warm_smoke_wall:,.1f} s",
            warm_smoke_wall / 3600.0,
            0.0,
            warm_smoke_wall / 3600.0 * HOURLY_B200_1,
            "measured",
        ),
        (
            "5-call .spawn() variance study (4096x1, e5c8bcf5)",
            "5 calls (4 B200 UUIDs)",
            f"{var5['parallel_wall_s']:.1f} s wall ({var5['sequential_sum_s']:.1f} s sum)",
            float(var5["sequential_sum_s"]) / 3600.0,
            0.0,
            var5_exact,
            "measured",
        ),
        (
            "5-shard .spawn() verification fan-out (e5c8bcf5)",
            "2xCPU16 + 2x(1xB200) + 1x(2xB200)",
            f"{fanout['parallel_wall_s']:.1f} s wall ({fanout['sequential_sum_s']:.1f} s sum)",
            fanout_b200_h,
            fanout_cpu_h,
            fanout_het_exact,
            "measured",
        ),
        (
            "Prior profiling, ablations & single-GPU dev suites (separate from fan-out)",
            "1x B200",
            "~1.80 h",
            1.80,
            0.0,
            1.80 * HOURLY_B200_1,
            "estimated",
        ),
        (
            "Prior 2x B200 EP=2/ETP=2 & frozen-bank dev runs (separate from fan-out)",
            "2x B200",
            "~0.25 h",
            0.50,
            0.0,
            0.25 * HOURLY_B200_2,
            "estimated",
        ),
        (
            "Prior CPU16 unit, data prep & convention dev runs (separate from fan-out)",
            "CPU16",
            "~1.50 h",
            0.0,
            1.50,
            1.50 * HOURLY_CPU16,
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
            hrs_str = f"{c_h:.2f} CPU16 + {b_h:.2f} B200-h"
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

    var5_runs = []
    for r in var5["runs"]:
        rr = r.get("reference_result") or {}
        var5_runs.append(
            {
                "worker": r["worker"],
                "gpu": r["gpu"].split(",")[1].strip() if "," in r["gpu"] else r["gpu"],
                "rate": round(float(r["rate_tok_s_gpu"]), 1),
                "peakGib": round(float(rr.get("peak_mem_allocated_gib") or r.get("peak_allocated_gib") or 0.0), 2),
                "step1Loss": round(float(r["step1_loss"]), 5),
                "lastLoss": round(float(rr.get("last_loss", 0.0)), 5),
                "wallS": round(float(r["wall_s"]), 2),
                "timeToFirstStepS": round(float(rr.get("time_to_first_step_s", 0.0)), 1),
            }
        )

    # Illustrative blend (not a floor): substituting the 4 paired preview ratios into Wave 2's 9 common-fit ratios.
    w2_four = [w2_by_key[k]["speedup"] for k in ("1024x1", "1024x16", "4096x7", "16384x1")]
    w3p_four = [w3p_by_key[k]["speedup"] for k in ("1024x1", "1024x16", "4096x7", "16384x1")]
    blend_nine = [
        w3p_by_key[pt["key"]]["speedup"] if pt["key"] in w3p_by_key else pt["speedup"]
        for pt in w2["points"]
        if pt.get("base_fits") and pt.get("speedup")
    ]

    data = {
        "meta": {
            "teamLead": "@Pranav-Karra-3301",
            "track": "opt-inkling",
            "partnerTrack": "modal",
            "category": "sft-step-time",
            "rowId": w2["row"],
            "hardware": "1x NVIDIA B200 (178.4 GiB)",
            "modelId": w2["model"],
            "modelRevision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            "baseCommit": w2["base_commit"],
            "wave2Commit": w2["head"]["commit"],
            "wave3PreviewCommit": w3p["head"]["commit"],
            "wave3PreviewCommitNote": "Synthetic dirty-mode commit created by modal_bench.py prior to e5c8bcf5 (not in git history).",
            "wave3HeadCommit": current_head_sha,
            "wave3OfficialCommit": w3o_commit,
            "wave3OfficialRepeats": w3o_repeats,
            "wave3OfficialProvenance": w3o_provenance,
            "dataset": "HuggingFaceH4/ultrachat_200k (train_sft, rev 8049631c)",
            "dataSha256": w2["data_sha256"],
            "batchDigest4k": var5["unique_batch_digests"][0],
            "wave3OfficialReady": w3o_ready,
            "headline": {
                "w2BaseGeomean": w2_base_gm,
                "w2HeadGeomean": w2_head_gm,
                "w2Gain": w2_gain,
                "w2PointsMeasured": w2_pts_measured,
                "w2PointsOutsideNoise": w2_pts_outside_noise,
                "w2ChecksTotal": w2_checks_total,
                "w2FourPtGeomean": round(_geomean(w2_four), 3),
                "w2PeakSpeedup": round(max(pt["speedup"] for pt in w2["points"] if pt.get("speedup")), 3),
                "w2PeakThroughput": round(max(pt["head_rate"] for pt in w2["points"] if pt.get("head_rate")), 1),
                "w2Vram4k7Base": _r(w2_by_key["4096x7"]["base_peak_allocated_gib"]),
                "w2Vram4k7Head": _r(w2_by_key["4096x7"]["head_peak_allocated_gib"]),
                "w2Seq32kHead": _r(w2_by_key["32768x1"]["head_rate"]),
                "w2Seq32kGib": _r(w2_by_key["32768x1"]["head_peak_allocated_gib"]),
                "w3PreviewRawGain4pt": round(float(w3p["verdict"]["preview_raw_gain"]), 3),
                "w3PreviewIllustrativeBlend9pt": round(_geomean(blend_nine), 3),
                "w3PreviewPeakThroughput": round(
                    max(pt["head_rate"] for pt in w3p["points"] if pt.get("head_rate")), 1
                ),
                "w3PreviewPeakSpeedup": round(max(pt["speedup"] for pt in w3p["points"] if pt.get("speedup")), 3),
                "w3PreviewSeq32kHead": _r(w3p_by_key["32768x1"]["head_rate"]),
                "w3PreviewSeq32kGib": _r(w3p_by_key["32768x1"]["head_peak_allocated_gib"]),
                "w3OfficialBaseGeomean": w3o_base_gm,
                "w3OfficialHeadGeomean": w3o_head_gm,
                "w3OfficialRawGeomeanRatio": w3o_raw_gm_ratio,
                "w3OfficialGain": w3o_gain,
                "w3OfficialPointsMeasured": w3o_pts_measured,
                "w3OfficialPointsOutsideNoise": w3o_pts_outside_noise,
                "w3OfficialChecksTotal": w3o_checks_total,
                "w3FourPtPreviewGeomean": round(_geomean(w3p_four), 3),
            },
        },
        "points": points,
        "architectureStages": [
            {
                "id": "attn_res",
                "name": "Block & Message Attention Residuals",
                "file": "halo/kernels/attention_residual.py",
                "impact": "13.7 ms -> 2.1 ms (6.5x) | 7.73 -> 0.99 GiB (standalone 8k benchmark)",
                "prScope": "PR 1: Standalone residual kernel",
                "sensitive": "No",
                "summary": "Replaces eager fp32 stacks and batched matmuls over accumulated block states with a 1D Triton kernel reading bf16 block_states and fp32 partial_block_states directly, saving only [N, 3, M] softmax stats.",
                "verification": "test_inkling2_block_residual.py (1-query, 3-query, strided message residuals; bounded fp32/bf16 parity against upstream).",
            },
            {
                "id": "short_conv",
                "name": "K=4 Static & Dynamic Short Convolutions",
                "file": "halo/kernels/short_convolution.py",
                "impact": "Disabling slows 4k x 7 by +838.7 ms (+29.3%)",
                "prScope": "PR 2: Token-major K=4 convs (unpacked + packed)",
                "sensitive": "No",
                "summary": "Runs causal K=4 depthwise convolutions directly on token-major [B, L, C] tensors with no transposes, fp32 input copies, or 4x unfold buffers, accumulating in fp32 rather than double-rounded bf16 conv1d. Packed fallbacks select valid taps via torch.where (immune to 0*Inf=NaN) and refuse explicit seq_idx or hooked/sharded weights.",
                "verification": "Bit-exact cross-document isolation on packed bf16 rows in the 95-token unit test (plus Inf-poison fallback regressions and a 64k forward/backward smoke check); finite grads on static, dynamic, and input weights.",
            },
            {
                "id": "l2_clip",
                "name": "Fused L2Clip, LogScale & Unweighted RMSNorm",
                "file": "halo/kernels/l2_clip.py",
                "impact": "Disabling slows 4k x 7 by +357.8 ms (+12.5%)",
                "prScope": "PR 3: Projection norms fused with BHLD transpose",
                "sensitive": "No",
                "summary": "Fuses Q/K/relative L2 clipping, version-checked (inference-mode safe) positional log-scaling, and V unweighted RMSNorm directly with the [B, L, H, D] -> [B, H, L, D] transpose. Also transposes compact d_rel=16 states before @ proj for contiguous position_bias.",
                "verification": "Direct kernel vs reference parity including trainable scale gradients (wsf.grad / scf.grad), exact equality boundary, and sub-epsilon derivative.",
            },
            {
                "id": "flex_fa4",
                "name": "Batched Flex + Near/Far FA4 + 2D Tiled Sinks",
                "file": "halo/models/attention/inkling2_relative_flex.py + attention_sink.py",
                "impact": "Microbenchmarked 16k full attn 4.70x | 4k x 7 full 1.95x | sliding 1.33x",
                "prScope": "PR 4: Relative attention + Blackwell FA4 split",
                "sensitive": "No",
                "summary": "Batches unpadded rows with B=None broadcast masks, uses a branch-free in-window score_mod on sliding layers, splits non-deterministic Blackwell SM100+ full-attention rows (head_dim in {64, 128}, length > rel_extent) into Near Flex + Far FA4, and merges near, far, and sinks in a 1D-grid fp32 softmax epilogue (no grid-Y cap). Shares tensor_memo.cached_on_tensor (inference-mode safe) and layout.positions_restart.",
                "verification": "Historical fp32-softmax oracle relative L2 error half of eager (4.56e-3 vs 8.36e-3); Wave 3.3 upgrades to pure fp64 softmax, required SM100+ FA4 positive/veto dispatch assertions, and ordinary-tensor inference-to-training regressions (pending GPU re-run).",
            },
            {
                "id": "gates",
                "name": "MessageGate, GatedOutput & Mixed-Precision Adds",
                "file": "halo/kernels/inkling2_gates.py",
                "impact": "Disabling gates +23.8% | norm/add +3.4% on 4k x 7",
                "prScope": "PR 5: Fused decoder elementwise ops",
                "sensitive": "No",
                "summary": "Fuses sigmoid*attn_out, dual RMSNorm+cat, tanh message mixing, weighted RMSNorm+bf16 cast, and fp32/bf16 residual adds inside upstream-parameter-guarded decoder forwards while leaving every linear projection module intact for PEFT and FSDP2 hooks.",
                "verification": "Independent unpatched upstream decoder-layer parity test across all 6 Inkling 2 / Loop classes (outputs, input grads, and parameter grads, pending GPU re-run); zero torch.distributed imports in halo/models/ (100% acyclic layer graph).",
            },
            {
                "id": "moe_glu",
                "name": "Softcapped SwiGLU & Frozen Grouped-GEMM Saves",
                "file": "halo/kernels/fused_glu.py + grouped_mm.py",
                "impact": "Fuses Inkling 2 MoE SwiGLU on EP/grouped-MM path; skips frozen x saves (not timed separately on 1-GPU LoRA)",
                "prScope": "PR 6: GluCombine.softcapped_silu + save guard",
                "sensitive": "halo/kernels/fused_glu.py, halo/distributed/expert_parallel/families/inkling2.py",
                "summary": "Adds GluCombine.softcapped_silu preserving Inkling 2's 4.0/25.0 caps with raw gate input to sigmoid in fp32 (HALO_FUSED_GLU=0 falls back to eager). Skips saving grouped_mm x when bf16 expert weights are frozen.",
                "verification": "test_fused_glu.py, 2xB200 EP=2 & ETP=2 parity, and synthetic EP2 Small/Mini NVFP4+MXFP8 lazy-load fixture PASS on reported e5c8bcf5 fan-out (Wave 3.3 c233a1d1 re-run pending space-1).",
            },
            {
                "id": "frozen_ce",
                "name": "Compacted Frozen-Head Chunked CE + Token Entropy",
                "file": "halo/kernels/frozen_head_loss.py + halo/trainers/sft.py",
                "impact": "Combined stack cuts 4k x 7 VRAM 171.5 -> 90.3/90.7 GiB & unlocks 32k; compaction saves 42.3 ms (+1.5%)",
                "prScope": "PR 7: Trainer frozen-head chunked CE",
                "sensitive": "halo/trainers/sft.py, halo/trainers/hidden_state_forward.py",
                "summary": "Automatically activates under use_liger_kernel=true when Liger lce_forward is inactive on a frozen plain nn.Linear head (logs activation once on first non-empty chunked step, logs once on miss/fallback, opts out via liger_kernel_config.fused_linear_cross_entropy=false). Compacts ignored targets before 200k GEMMs, writes dHidden in-place, preserves bf16 autocast casting semantics while rejecting fp16 autocast on both bf16 and fp32 operands, handles leading -inf tiles, and computes shifted-logit Shannon entropy.",
                "verification": "200,058-vocab scaled+accum dHidden vs fp32: 4.56e-3 vs base 4.40e-3; shifted entropy free of large-offset cancellation; Wave 3.3 adds shared-param unequal-microbatch, fp16-autocast rejection, and leading -inf tile tests (pending GPU re-run).",
            },
        ],
        # Every profile bar shows strictly CUDA kernel time (ms) so all 4 shapes share one apples-to-apples unit;
        # wallMs is shown alongside CUDA time in the panel header.
        "profiles": {
            "1024x1": {
                "label": "1k x 1 (1,024 tokens, Wave 2 B200 CUDA trace; +92.3 ms CPU launch/ckpt overhead in wall)",
                "cudaMs": 193.7,
                "wallMs": 286.0,
                "slices": [
                    {"name": "ep.expert_compute (48 MoE calls)", "ms": 69.4, "color": "#2563EB"},
                    {"name": "aten::mm (4,130 linear projections)", "ms": 36.9, "color": "#0EA5E9"},
                    {"name": "FlexAttention total (40 sliding + 8 full)", "ms": 33.0, "color": "#6366F1"},
                    {"name": "Decoder fused kernels + sinks + CE", "ms": 54.4, "color": "#10B981"},
                ],
            },
            "1024x16": {
                "label": "1k x 16 (16,384 tokens, Wave 2 B200 CUDA trace)",
                "cudaMs": 1512.0,
                "wallMs": 1531.8,
                "slices": [
                    {
                        "name": "FlexAttention total (targeted by W3 contiguous bias + in-window)",
                        "ms": 363.6,
                        "color": "#6366F1",
                    },
                    {"name": "aten::mm (attention + message projections)", "ms": 276.8, "color": "#0EA5E9"},
                    {"name": "ep.expert_compute (grouped MoE GEMMs)", "ms": 234.4, "color": "#2563EB"},
                    {"name": "lm_head 200k CE GEMMs (targeted by W3 compaction)", "ms": 97.4, "color": "#F59E0B"},
                    {"name": "attention_sink + decoder kernels + residuals", "ms": 539.8, "color": "#10B981"},
                ],
            },
            "4096x7": {
                "label": "4k x 7 (28,672 tokens, Wave 2 B200 CUDA trace)",
                "cudaMs": 2825.0,
                "wallMs": 2831.1,
                "slices": [
                    {
                        "name": "FlexAttention total (targeted by W3 Near+Far FA4 + in-window)",
                        "ms": 855.8,
                        "color": "#6366F1",
                    },
                    {"name": "aten::mm (linear projections)", "ms": 473.4, "color": "#0EA5E9"},
                    {"name": "ep.expert_compute (grouped MoE GEMMs)", "ms": 398.1, "color": "#2563EB"},
                    {
                        "name": "lm_head 200k CE GEMMs (42.3 ms saved by W3 compaction)",
                        "ms": 170.1,
                        "color": "#F59E0B",
                    },
                    {"name": "Strided bias copies + sink epilogue (targeted in W3)", "ms": 170.6, "color": "#EC4899"},
                    {"name": "Short conv, L2 clip, gates, residuals", "ms": 757.0, "color": "#10B981"},
                ],
            },
            "16384x1": {
                "label": "16k x 1 (16,384 tokens, Wave 2 B200 CUDA trace)",
                "cudaMs": 2051.0,
                "wallMs": 2080.0,
                "slices": [
                    {
                        "name": "FlexAttention total (44.0% of Wave 2 CUDA time across all 48 attention calls)",
                        "ms": 902.9,
                        "color": "#6366F1",
                    },
                    {"name": "aten::mm (linear projections)", "ms": 276.4, "color": "#0EA5E9"},
                    {"name": "ep.expert_compute (grouped MoE GEMMs)", "ms": 234.7, "color": "#2563EB"},
                    {"name": "lm_head 200k CE GEMMs", "ms": 97.2, "color": "#F59E0B"},
                    {"name": "Decoder kernels + sinks + residuals", "ms": 539.8, "color": "#10B981"},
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
                "id": "base_eager",
                "label": "Base (4a6c0a60) Eager Attention",
                "loss": 1.29115,
                "gradNorm": 0.5341,
                "deltaLabel": "reference",
                "routeExact": "100.00%",
                "routeOverlap": "100.00%",
                "cosLabel": "vs eager",
                "gradCos": 1.0000,
                "updCos": 1.0000,
                "verdict": "Unmodified Halo eager attention on released Inkling-2-Mini (s1024, step 1, 773 supervised tokens, identical LoRA init; FA4 is ineligible at L=1,024).",
            },
            {
                "id": "base_flex",
                "label": "Base (4a6c0a60) FlexAttention",
                "loss": 1.27592,
                "gradNorm": 0.7890,
                "deltaLabel": "+47.72% vs eager",
                "routeExact": "81.42%",
                "routeOverlap": "97.26%",
                "cosLabel": "vs eager",
                "gradCos": 0.5968,
                "updCos": 0.4930,
                "verdict": "Stock Halo FlexAttention shifts step-1 grad_norm +47.7% from stock eager and yields 0.493 AdamW update cosine in this single-batch probe, coinciding with narrow-margin top-8 routing flips (median flipped margin 3.36e-3 vs 9.28e-3 overall).",
            },
            {
                "id": "head_full",
                "label": "Wave 3 (e5c8bcf5) vs Eager & Base Flex",
                "loss": 1.28386,
                "gradNorm": 0.5369,
                "deltaLabel": "+0.53% vs eager / -31.94% vs base_flex",
                "routeExact": "82.33% eager / 82.45% base_flex",
                "routeOverlap": "97.40% eager / 97.41% base_flex",
                "cosLabel": "vs eager",
                "gradCos": 0.8691,
                "updCos": 0.5875,
                "verdict": "Wave 3 lands within +0.53% of stock eager grad_norm (grad_cos 0.869, upd_cos 0.588 vs eager; direct vs base_flex: grad_cos 0.521, upd_cos 0.424). Both comparisons show high single-step routing sensitivity on 1024x1; preview step-10 grad_norm also varied (0.3021 vs 0.4786).",
            },
            {
                "id": "head_no_ce",
                "label": "Wave 3 w/o Frozen-Head CE (vs Wave 3)",
                "loss": 1.28386,
                "gradNorm": 0.5363,
                "deltaLabel": "-0.12% vs W3",
                "routeExact": "100.00% (downstream of routing)",
                "routeOverlap": "100.00%",
                "cosLabel": "vs W3 full",
                "gradCos": 1.0000,
                "updCos": 0.9944,
                "verdict": "Disabling frozen_head_loss.py on this batch changes step-1 loss by 0.000%, grad_norm by -0.12%, and yields 0.9944 AdamW update cosine (1.0000 grad cosine), narrowing attribution away from the head CE kernel.",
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
                "point": var5["point"],
                "calls": var5["workers"],
                "uniqueGpus": var5["unique_gpus"],
                "parallelWallS": var5["parallel_wall_s"],
                "sequentialSumS": var5["sequential_sum_s"],
                "wallSpeedup": round(var5["sequential_sum_s"] / var5["parallel_wall_s"], 2),
                "meanRate": var5["mean_tok_s_gpu"],
                "stdRate": var5["std_tok_s_gpu"],
                "cvPct": round(var5["cv_pct"], 2),
                "costUsd": var5_usd,
                "runs": var5_runs,
            },
            "testFanout": {
                "parallel_wall_s": fanout["parallel_wall_s"],
                "sequential_sum_s": fanout["sequential_sum_s"],
                "speedup_vs_sequential": fanout["speedup_vs_sequential"],
                "cost_usd_heterogeneous": fanout_het_usd,
                "cost_usd_homogeneous_2xb200": fanout_homo_2xb200_usd,
                "rightsizing_savings_pct": round((1.0 - fanout_het_exact / fanout_homo_2xb200_exact) * 100.0, 2),
                "shards": fanout_shards,
            },
        },
    }

    out_path.write_text(
        "// Auto-generated by competition/demo/build_data.py from committed result.json and Modal study artifacts.\n"
        "// Do not hand-edit numbers here; re-run build_data.py after any new measurement.\n"
        f"window.OPT_INKLING_DATA = {json.dumps(data, indent=2)};\n"
    )
    sys.stdout.write(
        f"Wrote {out_path} ({out_path.stat().st_size} bytes); W2={w2_gain}x, W3_official_ready={w3o_ready}, "
        f"total=${round(total_exact_usd, 2):.2f} (measured=${round(measured_exact_usd, 2):.2f}, "
        f"estimated=${round(estimated_exact_usd, 2):.2f}, "
        f"b200_h={round(total_b200_h, 2):.2f}, cpu16_h={round(total_cpu16_h, 2):.2f})\n"
    )


if __name__ == "__main__":
    demo_dir = Path(__file__).resolve().parent
    repo_root = demo_dir.parents[1]
    studies_dir = repo_root / "competition/artifacts/opt-inkling/studies"
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--w2-official",
        type=Path,
        default=repo_root / "competition/artifacts/opt-inkling/result.json",
    )
    ap.add_argument(
        "--w3-preview",
        type=Path,
        default=studies_dir / "inkling_w3_preview_result.json",
        help="Path to Wave 3 preview result.json",
    )
    ap.add_argument("--w3-official", type=Path, default=None, help="Path to Wave 3 official 3-repeat result.json")
    ap.add_argument(
        "--w3-runner-json",
        type=Path,
        default=None,
        help="Path to modal_bench.py runner.json provenance sidecar for --w3-official (auto-checked as sibling if omitted)",
    )
    ap.add_argument(
        "--local-compare-provenance",
        action="store_true",
        help="Allow --w3-official without modal_bench.py runner.json when produced by a direct local compare.py run",
    )
    ap.add_argument(
        "--variance",
        type=Path,
        default=studies_dir / "inkling_w3_var5_variance.json",
        help="Path to modal_bench variance JSON",
    )
    ap.add_argument(
        "--fanout",
        type=Path,
        default=studies_dir / "inkling_w3_test_fanout_v3_test_fanout.json",
        help="Path to modal_bench test_fanout JSON",
    )
    ap.add_argument("--out", type=Path, default=demo_dir / "data.js")
    ap.add_argument("--head-sha", type=str, default="c233a1d1d4b28095e7fdf290107be042e043fc55")
    args = ap.parse_args()
    build(
        w2_official_path=args.w2_official,
        w3_preview_path=args.w3_preview,
        w3_official_path=args.w3_official,
        w3_runner_json_path=args.w3_runner_json,
        local_compare_provenance=args.local_compare_provenance,
        variance_path=args.variance,
        fanout_path=args.fanout,
        out_path=args.out,
        current_head_sha=args.head_sha,
    )
