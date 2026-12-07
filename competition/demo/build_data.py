#!/usr/bin/env python3
"""Generate competition/demo/data.js directly from raw benchmark and Modal JSON artifacts.

This keeps the interactive demo explorer strictly bound to committed repo artifacts with paired same-job
denominators, exact commit SHAs, raw time-to-window timings, three independent series (Wave 2 official,
Wave 3 preview, Wave 3 official), and full-precision Modal list-rate calculations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import posixpath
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


def _r(val: object, digits: int = 1) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected finite numeric value, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"non-finite numeric value {val!r}")
    return round(f, digits)


def _require_int(val: object, label: str) -> int:
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"{label} must be an integer (got {val!r}).")
    return val


def _require_finite_num(val: object, label: str, *, allow_zero: bool = True) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number (got {val!r}).")
    f = float(val)
    if not math.isfinite(f) or (f < 0.0 if allow_zero else f <= 0.0):
        raise ValueError(
            f"{label} must be a finite {'non-negative' if allow_zero else 'positive'} number (got {val!r})."
        )
    return f


def _opt_finite_num(val: object, digits: int, *, strict: bool) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        if strict:
            raise ValueError(f"expected finite numeric value, got {val!r}")
        return None
    f = float(val)
    if not math.isfinite(f):
        if strict:
            raise ValueError(f"non-finite numeric value {val!r}")
        return None
    return round(f, digits)


def _norm_dir(val: object, label: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{label} has missing or blank dir={val!r}.")
    collapsed = re.sub(r"/+", "/", val.strip().replace("\\", "/"))
    norm = posixpath.normpath(collapsed)
    if norm.startswith("//"):
        norm = "/" + norm.lstrip("/")
    if norm in ("", ".", ".."):
        raise ValueError(f"{label} has invalid normalized dir={val!r}.")
    return norm


def _cv_pct(vals: list[float] | None) -> float | None:
    if not vals or len(vals) < 2:
        return None
    m = statistics.mean(vals)
    return round(statistics.stdev(vals) / m * 100.0, 2) if m > 0 else None


def _geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


# Mirror scripts/benchmarks/reference/judging.py:35-82 and launching.py:342 so official validation matches the pinned kit.
_KIT_NOISE_MARGIN = 0.01
_KIT_NOISE_DEVIATIONS = 4
_KIT_MAX_BATCH_PROBES = 6


def _assert_all_finite(obj: object, path: str = "$") -> None:
    """Reject any non-finite float (including overflowed literals like ``1e309``) anywhere in a JSON payload."""
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite numeric value at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def _loads_strict_json(raw: str | bytes) -> dict:
    """Parse JSON while rejecting duplicate object keys, NaN/Infinity constants, and overflowed non-finite floats."""

    def _no_dupes(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON object key {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> None:
        raise ValueError(f"non-standard JSON numeric constant {tok!r}")

    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    parsed = json.loads(text, object_pairs_hook=_no_dupes, parse_constant=_reject_const)
    if not isinstance(parsed, dict):
        raise ValueError("expected top-level JSON object")
    _assert_all_finite(parsed)
    return parsed


def _replay_max_batch_probes(
    probes: list,
    *,
    seq: int,
    max_batch_tokens: int,
    max_probes: int = _KIT_MAX_BATCH_PROBES,
    seen_dirs: set[str] | None = None,
) -> int:
    """Replay ``scripts/benchmarks/reference/launching.py:search_max_batch`` step-by-step against ``probes``,
    raising ``ValueError`` on any truncated, reordered, or extra probe sequence. Returns the exact ``found`` batch."""
    limit = max_batch_tokens // seq
    cursor = 0
    local_dirs = seen_dirs if seen_dirs is not None else set()

    def _consume(expected_batch: int) -> bool:
        nonlocal cursor
        if cursor >= len(probes):
            raise ValueError(
                f"--w3-official max_batch seq={seq} probe sequence truncated before batch={expected_batch}."
            )
        entry = probes[cursor]
        cursor += 1
        if not isinstance(entry, dict) or entry.get("batch") != expected_batch or isinstance(entry.get("batch"), bool):
            raise ValueError(
                f"--w3-official max_batch seq={seq} probe #{cursor} has batch={entry.get('batch') if isinstance(entry, dict) else entry!r}, expected {expected_batch}."
            )
        outcome = entry.get("outcome")
        if outcome not in ("fits", "does not fit", "failed", "timed out"):
            raise ValueError(f"--w3-official max_batch seq={seq} probe #{cursor} has invalid outcome={outcome!r}.")
        pdir = _norm_dir(entry.get("dir"), f"--w3-official max_batch seq={seq} probe #{cursor}")
        if pdir in local_dirs:
            raise ValueError(
                f"--w3-official max_batch seq={seq} probe #{cursor} has duplicate dir={entry.get('dir')!r}."
            )
        local_dirs.add(pdir)
        return outcome == "fits"

    if not _consume(1):
        if cursor != len(probes):
            raise ValueError(
                f"--w3-official max_batch seq={seq} has {len(probes) - cursor} extra probe(s) after batch=1 OOM."
            )
        return 0
    used, low, high = 1, 1, limit + 1
    while low * 2 < high and used < max_probes:
        used += 1
        if _consume(low * 2):
            low *= 2
        else:
            high = low * 2
    while high - low > 1 and used < max_probes:
        used += 1
        middle = (low + high) // 2
        if _consume(middle):
            low = middle
        else:
            high = middle
    if cursor != len(probes):
        raise ValueError(f"--w3-official max_batch seq={seq} has {len(probes) - cursor} extra probe(s).")
    return low


def _is_finite_pos(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and float(val) > 0.0


def _kit_repeat_deviation(base: list[float], head: list[float]) -> float:
    deviations: list[float] = []
    for side in (base, head):
        center = statistics.median(side)
        distances = sorted(abs(value - center) / center for value in side)
        deviations += distances[len(side) % 2 :]
    return statistics.median(deviations)


def _kit_is_within_noise(base: list[float], head: list[float]) -> bool:
    margin = max(_KIT_NOISE_MARGIN, _KIT_NOISE_DEVIATIONS * _kit_repeat_deviation(base, head))
    return abs(statistics.median(head) / statistics.median(base) - 1.0) < margin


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
    if not isinstance(missing, list):
        problems.append("missing or non-list points_missing field")
    elif missing:
        problems.append(f"--points left out {', '.join(str(x) for x in missing)}")
    extra = result.get("points_outside_row")
    if not isinstance(extra, list):
        problems.append("missing or non-list points_outside_row field")
    elif extra:
        problems.append(f"--points added {', '.join(str(x) for x in extra)}, which the row does not have")
    if changed := _changed_kit_files(result):
        problems.append(f"the kit differs from the base commit's copy in {', '.join(changed)}")
    return problems


def _validate_official_result(
    w3o: dict,
    w2: dict,
    *,
    w3o_bytes: bytes,
    expected_head_sha: str,
    runner_json_path: Path | None,
    local_compare_provenance: bool,
) -> dict:
    """Enforce Halo's kit result-block eligibility, pinned workload/kit/shape/repeat/verdict integrity,
    exact SHA consistency, and cryptographic runner.json sidecar provenance."""
    if not _FULL_SHA_RE.match(expected_head_sha):
        raise ValueError(f"--head-sha must be a full 40-hex commit SHA (got {expected_head_sha!r}).")
    for field in (
        "row",
        "base_commit",
        "model",
        "gpu_name",
        "seed",
        "config",
        "data_sha256",
        "steps",
        "method",
        "unit",
    ):
        if w3o.get(field) != w2.get(field):
            raise ValueError(f"--w3-official {field}={w3o.get(field)!r} does not match Wave 2 {w2.get(field)!r}.")
    if problems := _result_block_problems(w3o):
        raise ValueError("--w3-official is not kit-eligible for a result block: " + "; ".join(problems))
    w2_kit = w2.get("kit") or {}
    w3_kit = w3o.get("kit") or {}
    if set(w3_kit.keys()) != set(w2_kit.keys()):
        raise ValueError("--w3-official kit file inventory does not match pinned base kit.")
    for kpath, w2_sha in w2_kit.items():
        w3_sha_pair = w3_kit.get(kpath) or {}
        if w3_sha_pair.get("base") != w2_sha.get("base") or w3_sha_pair.get("head") != w2_sha.get("base"):
            raise ValueError(f"--w3-official kit hash for {kpath!r} does not match pinned base commit.")

    verdict = w3o.get("verdict") or {}
    if verdict.get("pass") is not True:
        raise ValueError("--w3-official requires verdict.pass == true.")
    if verdict.get("preview") not in (None, False):
        raise ValueError("--w3-official cannot be a preview result.")
    if w3o.get("points_complete") is not True:
        raise ValueError(
            f"--w3-official requires boolean points_complete == true (got {w3o.get('points_complete')!r})."
        )
    repeats = _require_int(w3o.get("repeats"), "--w3-official repeats")
    if repeats < 3:
        raise ValueError(f"--w3-official requires repeats >= 3 (got {repeats}).")
    head = w3o.get("head") or {}
    if head.get("modified") is not False:
        raise ValueError("--w3-official requires head.modified == false.")
    if w3o.get("head_changed_during_run") is not False:
        raise ValueError("--w3-official requires head_changed_during_run == false.")
    if w3o.get("kit_modified") is not False:
        raise ValueError("--w3-official requires kit_modified == false.")
    w3_sha = str(head.get("commit") or "")
    top_head_sha = str(w3o.get("head_commit") or "")
    w2_sha = str((w2.get("head") or {}).get("commit") or "")
    if not _FULL_SHA_RE.match(w3_sha):
        raise ValueError(f"--w3-official head.commit must be a 40-hex SHA (got {w3_sha!r}).")
    if top_head_sha and top_head_sha != w3_sha:
        raise ValueError(f"--w3-official head_commit {top_head_sha!r} conflicts with head.commit {w3_sha!r}.")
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
    w3_points = w3o.get("points") or []
    by_key = {pt["key"]: pt for pt in w3_points}
    if len(by_key) != len(w3_points):
        raise ValueError("--w3-official contains duplicate point keys.")
    w2_max_by_seq = {int(mb["seq"]): mb for mb in (w2.get("max_batch") or []) if isinstance(mb, dict)}
    w3_max_list = w3o.get("max_batch")
    if not isinstance(w3_max_list, list) or len(w3_max_list) != len(w2_max_by_seq):
        raise ValueError("--w3-official max_batch probe history is missing or incomplete.")
    w3_max_by_seq: dict[int, dict] = {}
    seen_probe_dirs: set[str] = set()
    for mb in w3_max_list:
        if not isinstance(mb, dict):
            raise ValueError("--w3-official contains malformed max_batch entry.")
        seq = _require_int(mb.get("seq"), "--w3-official max_batch seq")
        if seq in w3_max_by_seq or seq not in w2_max_by_seq:
            raise ValueError(f"--w3-official max_batch has duplicate or unexpected seq={seq}.")
        pinned_cap = int(w2_max_by_seq[seq]["max_batch_tokens"])
        if (
            _require_int(mb.get("max_batch_tokens"), f"--w3-official max_batch seq={seq} max_batch_tokens")
            != pinned_cap
        ):
            raise ValueError(
                f"--w3-official max_batch seq={seq} max_batch_tokens={mb.get('max_batch_tokens')} != pinned {pinned_cap}."
            )
        probes = mb.get("probes")
        if not isinstance(probes, list) or not probes:
            raise ValueError(f"--w3-official max_batch seq={seq} has empty probes.")
        exp_found = _replay_max_batch_probes(probes, seq=seq, max_batch_tokens=pinned_cap, seen_dirs=seen_probe_dirs)
        found = _require_int(mb.get("found"), f"--w3-official max_batch seq={seq} found")
        if found != exp_found:
            raise ValueError(
                f"--w3-official max_batch seq={seq} found={found!r} does not match replayed probe history ({exp_found})."
            )
        if found * seq > pinned_cap:
            raise ValueError(f"--w3-official max_batch seq={seq} found={found} exceeds max_batch_tokens={pinned_cap}.")
        w3_max_by_seq[seq] = mb

    referenced_keys: set[str] = set()
    for rp in w3_row_points:
        req = str(rp.get("key") or "")
        measured = str(rp.get("measured") or "")
        if measured not in by_key:
            raise ValueError(f"--w3-official row_point {req!r} references missing measured point {measured!r}.")
        referenced_keys.add(measured)
        req_seq, _, req_b = req.partition("x")
        meas_seq, _, meas_b = measured.partition("x")
        if not req_seq or meas_seq != req_seq or not meas_b.isdigit() or int(meas_b) < 1:
            raise ValueError(f"--w3-official row_point {req!r} has invalid measured mapping {measured!r}.")
        if req_b != "max" and meas_b != req_b:
            raise ValueError(f"--w3-official fixed row_point {req!r} must map to {req!r}, got {measured!r}.")
        if req_b == "max":
            mb_found = int(w3_max_by_seq[int(req_seq)]["found"])
            exp_meas_b = mb_found if mb_found > 0 else 1
            if int(meas_b) != exp_meas_b:
                raise ValueError(
                    f"--w3-official max row_point {req!r} maps to batch {meas_b}, contradicting max_batch probe found={mb_found}."
                )
    if set(by_key.keys()) != referenced_keys:
        raise ValueError("--w3-official points do not match the referenced row_points measured keys.")

    required_checks = set(next((pt["checks"].keys() for pt in w2["points"] if pt.get("checks")), ()))
    common_fit_pts: list[dict] = []
    seen_launch_dirs: set[str] = set()
    base_fit_only_fields = (
        "base_launches",
        "base_repeats",
        "base_rate",
        "base_peak_allocated_gib",
        "base_time_to_window_s",
        "base_time_to_first_step_s",
        "base_step1_grad_norm",
        "base_step1_grad_norm_range",
        "speedup",
        "within_noise",
        "noise_margin",
        "checks",
    )
    head_fit_only_fields = (
        "head_launches",
        "head_repeats",
        "head_rate",
        "head_peak_allocated_gib",
        "head_time_to_window_s",
        "head_time_to_first_step_s",
        "head_step1_grad_norm",
        "head_step1_grad_norm_range",
        "speedup",
        "within_noise",
        "noise_margin",
        "checks",
    )

    def _validate_side_launches(pt: dict, side: str, launches: list, reps: list) -> None:
        for idx_l, entry in enumerate(launches):
            if not isinstance(entry, dict):
                raise ValueError(f"--w3-official point {pt['key']!r} has malformed {side}_launches entry #{idx_l}.")
            nd = _norm_dir(entry.get("dir"), f"--w3-official point {pt['key']!r} {side}_launches[{idx_l}]")
            if nd in seen_launch_dirs or nd in seen_probe_dirs:
                raise ValueError(f"--w3-official point {pt['key']!r} reuses launch/probe dir={entry.get('dir')!r}.")
            seen_launch_dirs.add(nd)
            for lnum_key in (
                "peak_mem_allocated_gib",
                "peak_mem_reserved_gib",
                "time_to_window_s",
                "time_to_first_step_s",
                "step1_loss",
                "loss_mean",
                "step1_grad_norm",
                "grad_norm_median",
            ):
                lv = entry.get(lnum_key)
                if lv is not None:
                    _require_finite_num(lv, f"--w3-official point {pt['key']!r} {side}_launches[{idx_l}].{lnum_key}")
        l_rates = [entry.get("tokens_per_second_per_gpu") for entry in launches]
        if len(l_rates) != repeats or any(not _is_finite_pos(v) for v in l_rates):
            raise ValueError(f"--w3-official point {pt['key']!r} has malformed {side}_launches records.")
        if any(abs(float(a) - float(b)) > 1e-2 for a, b in zip(sorted(l_rates), sorted(reps), strict=True)):
            raise ValueError(f"--w3-official point {pt['key']!r} {side}_launches do not match {side}_repeats.")
        # Cross-check point-level VRAM and timing aggregates against pinned judging.py:513,526 formulas.
        l_peaks = [entry.get("peak_mem_allocated_gib") for entry in launches]
        pt_peak = pt.get(f"{side}_peak_allocated_gib")
        if any(v is not None for v in l_peaks):
            if any(v is None for v in l_peaks) or pt_peak is None:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} {side}_peak_allocated_gib disagrees with {side}_launches."
                )
            exp_peak = max(float(v) for v in l_peaks)
            if abs(float(pt_peak) - exp_peak) > 1e-2:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} {side}_peak_allocated_gib={pt_peak} != max(launches) {exp_peak:.4f}."
                )
        elif pt_peak is not None:
            raise ValueError(
                f"--w3-official point {pt['key']!r} records {side}_peak_allocated_gib without launch peaks."
            )
        for tkey in ("time_to_window_s", "time_to_first_step_s"):
            l_vals = [entry.get(tkey) for entry in launches]
            pt_val = pt.get(f"{side}_{tkey}")
            exp_val = None if any(v is None for v in l_vals) else statistics.median(float(v) for v in l_vals)
            if exp_val is None:
                if pt_val is not None:
                    raise ValueError(
                        f"--w3-official point {pt['key']!r} records {side}_{tkey}={pt_val!r} despite incomplete launches."
                    )
            elif pt_val is None or abs(float(pt_val) - exp_val) > 1e-2:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} {side}_{tkey}={pt_val!r} != median(launches) {exp_val:.4f}."
                )

    for pt in by_key.values():
        pt_seq_str, _, pt_batch_str = pt["key"].partition("x")
        pt_seq, pt_batch = int(pt_seq_str), int(pt_batch_str)
        if pt_seq not in w3_max_by_seq:
            raise ValueError(f"--w3-official point {pt['key']!r} has seq={pt_seq} missing from max_batch.")
        if pt.get("fit_problems"):
            raise ValueError(f"--w3-official point {pt['key']!r} has fit_problems: {pt['fit_problems']!r}.")
        base_fits = pt.get("base_fits")
        head_fits = pt.get("head_fits")
        if not isinstance(base_fits, bool) or not isinstance(head_fits, bool):
            raise ValueError(
                f"--w3-official point {pt['key']!r} requires boolean base_fits/head_fits "
                f"(got {base_fits!r}/{head_fits!r})."
            )
        if base_fits and not head_fits:
            raise ValueError(f"--w3-official point {pt['key']!r} regressed to head OOM where base fits.")
        if not base_fits:
            if w3_max_by_seq[pt_seq]["found"] >= pt_batch:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} marks base_fits=false despite max_batch probe found="
                    f"{w3_max_by_seq[pt_seq]['found']} >= {pt_batch}."
                )
            leaked_base = [k for k in base_fit_only_fields if pt.get(k) is not None]
            if leaked_base:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} marks base_fits=false despite recording {leaked_base}."
                )
        if not head_fits:
            leaked_head = [k for k in head_fit_only_fields if pt.get(k) is not None]
            if leaked_head:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} marks head_fits=false despite recording {leaked_head}."
                )

        if head_fits:
            for opt_key in ("head_peak_allocated_gib", "head_time_to_window_s", "head_time_to_first_step_s"):
                if pt.get(opt_key) is not None and not _is_finite_pos(pt.get(opt_key)):
                    raise ValueError(f"--w3-official point {pt['key']!r} has invalid {opt_key}={pt.get(opt_key)!r}.")
            head_reps = pt.get("head_repeats") or []
            if len(head_reps) != repeats or any(not _is_finite_pos(v) for v in head_reps):
                raise ValueError(
                    f"--w3-official point {pt['key']!r} has invalid head_repeats (len={len(head_reps)}, expected {repeats})."
                )
            head_launches = pt.get("head_launches") or []
            if len(head_launches) != repeats:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} has {len(head_launches)} head_launches, expected {repeats}."
                )
            _validate_side_launches(pt, "head", head_launches, head_reps)
            head_rate = pt.get("head_rate")
            if not _is_finite_pos(head_rate) or abs(float(head_rate) - statistics.median(head_reps)) > 1e-2:
                raise ValueError(f"--w3-official point {pt['key']!r} head_rate does not match median(head_repeats).")
        if base_fits and head_fits:
            for opt_key in ("base_peak_allocated_gib", "base_time_to_window_s", "base_time_to_first_step_s"):
                if pt.get(opt_key) is not None and not _is_finite_pos(pt.get(opt_key)):
                    raise ValueError(f"--w3-official point {pt['key']!r} has invalid {opt_key}={pt.get(opt_key)!r}.")
            base_reps = pt.get("base_repeats") or []
            if len(base_reps) != repeats or any(not _is_finite_pos(v) for v in base_reps):
                raise ValueError(
                    f"--w3-official point {pt['key']!r} has invalid base_repeats (len={len(base_reps)}, expected {repeats})."
                )
            base_launches = pt.get("base_launches") or []
            if len(base_launches) != repeats:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} has {len(base_launches)} base_launches, expected {repeats}."
                )
            _validate_side_launches(pt, "base", base_launches, base_reps)
            base_rate = pt.get("base_rate")
            head_rate = pt.get("head_rate")
            speedup = pt.get("speedup")
            if not (_is_finite_pos(base_rate) and _is_finite_pos(head_rate) and _is_finite_pos(speedup)):
                raise ValueError(
                    f"--w3-official common-fit point {pt['key']!r} is missing finite positive rates/speedup."
                )
            if abs(float(base_rate) - statistics.median(base_reps)) > 1e-2:
                raise ValueError(f"--w3-official point {pt['key']!r} base_rate does not match median(base_repeats).")
            within_noise = pt.get("within_noise")
            if not isinstance(within_noise, bool):
                raise ValueError(
                    f"--w3-official point {pt['key']!r} requires boolean within_noise (got {within_noise!r})."
                )
            exp_within_noise = _kit_is_within_noise([float(v) for v in base_reps], [float(v) for v in head_reps])
            if within_noise != exp_within_noise:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} within_noise={within_noise!r} != kit {exp_within_noise!r}."
                )
            exp_speedup = 1.0 if exp_within_noise else (float(head_rate) / float(base_rate))
            if abs(float(speedup) - exp_speedup) > 1e-4:
                raise ValueError(
                    f"--w3-official point {pt['key']!r} speedup={float(speedup):.6f} != kit expected {exp_speedup:.6f}."
                )
            checks = pt.get("checks")
            if not isinstance(checks, dict) or not (required_checks <= set(checks.keys())):
                missing_chk = sorted(required_checks - set(checks.keys() if isinstance(checks, dict) else ()))
                raise ValueError(f"--w3-official point {pt['key']!r} is missing required check(s): {missing_chk}.")
            failed_checks = [k for k, v in checks.items() if not isinstance(v, dict) or v.get("pass") is not True]
            if failed_checks:
                raise ValueError(f"--w3-official point {pt['key']!r} has failing check(s): {failed_checks}.")
            common_fit_pts.append(pt)

    if not common_fit_pts:
        raise ValueError("--w3-official has zero common-fit points.")
    exp_measured = len(common_fit_pts)
    exp_outside_noise = sum(1 for pt in common_fit_pts if not pt.get("within_noise"))
    exp_gain = _geomean([1.0 if pt.get("within_noise") else float(pt["speedup"]) for pt in common_fit_pts])
    verdict_gain = verdict.get("gain")
    if not _is_finite_pos(verdict_gain):
        raise ValueError(f"--w3-official verdict.gain={verdict_gain!r} is not finite and positive.")
    if _require_int(verdict.get("points_measured"), "--w3-official verdict.points_measured") != exp_measured:
        raise ValueError(
            f"--w3-official verdict.points_measured={verdict.get('points_measured')} != recomputed {exp_measured}."
        )
    if (
        _require_int(verdict.get("points_outside_noise"), "--w3-official verdict.points_outside_noise")
        != exp_outside_noise
    ):
        raise ValueError(
            f"--w3-official verdict.points_outside_noise={verdict.get('points_outside_noise')} "
            f"!= recomputed {exp_outside_noise}."
        )
    exp_head_only = [pt.get("point") for pt in w3_points if not pt.get("base_fits") and pt.get("head_fits")]
    if "points_fit_on_head_only" in verdict and verdict.get("points_fit_on_head_only") != exp_head_only:
        raise ValueError(
            f"--w3-official verdict.points_fit_on_head_only={verdict.get('points_fit_on_head_only')!r} "
            f"!= recomputed {exp_head_only!r}."
        )
    if abs(float(verdict_gain) - exp_gain) > 5e-4:
        raise ValueError(f"--w3-official verdict.gain={verdict_gain} != recomputed {exp_gain:.4f}.")

    result_sha256 = hashlib.sha256(w3o_bytes).hexdigest()
    if runner_json_path is not None:
        if not runner_json_path.is_file():
            raise FileNotFoundError(f"--w3-runner-json not found: {runner_json_path}")
        meta = _loads_strict_json(runner_json_path.read_bytes())
        if meta.get("action") != "compare" or meta.get("status") != "ok":
            raise ValueError(
                f"runner.json must record action='compare' and status='ok' "
                f"(got action={meta.get('action')!r}, status={meta.get('status')!r})."
            )
        run_rc = _require_int(meta.get("run_returncode"), "runner.json run_returncode")
        rep_rc = _require_int(meta.get("report_returncode"), "runner.json report_returncode")
        if run_rc != 0 or rep_rc != 0 or meta.get("run_error"):
            raise ValueError(
                f"runner.json return codes/error conflict with status='ok' "
                f"(run_rc={run_rc!r}, report_rc={rep_rc!r}, "
                f"run_error={meta.get('run_error')!r})."
            )
        if meta.get("verdict_pass") is not True:
            raise ValueError(f"runner.json requires verdict_pass == true (got {meta.get('verdict_pass')!r}).")
        if meta.get("diagnostic") is not False or meta.get("cross_container_resume") is not False:
            raise ValueError(
                "runner.json requires boolean diagnostic==false and cross_container_resume==false for scored runs."
            )
        if meta.get("fresh_result") is not True:
            raise ValueError("runner.json requires fresh_result == true.")
        if meta.get("result_sha256") != result_sha256:
            raise ValueError(
                f"runner.json result_sha256={meta.get('result_sha256')!r} does not match "
                f"result.json sha256 {result_sha256!r}."
            )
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
            "resultSha256": result_sha256,
        }
    if local_compare_provenance:
        return {"source": "local_compare", "deliveryMode": "local_clean_checkout", "resultSha256": result_sha256}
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
    w2 = _loads_strict_json(w2_official_path.read_bytes())
    w3p = _loads_strict_json(w3_preview_path.read_bytes())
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
        w3o_bytes = w3_official_path.read_bytes()
        w3o = _loads_strict_json(w3o_bytes)
        w3o_provenance = _validate_official_result(
            w3o,
            w2,
            w3o_bytes=w3o_bytes,
            expected_head_sha=current_head_sha,
            runner_json_path=resolved_runner,
            local_compare_provenance=local_compare_provenance,
        )
    var5 = _loads_strict_json(variance_path.read_bytes())
    fanout = _loads_strict_json(fanout_path.read_bytes())

    w2_by_key = {pt["key"]: pt for pt in w2["points"]}
    w3p_by_key = {pt["key"]: pt for pt in w3p["points"]}
    w3o_by_key = {pt["key"]: pt for pt in w3o["points"]} if w3o else {}
    w2_max, w2_fixed = _row_point_roles(w2)
    w3p_max, w3p_fixed = _row_point_roles(w3p)
    w3o_max, w3o_fixed = _row_point_roles(w3o)

    w2_common = [
        pt
        for pt in w2["points"]
        if pt.get("base_fits")
        and pt.get("head_fits", pt.get("head_rate") is not None)
        and pt.get("base_rate")
        and pt.get("head_rate")
    ]
    w2_base_rates = [pt["base_rate"] for pt in w2_common]
    w2_head_rates = [pt["head_rate"] for pt in w2_common]
    w2_base_gm = round(_geomean(w2_base_rates), 1)
    w2_head_gm = round(_geomean(w2_head_rates), 1)
    w2_gain = round(float(w2["verdict"]["gain"]), 4)
    w2_pts_measured = int(w2["verdict"]["points_measured"])
    w2_pts_outside_noise = int(w2["verdict"]["points_outside_noise"])
    w2_checks_total = _series_check_total(w2)

    w3o_ready = w3o is not None
    if w3o_ready:
        assert w3o is not None
        w3o_common = [
            pt
            for pt in w3o["points"]
            if pt.get("base_fits")
            and pt.get("head_fits", pt.get("head_rate") is not None)
            and pt.get("base_rate")
            and pt.get("head_rate")
        ]
        w3o_base_rates = [pt["base_rate"] for pt in w3o_common]
        w3o_head_rates = [pt["head_rate"] for pt in w3o_common]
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
        points.append(
            {
                "id": key,
                "label": f"{seq // 1024}k x {batch}",
                "seq": seq,
                "batch": batch,
                "w2": _series_entry(
                    w2_by_key.get(key),
                    seq=seq,
                    batch=batch,
                    status="official",
                    is_max=key in w2_max,
                    is_fixed=key in w2_fixed,
                ),
                "w3Preview": _series_entry(
                    w3p_by_key.get(key),
                    seq=seq,
                    batch=batch,
                    status="preview",
                    is_max=key in w3p_max,
                    is_fixed=key in w3p_fixed,
                ),
                "w3Official": _series_entry(
                    w3o_by_key.get(key),
                    seq=seq,
                    batch=batch,
                    status="official",
                    is_max=key in w3o_max,
                    is_fixed=key in w3o_fixed,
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
    fanout_het_usd = round(fanout_het_exact, 2)
    fanout_seq_s = _require_finite_num(fanout.get("sequential_sum_s"), "fanout sequential_sum_s")
    fanout_par_s = _require_finite_num(fanout.get("parallel_wall_s"), "fanout parallel_wall_s")
    fanout_homo_2xb200_exact = fanout_seq_s / 3600.0 * HOURLY_B200_2
    fanout_homo_2xb200_usd = round(fanout_homo_2xb200_exact, 2)
    var5_seq_s = _require_finite_num(var5.get("sequential_sum_s"), "variance sequential_sum_s")
    var5_par_s = _require_finite_num(var5.get("parallel_wall_s"), "variance parallel_wall_s")
    var5_exact = var5_seq_s / 3600.0 * HOURLY_B200_1
    var5_usd = round(var5_exact, 2)

    w2_wall = _require_finite_num(w2.get("wall_seconds"), "w2 wall_seconds")
    w3p_wall = _require_finite_num(w3p.get("wall_seconds"), "w3p wall_seconds")
    interrupted_w3_wall = 2577.0  # 42m57s before first space-1 spend cap
    w39_verif_cpu_s = 3.64 + 148.86 + 322.40 + 257.69 + 224.07
    w39_verif_b200_s = 74.89 + 143.80 + 208.57 + 250.73 + 282.36 + 2.0 * 191.36
    w39_verif_exact = (w39_verif_cpu_s / 3600.0) * HOURLY_CPU16 + (w39_verif_b200_s / 3600.0) * HOURLY_B200_1
    interrupted_w39_wall = 6668.0  # 1h51m08s on d48d7892 before second space-1 spend cap at 4k x 7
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
            "Wave 3.9 base-scoped data, 5-shard fan-out & targeted B200 verif (2dbf7375..d48d7892)",
            "CPU16 + 1x/2x B200",
            f"{w39_verif_cpu_s:.0f} s CPU + {w39_verif_b200_s:.0f} s B200",
            w39_verif_b200_s / 3600.0,
            w39_verif_cpu_s / 3600.0,
            w39_verif_exact,
            "measured",
        ),
        (
            "Interrupted Wave 3.9 3-repeat sweep (d48d7892, paused on space-1 cap at 4k x 7)",
            "1x B200",
            f"{interrupted_w39_wall:,.1f} s",
            interrupted_w39_wall / 3600.0,
            0.0,
            interrupted_w39_wall / 3600.0 * HOURLY_B200_1,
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
            f"{var5_par_s:.1f} s wall ({var5_seq_s:.1f} s sum)",
            var5_seq_s / 3600.0,
            0.0,
            var5_exact,
            "measured",
        ),
        (
            "5-shard .spawn() verification fan-out (e5c8bcf5)",
            "2xCPU16 + 2x(1xB200) + 1x(2xB200)",
            f"{fanout_par_s:.1f} s wall ({fanout_seq_s:.1f} s sum)",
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

    var5_status = str(var5.get("status") or "ok")
    var5_strict = var5_status == "ok"
    var5_runs = []
    for r in var5.get("runs") or []:
        rr = r.get("reference_result") if isinstance(r.get("reference_result"), dict) else {}
        row_status = str(r.get("status") or "ok")
        row_strict = var5_strict and row_status == "ok"
        raw_gpu = str(r.get("gpu") or "")
        gpu_short = raw_gpu.split(",")[1].strip() if "," in raw_gpu else raw_gpu
        peak_raw = rr.get("peak_mem_allocated_gib")
        if peak_raw is None:
            peak_raw = r.get("peak_allocated_gib")
        peak_val = _opt_finite_num(peak_raw, 2, strict=row_strict)
        last_loss_val = _opt_finite_num(rr.get("last_loss"), 5, strict=row_strict)
        wall_val = _opt_finite_num(r.get("wall_s"), 2, strict=row_strict)
        ttfs_val = _opt_finite_num(rr.get("time_to_first_step_s"), 1, strict=row_strict)
        var5_runs.append(
            {
                "worker": r.get("worker"),
                "status": row_status,
                "gpu": gpu_short,
                "rate": _opt_finite_num(r.get("rate_tok_s_gpu"), 1, strict=row_strict),
                "peakGib": peak_val if peak_val is not None else 0.0,
                "step1Loss": _opt_finite_num(r.get("step1_loss"), 5, strict=row_strict),
                "lastLoss": last_loss_val if last_loss_val is not None else 0.0,
                "wallS": wall_val if wall_val is not None else 0.0,
                "timeToFirstStepS": ttfs_val if ttfs_val is not None else 0.0,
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
            "batchDigest4k": (var5.get("unique_batch_digests") or [""])[0],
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
                "summary": "Runs causal K=4 depthwise convolutions directly on token-major [B, L, C] tensors with no transposes, fp32 input copies, or 4x unfold buffers, accumulating in fp32 rather than double-rounded bf16 conv1d. Packed fallbacks select valid taps via torch.where (isolating forward outputs from prior-document Inf) and refuse explicit seq_idx or hooked/sharded weights.",
                "verification": "Bit-exact cross-document isolation on packed bf16 rows in the 95-token unit test, Inf-poison forward fallback regressions, native bf16 static-conv forward/backward cancellation witness ([0,0,1,1] / [0,0,1/512,-1] vs exact fp64 and pinned Transformers 5.24 bf16 conv + fp32 residual), and a 64k forward/backward smoke check; finite grads on static, dynamic, and input weights.",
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
                "summary": "Batches unpadded rows with B=None broadcast masks, gates custom 64x128 tiles to head_dim <= 128 (avoiding Blackwell's 232 KB SMEM limit at head_dim=256), uses a branch-free in-window score_mod on sliding layers, splits non-deterministic Blackwell SM100+ full-attention rows (head_dim in {64, 128}, length > rel_extent) into Near Flex + Far FA4 wired to selection.flash_attention_deterministic via register_fa4_determinism_check, and merges near, far, and sinks in a 1D-grid fp32 softmax epilogue (no grid-Y cap). Shares tensor_memo.cached_on_tensor (inference-mode safe) and layout.positions_restart; multi-rank runs warm at load behind a barrier while single-GPU runs follow Halo's base _warm_then_join contract.",
                "verification": "LIVE B200 PASS (d48d7892, 8/8 checks): pure fp64 softmax oracle relative L2 error half of eager bf16 (out 4.56e-3 vs 8.36e-3, dQ 6.31e-3 vs 1.34e-2, dK 6.11e-3 vs 1.26e-2, dRel 5.85e-3 vs 1.31e-2, dSink 2.40e-3 vs 3.32e-3), required SM100+ FA4 positive/veto and batched (2, E+1) dispatch, head_dim=256, real torch.use_deterministic_algorithms(True, warn_only=True) veto, KV-cache growth, and ordinary-tensor inference-to-training reuse.",
            },
            {
                "id": "gates",
                "name": "MessageGate, GatedOutput & Mixed-Precision Adds",
                "file": "halo/kernels/inkling2_gates.py",
                "impact": "Disabling gates +23.8% | norm/add +3.4% on 4k x 7",
                "prScope": "PR 5: Fused decoder elementwise ops",
                "sensitive": "No",
                "summary": "Fuses sigmoid*attn_out, dual RMSNorm+cat, tanh message mixing, weighted RMSNorm+bf16 cast, and fp32/bf16 residual adds inside upstream-parameter-guarded decoder forwards while leaving every linear projection module intact for PEFT and FSDP2 hooks.",
                "verification": "LIVE B200 PASS (2dbf7375): independent unpatched upstream decoder-layer parity across all 6 Inkling 2 / Loop classes (4 hybrid_sliding/hybrid Mini classes + 2 text classes, outputs + input grads + parameter grads), native bf16 static-conv witness on CUDA, and zero torch.distributed imports in halo/models/ (100% acyclic layer graph).",
            },
            {
                "id": "moe_glu",
                "name": "Softcapped SwiGLU & Frozen Grouped-GEMM Saves",
                "file": "halo/kernels/fused_glu.py + grouped_mm.py",
                "impact": "Fuses Inkling 2 MoE SwiGLU on EP/grouped-MM path; skips frozen x saves (not timed separately on 1-GPU LoRA)",
                "prScope": "PR 6: GluCombine.softcapped_silu + save guard",
                "sensitive": "halo/kernels/fused_glu.py, halo/distributed/expert_parallel/families/inkling2.py",
                "summary": "Adds GluCombine.softcapped_silu preserving Inkling 2's 4.0/25.0 caps with raw gate input to sigmoid in fp32 (HALO_FUSED_GLU=0 falls back to eager). Skips saving grouped_mm x when bf16 expert weights are frozen.",
                "verification": "LIVE B200 PASS: test_fused_glu.py (42/42 on d48d7892), 2xB200 EP=2 & ETP=2 parity and synthetic EP2 Small/Mini NVFP4+MXFP8 lazy-load fixtures (4/4 on 2dbf7375).",
            },
            {
                "id": "frozen_ce",
                "name": "Compacted Frozen-Head Chunked CE + Token Entropy",
                "file": "halo/kernels/frozen_head_loss.py + halo/trainers/sft.py",
                "impact": "Combined stack cuts 4k x 7 VRAM 171.5 -> 90.3/90.7 GiB & unlocks 32k; compaction saves 42.3 ms (+1.5%)",
                "prScope": "PR 7: Trainer frozen-head chunked CE",
                "sensitive": "halo/trainers/sft.py, halo/trainers/hidden_state_forward.py",
                "summary": "Automatically activates under use_liger_kernel=true when Liger lce_forward is inactive on a frozen plain nn.Linear head (logs activation once on first non-empty chunked step, logs once on miss/fallback via one helper, honors explicit user liger_kernel_config.fused_linear_cross_entropy=false in both dispatch.py and preloaded-model DistributedSFTTrainer.__init__ before normalization while tracking in-place mutations on reused training_args). Validates torch.long targets before either fused path, compacts ignored targets before 200k GEMMs, writes dHidden in-place, preserves bf16 autocast casting while rejecting fp16 autocast, matches F.cross_entropy on non-target NaNs and wholly -inf rows while guarding leading -inf tiles, and computes shifted-logit Shannon entropy.",
                "verification": "LIVE B200 & CPU16 PASS: 200,058-vocab scaled+accum dHidden vs fp32 (4.56e-3 vs base 4.40e-3), shifted entropy, shared-param unequal-microbatch, fp16-autocast rejection, leading -inf tile, wholly -inf row, non-target NaN propagation, and pre-Liger non-long target rejection all PASS on B200 (2dbf7375); 261/261 CPU SFT/Inkling tests including _SynthesizedLigerConfig reused-args mutation tests PASS on CPU16 (f16e1b4e).",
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
                "gradCos": 1.0002,
                "updCos": 0.9944,
                "verdict": "Disabling frozen_head_loss.py on this batch changes step-1 loss by 0.000%, grad_norm by -0.12%, and yields 0.9944 AdamW update cosine (archived PROOF stdout logs grad_cos=1.00020 due to fp32 inner-product rounding, i.e. ~1.000), narrowing attribution away from the head CE kernel.",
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
                "meanRate": _opt_finite_num(var5.get("mean_tok_s_gpu"), 2, strict=var5_strict),
                "stdRate": _opt_finite_num(var5.get("std_tok_s_gpu"), 2, strict=var5_strict),
                "cvPct": _opt_finite_num(var5.get("cv_pct"), 2, strict=var5_strict),
                "batchDigest4k": (var5.get("unique_batch_digests") or [""])[0],
                "costUsd": var5_usd,
                "runs": var5_runs,
            },
            "testFanout": {
                "parallel_wall_s": fanout_par_s,
                "sequential_sum_s": fanout_seq_s,
                "speedup_vs_sequential": _opt_finite_num(fanout.get("speedup_vs_sequential"), 2, strict=True),
                "cost_usd_heterogeneous": fanout_het_usd,
                "cost_usd_homogeneous_2xb200": fanout_homo_2xb200_usd,
                "rightsizing_savings_pct": round((1.0 - fanout_het_exact / fanout_homo_2xb200_exact) * 100.0, 2)
                if fanout_homo_2xb200_exact > 0
                else 0.0,
                "shards": fanout_shards,
            },
        },
    }

    out_path.write_text(
        "// Auto-generated by competition/demo/build_data.py from committed result.json and Modal study artifacts.\n"
        "// Do not hand-edit numbers here; re-run build_data.py after any new measurement.\n"
        f"window.OPT_INKLING_DATA = {json.dumps(data, indent=2, allow_nan=False)};\n"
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
    ap.add_argument("--head-sha", type=str, default="d48d7892aacc544636d6bbf0eb528a29bf354293")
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
