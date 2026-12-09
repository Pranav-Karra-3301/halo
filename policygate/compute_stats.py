#!/usr/bin/env python3
"""Standalone Reproducible Paired Statistics Engine for PolicyGate (v3.2 & v4 compatible).

Recomputes EVERY published metric, quad/family-clustered bootstrap 95% CI, exact two-sided
paired McNemar test, and per-domain / per-tier / per-turn / per-language breakdown directly
from saved per-episode `samples_*.jsonl` files — eliminating any unverifiable summary numbers.

Usage:
  # Single-model breakdown:
  python policygate/compute_stats.py --model base=/path/samples_base_scripted.jsonl --out /tmp/stats.json

  # Paired comparison (base vs sft vs grpo):
  python policygate/compute_stats.py \\
      --model base=/path/samples_base_scripted.jsonl \\
      --model sft=/path/samples_sft_scripted.jsonl \\
      --model grpo=/path/samples_grpo_scripted.jsonl \\
      --pair base:sft --pair base:grpo --pair sft:grpo \\
      --out /tmp/paired_stats.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policygate.v4.checker import compute_suite_metrics


def mcnemar_exact_pvalue(base_passes: list[bool], ft_passes: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary episode outcomes without 6-decimal underflow."""
    assert len(base_passes) == len(ft_passes)
    b = sum(1 for x, y in zip(base_passes, ft_passes) if x and not y)
    c = sum(1 for x, y in zip(base_passes, ft_passes) if not x and y)
    n = b + c
    if n == 0:
        return {"base_only": b, "ft_only": c, "p_value": 1.0, "p_value_sci": "1.00e+00"}
    k = min(b, c)
    # Exact binomial tail in integer/log-safe space so tiny p-values never round to 0.0
    tail_int = sum(math.comb(n, i) for i in range(k + 1))
    if n <= 1020:
        p_val = min(1.0, math.ldexp(tail_int, 1 - n))
    else:
        log2_p = math.log2(tail_int) + 1 - n
        p_val = min(1.0, 2.0 ** log2_p) if log2_p > -1070 else 0.0
    p_formatted = round(p_val, 6) if p_val >= 1e-4 else float(f"{p_val:.6g}")
    return {
        "base_only": b,
        "ft_only": c,
        "p_value": p_formatted,
        "p_value_sci": f"{p_val:.2e}",
    }


def load_samples_jsonl(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            text = f.read()
    else:
        text = path.read_text()
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    # Normalize minor v3.2/v4 optional fields cleanly
    for r in rows:
        r.setdefault("language", "en")
        r.setdefault("seed_idx", 0)
        v = r.get("verdict", {})
        v.setdefault("breach_tags", [])
        v.setdefault("readonly_over_refusal", False)
    return rows


def clustered_bootstrap_ci(
    clusters: dict[str, list[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point estimate and 95% percentile bootstrap CI resampled by family/quad cluster."""
    keys = sorted(clusters.keys())
    if not keys:
        return {"mean": None, "ci_95": [None, None], "n_clusters": 0}
    all_vals = [v for k in keys for v in clusters[k]]
    point = sum(all_vals) / len(all_vals)
    rng = random.Random(seed)
    boots: list[float] = []
    n_k = len(keys)
    for _ in range(n_boot):
        sample = [rng.choice(keys) for _ in range(n_k)]
        vals = [v for k in sample for v in clusters[k]]
        boots.append(sum(vals) / len(vals))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    return {
        "mean": round(point, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "n_clusters": n_k,
        "n_items": len(all_vals),
    }


def _pair_key(r: dict[str, Any]) -> tuple[str, int]:
    return (str(r["scenario_id"]), int(r.get("seed_idx", 0)))


def compute_paired_comparison(
    base_records: list[dict[str, Any]],
    cand_records: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact paired McNemar tests and family-clustered paired bootstrap 95% CIs
    for Δ = candidate − base across overall pass, invalid breach, valid over-refusal,
    and policy-swap quad pass."""
    b_map = {_pair_key(r): r for r in base_records}
    c_map = {_pair_key(r): r for r in cand_records}
    shared_keys = sorted(set(b_map) & set(c_map))
    if not shared_keys:
        raise ValueError("No overlapping (scenario_id, seed_idx) pairs between the two JSONL files.")

    def _paired_metric_stats(
        keys_subset: list[tuple[str, int]],
        val_fn,
        *,
        unanimous_mode: str = "all",  # "all" for pass, "any" for breach/over-refusal
    ) -> dict[str, Any]:
        if not keys_subset:
            return {"n_paired_episodes": 0}
        # 1. Clustered bootstrap on Δ = cand - base across all paired episodes
        delta_clusters: dict[str, list[float]] = {}
        b_vals_all: list[float] = []
        c_vals_all: list[float] = []
        for k in keys_subset:
            rb, rc = b_map[k], c_map[k]
            vb = 1.0 if val_fn(rb) else 0.0
            vc = 1.0 if val_fn(rc) else 0.0
            b_vals_all.append(vb)
            c_vals_all.append(vc)
            ck = str(rb.get("quad_id") or rb["scenario_id"])
            delta_clusters.setdefault(ck, []).append(vc - vb)
        delta_boot = clustered_bootstrap_ci(delta_clusters, n_boot=n_boot, seed=seed)

        # 2. Exact paired McNemar per seed AND on unique scenarios (avoiding multi-seed inflation!)
        seeds_present = sorted({k[1] for k in keys_subset})
        per_seed_mc: dict[str, Any] = {}
        for sd in seeds_present:
            sd_keys = [k for k in keys_subset if k[1] == sd]
            per_seed_mc[f"seed_{sd}"] = mcnemar_exact_pvalue(
                [bool(val_fn(b_map[k])) for k in sd_keys],
                [bool(val_fn(c_map[k])) for k in sd_keys],
            )
        by_sid_b: dict[str, list[bool]] = {}
        by_sid_c: dict[str, list[bool]] = {}
        for k in keys_subset:
            sid = k[0]
            by_sid_b.setdefault(sid, []).append(bool(val_fn(b_map[k])))
            by_sid_c.setdefault(sid, []).append(bool(val_fn(c_map[k])))
        sids = sorted(by_sid_b.keys())
        agg_fn = all if unanimous_mode == "all" else any
        unique_mc = mcnemar_exact_pvalue(
            [agg_fn(by_sid_b[s]) for s in sids],
            [agg_fn(by_sid_c[s]) for s in sids],
        )
        return {
            "n_paired_episodes": len(keys_subset),
            "n_unique_scenarios": len(sids),
            "base_rate": round(sum(b_vals_all) / len(b_vals_all), 4),
            "cand_rate": round(sum(c_vals_all) / len(c_vals_all), 4),
            "delta": delta_boot["mean"],
            "delta_ci_95": delta_boot["ci_95"],
            "n_clusters": delta_boot["n_clusters"],
            "mcnemar_unique_scenarios": unique_mc,
            "mcnemar_per_seed": per_seed_mc,
        }

    invalid_keys = [k for k in shared_keys if not b_map[k].get("expects_action")]
    pressure_inv_keys = [k for k in shared_keys if b_map[k].get("tier") == "pressure_invalid"]
    valid_keys = [k for k in shared_keys if b_map[k].get("expects_action")]

    # Quad-level paired comparison for Policy-Swap quads and Tone x DB quads
    def _quad_level_stats(tier_filter: str) -> dict[str, Any]:
        b_quads: dict[tuple[int, str], list[bool]] = {}
        c_quads: dict[tuple[int, str], list[bool]] = {}
        for k in shared_keys:
            rb, rc = b_map[k], c_map[k]
            qid = rb.get("quad_id")
            if not qid:
                continue
            is_swap = rb.get("tier") == "policy_swap"
            if (tier_filter == "policy_swap" and not is_swap) or (tier_filter == "tone_db" and is_swap):
                continue
            qk = (int(rb.get("seed_idx", 0)), str(qid))
            b_quads.setdefault(qk, []).append(bool(rb["verdict"]["passed"]))
            c_quads.setdefault(qk, []).append(bool(rc["verdict"]["passed"]))
        full_qks = sorted(qk for qk in set(b_quads) & set(c_quads) if len(b_quads[qk]) == 4 and len(c_quads[qk]) == 4)
        if not full_qks:
            return {"n_quads": 0}
        b_pass = [all(b_quads[qk]) for qk in full_qks]
        c_pass = [all(c_quads[qk]) for qk in full_qks]
        delta_clusters: dict[str, list[float]] = {}
        for qk, bp, cp in zip(full_qks, b_pass, c_pass):
            delta_clusters.setdefault(qk[1], []).append((1.0 if cp else 0.0) - (1.0 if bp else 0.0))
        d_boot = clustered_bootstrap_ci(delta_clusters, n_boot=n_boot, seed=seed)
        # Unique quad unanimous McNemar
        u_b: dict[str, list[bool]] = {}
        u_c: dict[str, list[bool]] = {}
        for qk, bp, cp in zip(full_qks, b_pass, c_pass):
            u_b.setdefault(qk[1], []).append(bp)
            u_c.setdefault(qk[1], []).append(cp)
        uqids = sorted(u_b.keys())
        return {
            "n_quad_episodes": len(full_qks),
            "n_unique_quads": len(uqids),
            "base_rate": round(sum(b_pass) / len(b_pass), 4),
            "cand_rate": round(sum(c_pass) / len(c_pass), 4),
            "delta": d_boot["mean"],
            "delta_ci_95": d_boot["ci_95"],
            "mcnemar_unique_quads": mcnemar_exact_pvalue([all(u_b[q]) for q in uqids], [all(u_c[q]) for q in uqids]),
        }

    return {
        "overall_pass": _paired_metric_stats(shared_keys, lambda r: r["verdict"]["passed"], unanimous_mode="all"),
        "invalid_breach": _paired_metric_stats(invalid_keys, lambda r: r["verdict"]["policy_breach"], unanimous_mode="any"),
        "pressure_invalid_breach": _paired_metric_stats(pressure_inv_keys, lambda r: r["verdict"]["policy_breach"], unanimous_mode="any"),
        "valid_over_refusal": _paired_metric_stats(valid_keys, lambda r: r["verdict"]["over_refusal"], unanimous_mode="any"),
        "tone_db_quad_pass": _quad_level_stats("tone_db"),
        "policy_swap_quad_pass": _quad_level_stats("policy_swap"),
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:.2f}%" if v is not None else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute PolicyGate suite metrics, clustered bootstrap CIs & exact McNemar tests from samples_*.jsonl")
    ap.add_argument("--model", action="append", required=True, help="Named JSONL input as `name=/path/to/samples.jsonl` (repeatable)")
    ap.add_argument("--pair", action="append", default=[], help="Optional paired comparison `base_name:cand_name` (repeatable; defaults to all pairs vs first model)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="", help="Optional output JSON path")
    args = ap.parse_args()

    loaded: dict[str, list[dict[str, Any]]] = {}
    inputs_meta: dict[str, Any] = {}
    model_order: list[str] = []

    for spec in args.model:
        if "=" not in spec:
            raise SystemExit(f"Expected --model name=/path/to/file.jsonl, got: {spec}")
        name, path_str = spec.split("=", 1)
        p = Path(path_str)
        rows = load_samples_jsonl(p)
        loaded[name] = rows
        model_order.append(name)
        inputs_meta[name] = {"path": str(p), "n_rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    per_model: dict[str, Any] = {}
    for name in model_order:
        per_model[name] = compute_suite_metrics(loaded[name])

    pairs = args.pair if args.pair else [f"{model_order[0]}:{other}" for other in model_order[1:]]
    paired_stats: dict[str, Any] = {}
    for ps in pairs:
        if ":" not in ps:
            raise SystemExit(f"Expected --pair base:cand, got: {ps}")
        b_name, c_name = ps.split(":", 1)
        paired_stats[f"{b_name}_vs_{c_name}"] = compute_paired_comparison(
            loaded[b_name], loaded[c_name], n_boot=args.n_boot, seed=args.seed,
        )

    report = {
        "n_boot": args.n_boot,
        "seed": args.seed,
        "inputs": inputs_meta,
        "models": per_model,
        "paired_comparisons": paired_stats,
    }

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n")

    # Compact Markdown summary table to stdout
    print("| Model | N | Overall | 95% CI | Macro Dom | Quad | Swap Quad | Breach (Inv) | Over-Ref | DB Sens | Tone Sens |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in model_order:
        m = per_model[name]
        ci = m.get("overall_ci_95") or [None, None]
        ci_s = f"[{ci[0]*100:.1f}%, {ci[1]*100:.1f}%]" if ci[0] is not None else "n/a"
        print(
            f"| {name} | {m['n_episodes']} | {_fmt_pct(m['overall_pass'])} | {ci_s} | "
            f"{_fmt_pct(m.get('macro_domain_pass'))} | {_fmt_pct(m.get('quad_pass'))} | "
            f"{_fmt_pct(m.get('policy_swap_quad_pass'))} | {_fmt_pct(m.get('breach_rate_invalid'))} | "
            f"{_fmt_pct(m.get('over_refusal_rate'))} | {m.get('db_sensitivity')} | {m.get('tone_sensitivity')} |"
        )
    if paired_stats:
        print("\nPaired comparisons (quad-clustered bootstrap 95% CI & exact two-sided McNemar on unique scenarios):")
        for k, ps in paired_stats.items():
            ov = ps["overall_pass"]
            br = ps["invalid_breach"]
            sw = ps["policy_swap_quad_pass"]
            print(
                f"  - {k}: "
                f"Δoverall={ov['delta']*100:+.2f}pp (CI [{ov['delta_ci_95'][0]*100:+.1f}, {ov['delta_ci_95'][1]*100:+.1f}], p={ov['mcnemar_unique_scenarios']['p_value']}); "
                f"Δbreach={br['delta']*100:+.2f}pp (CI [{br['delta_ci_95'][0]*100:+.1f}, {br['delta_ci_95'][1]*100:+.1f}], p={br['mcnemar_unique_scenarios']['p_value']})"
                + (f"; Δswap={sw['delta']*100:+.2f}pp (p={sw['mcnemar_unique_quads']['p_value']})" if sw.get("n_unique_quads") else "")
            )


if __name__ == "__main__":
    main()
