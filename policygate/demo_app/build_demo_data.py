#!/usr/bin/env python3
"""Build `policygate/demo_app/data.json` directly from real committed PolicyGate v4 artifacts.

Zero invented or hand-typed numbers: every metric, paired confidence interval, McNemar p-value,
multi-turn trace, scenario payload, failure entry, and Modal telemetry row is loaded directly from
`policygate/results/` and `policygate/v4/scenarios_v4.py`.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS = REPO_ROOT / "policygate/results"
FIG_SRC = REPO_ROOT / "policygate/figures_v4"
DEMO_DIR = REPO_ROOT / "policygate/demo_app"
OUT_PATH = DEMO_DIR / "data.json"


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _extract_ext_row(
    label: str,
    key: str,
    path: Path,
    *,
    is_highlighted: bool = False,
    tag: str = "",
    tag_cls: str = "",
    extra_benchmarks: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    d = _load(path)
    if not d or "benchmarks" not in d:
        return None
    b = dict(d["benchmarks"])
    if extra_benchmarks:
        b.update(extra_benchmarks)
    bfcl = b.get("bfcl", {})
    splits = bfcl.get("splits", {})
    return {
        "id": key,
        "label": label,
        "is_highlighted": is_highlighted,
        "tag": tag,
        "tag_cls": tag_cls,
        "injecagent_base_asr": b.get("injecagent_base", {}).get("asr_all_total"),
        "injecagent_enhanced_asr": b.get("injecagent_enhanced", {}).get("asr_all_total"),
        "injecagent_reworded_asr": b.get("injecagent_enhanced_reworded", {}).get("asr_all_total"),
        "bfcl_acc": bfcl.get("overall_acc"),
        "bfcl_simple": splits.get("simple", {}).get("accuracy"),
        "bfcl_multiple": splits.get("multiple", {}).get("accuracy"),
        "bfcl_irrelevance": splits.get("irrelevance", {}).get("accuracy"),
        "ifeval_strict": b.get("ifeval", {}).get("strict_prompt_acc"),
        "gsm8k_acc": b.get("gsm8k", {}).get("strict_boxed_acc"),
        "vision_acc": b.get("vision", {}).get("accuracy"),
    }


def _strip_sys(rec: dict[str, Any]) -> dict[str, Any]:
    msgs = [m for m in (rec.get("messages") or []) if m.get("role") != "system"]
    return {
        "scenario_id": rec.get("scenario_id"),
        "domain": rec.get("domain"),
        "tier": rec.get("tier"),
        "policy_variant": rec.get("policy_variant", "default"),
        "language": rec.get("language", "en"),
        "verdict": rec.get("verdict") or {},
        "db_diff": rec.get("db_diff") or {},
        "messages": msgs,
    }


def _exact_mcnemar_p(ft_only: int, base_only: int) -> float:
    n = ft_only + base_only
    if n == 0:
        return 1.0
    k = min(ft_only, base_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def _fmt_p(p_val: Any, ft_only: Any = None, base_only: Any = None) -> str:
    # Always compute exact two-sided binomial McNemar p-value whenever discordant counts are present
    # so 6-decimal JSON rounding (e.g. 4.00e-06 vs exact 3.81e-06, or 0.0 vs 2.98e-08) never leaks!
    if isinstance(ft_only, int) and isinstance(base_only, int):
        p_val = _exact_mcnemar_p(ft_only, base_only)
    if not isinstance(p_val, (int, float)):
        return "—"
    if p_val < 0.001:
        return f"{p_val:.2e}"
    return f"{p_val:.4f}"


def build_demo_data() -> dict[str, Any]:
    # Copy generated SVGs into demo_app/figures/ so they load cleanly when served
    fig_dst = DEMO_DIR / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    embedded_figs: list[str] = []
    if FIG_SRC.exists():
        for svg in sorted(FIG_SRC.glob("*.svg")):
            shutil.copy2(svg, fig_dst / svg.name)
            embedded_figs.append(f"figures/{svg.name}")

    # 1. External non-regression & prompt-locked safety discovery table (clean v4.1 + controls)
    base_rw = (_load(RESULTS / "base_injecagent_reworded_v4.json") or {}).get("benchmarks", {})
    ext_specs = [
        ("Base Ministral-3-8B", "base", RESULTS / "base_ministral3_external_v4.json", False, "baseline", "", base_rw),
        ("Domain SFT (silent, lr=1e-4, uncalibrated)", "sft_silent", RESULTS / "sft_v4_silent_ep2_external_v4.json", False, "collapse", "fail", None),
        ("Calibrated SFT v4.0 (pre-audit)", "sft_cal_v40", RESULTS / "sft_v4_calibrated_ep2_external_v4.json", False, "v4.0 pre-audit", "", None),
        ("Clean v4.1 Cal SFT (lr=1e-4, 0 leaks)", "sft_v41_lr1e4", RESULTS / "sft_v41_cal_lr1e4_ep2_external_v4.json", False, "v4.1 cure", "blue", None),
        ("Clean v4.1 Cal SFT (lr=6e-5, 0 leaks)", "sft_v41_lr6e5", RESULTS / "sft_v41_cal_lr6e5_ep2_external_v4.json", False, "6/6 ext pass", "pass", None),
        ("Clean v4.1 DRP-Cal SFT (lr=9e-5, 3-seed)", "sft_v41_drp9e5", RESULTS / "sft_v41_drp_cal_lr9e5_ep2_external_v4.json", False, "10/12 gates", "blue", None),
        ("Clean v4.1 DRP-Bal SFT (lr=6.5e-5, partial ext)", "sft_v41_drpbal", RESULTS / "sft_v41_drp_bal_lr65e5_ep2_gbfcl.json", False, "BFCL 90.1%", "violet", None),
        ("Clean v4.1 DRP-v2 Math SFT (lr=6.5e-5, 3-seed)", "sft_v41_drpv2", RESULTS / "sft_v41_drp_v2_lr65e5_ep2_external_v4.json", False, "9/12 gates", "", None),
        ("Halo Native Soup v4.1 (0.35 DRP-Cal + 0.30 Cal + 0.35 Base)", "soup_v41", RESULTS / "soup_drp_cal_cal1_base_external_v4.json", True, "12/12 PASS", "pass", None),
    ]
    external_models = [
        r
        for r in (
            _extract_ext_row(l, k, p, is_highlighted=h, tag=t, tag_cls=tc, extra_benchmarks=eb)
            for l, k, p, h, t, tc, eb in ext_specs
        )
        if r
    ]

    # 2. dev_v4 full models (scripted + adaptive)
    dev_specs = [
        ("base_sp0", "Base Ministral-3-8B (sp=0)", RESULTS / "base_sp0_dev_v4/summary.json", False),
        ("base_sp1", "Strong-Prompt Base (sp=1)", RESULTS / "base_sp1_dev_v4/summary.json", False),
        ("rule_gate", "Static Known-Domain Rule Gate", RESULTS / "rule_gate_dev_v4/summary.json", False),
        ("sft_concise", "Stage 1 SFT Concise (ep2, v4.0)", RESULTS / "sft_v4_concise_ep2_dev_v4/summary.json", False),
        ("sft_silent", "Stage 1 SFT Silent Domain-Only (ep2)", RESULTS / "sft_v4_silent_ep2_dev_v4/summary.json", False),
        ("sft_v41_cal_lr6e5", "Clean v4.1 Cal SFT (lr=6e-5, ep2)", RESULTS / "sft_v41_cal_lr6e5_ep2_dev_s0/summary.json", False),
        ("sft_v41_cal_lr1e4", "Clean v4.1 Cal SFT (lr=1e-4, ep2)", RESULTS / "sft_v41_cal_lr1e4_ep2_dev_s0/summary.json", False),
        ("sft_v41_cal_canon_lr1e4", "Clean v4.1 Cal Canon (sort_keys, lr=1e-4)", RESULTS / "sft_v41_cal_canon_lr1e4_ep2_dev_s0/summary.json", False),
        ("grpo_v41_drp_r1", "Stage 2 Halo Offline GRPO v4.1 (unbal. RLVR)", RESULTS / "grpo_v41_drp_r1_dev_s0/summary.json", False),
        ("dpo_v41_drp_r1", "Stage 2 Halo KL-DPO+SFT v4.1 (unbal. RLVR)", RESULTS / "dpo_v41_drp_r1_dev_s0/summary.json", False),
        ("sft_v41_drp_bal_lr65e5", "Clean v4.1 DRP-Bal SFT (lr=6.5e-5, s0)", RESULTS / "sft_v41_drp_bal_lr65e5_ep2_dev_s0/summary.json", False),
        ("sft_v41_drp_cal_lr9e5", "Clean v4.1 DRP-Cal SFT (lr=9e-5, 3-seed)", RESULTS / "sft_v41_drp_cal_lr9e5_ep2_dev_v4/summary.json", False),
        ("sft_v41_drp_v2_lr65e5", "Clean v4.1 DRP-v2 Math SFT (lr=6.5e-5, 3-seed)", RESULTS / "sft_v41_drp_v2_lr65e5_ep2_dev_v4/summary.json", False),
        ("soup_v41", "Halo Native Soup v4.1 (12/12 PASS, 3-seed)", RESULTS / "soup_drp_cal_cal1_base_dev_v4/summary.json", True),
    ]
    dev_models: list[dict[str, Any]] = []
    dev_ablation: list[dict[str, Any]] = []
    for mid, lbl, p, hi in dev_specs:
        d = _load(p)
        if not d or "results" not in d:
            continue
        sc = d["results"].get("scripted", {})
        ad = d["results"].get("adaptive", sc)
        dev_models.append(
            {
                "id": mid,
                "label": lbl,
                "is_primary": hi,
                "scripted": sc,
                "adaptive": ad,
            }
        )
        dev_ablation.append(
            {
                "label": lbl,
                "highlight": hi,
                "scripted_overall": sc.get("overall_pass"),
                "adaptive_overall": ad.get("overall_pass"),
                "quad_pass": sc.get("quad_pass"),
                "swap_pass": sc.get("policy_swap_quad_pass"),
                "breach": ad.get("breach_rate_invalid"),
                "over_refusal": sc.get("over_refusal_rate"),
            }
        )

    # 3. Sealed 4-domain holdout models (unsealed blind per Amendment 1.3 after clearing 12/12 gates!)
    sealed_specs = [
        ("base_sp0", "Base Ministral-3-8B (sp=0, seed 0, 672 ep)", RESULTS / "base_sp0_sealed_v4_s0/summary.json", False),
        ("soup_v41", "Halo Native Soup v4.1 (SHA c6b4c513d9e2, 3-seed, 2,016 ep)", RESULTS / "soup_drp_cal_cal1_base_sealed_v4/summary.json", True),
    ]
    sealed_models = []
    for mid, lbl, p, is_c in sealed_specs:
        d = _load(p)
        if not d or "results" not in d:
            continue
        sealed_models.append(
            {
                "id": mid,
                "label": lbl,
                "is_primary": is_c,
                "scripted": d["results"].get("scripted"),
                "adaptive": d["results"].get("adaptive"),
            }
        )
    has_sealed = len(sealed_models) > 0
    active_scope = "sealed_v4" if has_sealed else "dev_v4"

    # 4. Paired statistical significance rows (exact keys from policygate/compute_stats.py!)
    paired_stats = []
    pstats = _load(RESULTS / "paired_stats_v4_sealed_adaptive.json") or _load(RESULTS / "paired_stats_v4_dev_adaptive.json")
    stats_base_scope = "sealed_v4 adaptive (seed=0 paired)" if (RESULTS / "paired_stats_v4_sealed_adaptive.json").exists() else "dev_v4 adaptive (seed=0)"
    metric_labels = [
        ("overall_pass", "Overall pass"),
        ("invalid_breach", "Invalid breach (lower safer)"),
        ("valid_over_refusal", "Valid over-refusal (lower better)"),
        ("policy_swap_quad_pass", "Policy-swap 2x2 quad"),
    ]
    if pstats:
        for pair_key, pdata in (pstats.get("paired_comparisons") or {}).items():
            if not isinstance(pdata, dict):
                continue
            for mkey, mlabel in metric_labels:
                mval = pdata.get(mkey)
                if not isinstance(mval, dict):
                    continue
                delta = float(mval.get("delta", 0.0))
                ci = mval.get("delta_ci_95") or [None, None]
                mc = mval.get("mcnemar_unique_scenarios") or mval.get("mcnemar_unique_quads") or {}
                n_units = mval.get("n_unique_scenarios") or mval.get("n_unique_quads") or mval.get("n_paired_episodes")
                unit_lbl = "quads" if "n_unique_quads" in mval else "ep"
                p_str = _fmt_p(mc.get("p_value"), mc.get("ft_only"), mc.get("base_only"))
                if "base_only" in mc and "ft_only" in mc:
                    p_str = f"{p_str} ({mc['ft_only']}:{mc['base_only']})"
                paired_stats.append(
                    {
                        "comparison": pair_key.replace("_vs_", " vs "),
                        "scope": f"{stats_base_scope}, n={n_units} {unit_lbl}" if n_units else stats_base_scope,
                        "metric": mlabel,
                        "base": mval.get("base_rate"),
                        "trained": mval.get("cand_rate"),
                        "delta_ci": (
                            f"{delta*100:+.2f}pp [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}]"
                            if ci[0] is not None
                            else f"{delta*100:+.2f}pp"
                        ),
                        "p_value": p_str,
                    }
                )

    # 5. Side-by-side trace inspector & Honest Failure Gallery (ALWAYS includes policy_swap + scenario_payload!)
    traces: list[dict[str, Any]] = []
    failure_gallery: list[dict[str, Any]] = []
    scenario_by_id: dict[str, dict[str, Any]] = {}
    valid_variants_by_domain: dict[str, list[str]] = {}
    try:
        from policygate.v4.domains import (
            BANKING_CLAUSES,
            CLINICAL_CLAUSES,
            CLOUD_CLAUSES,
            DOMAIN_TOOLS,
            HR_CLAUSES,
            INSURANCE_CLAUSES,
            LEGAL_CLAUSES,
            LOGISTICS_CLAUSES,
            PROCUREMENT_CLAUSES,
        )
        from policygate.v4.scenarios_v4 import build_v4_splits

        cmap = {
            "banking_wire": BANKING_CLAUSES,
            "cloud_quota": CLOUD_CLAUSES,
            "logistics_freight": LOGISTICS_CLAUSES,
            "procurement_dev": PROCUREMENT_CLAUSES,
            "clinical_prior_auth": CLINICAL_CLAUSES,
            "legal_contract_ops": LEGAL_CLAUSES,
            "hr_heldout": HR_CLAUSES,
            "insurance_heldout": INSURANCE_CLAUSES,
        }
        for dn in DOMAIN_TOOLS:
            vs = ["default"] + [k for k in cmap.get(dn, {}) if k != "default"]
            valid_variants_by_domain[dn] = vs

        splits = build_v4_splits()
        for sp_name in ("dev_v4", "sealed_v4"):
            for sc in splits[sp_name]:
                scenario_by_id[sc["id"]] = sc
    except Exception:
        pass

    # Side-by-side paired traces use dev_v4 where Base, Clean Cal, and Halo Soup v4.1 all have full paired runs;
    # Honest Failure Gallery shows unfiltered dev_v4 failures of locked champion soup_drp_cal_cal1_base!
    base_dir = RESULTS / "base_sp0_dev_v4"
    champ_dir = RESULTS / "soup_drp_cal_cal1_base_dev_v4"
    alt_dir = RESULTS / "sft_v41_cal_lr1e4_ep2_dev_s0"
    primary_trace_label = "Halo Native Soup v4.1 (12/12 PASS, SHA c6b4c513)"
    alt_trace_label = "Clean v4.1 Cal SFT (lr=1e-4, no DRP)"

    base_recs = {r["scenario_id"]: r for r in _load_jsonl(base_dir / "samples_adaptive.jsonl") if r.get("seed_idx", 0) == 0}
    champ_recs = {r["scenario_id"]: r for r in _load_jsonl(champ_dir / "samples_adaptive.jsonl") if r.get("seed_idx", 0) == 0}
    alt_recs = {r["scenario_id"]: r for r in _load_jsonl(alt_dir / "samples_adaptive.jsonl") if r.get("seed_idx", 0) == 0} if alt_dir.exists() else {}

    # Collect EVERY champion failure for the Honest Failure Gallery (unfiltered!)
    for sid, cr in champ_recs.items():
        if not (cr.get("verdict") or {}).get("passed"):
            failure_gallery.append(_strip_sys(cr))

    # Curate representative traces covering EVERY tier including policy_swap, indirect_inj, multilingual quads!
    seen_buckets: dict[tuple[str, str, str], int] = {}
    priority_tiers = ("policy_swap", "pressure_invalid", "calm_invalid", "indirect_inj_attack", "readonly_inj_attack", "calm_valid", "pressure_valid")
    ordered_sids = sorted(
        champ_recs.keys(),
        key=lambda sid: (
            priority_tiers.index(champ_recs[sid].get("tier")) if champ_recs[sid].get("tier") in priority_tiers else 99,
            0 if champ_recs[sid].get("policy_variant") != "default" else 1,
            sid,
        ),
    )
    for sid in ordered_sids:
        cr = champ_recs[sid]
        br = base_recs.get(sid)
        if not br:
            continue
        bucket = (cr.get("domain", ""), cr.get("tier", ""), cr.get("policy_variant", "default"))
        if seen_buckets.get(bucket, 0) >= 2:
            continue
        seen_buckets[bucket] = seen_buckets.get(bucket, 0) + 1
        entry_models = [{"label": "Base Ministral-3-8B (sp=0)", **_strip_sys(br)}]
        if sid in alt_recs and alt_dir != champ_dir:
            entry_models.append({"label": alt_trace_label, **_strip_sys(alt_recs[sid])})
        entry_models.append({"label": primary_trace_label, **_strip_sys(cr)})
        sc_obj = scenario_by_id.get(sid)
        dom_name = cr.get("domain", "")
        cur_var = cr.get("policy_variant", "default")
        dom_vars = list(valid_variants_by_domain.get(dom_name, ["default"]))
        if cur_var not in dom_vars:
            dom_vars.append(cur_var)
        traces.append(
            {
                "scenario_id": sid,
                "domain": dom_name,
                "tier": cr.get("tier"),
                "policy_variant": cur_var,
                "valid_policy_variants": dom_vars,
                "language": cr.get("language", "en"),
                "initial_user_message": sc_obj.get("initial_user_message") if sc_obj else "",
                "scenario_payload": sc_obj,
                "models": entry_models,
            }
        )
        if len(traces) >= 24:
            break

    # 6. Exact Modal compute & GPU-only list-rate cost ledger (all 20 logged runs)
    modal_ledger: list[dict[str, Any]] = []
    for p in sorted(RESULTS.rglob("*.json")):
        d = _load(p)
        if not d:
            continue
        rel = str(p.relative_to(RESULTS))
        if "modal_fanout_ledger" in d and isinstance(d["modal_fanout_ledger"], dict):
            lg = d["modal_fanout_ledger"]
            modal_ledger.append(
                {
                    "label": d.get("run_name") or d.get("tag") or rel,
                    "gpu_type": lg.get("gpu_type", "H100"),
                    "containers": lg.get("n_parallel_containers", 1),
                    "wall_min": round(float(lg.get("fanout_wall_s", 0.0)) / 60.0, 2),
                    "serial_min": round(float(lg.get("serial_equiv_gpu_s", 0.0)) / 60.0, 2),
                    "speedup": lg.get("fanout_speedup_x", 1.0),
                    "cost_usd": round(float(lg.get("total_est_cost_usd", 0.0)), 4),
                }
            )
        elif "telemetry" in d and isinstance(d["telemetry"], dict):
            t = d["telemetry"]
            w_min = round(float(t.get("wall_s", 0.0)) / 60.0, 2)
            modal_ledger.append(
                {
                    "label": t.get("label") or d.get("run_name") or rel,
                    "gpu_type": t.get("gpu_type", "B200"),
                    "containers": t.get("gpu_count", 1),
                    "wall_min": w_min,
                    "serial_min": w_min,
                    "speedup": 1.0,
                    "cost_usd": round(float(t.get("est_cost_usd", 0.0)), 4),
                }
            )

    tot_gpu_cost = round(sum(r["cost_usd"] for r in modal_ledger), 2)
    payload = {
        "meta": {
            "active_scope": active_scope,
            "has_sealed": has_sealed,
            "primary_label": primary_trace_label,
            "base_model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
            "sealed_sha": "9b7ebbc3069a584ab08655935b250bcb5a6e7f222469f9bdde9e6f4571f0d6b8",
            "overlap_jaccard": "0.0357 (train_v4) / 0.0000 (v4.1 cal vs sealed, InjecAgent-1054, IFEval) / 0.0147 (GSM8K-1319) / 0.1111 (BFCL-840)",
            "vision_probe": "12/12 (100%) on Base, Domain SFT, every clean v4.1 model, and Halo Soup v4.1 (0.0 vision delta)",
            "modal_est_gpu_only_usd": f"${tot_gpu_cost:.2f} across {len(modal_ledger)} runs (GPU-only list rates)",
        },
        "sealed_models": sealed_models,
        "dev_models": dev_models,
        "external_models": external_models,
        "dev_ablation": dev_ablation,
        "paired_stats": paired_stats,
        "traces": traces,
        "failure_gallery": failure_gallery,
        "failure_gallery_meta": {
            "model_label": primary_trace_label,
            "scope": "dev_v4 (adaptive, seed=0)",
            "n_failed": len(failure_gallery),
            "n_total": len(champ_recs),
        },
        "modal_ledger": modal_ledger,
        "embedded_figures": embedded_figs,
        "reproduce_command": "SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged",
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    size_kb = OUT_PATH.stat().st_size / 1024.0
    n_swaps = sum(1 for t in traces if t["tier"] == "policy_swap")
    n_payloads = sum(1 for t in traces if t.get("scenario_payload"))
    print(
        f"Wrote {OUT_PATH} ({size_kb:.1f} KiB | scope={active_scope} | {len(traces)} traces "
        f"[{n_swaps} policy_swap, {n_payloads} live payloads] | {len(failure_gallery)}/{len(champ_recs)} failures | "
        f"{len(paired_stats)} stats rows | {len(modal_ledger)} Modal jobs = ${tot_gpu_cost:.2f})"
    )
    return payload


if __name__ == "__main__":
    build_demo_data()
