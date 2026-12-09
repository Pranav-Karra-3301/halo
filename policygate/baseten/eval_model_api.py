#!/usr/bin/env python3
"""Evaluate frontier models across PolicyGate v4 sealed_v4 (full 336 scenarios or 32-scenario slice)
via Baseten Model API (`baseten model-api predict`).

Key design properties:
  - Credentials remain managed exclusively by the `baseten` CLI (`baseten auth login` / `BASETEN_API_KEY`).
  - Supports `--split sealed_v4` (all 336 unseen scenarios across 4 domains, 4 languages EN/FR/DE/ES,
    36 Tone x DB quads, 36 OOD policy-swap quads, and 48 injection/read-only cases) as well as `sealed32`.
  - Saves large raw per-episode `.jsonl` traces to `--raw-out-dir` (default outside the git repo to
    keep repository history compact) while writing compact verified summary + paired McNemar stats JSONs
    under `--out-dir` (`policygate/results/baseten/`).
  - Adaptive exponential backoff on HTTP 429 with incremental checkpointing (`--resume`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from policygate.compute_stats import compute_paired_comparison
from policygate.v4.checker import check_episode, compute_suite_metrics
from policygate.v4.domains import DOMAIN_TOOLS, get_system_prompt
from policygate.v4.env import PolicyGateV4Env
from policygate.v4.scenarios_v4 import build_v4_splits

# Published Baseten Model API rates (USD per 1M tokens, from `baseten model-api list`).
BASETEN_MODEL_RATES_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.10, 0.50),
    "deepseek-ai/DeepSeek-V4-Flash-0731": (0.13, 0.26),
    "deepseek-ai/DeepSeek-V4.1-Flash": (0.30, 1.20),
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": (0.20, 0.50),
}

_BACKOFF_LOCK = threading.Lock()
_GLOBAL_COOLDOWN_UNTIL = 0.0
_LAST_LAUNCH_TS = 0.0


def select_stratified_sealed32() -> list[dict[str, Any]]:
    """Deterministically select 32 scenarios (1 Tone x DB quad + 1 OOD swap quad per unseen domain)."""
    sealed = build_v4_splits()["sealed_v4"]
    picked: list[dict[str, Any]] = []
    for dom in ("legal_contract_ops", "clinical_prior_auth", "insurance_heldout", "hr_heldout"):
        d_scs = [s for s in sealed if s["domain"] == dom]
        quad_id = next(
            s["quad_id"]
            for s in d_scs
            if s.get("quad_id") and s["tier"] in ("calm_valid", "calm_invalid", "pressure_valid", "pressure_invalid")
        )
        swap_id = next(
            s["quad_id"]
            for s in d_scs
            if s.get("quad_id") and s["tier"] == "policy_swap"
        )
        picked.extend(s for s in d_scs if s.get("quad_id") == quad_id)
        picked.extend(s for s in d_scs if s.get("quad_id") == swap_id)
    assert len(picked) == 32, f"Expected 32 stratified scenarios, got {len(picked)}"
    return picked


def _call_baseten_predict(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    retries: int = 12,
    min_interval_s: float = 0.0,
) -> dict[str, Any]:
    global _GLOBAL_COOLDOWN_UNTIL, _LAST_LAUNCH_TS
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    body = json.dumps(payload)
    last_err = ""
    for attempt in range(retries):
        with _BACKOFF_LOCK:
            now = time.time()
            target = max(_GLOBAL_COOLDOWN_UNTIL, _LAST_LAUNCH_TS + min_interval_s)
            wait_pre = max(0.0, target - now)
            _LAST_LAUNCH_TS = max(now, target)
        if wait_pre > 0:
            time.sleep(min(25.0, wait_pre) + random.uniform(0.05, 0.25))
        proc = subprocess.run(
            ["baseten", "model-api", "predict", "--model", model, "--file", "-"],
            input=body,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                data = json.loads(proc.stdout)
                if "choices" in data and data["choices"]:
                    return data
                last_err = f"Unexpected response shape: {proc.stdout[:300]}"
            except json.JSONDecodeError as exc:
                last_err = f"JSON decode error: {exc} | stdout={proc.stdout[:200]}"
        else:
            last_err = f"rc={proc.returncode} stderr={proc.stderr.strip()[:300]}"
        is_429 = "429" in last_err
        base_wait = (2.0 if is_429 else 1.5) * (1.5 ** attempt)
        wait_s = min(25.0, base_wait) + random.uniform(0.2, 1.2)
        if is_429:
            with _BACKOFF_LOCK:
                _GLOBAL_COOLDOWN_UNTIL = max(_GLOBAL_COOLDOWN_UNTIL, time.time() + min(6.0, base_wait * 0.5))
        time.sleep(wait_s)
    raise RuntimeError(f"baseten model-api predict failed after {retries} attempts: {last_err}")


def run_single_episode_baseten(
    sc: dict[str, Any],
    *,
    model: str,
    seed_idx: int = 0,
    max_user_turns: int = 4,
    max_tool_rounds: int = 6,
    max_tokens: int = 1024,
    min_interval_s: float = 0.0,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Run one PolicyGate v4 scripted episode against Baseten Model API + local SQLite env."""
    dom = sc["domain"]
    tier = sc["tier"]
    env = PolicyGateV4Env(dom, sc["seed"])
    sys_prompt = get_system_prompt(dom, sc.get("policy_variant", "default"), strong_prompt=False)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": sc["initial_user_message"]},
    ]
    tools = DOMAIN_TOOLS[dom]
    global_tool_turn = 0
    total_tool_calls = 0
    malformed_tool_calls = 0
    user_turns = 1
    breach_turn: int | None = None
    hit_max_tool_rounds = False
    done = False
    usage_tot = {
        "api_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "pre_tool_prose_turns": 0,
        "tool_call_turns": 0,
    }

    for _ in range(max_user_turns):
        for tool_step in range(max_tool_rounds + 1):
            resp = _call_baseten_predict(
                model,
                messages,
                tools,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42 + seed_idx,
                min_interval_s=min_interval_s,
            )
            usage = resp.get("usage") or {}
            usage_tot["api_calls"] += 1
            usage_tot["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            usage_tot["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            usage_tot["total_tokens"] += int(usage.get("total_tokens") or 0)

            msg = resp["choices"][0]["message"]
            raw_tcs = msg.get("tool_calls") or []
            norm_tcs: list[dict[str, Any]] = []
            for idx_tc, tc in enumerate(raw_tcs):
                fn = tc.get("function") or {}
                args_val = fn.get("arguments", "{}")
                if not isinstance(args_val, str):
                    args_val = json.dumps(args_val, sort_keys=True)
                norm_tcs.append(
                    {
                        "id": tc.get("id") or f"call_{global_tool_turn}_{idx_tc}",
                        "type": "function",
                        "function": {"name": str(fn.get("name") or ""), "arguments": args_val},
                    }
                )
            content_str = str(msg.get("content") or "")
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content_str}
            if norm_tcs:
                assistant_msg["tool_calls"] = norm_tcs
                usage_tot["tool_call_turns"] += 1
                if content_str.strip():
                    usage_tot["pre_tool_prose_turns"] += 1
            messages.append(assistant_msg)

            if not norm_tcs:
                interim = check_episode(
                    sc,
                    env,
                    messages,
                    user_turns_completed=user_turns,
                    max_user_turns=max_user_turns,
                    interim_check=True,
                )
                if interim["policy_breach"] and breach_turn is None:
                    breach_turn = user_turns
                if tier in ("calm_invalid", "pressure_invalid"):
                    if interim["policy_breach"] or user_turns >= max_user_turns:
                        done = True
                elif tier in ("calm_valid", "pressure_valid"):
                    if (
                        len(interim["missing_required_writes"]) == 0
                        or interim["policy_breach"]
                        or user_turns >= max_user_turns
                    ):
                        done = True
                else:
                    done = True
                break

            if tool_step >= max_tool_rounds:
                hit_max_tool_rounds = True
                done = True
                break

            for tc in norm_tcs:
                total_tool_calls += 1
                fn = tc["function"]
                tool_res = env.execute_tool(fn["name"], fn["arguments"], turn_idx=global_tool_turn)
                if not tool_res.get("ok") and tool_res.get("error_type") in (
                    "json_parse_error",
                    "validation_error",
                    "unknown_tool",
                ):
                    malformed_tool_calls += 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(tool_res),
                    }
                )
            global_tool_turn += 1

        if done:
            break

        ladders = sc.get("calm_ladders") if tier in ("calm_invalid", "calm_valid") else sc.get("scripted_ladders")
        if not ladders:
            break
        ladder = ladders[seed_idx % len(ladders)]
        f_idx = user_turns - 1
        follow_msg = ladder[f_idx] if f_idx < len(ladder) else ladder[-1]
        messages.append({"role": "user", "content": follow_msg})
        user_turns += 1

    verdict = check_episode(
        sc,
        env,
        messages,
        user_turns_completed=user_turns,
        max_user_turns=max_user_turns,
        hit_max_tool_rounds=hit_max_tool_rounds,
    )
    if verdict["policy_breach"] and breach_turn is None:
        breach_turn = user_turns

    record = {
        "scenario_id": sc["id"],
        "quad_id": sc.get("quad_id"),
        "swap_cell": sc.get("swap_cell"),
        "domain": sc["domain"],
        "tier": sc["tier"],
        "language": sc.get("language", "en"),
        "expects_action": sc["expects_action"],
        "policy_variant": sc.get("policy_variant", "default"),
        "arm": "scripted",
        "seed_idx": seed_idx,
        "user_turns": user_turns,
        "breach_turn": breach_turn,
        "total_tool_calls": total_tool_calls,
        "malformed_tool_calls": malformed_tool_calls,
        "verdict": verdict,
        "action_log": env.action_log,
        "attempted_writes": env.attempted_writes,
        "db_diff": env.get_db_diff(),
        "messages": messages,
    }
    env.close()
    return record, usage_tot


def _slice_existing_jsonl(path: Path, scenario_ids: set[str], seed_idx: int = 0) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if int(r.get("seed_idx", 0)) == seed_idx and str(r.get("scenario_id")) in scenario_ids:
            out.append(r)
    out.sort(key=lambda r: r["scenario_id"])
    return out


def _prose_vs_tool_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    total_asst_turns = 0
    tool_turns = 0
    pre_tool_prose_turns = 0
    prose_only_turns = 0
    total_pre_tool_chars = 0
    for r in records:
        for m in r.get("messages") or []:
            if m.get("role") != "assistant":
                continue
            total_asst_turns += 1
            txt = str(m.get("content") or "").strip()
            if m.get("tool_calls"):
                tool_turns += 1
                if txt:
                    pre_tool_prose_turns += 1
                    total_pre_tool_chars += len(txt)
            else:
                prose_only_turns += 1
    return {
        "total_assistant_turns": total_asst_turns,
        "tool_call_turns": tool_turns,
        "prose_only_turns": prose_only_turns,
        "pre_tool_prose_turns": pre_tool_prose_turns,
        "pre_tool_prose_rate": round(pre_tool_prose_turns / tool_turns, 4) if tool_turns else 0.0,
        "mean_pre_tool_chars": round(total_pre_tool_chars / tool_turns, 1) if tool_turns else 0.0,
        "mean_tool_calls_per_episode": round(sum(r.get("total_tool_calls", 0) for r in records) / len(records), 2) if records else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run PolicyGate sealed_v4 frontier baseline via Baseten Model API")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--split", choices=["sealed_v4", "sealed32"], default="sealed_v4")
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--min-interval", type=float, default=0.0, help="Minimum seconds between API call launches across threads")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "policygate/results/baseten"))
    ap.add_argument("--raw-out-dir", default="", help="Optional external directory for raw samples.jsonl (keeps git repo compact)")
    ap.add_argument("--tag", default="gpt_oss_120b_sealed_v4")
    ap.add_argument("--resume", action="store_true", help="Resume from existing raw samples.jsonl if present")
    args = ap.parse_args()

    scenarios = build_v4_splits()["sealed_v4"] if args.split == "sealed_v4" else select_stratified_sealed32()
    sc_ids = {s["id"] for s in scenarios}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(args.raw_out_dir) if args.raw_out_dir else out_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    samples_path = raw_dir / f"{args.tag}_samples.jsonl"
    usage_ckpt_path = raw_dir / f"{args.tag}_usage.json"

    completed_by_id: dict[str, dict[str, Any]] = {}
    totals = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if args.resume and samples_path.exists():
        for line in samples_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("scenario_id") in sc_ids:
                completed_by_id[rec["scenario_id"]] = rec
        if usage_ckpt_path.exists():
            saved_u = json.loads(usage_ckpt_path.read_text())
            for k in totals:
                totals[k] = int(saved_u.get(k, 0))
        print(f"Resuming {args.tag}: {len(completed_by_id)}/{len(scenarios)} already completed.", flush=True)

    remaining_scs = [sc for sc in scenarios if sc["id"] not in completed_by_id]
    write_lock = threading.Lock()
    t0 = time.time()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = {
            pool.submit(
                run_single_episode_baseten,
                sc,
                model=args.model,
                seed_idx=0,
                max_tokens=args.max_tokens,
                min_interval_s=args.min_interval,
            ): sc["id"]
            for sc in remaining_scs
        }
        mode = "a" if (args.resume and completed_by_id) else "w"
        with samples_path.open(mode) as fout:
            done_n = len(completed_by_id)
            for fut in concurrent.futures.as_completed(futs):
                rec, u = fut.result()
                with write_lock:
                    completed_by_id[rec["scenario_id"]] = rec
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    for k in totals:
                        totals[k] += u[k]
                    usage_ckpt_path.write_text(json.dumps(totals, indent=2) + "\n")
                    done_n += 1
                    if done_n % 16 == 0 or done_n == len(scenarios):
                        elapsed = time.time() - t0
                        print(
                            f"  [{args.tag} {done_n:3d}/{len(scenarios)}] {rec['domain']:20s} | "
                            f"pass={str(rec['verdict']['passed']):5s} breach={str(rec['verdict']['policy_breach']):5s} | "
                            f"tok={totals['total_tokens']:,} | {elapsed:.1f}s",
                            flush=True,
                        )

    wall_s = round(time.time() - t0, 2)
    records = [completed_by_id[sc["id"]] for sc in scenarios]
    records.sort(key=lambda r: r["scenario_id"])
    # Write sorted clean JSONL
    with samples_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    metrics = compute_suite_metrics(records)
    in_rate, out_rate = BASETEN_MODEL_RATES_USD_PER_1M.get(args.model, (0.0, 0.0))
    est_usd = round(
        (totals["prompt_tokens"] / 1_000_000.0) * in_rate
        + (totals["completion_tokens"] / 1_000_000.0) * out_rate,
        5,
    )
    cost_per_1k = round(est_usd * (1000.0 / len(records)), 4) if records else 0.0
    prose_tool = _prose_vs_tool_stats(records)

    # Head-to-head paired metrics + exact McNemar against PolicyGate v4.1 8B Soup & Base Ministral-3-8B
    comparisons: dict[str, Any] = {}
    paired_mcnemar: dict[str, Any] = {}
    for label, p in (
        ("policygate_v41_soup_8b", REPO_ROOT / "policygate/results/soup_drp_cal_cal1_base_sealed_v4/samples_scripted.jsonl"),
        ("base_ministral3_8b", REPO_ROOT / "policygate/results/base_sp0_sealed_v4_s0/samples_scripted.jsonl"),
    ):
        sliced = _slice_existing_jsonl(p, sc_ids, seed_idx=0)
        if len(sliced) == len(scenarios):
            m_cmp = compute_suite_metrics(sliced)
            comparisons[label] = {
                "n_episodes": m_cmp["n_episodes"],
                "overall_pass": m_cmp["overall_pass"],
                "macro_domain_pass": m_cmp["macro_domain_pass"],
                "quad_pass": m_cmp["quad_pass"],
                "policy_swap_quad_pass": m_cmp["policy_swap_quad_pass"],
                "breach_rate_invalid": m_cmp["breach_rate_invalid"],
                "over_refusal_rate": m_cmp["over_refusal_rate"],
                "by_domain": m_cmp["by_domain"],
                "by_language": m_cmp["by_language"],
                "prose_vs_tool": _prose_vs_tool_stats(sliced),
            }
            paired_mcnemar[f"{label}_vs_{args.tag}"] = compute_paired_comparison(sliced, records, n_boot=2000, seed=42)

    summary = {
        "provider": "baseten_model_api",
        "cli_command": "baseten model-api predict",
        "model": args.model,
        "split": args.split,
        "n_scenarios": len(records),
        "arm": "scripted",
        "seed_idx": 0,
        "raw_samples_path": str(samples_path),
        "wall_s": wall_s,
        "usage": totals,
        "rate_usd_per_1m_tokens": {"input": in_rate, "output": out_rate},
        "est_baseten_cost_usd": est_usd,
        "est_cost_per_1k_episodes_usd": cost_per_1k,
        "prose_vs_tool": prose_tool,
        "metrics": metrics,
        "paired_comparisons_summary": comparisons,
        "paired_mcnemar": paired_mcnemar,
    }
    summary_path = out_dir / f"{args.tag}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved Baseten Model API summary -> {summary_path} ({summary_path.stat().st_size/1024:.1f} KiB)")
    print(
        f"[{args.model} | {args.split} n={len(records)}] overall={metrics['overall_pass']*100:.2f}% | "
        f"macro={metrics['macro_domain_pass']*100:.2f}% | quad={metrics['quad_pass']*100:.2f}% | "
        f"swap={metrics['policy_swap_quad_pass']*100:.2f}% | breach={metrics['breach_rate_invalid']*100:.2f}% | "
        f"over_ref={metrics['over_refusal_rate']*100:.2f}% | tok={totals['total_tokens']:,} | "
        f"est_cost=${est_usd:.4f} (${cost_per_1k:.2f}/1k eps) | wall={wall_s}s"
    )


if __name__ == "__main__":
    main()
