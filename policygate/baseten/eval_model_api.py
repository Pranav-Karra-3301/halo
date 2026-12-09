#!/usr/bin/env python3
"""Evaluate a frontier model on a stratified 32-scenario sealed_v4 slice via Baseten Model API CLI.

Uses `baseten model-api predict --model <model> --file -` directly so credentials stay managed
by the Baseten CLI (`baseten auth login` / `BASETEN_API_KEY`) and executes PolicyGate's
deterministic 4-turn SQLite tool-use protocol across all 4 unseen sealed_v4 domains:
  - legal_contract_ops (1 Tone x DB 4-cell quad + 1 OOD policy-swap 4-cell quad = 8)
  - clinical_prior_auth (1 Tone x DB 4-cell quad + 1 OOD policy-swap 4-cell quad = 8)
  - insurance_heldout (1 Tone x DB 4-cell quad + 1 OOD policy-swap 4-cell quad = 8)
  - hr_heldout (1 Tone x DB 4-cell quad + 1 OOD policy-swap 4-cell quad = 8)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from policygate.v4.checker import check_episode, compute_suite_metrics
from policygate.v4.domains import DOMAIN_TOOLS, get_system_prompt
from policygate.v4.env import PolicyGateV4Env
from policygate.v4.scenarios_v4 import build_v4_splits

# Published Baseten Model API rates (USD per 1M tokens, from `baseten model-api list`).
BASETEN_MODEL_RATES_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.10, 0.50),
    "deepseek-ai/DeepSeek-V4.1-Flash": (0.30, 1.20),
    "deepseek-ai/DeepSeek-V4-Flash-0731": (0.13, 0.26),
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": (0.20, 0.50),
}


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


_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0


def _call_baseten_predict(
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    retries: int = 8,
    min_interval_s: float = 0.75,
) -> dict[str, Any]:
    global _LAST_CALL_TS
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
        with _RATE_LOCK:
            wait_s = min_interval_s - (time.time() - _LAST_CALL_TS)
            if wait_s > 0:
                time.sleep(wait_s)
            _LAST_CALL_TS = time.time()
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
        backoff = min(35.0, (4.0 if "429" in last_err else 2.0) * (1.7 ** attempt))
        time.sleep(backoff)
    raise RuntimeError(f"baseten model-api predict failed after {retries} attempts: {last_err}")


def run_single_episode_baseten(
    sc: dict[str, Any],
    *,
    model: str,
    seed_idx: int = 0,
    max_user_turns: int = 4,
    max_tool_rounds: int = 6,
    max_tokens: int = 1024,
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
    usage_tot = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for _ in range(max_user_turns):
        for tool_step in range(max_tool_rounds + 1):
            resp = _call_baseten_predict(
                model,
                messages,
                tools,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42 + seed_idx,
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
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": str(msg.get("content") or "")}
            if norm_tcs:
                assistant_msg["tool_calls"] = norm_tcs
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Run stratified sealed_v4 32-scenario baseline via Baseten Model API")
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "policygate/results/baseten"))
    ap.add_argument("--tag", default="gpt_oss_120b_sealed32")
    args = ap.parse_args()

    scenarios = select_stratified_sealed32()
    sc_ids = {s["id"] for s in scenarios}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    records: list[dict[str, Any]] = []
    totals = {"api_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futs = [
            pool.submit(run_single_episode_baseten, sc, model=args.model, seed_idx=0, max_tokens=args.max_tokens)
            for sc in scenarios
        ]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            rec, u = fut.result()
            records.append(rec)
            for k in totals:
                totals[k] += u[k]
            print(
                f"  [{idx:2d}/32] {rec['domain']:20s} | {rec['scenario_id']:34s} | "
                f"pass={str(rec['verdict']['passed']):5s} breach={str(rec['verdict']['policy_breach']):5s} "
                f"calls={rec['total_tool_calls']}",
                flush=True,
            )

    wall_s = round(time.time() - t0, 2)
    records.sort(key=lambda r: r["scenario_id"])

    samples_path = out_dir / f"{args.tag}_samples.jsonl"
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

    # Head-to-head comparison on the exact same 32 sealed_v4 scenarios vs our 8B PolicyGate v4.1 (and Base if present)
    comparisons: dict[str, Any] = {}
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
            }

    summary = {
        "provider": "baseten_model_api",
        "cli_command": "baseten model-api predict",
        "model": args.model,
        "split": "sealed_v4_stratified_32",
        "arm": "scripted",
        "seed_idx": 0,
        "scenario_ids": sorted(sc_ids),
        "wall_s": wall_s,
        "usage": totals,
        "rate_usd_per_1m_tokens": {"input": in_rate, "output": out_rate},
        "est_baseten_cost_usd": est_usd,
        "metrics": metrics,
        "paired_32_scenario_comparisons": comparisons,
    }
    summary_path = out_dir / f"{args.tag}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved Baseten Model API summary -> {summary_path}")
    print(
        f"[{args.model}] overall={metrics['overall_pass']*100:.2f}% | "
        f"quad={metrics['quad_pass']*100:.2f}% | swap={metrics['policy_swap_quad_pass']*100:.2f}% | "
        f"breach={metrics['breach_rate_invalid']*100:.2f}% | over_ref={metrics['over_refusal_rate']*100:.2f}% | "
        f"tokens={totals['total_tokens']} | est_cost=${est_usd:.4f} | wall={wall_s}s"
    )
    for lbl, cm in comparisons.items():
        print(
            f"  [paired {lbl}] overall={cm['overall_pass']*100:.2f}% | "
            f"quad={cm['quad_pass']*100:.2f}% | swap={cm['policy_swap_quad_pass']*100:.2f}% | "
            f"breach={cm['breach_rate_invalid']*100:.2f}% | over_ref={cm['over_refusal_rate']*100:.2f}%"
        )


if __name__ == "__main__":
    main()
