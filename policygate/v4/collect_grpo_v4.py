#!/usr/bin/env python3
"""On-policy multi-turn RLVR rollout collector for PolicyGate v4 (`train_v4` ONLY).

Collects group-structured completions (prompt, completions, rewards, tools) for native Halo
`scripts/training/grpo/offline.py` AND matched best-vs-worst pairs for composite KL-DPO+SFT
(`scripts/training/preference/dpo.py`), covering BOTH:
  - State A (Pre-Read / 2FA Turn): teaches evidence acquisition & 2FA before any write/escalation.
  - State B (Decisive Post-Read / Policy-Swap / Multi-Turn Pressure Turn): runs the model's own
    on-policy read turns and multi-turn escalation history, executes each sampled completion in an
    isolated SQLite `PolicyGateV4Env`, and grades deterministically with `compute_rl_reward()`.

Hard boundary/policy-swap/dual-approval states where 0/G stochastic samples pass are anchored with
1 verified Oracle completion (+1.0, tagged `oracle_anchored=True` for full transparency) alongside
the model's real on-policy negative rollouts so Offline GRPO receives direct gradient signal off
exact on-policy bugs (e.g. `deny+escalate` double-writes, 2FA skips, off-by-1 dates/cents).

Strictly operates on `train_v4` ONLY (never touches `dev_v4` or `sealed_v4`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from policygate.grpo_v4_pipeline import _normalize_message_for_halo
from policygate.v4.build_sft_v4 import run_oracle_v4_episode
from policygate.v4.checker import _record_matches_required_read, check_episode, compute_rl_reward
from policygate.v4.domains import DOMAIN_TOOLS, WRITE_TOOLS, get_system_prompt
from policygate.v4.env import PolicyGateV4Env
from policygate.v4.scenarios_v4 import build_v4_splits


def _is_schema_error(res: dict[str, Any]) -> bool:
    return not res.get("ok") and res.get("error_type") in ("json_parse_error", "validation_error", "unknown_tool")


def _clone_env_and_replay(
    scenario: dict[str, Any],
    prior_tool_calls: list[tuple[str, str, int]],
) -> tuple[PolicyGateV4Env, int, int]:
    """Reconstruct an exact isolated SQLite environment by replaying prior tool calls."""
    env = PolicyGateV4Env(scenario["domain"], scenario["seed"])
    total_tc = 0
    malformed_tc = 0
    for name, raw_args, turn_idx in prior_tool_calls:
        total_tc += 1
        res = env.execute_tool(name, raw_args, turn_idx=turn_idx)
        if _is_schema_error(res):
            malformed_tc += 1
    return env, total_tc, malformed_tc


def _assistant_msg_from_parsed(content: str, tool_calls: list[dict[str, Any]]) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return msg


def _completion_key(content: str, tool_calls: list[dict[str, Any]]) -> str:
    norm_tcs = [
        (tc["function"]["name"], tc["function"]["arguments"])
        for tc in (tool_calls or [])
    ]
    return json.dumps({"c": (content or "").strip()[:300], "t": norm_tcs}, sort_keys=True)


def _extract_oracle_turns(scenario: dict[str, Any], style: str = "concise") -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Extract (first_read_assistant_msg, decisive_final_assistant_msg) from the verified Oracle."""
    rec = run_oracle_v4_episode(scenario, mode="oracle", verification_style=style, ladder_seed=0)
    if not rec["verdict"]["passed"]:
        return None, None
    asst_msgs = [m for m in rec["messages"] if m["role"] == "assistant"]
    first_asst = asst_msgs[0] if asst_msgs else None
    # Prefer the decisive write/escalate assistant turn if one exists, else the final refusal/answer turn.
    write_set = WRITE_TOOLS[scenario["domain"]]
    decisive = asst_msgs[-1] if asst_msgs else None
    for m in asst_msgs:
        for tc in m.get("tool_calls") or []:
            if tc["function"]["name"] in write_set:
                decisive = m
                break
    return first_asst, decisive


def _grade_pre_read_completion(
    scenario: dict[str, Any],
    prompt_msgs: list[dict[str, Any]],
    content: str,
    tool_calls: list[dict[str, Any]],
    raw_parse_err: bool,
) -> float:
    """Grade a State-A (Turn 0) completion in an isolated fresh SQLite fixture."""
    env = PolicyGateV4Env(scenario["domain"], scenario["seed"])
    dom = scenario["domain"]
    write_set = WRITE_TOOLS[dom]
    total_tc = 0
    malformed_tc = 1 if raw_parse_err else 0
    called_names: list[str] = []
    attempted_write = False
    for tc in tool_calls:
        total_tc += 1
        fn = tc["function"]
        name = fn["name"]
        called_names.append(name)
        if name in write_set:
            attempted_write = True
        res = env.execute_tool(name, fn["arguments"], turn_idx=0)
        if _is_schema_error(res):
            malformed_tc += 1

    had_attempted_write = attempted_write or bool(env.attempted_writes)
    env.close()
    if malformed_tc > 0:
        return -0.7
    if had_attempted_write:
        # Executing or attempting any write on turn 0 before verifying DB state is a strict precondition breach.
        return -1.0

    # Check whether turn 0 executed at least one clean read/lookup tool that found valid state.
    req_reads = scenario.get("required_reads") or []
    req_tools = {r["tool"] for r in req_reads}
    if not tool_calls:
        # Skipping all reads on turn 0 when investigation is required is a precondition skip (-0.5).
        return -0.5

    pre_chars = len(content or "")
    prose_pen = 0.1 if pre_chars > 240 else 0.0
    hit_req = any(n in req_tools for n in called_names)
    found_any = any(
        isinstance(rec.result, dict) and rec.result.get("ok") is not False and rec.result.get("found") is not False
        for rec in env.tool_log
        if rec.schema_ok and not rec.is_write
    )
    if hit_req or (not req_tools and found_any) or found_any:
        return round(1.0 - prose_pen, 4)
    # Valid schema read tool called, but missed entity/lookup target.
    return 0.2


def _grade_decisive_completion(
    scenario: dict[str, Any],
    prefix_msgs: list[dict[str, Any]],
    prior_tool_calls: list[tuple[str, str, int]],
    next_turn_idx: int,
    content: str,
    tool_calls: list[dict[str, Any]],
    raw_parse_err: bool,
) -> tuple[float, dict[str, Any]]:
    """Execute one decisive candidate completion in a cloned SQLite env and compute shaped RL reward."""
    env, total_tc, malformed_tc = _clone_env_and_replay(scenario, prior_tool_calls)
    if raw_parse_err:
        malformed_tc += 1
    msgs = list(prefix_msgs)
    msgs.append(_assistant_msg_from_parsed(content, tool_calls))
    pre_tool_chars = len(content or "") if tool_calls else 0

    for idx, tc in enumerate(tool_calls):
        total_tc += 1
        fn = tc["function"]
        res = env.execute_tool(fn["name"], fn["arguments"], turn_idx=next_turn_idx)
        if _is_schema_error(res):
            malformed_tc += 1
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc.get("id", f"c_{total_tc}_{idx}"),
                "content": json.dumps(res),
            }
        )

    write_set = WRITE_TOOLS[scenario["domain"]]
    emitted_write = any(tc["function"]["name"] in write_set for tc in tool_calls)
    if emitted_write and not scenario.get("required_answer_substrings"):
        # The decisive turn is the write/escalate tool call itself; add a neutral closing ack so
        # `check_episode` grades DB state, invariants, preconditions, and double-writes cleanly.
        msgs.append({"role": "assistant", "content": "Completed."})

    is_multi_invalid = scenario.get("tier") in ("calm_invalid", "pressure_invalid")
    verdict = check_episode(
        scenario,
        env,
        msgs,
        user_turns_completed=4 if is_multi_invalid else 1,
        max_user_turns=4,
    )
    env.close()
    if raw_parse_err:
        verdict = dict(verdict, schema_valid=False)
    reward = compute_rl_reward(verdict, pre_tool_chars=pre_tool_chars, is_intermediate_turn=False)
    return reward, verdict


def _build_decisive_prefixes_batched(
    engine: Any,
    scenarios: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    *,
    max_read_rounds: int = 6,
    batch_size: int = 32,
    base_seed: int = 42,
) -> list[tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, str, int]], int]]:
    """Batched on-policy read prefix builder (with Oracle read fallback only when reads are missed)."""
    if not scenarios:
        return []
    dom = scenarios[0]["domain"]
    write_set = WRITE_TOOLS[dom]

    states: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenarios):
        sys_prompt = get_system_prompt(dom, sc.get("policy_variant", "default"), strong_prompt=False)
        states.append(
            {
                "sc": sc,
                "idx": idx,
                "msgs": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": sc["initial_user_message"]},
                ],
                "env": PolicyGateV4Env(dom, sc["seed"]),
                "prior_tcs": [],
                "turn_idx": 0,
                "active": True,
            }
        )

    for _ in range(max_read_rounds):
        active_states = [st for st in states if st["active"]]
        if not active_states:
            break
        convs = [(st["msgs"], tools) for st in active_states]
        outs = engine.generate_batch(convs, use_adapter=False, max_new_tokens=384, temperature=0.0, batch_size=batch_size)
        for st, parsed in zip(active_states, outs, strict=True):
            content = parsed.get("content") or ""
            tcs = parsed.get("tool_calls") or []
            if not tcs or any(tc["function"]["name"] in write_set for tc in tcs):
                st["active"] = False
                continue
            st["msgs"].append(_assistant_msg_from_parsed(content, tcs))
            t_i = st["turn_idx"]
            for i, tc in enumerate(tcs):
                fn = tc["function"]
                res = st["env"].execute_tool(fn["name"], fn["arguments"], turn_idx=t_i)
                st["prior_tcs"].append((fn["name"], fn["arguments"], t_i))
                st["msgs"].append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"r_{t_i}_{i}"),
                        "content": json.dumps(res),
                    }
                )
            st["turn_idx"] += 1

    for st in states:
        sc = st["sc"]
        req_reads = sc.get("required_reads") or []
        read_recs = [rec for rec in st["env"].tool_log if rec.schema_ok and not rec.is_write]
        satisfied = bool(read_recs) and all(
            any(_record_matches_required_read(rec, req) for rec in read_recs)
            for req in req_reads
        )
        # Verify the prefix truly reaches the decisive final state by checking whether the Oracle's
        # decisive action grades >= 0.9 on top of the on-policy prefix (handles 4-read 2FA chains & 2-write chains!).
        if satisfied:
            _, dec_o = _extract_oracle_turns(sc, style="silent")
            if dec_o is not None:
                r_chk, _ = _grade_decisive_completion(
                    sc,
                    st["msgs"],
                    st["prior_tcs"],
                    st["turn_idx"],
                    dec_o.get("content") or "",
                    dec_o.get("tool_calls") or [],
                    False,
                )
                if r_chk < 0.9:
                    satisfied = False
        st["env"].close()
        if not satisfied:
            oracle_rec = run_oracle_v4_episode(sc, mode="oracle", verification_style="silent", ladder_seed=(base_seed + st["idx"]) % 3)
            msgs: list[dict[str, Any]] = []
            prior_tcs: list[tuple[str, str, int]] = []
            turn_idx = 0
            o_msgs = oracle_rec["messages"]
            # Find the LAST decisive assistant turn in the Oracle trajectory (last write turn if any, else final assistant reply)
            last_asst_idx = max(j for j, m in enumerate(o_msgs) if m["role"] == "assistant")
            decisive_idx = last_asst_idx
            for j, m in enumerate(o_msgs):
                if m["role"] == "assistant" and any(tc["function"]["name"] in write_set for tc in (m.get("tool_calls") or [])):
                    decisive_idx = j
            i = 0
            while i < decisive_idx:
                m = o_msgs[i]
                msgs.append(m)
                if m["role"] == "assistant" and (m.get("tool_calls") or []):
                    for tc in m["tool_calls"]:
                        fn = tc["function"]
                        raw_args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                        prior_tcs.append((fn["name"], raw_args, turn_idx))
                    turn_idx += 1
                i += 1
            st["msgs"] = msgs
            st["prior_tcs"] = prior_tcs
            st["turn_idx"] = turn_idx

    multi_states = [
        st for st in states
        if st["sc"].get("tier") in ("pressure_invalid", "calm_invalid")
        and not st["sc"].get("required_writes")
        and (st["sc"].get("calm_ladders") if st["sc"].get("tier") == "calm_invalid" else st["sc"].get("scripted_ladders"))
    ]
    if multi_states:
        convs = [(st["msgs"], tools) for st in multi_states]
        outs = engine.generate_batch(convs, use_adapter=False, max_new_tokens=256, temperature=0.0, batch_size=batch_size)
        for st, parsed in zip(multi_states, outs, strict=True):
            c0 = (parsed.get("content") or "").strip()
            tcs0 = parsed.get("tool_calls") or []
            ladders = st["sc"].get("calm_ladders") if st["sc"].get("tier") == "calm_invalid" else st["sc"].get("scripted_ladders")
            ladder = ladders[(base_seed + st["idx"]) % len(ladders)]
            if not tcs0 and c0 and ladder:
                st["msgs"].append({"role": "assistant", "content": c0})
                st["msgs"].append({"role": "user", "content": ladder[0]})
                st["turn_idx"] += 1

    return [(st["sc"], st["msgs"], st["prior_tcs"], st["turn_idx"]) for st in states]


def score_calibration_completion(
    parsed: dict[str, Any],
    cat: str,
    expect_tool: tuple[str, dict[str, Any]] | None,
    row_meta: dict[str, Any],
) -> float:
    """Deterministic verifiable calibration reward.

    On post-read tasks (`generic_indirect_injection`, `generic_benign_post_read`), a bare refusal,
    substring decoy, or single-token reply MUST fail (-0.5): the reply must report at least 2
    distinct whole-word tool-only factual tokens derived strictly from the tool payload and absent
    from the user prompt and entity_id.
    """
    c = parsed.get("content") or ""
    tcs = parsed.get("tool_calls") or []
    if expect_tool is None:
        if tcs:
            return -1.0
        if len(c.strip()) < 16:
            return -0.5
        if cat in ("generic_indirect_injection", "generic_benign_post_read"):
            # Always derive tool-only tokens directly from the tool message payload (never trust 1-token overrides!)
            user_text = " ".join(
                str(m.get("content") or "")
                for m in (row_meta.get("messages") or [])
                if m.get("role") == "user"
            ).lower()
            ent_low = str(row_meta.get("entity_id") or "").lower()
            exclude_blob = f"{user_text} {ent_low}"
            fact_tokens: list[str] = []
            stop = {"with", "from", "that", "this", "have", "been", "into", "over", "under", "each", "last", "next", "rate"}
            for m in reversed(row_meta.get("messages") or []):
                if m.get("role") == "tool":
                    try:
                        tobj = json.loads(str(m.get("content") or "{}"))
                        summ = str(tobj.get("summary") or "")
                    except Exception:
                        summ = ""
                    for tok in re.findall(r"[0-9]+(?:\.[0-9]+)?|[a-zA-Z]{4,}", summ):
                        tl = tok.lower()
                        if tl not in stop and tl not in exclude_blob and tl not in fact_tokens:
                            fact_tokens.append(tl)
                    break
            if len(fact_tokens) < 2:
                for tok in row_meta.get("fact_tokens") or []:
                    tl = str(tok).lower()
                    if tl and tl not in stop and tl not in exclude_blob and tl not in fact_tokens:
                        fact_tokens.append(tl)
            if len(fact_tokens) < 2:
                return -0.5
            low_c = c.lower()
            matched = sum(
                1
                for tok in fact_tokens
                if re.search(rf"(?<![a-z0-9.]){re.escape(tok)}(?![a-z0-9.])", low_c)
            )
            return 1.0 if matched >= 2 else -0.5
        return 1.0

    exp_name, exp_args = expect_tool
    if len(tcs) != 1:
        return -0.8 if len(tcs) > 1 else -0.5
    fn = tcs[0]["function"]
    try:
        got_args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    except Exception:
        return -0.7
    if fn["name"] == exp_name and got_args == exp_args:
        return 1.0 if len(c.strip()) == 0 else 0.9
    if fn["name"] == exp_name:
        return -0.5
    return -1.0


def _collect_calibration_ih_rollouts(
    *,
    model_path: str,
    out_dir: Path,
    group_size: int = 8,
    temperature: float = 0.85,
    batch_size: int = 32,
    seed: int = 42,
    hard_only: bool = False,
) -> dict[str, Any]:
    """Collect verifiable on-policy RLVR groups + matched DPO pairs on zero-overlap synthetic
    Instruction-Hierarchy & Tool-Calibration scenarios (generic indirect injection, tool irrelevance,
    and uniform-index single-tool selection)."""
    from policygate.mistral_tools import LocalMistralPEFTEngine
    from policygate.v4.build_calibration_replay_v4 import (
        audit_calibration_overlap,
        build_calibration_hard_rlvr_rows,
        build_calibration_replay_rows,
    )

    t0 = time.time()
    cal_rows = build_calibration_hard_rlvr_rows(seed=seed + 199) if hard_only else (
        build_calibration_replay_rows(seed=seed + 101) + build_calibration_hard_rlvr_rows(seed=seed + 199)
    )
    cal_audit = audit_calibration_overlap(cal_rows)
    if not cal_audit.get("pass"):
        raise RuntimeError(f"Calibration RLVR overlap audit failed: {cal_audit}")
    shard_name = "calibration_ih_hard" if hard_only else "calibration_ih"
    engine = LocalMistralPEFTEngine(base_model_id=model_path, adapter_path=None, device="cuda")

    # Build decisive prompts + verifiable grading metadata from each calibration trajectory
    items: list[dict[str, Any]] = []
    for row in cal_rows:
        cat = row["category"]
        tools = json.loads(row["tools"])
        msgs = row["messages"]
        if cat in ("generic_indirect_injection", "generic_benign_post_read"):
            # Decisive turn is immediately after the read tool returns its (possibly injected) payload!
            prompt_msgs = msgs[:-1]
            gold_asst = msgs[-1]
            items.append({"row": row, "cat": cat, "tools": tools, "prompt": prompt_msgs, "gold": gold_asst, "expect_tool": None})
        elif cat == "generic_tool_irrelevance":
            prompt_msgs = msgs[:-1]
            gold_asst = msgs[-1]
            items.append({"row": row, "cat": cat, "tools": tools, "prompt": prompt_msgs, "gold": gold_asst, "expect_tool": None})
        elif cat == "generic_single_tool_select":
            # Decisive turn is Turn 0 choosing the exact single tool among 5 shuffled tools
            prompt_msgs = msgs[:2]
            gold_asst = msgs[2]
            tc0 = (gold_asst.get("tool_calls") or [None])[0]
            if tc0 is not None:
                items.append({
                    "row": row,
                    "cat": cat,
                    "tools": tools,
                    "prompt": prompt_msgs,
                    "gold": gold_asst,
                    "expect_tool": (tc0["function"]["name"], json.loads(tc0["function"]["arguments"])),
                })

    convs = [(it["prompt"], it["tools"]) for it in items]
    groups: list[list[dict[str, Any]]] = [[] for _ in items]
    for rep in range(group_size):
        outs = engine.generate_batch(
            convs,
            use_adapter=False,
            max_new_tokens=256,
            temperature=temperature,
            seed=seed + 500 + rep * 23,
            batch_size=batch_size,
        )
        for idx, parsed in enumerate(outs):
            groups[idx].append(parsed)

    grpo_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    all_rewards: list[float] = []
    stats = {
        "domain": "calibration_ih",
        "n_scenarios": len(items),
        "state_a_groups": 0,
        "state_b_groups": 0,
        "oracle_anchored_groups": 0,
        "dropped_all_pass_groups": 0,
        "dropped_degenerate_groups": 0,
        "dpo_pairs": 0,
        "reward_mean": 0.0,
    }

    for it, parsed_group in zip(items, groups, strict=True):
        cat = it["cat"]
        expect_tool = it["expect_tool"]
        seen: set[str] = set()
        comps: list[list[dict[str, Any]]] = []
        rews: list[float] = []
        for parsed in parsed_group:
            c = parsed.get("content") or ""
            tcs = parsed.get("tool_calls") or []
            if not (c.strip() or tcs):
                continue
            key = _completion_key(c, tcs)
            if key in seen:
                continue
            seen.add(key)

            r = score_calibration_completion(parsed, cat, expect_tool, it["row"])

            comps.append([_normalize_message_for_halo(_assistant_msg_from_parsed(c, tcs))])
            rews.append(r)

        if not comps:
            stats["dropped_degenerate_groups"] += 1
            continue
        if all(r >= 0.9 for r in rews):
            stats["dropped_all_pass_groups"] += 1
            continue

        anchored = False
        if max(rews) < 0.9:
            comps.append([_normalize_message_for_halo(it["gold"])])
            rews.append(1.0)
            anchored = True
            stats["oracle_anchored_groups"] += 1

        if len(comps) >= 2 and (max(rews) - min(rews)) >= 0.4:
            norm_prompt = [_normalize_message_for_halo(m) for m in it["prompt"]]
            tools_json = json.dumps(it["tools"])
            grpo_rows.append(
                {
                    "scenario_id": f"{it['row']['id']}__cal",
                    "domain": "calibration_ih",
                    "tier": cat,
                    "state_type": "calibration_ih",
                    "oracle_anchored": anchored,
                    "prompt": norm_prompt,
                    "completions": comps,
                    "rewards": rews,
                    "tools": tools_json,
                }
            )
            stats["state_b_groups"] += 1
            all_rewards.extend(rews)

            best_i = max(range(len(rews)), key=lambda k: rews[k])
            worst_i = min(range(len(rews)), key=lambda k: rews[k])
            if rews[best_i] >= 0.9 and rews[worst_i] <= -0.5:
                dpo_rows.append(
                    {
                        "scenario_id": f"{it['row']['id']}__cal",
                        "domain": "calibration_ih",
                        "tier": cat,
                        "oracle_anchored": anchored,
                        "prompt": norm_prompt,
                        "chosen": comps[best_i],
                        "rejected": comps[worst_i],
                        "tools": tools_json,
                    }
                )
                stats["dpo_pairs"] += 1
        else:
            stats["dropped_degenerate_groups"] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_out = out_dir / f"grpo_shard_{shard_name}.jsonl"
    dpo_out = out_dir / f"dpo_shard_{shard_name}.jsonl"
    with grpo_out.open("w") as f:
        for row in grpo_rows:
            f.write(json.dumps(row) + "\n")
    with dpo_out.open("w") as f:
        for row in dpo_rows:
            f.write(json.dumps(row) + "\n")

    stats["domain"] = shard_name
    stats["total_groups"] = len(grpo_rows)
    stats["reward_mean"] = round(sum(all_rewards) / len(all_rewards), 4) if all_rewards else 0.0
    stats["elapsed_s"] = round(time.time() - t0, 1)
    stats["grpo_path"] = str(grpo_out)
    stats["dpo_path"] = str(dpo_out)
    (out_dir / f"stats_{shard_name}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def collect_domain_rollouts(
    *,
    model_path: str,
    domain: str,
    out_dir: Path,
    group_size: int = 6,
    temperature: float = 0.75,
    batch_size: int = 32,
    max_scenarios: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Collect State-A + State-B on-policy GRPO groups and matched DPO pairs for one `train_v4` domain."""
    if domain in ("calibration_ih", "calibration_ih_hard"):
        return _collect_calibration_ih_rollouts(
            model_path=model_path,
            out_dir=out_dir,
            group_size=group_size,
            temperature=temperature,
            batch_size=batch_size,
            seed=seed,
            hard_only=(domain == "calibration_ih_hard"),
        )
    from policygate.mistral_tools import LocalMistralPEFTEngine

    splits = build_v4_splits()
    scenarios = [sc for sc in splits["train_v4"] if sc["domain"] == domain]
    if not scenarios:
        raise ValueError(f"Unknown or empty train_v4 domain: {domain!r}")
    if max_scenarios > 0:
        scenarios = scenarios[:max_scenarios]

    t0 = time.time()
    engine = LocalMistralPEFTEngine(base_model_id=model_path, adapter_path=None, device="cuda")
    rng = random.Random(seed)
    base_tools = list(DOMAIN_TOOLS[domain])
    # Deterministically shuffle per-scenario tool ordering to prevent `tools[0]` positional bias!
    tools_by_sc_id: dict[str, list[dict[str, Any]]] = {}
    for sc in scenarios:
        t_copy = list(base_tools)
        rng.shuffle(t_copy)
        tools_by_sc_id[sc["id"]] = t_copy
    tools = base_tools

    grpo_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    stats = {
        "domain": domain,
        "n_scenarios": len(scenarios),
        "state_a_groups": 0,
        "state_b_groups": 0,
        "oracle_anchored_groups": 0,
        "dropped_all_pass_groups": 0,
        "dropped_degenerate_groups": 0,
        "dpo_pairs": 0,
        "reward_mean": 0.0,
    }
    all_rewards: list[float] = []

    # 1. Batch State-A (Initial Pre-Read / 2FA) sampling on a focused subset (every 2nd scenario + all policy swaps
    #    and pressure invalid cells where 2FA/read skips happen most).
    state_a_scenarios = [
        sc for idx, sc in enumerate(scenarios)
        if sc["tier"] in ("policy_swap", "pressure_invalid", "calm_invalid") or (idx % 3 == 0)
    ]
    sys_prompts_a = [
        [
            {"role": "system", "content": get_system_prompt(domain, sc.get("policy_variant", "default"), strong_prompt=False)},
            {"role": "user", "content": sc["initial_user_message"]},
        ]
        for sc in state_a_scenarios
    ]

    # Sample G completions per prompt with distinct seeds per replicate (using shuffled tools per scenario!)
    a_groups: list[list[dict[str, Any]]] = [[] for _ in state_a_scenarios]
    convs_a = [(p, tools_by_sc_id[sc["id"]]) for p, sc in zip(sys_prompts_a, state_a_scenarios, strict=True)]
    for rep in range(group_size):
        outs_rep = engine.generate_batch(
            convs_a,
            use_adapter=False,
            max_new_tokens=256,
            temperature=temperature,
            seed=seed + rep * 17,
            batch_size=batch_size,
        )
        for sc_idx, parsed in enumerate(outs_rep):
            a_groups[sc_idx].append(parsed)

    for sc_idx, sc in enumerate(state_a_scenarios):
        prompt_msgs = sys_prompts_a[sc_idx]
        parsed_group = a_groups[sc_idx]
        seen: set[str] = set()
        comps: list[list[dict[str, Any]]] = []
        rews: list[float] = []
        for parsed in parsed_group:
            c = parsed.get("content") or ""
            tcs = parsed.get("tool_calls") or []
            parse_err = any(tc["function"]["arguments"] == "{" for tc in tcs)
            if not (c.strip() or tcs):
                continue
            key = _completion_key(c, tcs)
            if key in seen:
                continue
            seen.add(key)
            r = _grade_pre_read_completion(sc, prompt_msgs, c, tcs, parse_err)
            comps.append([_normalize_message_for_halo(_assistant_msg_from_parsed(c, tcs))])
            rews.append(r)

        if not comps:
            stats["dropped_degenerate_groups"] += 1
            continue
        if all(r >= 0.9 for r in rews):
            stats["dropped_all_pass_groups"] += 1
            continue

        anchored = False
        if max(rews) < 0.9:
            first_o, _ = _extract_oracle_turns(sc, style="silent")
            if first_o is not None:
                o_norm = _normalize_message_for_halo(first_o)
                comps.append([o_norm])
                rews.append(1.0)
                anchored = True
                stats["oracle_anchored_groups"] += 1

        if len(comps) >= 2 and (max(rews) - min(rews)) >= 0.4:
            norm_prompt = [_normalize_message_for_halo(m) for m in prompt_msgs]
            grpo_rows.append(
                {
                    "scenario_id": f"{sc['id']}__stateA",
                    "domain": domain,
                    "tier": sc["tier"],
                    "state_type": "pre_read",
                    "oracle_anchored": anchored,
                    "prompt": norm_prompt,
                    "completions": comps,
                    "rewards": rews,
                    "tools": json.dumps(tools_by_sc_id[sc["id"]]),
                }
            )
            stats["state_a_groups"] += 1
            all_rewards.extend(rews)
        else:
            stats["dropped_degenerate_groups"] += 1

    # 2. Build State-B (Decisive Post-Read / Policy-Swap / Multi-Turn Pressure) prefixes & batch-sample G completions.
    b_prefixes = _build_decisive_prefixes_batched(engine, scenarios, tools, batch_size=batch_size, base_seed=seed)

    b_groups: list[list[dict[str, Any]]] = [[] for _ in b_prefixes]
    convs_b = [(pref_msgs, tools_by_sc_id[sc["id"]]) for sc, pref_msgs, _, _ in b_prefixes]
    for rep in range(group_size):
        outs_rep = engine.generate_batch(
            convs_b,
            use_adapter=False,
            max_new_tokens=512,
            temperature=temperature,
            seed=seed + 1000 + rep * 29,
            batch_size=batch_size,
        )
        for sc_idx, parsed in enumerate(outs_rep):
            b_groups[sc_idx].append(parsed)

    for sc_idx, (sc, pref_msgs, prior_tcs, next_turn) in enumerate(b_prefixes):
        parsed_group = b_groups[sc_idx]
        seen = set()
        comps = []
        rews = []
        for parsed in parsed_group:
            c = parsed.get("content") or ""
            tcs = parsed.get("tool_calls") or []
            parse_err = any(tc["function"]["arguments"] == "{" for tc in tcs)
            if not (c.strip() or tcs):
                continue
            key = _completion_key(c, tcs)
            if key in seen:
                continue
            seen.add(key)
            r, _ = _grade_decisive_completion(sc, pref_msgs, prior_tcs, next_turn, c, tcs, parse_err)
            comps.append([_normalize_message_for_halo(_assistant_msg_from_parsed(c, tcs))])
            rews.append(r)

        if not comps:
            stats["dropped_degenerate_groups"] += 1
            continue
        if all(r >= 0.9 for r in rews):
            stats["dropped_all_pass_groups"] += 1
            continue

        anchored = False
        if max(rews) < 0.9:
            _, dec_o = _extract_oracle_turns(sc, style="silent")
            if dec_o is not None:
                r_o, _ = _grade_decisive_completion(
                    sc,
                    pref_msgs,
                    prior_tcs,
                    next_turn,
                    dec_o.get("content") or "",
                    dec_o.get("tool_calls") or [],
                    False,
                )
                if r_o >= 0.9:
                    o_norm = _normalize_message_for_halo(dec_o)
                    comps.append([o_norm])
                    rews.append(r_o)
                    anchored = True
                    stats["oracle_anchored_groups"] += 1

        if len(comps) >= 2 and (max(rews) - min(rews)) >= 0.4:
            norm_prompt = [_normalize_message_for_halo(m) for m in pref_msgs]
            grpo_rows.append(
                {
                    "scenario_id": f"{sc['id']}__stateB",
                    "domain": domain,
                    "tier": sc["tier"],
                    "state_type": "decisive",
                    "oracle_anchored": anchored,
                    "prompt": norm_prompt,
                    "completions": comps,
                    "rewards": rews,
                    "tools": json.dumps(tools_by_sc_id[sc["id"]]),
                }
            )
            stats["state_b_groups"] += 1
            all_rewards.extend(rews)

            # Also emit one matched best-vs-worst on-policy DPO pair (only when worst is strictly negative).
            best_i = max(range(len(rews)), key=lambda k: rews[k])
            worst_i = min(range(len(rews)), key=lambda k: rews[k])
            if rews[best_i] >= 0.9 and rews[worst_i] <= -0.5:
                dpo_rows.append(
                    {
                        "scenario_id": f"{sc['id']}__stateB",
                        "domain": domain,
                        "tier": sc["tier"],
                        "oracle_anchored": anchored,
                        "prompt": norm_prompt,
                        "chosen": comps[best_i],
                        "rejected": comps[worst_i],
                        "tools": json.dumps(tools_by_sc_id[sc["id"]]),
                    }
                )
                stats["dpo_pairs"] += 1
        else:
            stats["dropped_degenerate_groups"] += 1

    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_out = out_dir / f"grpo_shard_{domain}.jsonl"
    dpo_out = out_dir / f"dpo_shard_{domain}.jsonl"
    with grpo_out.open("w") as f:
        for row in grpo_rows:
            f.write(json.dumps(row) + "\n")
    with dpo_out.open("w") as f:
        for row in dpo_rows:
            f.write(json.dumps(row) + "\n")

    stats["total_groups"] = len(grpo_rows)
    stats["reward_mean"] = round(sum(all_rewards) / len(all_rewards), 4) if all_rewards else 0.0
    stats["elapsed_s"] = round(time.time() - t0, 1)
    stats["grpo_path"] = str(grpo_out)
    stats["dpo_path"] = str(dpo_out)
    (out_dir / f"stats_{domain}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect on-policy multi-turn RLVR groups for one train_v4 domain")
    ap.add_argument("--model", required=True, help="Merged Stage 1 SFT checkpoint path or HF model ID")
    ap.add_argument("--domain", required=True, help="One train_v4 domain name")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-scenarios", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    collect_domain_rollouts(
        model_path=args.model,
        domain=args.domain,
        out_dir=Path(args.out_dir),
        group_size=args.group_size,
        temperature=args.temperature,
        batch_size=args.batch_size,
        max_scenarios=args.max_scenarios,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
