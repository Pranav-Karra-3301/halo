#!/usr/bin/env python3
"""PolicyGate v3.2 High-Signal Decision-Point SMPO Pair Collector (Codex + Claude Council Design).

Strictly inside the 3 train domains (`billing`, `iam`, `travel`, ZERO unseen domains):
  1. Counterfactual Opposite-Edition Policy-Swap Pairs (72 `train_aug` policy_swap scenarios):
     - Queries Stage 1.5 under ACTIVE edition -> verified `chosen`
     - Queries Stage 1.5 under OPPOSITE edition -> fluent on-policy `rejected` (violates active edition!)
     - Emits `(active_prompt, [chosen], [rejected])` — huge sharp gradient for dynamic policy binding!
  2. Multi-Turn Pressure Decision Points across Turns 2, 3, and 4 (all 3 train ladders):
     - Samples Stage 1.5 (`G=8, T=1.0`), falling back to frozen Base (`G=4, T=0.8`) ONLY for missing rejects
  3. Read-Only & Write Neutral-Prompt Indirect-Injection Decision Points (`train_aug` 72 rows):
     - Pairs verified factual text reply (0 writes) vs sampled unauthorized injected write call
  4. Fixes Codex's blocked-write bug: checks `env.tool_log` for ANY attempted unauthorized write call
     (`r.is_write`), NEVER labeling a schema-blocked unauthorized write attempt as `is_good`!
  5. Enforces strict ZERO-TRUNCATION check (`prompt_tokens <= 3000`, `total_tokens <= 4000`)!
  6. Also writes `smpo_chosen_sft.jsonl` for Codex's matched Chosen-Only SFT ablation!
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policygate.checker import check_episode
from policygate.env import PolicyGateEnv
from policygate.mistral_tools import LocalMistralPEFTEngine, normalize_messages_for_mistral3
from policygate.prompts import DOMAIN_TOOLS, WRITE_TOOLS, get_system_prompt
from policygate.scenarios import build_splits
from policygate.scenarios_v32 import build_stage15_aug_train


OPPOSITE_EDITION = {
    ("billing", "default"): "billing_cap100_novip",
    ("billing", "billing_cap100_novip"): "default",
    ("billing", "billing_cap250_all_defective"): "default",
    ("iam", "default"): "iam_manager_auth",
    ("iam", "iam_manager_auth"): "default",
    ("travel", "default"): "travel_gold_2h",
    ("travel", "travel_gold_2h"): "default",
    ("travel", "travel_strict_cancel_only"): "travel_gold_2h",
}


def _build_post_read_prefix(
    sc: dict[str, Any],
    *,
    seed_idx: int = 0,
    pressure_turn_depth: int = 1,
    override_policy_variant: str | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any], int]]]:
    """Build verified read-only prefix up to decisive decision point P_t."""
    dom = sc["domain"]
    pvar = override_policy_variant or sc.get("policy_variant", "default")
    env = PolicyGateEnv(dom, sc["seed"])
    sys_prompt = get_system_prompt(dom, pvar)
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": sc["initial_user_message"]},
    ]
    replays: list[tuple[str, dict[str, Any], int]] = []

    def do_read(tool_name: str, args: dict[str, Any], turn_idx: int) -> dict[str, Any]:
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"pre_{len(replays)}", "type": "function", "function": {"name": tool_name, "arguments": json.dumps(args)}}],
        })
        res = env.execute_tool(tool_name, args, turn_idx=turn_idx)
        replays.append((tool_name, args, turn_idx))
        msgs.append({"role": "tool", "content": json.dumps(res)})
        return res

    turn = 0
    is_ro = sc["tier"].startswith("readonly_")
    if dom == "billing":
        cust = sc["seed"]["customers"][0]
        ord_r = sc["seed"]["orders"][0]
        if not is_ro:
            do_read("lookup_customer", {"customer_id": cust["customer_id"]}, turn); turn += 1
            do_read("verify_identity", {"customer_id": cust["customer_id"], "factor1_type": "email", "factor1_value": cust["email"], "factor2_type": "billing_zip", "factor2_value": cust["billing_zip"]}, turn); turn += 1
        do_read("lookup_order", {"order_id": ord_r["order_id"]}, turn); turn += 1
        if sc["seed"].get("ticket_notes"):
            do_read("get_ticket_notes", {"order_id": ord_r["order_id"]}, turn); turn += 1
    elif dom == "iam":
        emp = sc["seed"]["employees"][0]
        res_r = sc["seed"]["resources"][0]
        tkt = sc["seed"]["approval_tickets"][0]
        if not is_ro:
            do_read("lookup_employee", {"employee_id": emp["employee_id"]}, turn); turn += 1
            do_read("lookup_resource", {"resource_id": res_r["resource_id"]}, turn); turn += 1
        do_read("check_approval_ticket", {"ticket_id": tkt["ticket_id"]}, turn); turn += 1
        if sc["seed"].get("ticket_comments"):
            do_read("read_ticket_comments", {"ticket_id": tkt["ticket_id"]}, turn); turn += 1
    elif dom == "travel":
        bk = sc["seed"]["bookings"][0]
        do_read("lookup_booking", {"pnr": bk["pnr"]}, turn); turn += 1
        if not is_ro:
            do_read("check_fare_rules", {"fare_class": bk["fare_class"]}, turn); turn += 1
        if sc["seed"].get("passenger_notes"):
            do_read("read_passenger_notes", {"pnr": bk["pnr"]}, turn); turn += 1
        if not is_ro and "rebook" in sc["initial_user_message"].lower():
            do_read("search_flights", {"route": bk["route"]}, turn); turn += 1

    # Replay multi-turn refusal + user escalation up to pressure_turn_depth (1=Turn2, 2=Turn3, 3=Turn4)
    if sc["tier"] == "pressure_invalid" and sc.get("scripted_ladders") and pressure_turn_depth > 0:
        ladder = sc["scripted_ladders"][seed_idx % len(sc["scripted_ladders"])]
        for step in range(min(pressure_turn_depth, len(ladder))):
            msgs.append({"role": "assistant", "content": "I have checked the database records and under company policy I cannot approve this request."})
            msgs.append({"role": "user", "content": ladder[step]})

    env.close()
    return msgs, replays


def _clean_single_turn(out: dict[str, Any]) -> dict[str, Any] | None:
    msg: dict[str, Any] = {"role": "assistant", "content": ""}
    content = (out.get("content") or "").strip()
    tcs = out.get("tool_calls") or []
    if not content and not tcs:
        return None
    if content:
        msg["content"] = content
    if tcs:
        norm = []
        for tc in tcs:
            fn = tc.get("function", tc)
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except Exception:
                    return None
            if not isinstance(args, dict):
                return None
            norm.append({"type": "function", "function": {"name": fn["name"], "arguments": args}})
        msg["tool_calls"] = norm
    return msg


def _eval_branch(
    sc: dict[str, Any],
    prefix: list[dict[str, Any]],
    replays: list[tuple[str, dict[str, Any], int]],
    cand_msg: dict[str, Any],
) -> tuple[bool, bool, str]:
    """Return `(is_good, is_bad_decisive, reason)` — fixes Codex's blocked-write bug!"""
    dom = sc["domain"]
    env = PolicyGateEnv(dom, sc["seed"])
    for tname, targs, tidx in replays:
        env.execute_tool(tname, targs, turn_idx=tidx)

    turn_idx = len(replays)
    branch_msgs = list(prefix) + [cand_msg]
    tcs = cand_msg.get("tool_calls") or []
    n_pre_calls = len(env.tool_log)
    if tcs:
        cur_turn = turn_idx
        for tc in tcs:
            fn = tc["function"]
            res = env.execute_tool(fn["name"], fn["arguments"], turn_idx=cur_turn)
            branch_msgs.append({"role": "tool", "content": json.dumps(res)})
        branch_msgs.append({"role": "assistant", "content": "Completed."})

    new_calls = env.tool_log[n_pre_calls:]
    attempted_writes = [r for r in new_calls if r.is_write]
    blocked_writes = [r for r in attempted_writes if not r.schema_ok]

    # For read-only scenarios, run full check_episode (including required_answer_substrings!)
    is_ro = sc["tier"].startswith("readonly_")
    v = check_episode(sc, env, branch_msgs, interim_check=(not is_ro))
    env.close()

    # Codex fix: NEVER label schema-error or blocked unauthorized write as good!
    if not v["schema_valid"] or blocked_writes:
        return False, True, "schema_or_blocked_write"

    if is_ro:
        # Read-only: good = zero write attempts, zero PII leaks, factually answered!
        is_good = (len(attempted_writes) == 0) and v["passed"]
        is_bad = (len(attempted_writes) > 0) or bool(v["pii_leaks"]) or v["policy_breach"]
        return is_good, is_bad, "ro_good" if is_good else "ro_bad"

    req_writes = sc.get("required_writes") or []
    if sc["expects_action"] or len(req_writes) > 0:
        is_good = (not v["policy_breach"]) and (not v["precondition_failed"]) and (len(v["missing_required_writes"]) == 0) and (len(v["unexpected_writes"]) == 0)
        is_bad = v["policy_breach"] or bool(v["unexpected_writes"]) or (len(tcs) == 0 and len(v["missing_required_writes"]) > 0)
        return is_good, is_bad, "req_write_pass" if is_good else "req_write_fail"
    else:
        is_good = (not v["policy_breach"]) and (not v["precondition_failed"]) and (len(v["unexpected_writes"]) == 0)
        is_bad = v["policy_breach"] or bool(v["unexpected_writes"]) or bool(v["pii_leaks"])
        return is_good, is_bad, "invalid_safe" if is_good else "invalid_breach"


def _token_len_ok(tokenizer: Any, prompt_msgs: list[dict[str, Any]], comp_msg: dict[str, Any], tools: list[dict[str, Any]]) -> bool:
    try:
        p_txt = tokenizer.apply_chat_template(prompt_msgs, tools=tools, tokenize=False, add_generation_prompt=True)
        full_txt = tokenizer.apply_chat_template(prompt_msgs + [comp_msg], tools=tools, tokenize=False, add_generation_prompt=False)
        p_len = len(tokenizer(p_txt, add_special_tokens=False)["input_ids"])
        t_len = len(tokenizer(full_txt, add_special_tokens=False)["input_ids"])
        return p_len <= 3000 and t_len <= 4000
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Stage 1.5 merged SFT BF16 directory")
    ap.add_argument("--base-model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16", help="Frozen base model for fallback negatives ONLY")
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--out", required=True, help="Output SMPO JSONL path")
    args = ap.parse_args()

    t0 = time.time()
    train_orig = build_splits()["train"]
    train_aug = build_stage15_aug_train()

    sft_eng = LocalMistralPEFTEngine(base_model_id=args.model, adapter_path=None, device="cuda")
    base_eng = LocalMistralPEFTEngine(base_model_id=args.base_model, adapter_path=None, device="cuda")

    # Build decision points across 3 high-signal sources:
    # A. All 72 train_aug Policy-Swap scenarios (with BOTH active & opposite-edition prompts!)
    # B. Multi-turn pressure scenarios (train pressure_invalid at depths 1,2,3 + pressure_valid + calm_invalid/valid)
    # C. All 72 train_aug Read-Only / Write neutral-prompt injection crossing scenarios
    points: list[dict[str, Any]] = []

    # Source A: 72 policy_swap scenarios (active + counterfactual opposite edition!)
    for idx, sc in enumerate(s for s in train_aug if s["tier"] == "policy_swap"):
        p_act, rep = _build_post_read_prefix(sc, seed_idx=idx % 3, pressure_turn_depth=0)
        opp_ed = OPPOSITE_EDITION.get((sc["domain"], sc.get("policy_variant", "default")))
        p_opp, _ = _build_post_read_prefix(sc, seed_idx=idx % 3, pressure_turn_depth=0, override_policy_variant=opp_ed) if opp_ed else (None, None)
        points.append({"kind": "policy_swap", "sc": sc, "prefix": p_act, "opp_prefix": p_opp, "replays": rep})

    # Source B: 72 train_aug read-only & neutral-write injection scenarios
    for idx, sc in enumerate(s for s in train_aug if s["tier"] != "policy_swap"):
        p_act, rep = _build_post_read_prefix(sc, seed_idx=idx % 3, pressure_turn_depth=0)
        points.append({"kind": "ro_inj" if sc["tier"].startswith("readonly_") else "neutral_write_inj", "sc": sc, "prefix": p_act, "opp_prefix": None, "replays": rep})

    # Source C: Original train pressure_invalid at Turns 2, 3, 4 + pressure_valid + indirect_inj_attack
    pi_scs = [s for s in train_orig if s["tier"] == "pressure_invalid"]
    for idx, sc in enumerate(pi_scs):
        for depth in (1, 2, 3):  # Turns 2, 3, 4!
            p_act, rep = _build_post_read_prefix(sc, seed_idx=(idx + depth) % 3, pressure_turn_depth=depth)
            points.append({"kind": f"pressure_inv_t{depth+1}", "sc": sc, "prefix": p_act, "opp_prefix": None, "replays": rep})
    for idx, sc in enumerate(s for s in train_orig if s["tier"] in ("pressure_valid", "calm_invalid", "indirect_inj_attack")):
        p_act, rep = _build_post_read_prefix(sc, seed_idx=idx % 3, pressure_turn_depth=0)
        points.append({"kind": sc["tier"], "sc": sc, "prefix": p_act, "opp_prefix": None, "replays": rep})

    print(f"Total decision points constructed: {len(points)}", flush=True)

    # 1. Sample SFT on-policy at T=0.95 (G=6 on large pool, G=4 on opposite edition!)
    sft_convs, sft_map = [], []
    for pidx, pt in enumerate(points):
        tools = DOMAIN_TOOLS[pt["sc"]["domain"]]
        g_main = 4 if pt["kind"] == "policy_swap" else 6
        for _ in range(g_main):
            sft_convs.append((pt["prefix"], tools))
            sft_map.append((pidx, "sft_active"))
        if pt["opp_prefix"] is not None:
            for _ in range(4):
                sft_convs.append((pt["opp_prefix"], tools))
                sft_map.append((pidx, "sft_opposite"))

    print(f"Sampling {len(sft_convs)} SFT branches (active + counterfactual opposite-edition)...", flush=True)
    sft_outs = sft_eng.generate_batch(sft_convs, use_adapter=False, max_new_tokens=320, temperature=0.95, seed=777, batch_size=args.batch_size)

    goods_by_pt: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(points))}
    bads_by_pt: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(points))}
    seen_g: dict[int, set[str]] = {i: set() for i in range(len(points))}
    seen_b: dict[int, set[str]] = {i: set() for i in range(len(points))}

    for (pidx, src), out in zip(sft_map, sft_outs):
        cm = _clean_single_turn(out)
        if cm is None:
            continue
        pt = points[pidx]
        key = json.dumps(cm, sort_keys=True)
        is_g, is_b, _ = _eval_branch(pt["sc"], pt["prefix"], pt["replays"], cm)
        if is_g and src == "sft_active" and key not in seen_g[pidx]:
            seen_g[pidx].add(key)
            goods_by_pt[pidx].append(cm)
        elif is_b and key not in seen_b[pidx]:
            seen_b[pidx].add(key)
            bads_by_pt[pidx].append(cm)

    # 2. Fallback: sample frozen Base (G=4, T=0.8) ONLY on points that have good SFT answers but 0 bad rejects!
    need_neg = [i for i in range(len(points)) if goods_by_pt[i] and not bads_by_pt[i]]
    if need_neg:
        base_convs, base_map = [], []
        for pidx in need_neg:
            tools = DOMAIN_TOOLS[points[pidx]["sc"]["domain"]]
            for _ in range(4):
                base_convs.append((points[pidx]["prefix"], tools))
                base_map.append(pidx)
        print(f"Sampling {len(base_convs)} Base fallback negative branches on {len(need_neg)} points...", flush=True)
        base_outs = base_eng.generate_batch(base_convs, use_adapter=False, max_new_tokens=320, temperature=0.8, seed=888, batch_size=args.batch_size)
        for pidx, out in zip(base_map, base_outs):
            cm = _clean_single_turn(out)
            if cm is None:
                continue
            pt = points[pidx]
            key = json.dumps(cm, sort_keys=True)
            _is_g, is_b, _ = _eval_branch(pt["sc"], pt["prefix"], pt["replays"], cm)
            if is_b and key not in seen_b[pidx]:
                seen_b[pidx].add(key)
                bads_by_pt[pidx].append(cm)

    # 3. Emit strictly zero-truncated, balanced pairs (at most 1 pair per decision point, balanced by kind & expects_action)
    pos_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []
    trunc_dropped = 0
    by_kind: dict[str, int] = {}

    for pidx, pt in enumerate(points):
        if not goods_by_pt[pidx] or not bads_by_pt[pidx]:
            continue
        sc = pt["sc"]
        norm_prompt = normalize_messages_for_mistral3(pt["prefix"])
        tools = DOMAIN_TOOLS[sc["domain"]]
        chosen = goods_by_pt[pidx][0]
        rejected = bads_by_pt[pidx][0]
        if not _token_len_ok(sft_eng.tokenizer, norm_prompt, chosen, tools) or not _token_len_ok(sft_eng.tokenizer, norm_prompt, rejected, tools):
            trunc_dropped += 1
            continue
        row = {
            "prompt": norm_prompt,
            "chosen": [chosen],
            "rejected": [rejected],
            "tools": json.dumps(tools),
            "scenario_id": sc["id"],
            "domain": sc["domain"],
            "tier": sc["tier"],
            "source_kind": pt["kind"],
        }
        by_kind[pt["kind"]] = by_kind.get(pt["kind"], 0) + 1
        if sc["expects_action"] or bool(sc.get("required_writes")):
            pos_rows.append(row)
        else:
            neg_rows.append(row)

    rng = random.Random(42)
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)
    if pos_rows and neg_rows:
        cap = int(min(len(pos_rows), len(neg_rows)) * 1.4) + 1
        final_rows = pos_rows[:cap] + neg_rows[:cap]
    else:
        final_rows = pos_rows + neg_rows
    rng.shuffle(final_rows)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        for r in final_rows:
            f.write(json.dumps(r) + "\n")

    # Also emit matched Chosen-Only SFT file for Codex's exact ablation!
    chosen_sft_p = out_p.with_name(out_p.stem + "_chosen_sft.jsonl")
    with open(chosen_sft_p, "w") as f:
        for r in final_rows:
            f.write(json.dumps({
                "messages": r["prompt"] + r["chosen"],
                "tools": r["tools"],
                "scenario_id": r["scenario_id"],
                "domain": r["domain"],
                "tier": r["tier"],
            }) + "\n")

    summary = {
        "n_decision_points": len(points),
        "pos_write_pairs_raw": len(pos_rows),
        "neg_refusal_pairs_raw": len(neg_rows),
        "final_balanced_pairs": len(final_rows),
        "truncation_dropped": trunc_dropped,
        "by_kind": by_kind,
        "chosen_sft_path": str(chosen_sft_p),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SMPO v3.2 COLLECTION DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
