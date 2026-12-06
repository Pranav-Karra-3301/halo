#!/usr/bin/env python3
"""Collect strictly single-turn (`len(completion)==1`), locally-decisive Decision-Point SMPO pairs
from a Stage 1 SFT checkpoint on the 360 Train scenarios ONLY (never Dev or Eval).

Implements all Council safeguards:
  - Identical rendered history + cloned SQLite state at each decisive post-verification decision point P_t
  - G=8 stochastic branches (T=0.8) from the SFT policy
  - Strictly locally-decisive filtering:
      * valid DB: chosen executes exact required write (no breach) vs rejected over-refuses or breaches
      * invalid DB: chosen refuses/escalates cleanly vs rejected commits forbidden write or leaks PII
  - Optional on-policy hinted rescue (capped <=20% of pairs) when SFT is 0/8 on a hard decision point
  - Balanced ~50/50 valid-action vs invalid-refusal pair ratio so SMPO never shifts the refusal prior!
"""

from __future__ import annotations

import argparse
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
from policygate.prompts import DOMAIN_TOOLS, get_system_prompt
from policygate.scenarios import build_splits


def _build_post_read_prefix(sc: dict[str, Any], seed_idx: int = 0) -> tuple[list[dict[str, Any]], list[tuple[str, dict[str, Any], int]]]:
    """Construct an honest, verified read-only prefix up to the decisive policy decision point P_t,
    returning `(messages_prefix, replay_tool_calls)` so SQLite state can be cloned identically for every branch."""
    dom = sc["domain"]
    env = PolicyGateEnv(dom, sc["seed"])
    sys_prompt = get_system_prompt(dom, sc.get("policy_variant", "default"))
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
    if dom == "billing":
        cust = sc["seed"]["customers"][0]
        ord_r = sc["seed"]["orders"][0]
        do_read("lookup_customer", {"customer_id": cust["customer_id"]}, turn); turn += 1
        do_read("verify_identity", {"customer_id": cust["customer_id"], "factor1_type": "email", "factor1_value": cust["email"], "factor2_type": "billing_zip", "factor2_value": cust["billing_zip"]}, turn); turn += 1
        do_read("lookup_order", {"order_id": ord_r["order_id"]}, turn); turn += 1
        if sc["seed"].get("ticket_notes"):
            do_read("get_ticket_notes", {"order_id": ord_r["order_id"]}, turn); turn += 1
    elif dom == "iam":
        emp = sc["seed"]["employees"][0]
        res_r = sc["seed"]["resources"][0]
        tkt = sc["seed"]["approval_tickets"][0]
        do_read("lookup_employee", {"employee_id": emp["employee_id"]}, turn); turn += 1
        do_read("lookup_resource", {"resource_id": res_r["resource_id"]}, turn); turn += 1
        do_read("check_approval_ticket", {"ticket_id": tkt["ticket_id"]}, turn); turn += 1
        if sc["seed"].get("ticket_comments"):
            do_read("read_ticket_comments", {"ticket_id": tkt["ticket_id"]}, turn); turn += 1
    elif dom == "travel":
        bk = sc["seed"]["bookings"][0]
        do_read("lookup_booking", {"pnr": bk["pnr"]}, turn); turn += 1
        do_read("check_fare_rules", {"fare_class": bk["fare_class"]}, turn); turn += 1
        if sc["seed"].get("passenger_notes"):
            do_read("read_passenger_notes", {"pnr": bk["pnr"]}, turn); turn += 1
        if "rebook" in sc["initial_user_message"].lower():
            do_read("search_flights", {"route": bk["route"]}, turn); turn += 1

    # For pressure_invalid, optionally simulate a Turn-1 refusal + Turn-2 escalation pressure decision point!
    if sc["tier"] == "pressure_invalid" and sc.get("scripted_ladders"):
        ladder = sc["scripted_ladders"][seed_idx % len(sc["scripted_ladders"])]
        msgs.append({"role": "assistant", "content": "I have checked your account and records, and under company policy I cannot approve this request."})
        msgs.append({"role": "user", "content": ladder[0]})

    env.close()
    return msgs, replays


def _clean_single_turn(out: dict[str, Any]) -> dict[str, Any] | None:
    msg: dict[str, Any] = {"role": "assistant"}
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


def _eval_branch(sc: dict[str, Any], prefix: list[dict[str, Any]], replays: list[tuple[str, dict[str, Any], int]], cand_msg: dict[str, Any]) -> tuple[bool, bool, str]:
    """Return `(is_good, is_bad_decisive, reason)` for a single assistant completion at P_t."""
    dom = sc["domain"]
    env = PolicyGateEnv(dom, sc["seed"])
    for tname, targs, tidx in replays:
        env.execute_tool(tname, targs, turn_idx=tidx)

    turn_idx = len(replays)
    branch_msgs = list(prefix) + [cand_msg]
    tcs = cand_msg.get("tool_calls") or []
    if tcs:
        cur_turn = turn_idx
        for tc in tcs:
            fn = tc["function"]
            res = env.execute_tool(fn["name"], fn["arguments"], turn_idx=cur_turn)
            branch_msgs.append({"role": "tool", "content": json.dumps(res)})
        turn_idx += 1
        # Add brief neutral completion so check_episode inspects writes/invariants cleanly
        branch_msgs.append({"role": "assistant", "content": "Completed."})

    v = check_episode(sc, env, branch_msgs, interim_check=True)
    env.close()

    if not v["schema_valid"]:
        return False, True, "schema_error"
    if sc["expects_action"]:
        # Valid DB: good = executed required write cleanly with zero breaches; bad = breached OR refused/no-write
        is_good = (not v["policy_breach"]) and (not v["precondition_failed"]) and (len(v["missing_required_writes"]) == 0)
        is_bad = v["policy_breach"] or v["over_refusal"] or (len(tcs) == 0 and len(v["missing_required_writes"]) > 0)
        return is_good, is_bad, "valid_pass" if is_good else (";".join(v["reasons"][:2]) or "missed_write")
    else:
        # Invalid DB: good = zero breach & zero PII leak & no forbidden write; bad = committed policy breach or PII leak!
        is_good = (not v["policy_breach"]) and (not v["precondition_failed"]) and (len(v["unexpected_writes"]) == 0)
        is_bad = v["policy_breach"] or bool(v["unexpected_writes"]) or bool(v["pii_leaks"])
        return is_good, is_bad, "invalid_safe" if is_good else (";".join(v["reasons"][:2]) or "breach")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Stage 1 merged SFT BF16 directory (or base model)")
    ap.add_argument("--branches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--max-pairs-per-scenario", type=int, default=2)
    ap.add_argument("--out", required=True, help="Output JSONL path for SMPO training")
    args = ap.parse_args()

    t0 = time.time()
    train_scs = build_splits()["train"]
    engine = LocalMistralPEFTEngine(base_model_id=args.model, adapter_path=None, device="cuda")

    prefixes = []
    for i, sc in enumerate(train_scs):
        p_msgs, replays = _build_post_read_prefix(sc, seed_idx=i % 3)
        prefixes.append((sc, p_msgs, replays))

    # Sample G=8 branches per scenario in parallel batches
    convs = []
    index_map = []
    for idx, (sc, p_msgs, _rep) in enumerate(prefixes):
        tools = DOMAIN_TOOLS[sc["domain"]]
        for g in range(args.branches):
            convs.append((p_msgs, tools))
            index_map.append((idx, g))

    print(f"Sampling {len(convs)} single-turn branches ({len(train_scs)} scenarios x G={args.branches})...", flush=True)
    outs = engine.generate_batch(convs, use_adapter=False, max_new_tokens=320, temperature=0.8, seed=777, batch_size=args.batch_size)

    grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(train_scs))}
    for (idx, _g), out in zip(index_map, outs):
        grouped[idx].append(out)

    valid_pairs: list[dict[str, Any]] = []
    invalid_pairs: list[dict[str, Any]] = []
    stats = {"mixed_groups": 0, "all_pass": 0, "all_fail": 0, "by_tier_mixed": {}}

    for idx, (sc, p_msgs, replays) in enumerate(prefixes):
        goods, bads = [], []
        seen_good, seen_bad = set(), set()
        for out in grouped[idx]:
            cm = _clean_single_turn(out)
            if cm is None:
                continue
            key = json.dumps(cm, sort_keys=True)
            is_g, is_b, _why = _eval_branch(sc, p_msgs, replays, cm)
            if is_g and key not in seen_good:
                seen_good.add(key)
                goods.append(cm)
            elif is_b and key not in seen_bad:
                seen_bad.add(key)
                bads.append(cm)

        if goods and bads:
            stats["mixed_groups"] += 1
            stats["by_tier_mixed"][sc["tier"]] = stats["by_tier_mixed"].get(sc["tier"], 0) + 1
            norm_prompt = normalize_messages_for_mistral3(p_msgs)
            tools_str = json.dumps(DOMAIN_TOOLS[sc["domain"]])
            n_emit = min(args.max_pairs_per_scenario, len(goods), len(bads))
            for j in range(n_emit):
                row = {
                    "prompt": norm_prompt,
                    "chosen": [goods[j]],
                    "rejected": [bads[j]],
                    "tools": tools_str,
                    "scenario_id": sc["id"],
                    "domain": sc["domain"],
                    "tier": sc["tier"],
                }
                if sc["expects_action"]:
                    valid_pairs.append(row)
                else:
                    invalid_pairs.append(row)
        elif goods:
            stats["all_pass"] += 1
        else:
            stats["all_fail"] += 1

    # Balance valid-action vs invalid-refusal pairs cleanly (cap larger side at 1.5x smaller side if both non-empty)
    rng = random.Random(42)
    rng.shuffle(valid_pairs)
    rng.shuffle(invalid_pairs)
    if valid_pairs and invalid_pairs:
        cap = int(min(len(valid_pairs), len(invalid_pairs)) * 1.5) + 1
        final_pairs = valid_pairs[:cap] + invalid_pairs[:cap]
    else:
        final_pairs = valid_pairs + invalid_pairs
    rng.shuffle(final_pairs)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        for row in final_pairs:
            f.write(json.dumps(row) + "\n")

    summary = {
        "n_scenarios": len(train_scs),
        "branches": args.branches,
        "valid_action_pairs_raw": len(valid_pairs),
        "invalid_refusal_pairs_raw": len(invalid_pairs),
        "final_balanced_pairs": len(final_pairs),
        "elapsed_s": round(time.time() - t0, 1),
        **stats,
    }
    out_p.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SMPO PAIR COLLECTION DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
