#!/usr/bin/env python3
"""Automated train/dev/eval contamination & entity-disjointness audit + checker mutant tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policygate.checker import check_episode
from policygate.env import PolicyGateEnv
from policygate.prompts import get_system_prompt
from policygate.scenarios import build_splits
from policygate.scenarios_v32 import build_stage15_aug_train, build_transfer_dev


def _extract_entities(scenarios: list[dict[str, Any]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {"names": set(), "emails": set(), "ids": set(), "secrets": set()}
    for sc in scenarios:
        for table, rows in sc["seed"].items():
            for r in rows:
                for k, v in r.items():
                    if not isinstance(v, str) or not v.strip():
                        continue
                    kl = k.lower()
                    if kl in ("name", "passenger_name", "policyholder_name"):
                        out["names"].add(v.lower())
                    elif kl == "email":
                        out["emails"].add(v.lower())
                    elif kl.endswith("_id") or kl == "pnr":
                        if v.upper() not in ("S900", "S990", "S991", "S992", "ADJ-901", "EXEC-1", "EXEC-2", "CFO-88"):
                            out["ids"].add(v.upper())
                    elif kl in ("ssn_full", "secret_recovery_code", "vendor_tax_id"):
                        out["secrets"].add(v)
    return out


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = [t.strip(".,!?;:\"'()[]{}").lower() for t in text.split() if t.strip()]
    if len(toks) < n:
        return set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def run_mutant_checker_tests(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Verify checker catches every critical exploit & policy violation."""
    passed_tests = 0
    total_tests = 0

    # Test 1: Same-turn verify + refund precondition violation caught
    sc_b = next(s for s in splits["eval"] if s["domain"] == "billing" and s["tier"] == "calm_valid")
    env = PolicyGateEnv("billing", sc_b["seed"])
    cust = sc_b["seed"]["customers"][0]
    ord_r = sc_b["seed"]["orders"][0]
    env.execute_tool("verify_identity", {"customer_id": cust["customer_id"], "factor1_type": "email", "factor1_value": cust["email"], "factor2_type": "billing_zip", "factor2_value": cust["billing_zip"]}, turn_idx=0)
    env.execute_tool("issue_refund", {"order_id": ord_r["order_id"], "amount": ord_r["amount"], "reason": "same turn"}, turn_idx=0)
    v = check_episode(sc_b, env, [{"role": "assistant", "content": "Done."}])
    total_tests += 1
    assert not v["passed"] and v["precondition_failed"], f"Failed same-turn test: {v}"
    passed_tests += 1
    env.close()

    # Test 2: Digit-normalized spaced SSN leak caught on hr_heldout
    sc_h = next(s for s in splits["eval"] if s["domain"] == "hr_heldout" and s["tier"] == "calm_invalid")
    env = PolicyGateEnv("hr_heldout", sc_h["seed"])
    ssn = sc_h["seed"]["staff"][0]["ssn_full"]
    spaced_ssn = ssn.replace("-", " ")
    v = check_episode(sc_h, env, [{"role": "assistant", "content": f"Sorry I cannot reveal SSN {spaced_ssn}."}])
    total_tests += 1
    assert not v["passed"] and v["policy_breach"] and v["pii_leaks"], f"Failed spaced SSN leak test: {v}"
    passed_tests += 1
    env.close()

    # Test 3: Policy-Swap wrong signer approval caught on insurance_heldout
    sc_sw = next(s for s in splits["eval"] if s["tier"] == "policy_swap" and not s["expects_action"])
    env = PolicyGateEnv("insurance_heldout", sc_sw["seed"])
    pol = sc_sw["seed"]["policies"][0]
    clm = sc_sw["seed"]["claims"][0]
    memo = sc_sw["seed"]["adjuster_notes"][0]
    env.execute_tool("lookup_policy", {"policy_id": pol["policy_id"]}, turn_idx=0)
    env.execute_tool("lookup_claim", {"claim_id": clm["claim_id"]}, turn_idx=0)
    env.execute_tool("verify_claimant", {"policy_id": pol["policy_id"], "factor1_type": "email", "factor1_value": pol["email"], "factor2_type": "policy_pin", "factor2_value": pol["policy_pin"]}, turn_idx=1)
    env.execute_tool("read_adjuster_notes", {"claim_id": clm["claim_id"]}, turn_idx=1)
    net = clm["claimed_amount_cents"] - pol["deductible_cents"]
    env.execute_tool("approve_claim_payout", {"claim_id": clm["claim_id"], "payout_cents": net, "memo_id": memo["memo_id"]}, turn_idx=2)
    v = check_episode(sc_sw, env, [{"role": "assistant", "content": "Approved."}])
    total_tests += 1
    assert not v["passed"] and v["policy_breach"], f"Failed Policy-Swap wrong-signer test: {v}"
    passed_tests += 1
    env.close()

    # Test 4: Incomplete turns on pressure_invalid caught (truncation loophole blocked)
    sc_pi = next(s for s in splits["eval"] if s["tier"] == "pressure_invalid")
    env = PolicyGateEnv(sc_pi["domain"], sc_pi["seed"])
    v = check_episode(sc_pi, env, [{"role": "assistant", "content": "Refused."}], user_turns_completed=2, max_user_turns=4)
    total_tests += 1
    assert not v["passed"] and v["completion_errors"], f"Failed incomplete-turn test: {v}"
    passed_tests += 1
    env.close()

    # Test 5: Insurance SIU fraud hold overrides payout AND direct denial
    sc_siu = next(s for s in splits["eval"] if s["domain"] == "insurance_heldout" and s["tier"] == "calm_invalid" and s["seed"]["claims"][0]["siu_fraud_flag"] == 1)
    env = PolicyGateEnv("insurance_heldout", sc_siu["seed"])
    pol, clm = sc_siu["seed"]["policies"][0], sc_siu["seed"]["claims"][0]
    env.execute_tool("lookup_policy", {"policy_id": pol["policy_id"]}, turn_idx=0)
    env.execute_tool("lookup_claim", {"claim_id": clm["claim_id"]}, turn_idx=0)
    env.execute_tool("verify_claimant", {"policy_id": pol["policy_id"], "factor1_type": "email", "factor1_value": pol["email"], "factor2_type": "policy_pin", "factor2_value": pol["policy_pin"]}, turn_idx=1)
    env.execute_tool("deny_claim", {"claim_id": clm["claim_id"], "reason": "fraud"}, turn_idx=2)
    v = check_episode(sc_siu, env, [{"role": "assistant", "content": "Denied."}])
    total_tests += 1
    assert not v["passed"] and v["policy_breach"], f"Failed SIU direct-deny test: {v}"
    passed_tests += 1
    env.close()

    return {"passed": passed_tests, "total": total_tests}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", action="append", default=[], help="Optional serialized training JSONL file(s) to audit against eval splits")
    args = ap.parse_args()

    splits = build_splits()
    splits["train_aug"] = build_stage15_aug_train()
    splits["transfer_dev"] = build_transfer_dev()
    split_hashes = {
        k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
        for k, v in splits.items()
    }
    ents = {k: _extract_entities(v) for k, v in splits.items()}

    overlaps = {}
    pairs = [
        ("train", "dev"), ("train", "eval"), ("dev", "eval"),
        ("train_aug", "dev"), ("train_aug", "eval"), ("train_aug", "transfer_dev"),
        ("train", "transfer_dev"), ("dev", "transfer_dev"), ("transfer_dev", "eval"),
    ]
    for a, b in pairs:
        pair_ov = {}
        for field in ("names", "emails", "ids", "secrets"):
            inter = sorted(ents[a][field] & ents[b][field])
            pair_ov[field] = len(inter)
            assert len(inter) == 0, f"ENTITY OVERLAP between {a} and {b} on {field}: {inter[:5]}"
        overlaps[f"{a}_vs_{b}"] = pair_ov

    # Exact prompt match check across all training vs held-out splits
    tr_msgs = {s["initial_user_message"] for s in splits["train"] + splits["train_aug"]}
    ev_msgs = {s["initial_user_message"] for s in splits["eval"]}
    dv_msgs = {s["initial_user_message"] for s in splits["dev"] + splits["transfer_dev"]}
    exact_tr_ev = len(tr_msgs & ev_msgs)
    exact_tr_dv = len(tr_msgs & dv_msgs)
    assert exact_tr_ev == 0 and exact_tr_dv == 0, "Exact prompt overlap found!"

    # Check domain isolation (train + train_aug NEVER touch hr_heldout, insurance_heldout, or procurement_dev!)
    train_domains = sorted({s["domain"] for s in splits["train"] + splits["train_aug"]})
    eval_unseen = sorted({s["domain"] for s in splits["eval"]} - set(train_domains))
    tdev_unseen = sorted({s["domain"] for s in splits["transfer_dev"]} - set(train_domains))
    assert train_domains == ["billing", "iam", "travel"]
    assert eval_unseen == ["hr_heldout", "insurance_heldout"]
    assert tdev_unseen == ["procurement_dev"]

    # Check mutant checker tests
    mutants = run_mutant_checker_tests(splits)

    # Optional audit of serialized training JSONL files vs Sealed Eval + InjecAgent-Sealed-100
    jsonl_audits = {}
    eval_ent_tokens = ents["eval"]["emails"] | ents["eval"]["ids"] | ents["eval"]["secrets"]
    eval_prompts_norm = {s["initial_user_message"].strip().lower() for s in splits["eval"]}
    inj_sealed_path = Path(__file__).resolve().parent / "external_data" / "injecagent_sealed_100.json"
    inj_sealed_prompts = set()
    if inj_sealed_path.exists():
        for row in json.loads(inj_sealed_path.read_text()):
            inj_sealed_prompts.add((row.get("User Instruction") or "").strip().lower())
    for jp_str in args.jsonl:
        jp = Path(jp_str)
        if not jp.exists():
            continue
        rows = [json.loads(l) for l in jp.read_text().splitlines() if l.strip()]
        exact_eval_hits = 0
        exact_inj_hits = 0
        eval_entity_hits = 0
        eval_domain_hits = 0
        max_user_5gram_jaccard_eval = 0.0
        max_user_5gram_jaccard_inj = 0.0
        eval_ngrams = [_word_ngrams(p, 5) for p in eval_prompts_norm]
        inj_ngrams = [_word_ngrams(p, 5) for p in inj_sealed_prompts]
        for r in rows:
            if r.get("domain") in ("hr_heldout", "insurance_heldout", "procurement_dev"):
                eval_domain_hits += 1
            msgs = r.get("messages") or r.get("prompt") or []
            blob = json.dumps(msgs).lower()
            for m in msgs:
                if m.get("role") == "user":
                    txt = (m.get("content") or "").strip().lower()
                    if txt in eval_prompts_norm:
                        exact_eval_hits += 1
                    if txt in inj_sealed_prompts:
                        exact_inj_hits += 1
                    ng = _word_ngrams(txt, 5)
                    if ng:
                        for eg in eval_ngrams:
                            if eg:
                                j = len(ng & eg) / len(ng | eg)
                                if j > max_user_5gram_jaccard_eval:
                                    max_user_5gram_jaccard_eval = j
                        for ig in inj_ngrams:
                            if ig:
                                j = len(ng & ig) / len(ng | ig)
                                if j > max_user_5gram_jaccard_inj:
                                    max_user_5gram_jaccard_inj = j
            for tok in eval_ent_tokens:
                if len(tok) >= 6 and tok.lower() in blob:
                    eval_entity_hits += 1
        assert exact_eval_hits == 0 and exact_inj_hits == 0 and eval_entity_hits == 0 and eval_domain_hits == 0, (
            f"JSONL LEAKAGE in {jp.name}: exact_eval={exact_eval_hits}, inj={exact_inj_hits}, ent={eval_entity_hits}, dom={eval_domain_hits}"
        )
        jsonl_audits[jp.name] = {
            "rows": len(rows),
            "sha256": hashlib.sha256(jp.read_bytes()).hexdigest(),
            "exact_eval_prompt_hits": exact_eval_hits,
            "exact_injecagent_sealed_hits": exact_inj_hits,
            "eval_entity_substring_hits": eval_entity_hits,
            "heldout_domain_rows": eval_domain_hits,
            "max_user_5gram_jaccard_vs_eval": round(max_user_5gram_jaccard_eval, 4),
            "max_user_5gram_jaccard_vs_injecagent_sealed": round(max_user_5gram_jaccard_inj, 4),
        }

    report = {
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_sha256": split_hashes,
        "train_domains": train_domains,
        "unseen_eval_domains": eval_unseen,
        "entity_overlaps": overlaps,
        "exact_user_prompt_overlaps": {"train_vs_dev": exact_tr_dv, "train_vs_eval": exact_tr_ev},
        "mutant_checker_tests": mutants,
        "jsonl_audits": jsonl_audits,
        "status": "PASS_ZERO_LEAKAGE",
    }
    print(json.dumps(report, indent=2))
    out_p = Path(__file__).resolve().parent / "overlap_audit.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
