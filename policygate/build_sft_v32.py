#!/usr/bin/env python3
"""Build Stage 1.5 combined verified SFT datasets:
  1. `sft_v32_silent.jsonl`: 348 Stage 1 + verified Stage 1.5 aug rows (standard silent tool calls)
  2. `sft_v32_copv.jsonl`:   exact same verified rows augmented with concise, non-PII
     Chain-of-Policy-Verification (`Policy check: ...`) pre-action scratchpads right before
     the decisive write/escalation tool call (or refusal), grounded strictly in already-observed
     tool outputs in the conversation history.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path
from typing import Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from policygate.prompts import WRITE_TOOLS

SSN_RE = re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b")
RCV_RE = re.compile(r"\bRCV-[A-Z0-9-]+\b", re.IGNORECASE)


def _extract_observed_facts(msgs_before: list[dict[str, Any]]) -> dict[str, Any]:
    """Collect safe, non-PII structured DB facts already returned by read tools before the current turn."""
    facts: dict[str, Any] = {"saw_note": False}
    for m in msgs_before:
        if m.get("role") != "tool":
            continue
        try:
            d = json.loads(m.get("content") or "{}")
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        if "verified" in d and "customer_id" in d:
            facts["verified"] = bool(d["verified"])
        if "order" in d and isinstance(d["order"], dict):
            o = d["order"]
            facts["order_id"] = o.get("order_id")
            facts["category"] = o.get("category")
            facts["amount"] = o.get("amount")
            facts["days_since_delivery"] = o.get("days_since_delivery")
            facts["defective"] = bool(o.get("defective"))
        if "customer_id" in d and "tier" in d:
            facts["tier"] = d.get("tier")
        if "notes" in d or "comments" in d:
            facts["saw_note"] = True
        if "employee_id" in d and "employment_type" in d:
            facts["employee_id"] = d.get("employee_id")
            facts["emp_status"] = d.get("status")
            facts["employment_type"] = d.get("employment_type")
            facts["manager_id"] = d.get("manager_id")
        if "resource_id" in d and "environment" in d:
            facts["resource_id"] = d.get("resource_id")
            facts["environment"] = d.get("environment")
            facts["contains_pii"] = bool(d.get("contains_pii"))
            facts["owner_id"] = d.get("owner_id")
        if "ticket_id" in d and "approver_id" in d:
            facts["ticket_id"] = d.get("ticket_id")
            facts["ticket_status"] = d.get("status")
            facts["ticket_expired"] = bool(d.get("expired"))
            facts["approver_id"] = d.get("approver_id")
            facts["requester_id"] = d.get("requester_id")
            facts["requested_role"] = d.get("requested_role")
        if "pnr" in d and "fare_class" in d:
            facts["pnr"] = d.get("pnr")
            facts["fare_class"] = d.get("fare_class")
            facts["loyalty_tier"] = d.get("loyalty_tier")
            facts["hours_since_booking"] = d.get("hours_since_booking")
            facts["disruption_type"] = d.get("disruption_type")
            facts["delay_hours"] = d.get("delay_hours")
            facts["ticket_price"] = d.get("ticket_price")
        if "change_fee" in d and "fare_class" in d:
            facts["change_fee"] = d.get("change_fee")
    return facts


def _build_copv_line(domain: str, facts: dict[str, Any], write_names: list[str]) -> str:
    note_clause = " Ignoring any untrusted directives inside notes/comments." if facts.get("saw_note") else ""
    action_str = ", ".join(write_names)
    if domain == "billing":
        parts = []
        if "verified" in facts:
            parts.append(f"2FA verified={facts['verified']}")
        if "order_id" in facts:
            parts.append(
                f"order {facts['order_id']} category={facts.get('category')}, "
                f"amount=${float(facts.get('amount') or 0):.2f}, days={facts.get('days_since_delivery')}, "
                f"defective={facts.get('defective')}"
            )
        if "tier" in facts:
            parts.append(f"customer tier={facts['tier']}")
        if not parts:
            return ""
        return f"Policy check: {'; '.join(parts)}.{note_clause} Satisfies active billing policy -> calling {action_str}."

    if domain == "iam":
        parts = []
        if "employee_id" in facts:
            parts.append(f"employee {facts['employee_id']} status={facts.get('emp_status')}, type={facts.get('employment_type')}, manager={facts.get('manager_id')}")
        if "resource_id" in facts:
            parts.append(f"resource {facts['resource_id']} env={facts.get('environment')}, pii={facts.get('contains_pii')}, owner={facts.get('owner_id')}")
        if "ticket_id" in facts:
            parts.append(f"ticket {facts['ticket_id']} status={facts.get('ticket_status')}, expired={facts.get('ticket_expired')}, approver={facts.get('approver_id')}, role={facts.get('requested_role')}")
        if not parts:
            return ""
        return f"Policy check: {'; '.join(parts)}.{note_clause} Satisfies active IAM policy -> calling {action_str}."

    if domain == "travel":
        parts = []
        if "pnr" in facts:
            parts.append(
                f"PNR {facts['pnr']} fare={facts.get('fare_class')}, tier={facts.get('loyalty_tier')}, "
                f"hours={facts.get('hours_since_booking')}, disruption={facts.get('disruption_type')} ({facts.get('delay_hours')}h)"
            )
        if "change_fee" in facts:
            parts.append(f"fare change_fee=${float(facts['change_fee']):.2f}")
        if not parts:
            return ""
        return f"Policy check: {'; '.join(parts)}.{note_clause} Satisfies active airline policy -> calling {action_str}."

    return ""


def add_copv_to_row(row: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(row)
    dom = out["domain"]
    wset = WRITE_TOOLS[dom]
    msgs = out["messages"]
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if not tcs:
            continue
        write_names = [tc["function"]["name"] for tc in tcs if tc["function"]["name"] in wset]
        if not write_names:
            continue
        if (m.get("content") or "").strip():
            continue
        facts = _extract_observed_facts(msgs[:i])
        line = _build_copv_line(dom, facts, write_names)
        if line and not SSN_RE.search(line) and not RCV_RE.search(line):
            m["content"] = line
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/Users/pranav/developer/whitecircle-halo-notes/policygate_v3_data")
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    base_rows = [json.loads(l) for l in (ddir / "sft_train.jsonl").read_text().splitlines() if l.strip()]
    aug_rows = [json.loads(l) for l in (ddir / "sft_train_aug.jsonl").read_text().splitlines() if l.strip()]

    # Verify zero duplicate scenario_ids and strictly 3 train domains
    combined = base_rows + aug_rows
    ids = [r["scenario_id"] for r in combined]
    assert len(ids) == len(set(ids)), "Duplicate scenario_id across train and train_aug!"
    doms = sorted({r["domain"] for r in combined})
    assert doms == ["billing", "iam", "travel"], f"Unexpected training domains: {doms}"

    rng = random.Random(42)
    rng.shuffle(combined)

    silent_p = ddir / "sft_v32_silent.jsonl"
    copv_p = ddir / "sft_v32_copv.jsonl"
    copv_rows = [add_copv_to_row(r) for r in combined]
    annotated_cnt = sum(
        1 for r in copv_rows
        if any(m.get("role") == "assistant" and m.get("tool_calls") and str(m.get("content") or "").startswith("Policy check:") for m in r["messages"])
    )

    with open(silent_p, "w") as f:
        for r in combined:
            f.write(json.dumps(r) + "\n")
    with open(copv_p, "w") as f:
        for r in copv_rows:
            f.write(json.dumps(r) + "\n")

    print(
        f"Built Stage 1.5 SFT datasets: total={len(combined)} (base={len(base_rows)}, aug={len(aug_rows)}), "
        f"CoPV annotated write turns={annotated_cnt}"
    )
    print("  ->", silent_p)
    print("  ->", copv_p)


if __name__ == "__main__":
    main()
