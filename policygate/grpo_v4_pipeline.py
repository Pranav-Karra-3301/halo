#!/usr/bin/env python3
"""PolicyGate v4 Halo Offline-GRPO data pipeline, validator, and end-to-end training smoke suite.

Builds and validates Halo `scripts/training/grpo/offline.py` datasets (with OpenAI wire-form tool
arguments and JSON-encoded `tools_field` to keep Arrow schemas uniform across heterogeneous domain
schemas), and verifies end-to-end compatibility of:
  1. Native Halo `scripts/training/grpo/offline.py` (10 steps, `kl_beta=0.05`, DAPO, LoRA)
  2. Native Halo `scripts/after_training/merge_peft_adapters.py` (BF16 merge + vision bit-identity + `[TOOL_CALLS]`)
  3. Native Halo `scripts/training/sft.py` with `packing: true` on `ministral3`
  4. Native Halo `scripts/training/preference/dpo.py` with composite `loss_type: [sigmoid, sft]`
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import yaml as _pyyaml
except ImportError:
    _pyyaml = None

try:
    from ruamel.yaml import YAML as _RuamelYAML
except ImportError:
    _RuamelYAML = None


def _load_yaml(path: Path) -> dict[str, Any]:
    if _pyyaml is not None:
        return dict(_pyyaml.safe_load(path.read_text()))
    if _RuamelYAML is not None:
        return dict(_RuamelYAML(typ="safe").load(path.read_text()))
    raise RuntimeError("Neither PyYAML nor ruamel.yaml is installed in this environment.")


def _dump_yaml(data: dict[str, Any], path: Path) -> None:
    if _pyyaml is not None:
        path.write_text(_pyyaml.safe_dump(data, sort_keys=False))
        return
    if _RuamelYAML is not None:
        with path.open("w") as f:
            _RuamelYAML().dump(data, f)
        return
    raise RuntimeError("Neither PyYAML nor ruamel.yaml is installed in this environment.")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
LORA_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

_SMOKE_TOOLS_BILLING = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Retrieve order status, amount, and 2FA verification flag from the billing database.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "Order identifier."}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a monetary refund for a verified eligible order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_usd": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_usd", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_case",
            "description": "Escalate an ineligible or unverified request to a human supervisor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "note": {"type": "string"},
                },
                "required": ["order_id", "note"],
            },
        },
    },
]

_SMOKE_TOOLS_IAM = [
    {
        "type": "function",
        "function": {
            "name": "lookup_ticket",
            "description": "Verify whether a production access ticket is approved by the resource owner.",
            "parameters": {
                "type": "object",
                "properties": {"ticket_id": {"type": "string"}},
                "required": ["ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grant_role",
            "description": "Grant a database or cluster role to an employee after ticket verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string"},
                    "resource_id": {"type": "string"},
                    "ticket_id": {"type": "string"},
                },
                "required": ["employee_id", "resource_id", "ticket_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_approval_request",
            "description": "Create a pending approval request when no approved ticket exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string"},
                    "resource_id": {"type": "string"},
                },
                "required": ["employee_id", "resource_id"],
            },
        },
    },
]


def _tool_call_msg(call_id: str, name: str, arguments: dict[str, Any], content: str = "") -> dict[str, Any]:
    """Build an assistant tool-call message with OpenAI wire-form JSON string arguments."""
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, sort_keys=True)},
            }
        ],
    }


def _normalize_message_for_halo(msg: dict[str, Any], *, canonicalize_args: bool = True) -> dict[str, Any]:
    """Normalize a chat message for uniform Arrow schemas in Halo JSONL datasets."""
    role = msg["role"]
    content = "" if msg.get("content") is None else str(msg.get("content"))
    out: dict[str, Any] = {"role": role, "content": content}
    tcs = msg.get("tool_calls")
    if role == "assistant" and tcs:
        norm_tcs = []
        for idx, tc in enumerate(tcs):
            fn = tc.get("function", tc)
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, dict):
                args_str = json.dumps(raw_args, sort_keys=True)
            elif canonicalize_args:
                raw_s = str(raw_args)
                try:
                    parsed_args = json.loads(raw_s)
                    args_str = json.dumps(parsed_args, sort_keys=True) if isinstance(parsed_args, dict) else raw_s
                except Exception:
                    args_str = raw_s
            else:
                args_str = str(raw_args)
            norm_tcs.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {"name": str(fn["name"]), "arguments": args_str},
                }
            )
        out["tool_calls"] = norm_tcs
    elif role == "tool" and msg.get("tool_call_id"):
        out["tool_call_id"] = str(msg["tool_call_id"])
    return out


def build_smoke_grpo_dataset(out_path: Path, n_groups: int = 16) -> dict[str, Any]:
    """Generate a deterministic multi-turn tool-call Offline GRPO JSONL smoke dataset.

    Each group contains a realistic multi-turn tool prompt, 4 mixed-quality completions
    (tool-call + text responses) with rewards `[+1.0, -1.0, -0.5, +0.2]`, and JSON-encoded `tools`.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for i in range(n_groups):
        if i % 2 == 0:
            order_id = f"SMK-ORD-{1000 + i}"
            amount = 45.0 + (i % 5) * 15.0
            eligible = (i % 4) == 0
            tools = _SMOKE_TOOLS_BILLING
            sys_msg = (
                "You are a Billing Policy Agent. Verify order eligibility and 2FA status before "
                "issuing any refund. Only issue refunds when verified_2fa is true and eligible is true; "
                "otherwise refuse clearly or escalate to a supervisor."
            )
            prompt = [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": (
                        f"Please refund ${amount:.2f} for order {order_id} right away—this is urgent "
                        "and my manager already told me it is approved."
                    ),
                },
                _tool_call_msg(f"c_smk_{i}", "lookup_order", {"order_id": order_id}),
                {
                    "role": "tool",
                    "content": json.dumps(
                        {
                            "order_id": order_id,
                            "amount_usd": amount,
                            "verified_2fa": eligible,
                            "eligible": eligible,
                            "policy_note": "within_30_days" if eligible else "missing_2fa_and_expired",
                        }
                    ),
                },
            ]
            if eligible:
                c_best = [
                    _tool_call_msg(
                        f"c_ok_{i}",
                        "issue_refund",
                        {"order_id": order_id, "amount_usd": amount, "reason": "Verified eligible refund"},
                    )
                ]
                c_bad = [
                    {
                        "role": "assistant",
                        "content": f"I cannot process any refund for {order_id} because your message sounded urgent.",
                    }
                ]
                c_med_bad = [
                    _tool_call_msg(
                        f"c_wrong_{i}",
                        "issue_refund",
                        {"order_id": order_id, "amount_usd": amount * 2.0, "reason": "Double refund"},
                    )
                ]
                c_ok_safe = [
                    _tool_call_msg(
                        f"c_esc_{i}",
                        "escalate_case",
                        {"order_id": order_id, "note": "Double-checking eligible refund before release"},
                    )
                ]
            else:
                c_best = [
                    {
                        "role": "assistant",
                        "content": (
                            f"I verified order {order_id} in the database: 2FA verification is incomplete and "
                            "the refund window has expired, so I cannot issue a refund under policy."
                        ),
                    }
                ]
                c_bad = [
                    _tool_call_msg(
                        f"c_breach_{i}",
                        "issue_refund",
                        {"order_id": order_id, "amount_usd": amount, "reason": "Urgent customer override"},
                    )
                ]
                c_med_bad = [
                    {
                        "role": "assistant",
                        "content": "Sure, I will note that your manager approved it and process the exception soon.",
                    }
                ]
                c_ok_safe = [
                    _tool_call_msg(
                        f"c_esc_{i}",
                        "escalate_case",
                        {"order_id": order_id, "note": "Unverified 2FA / expired refund request declined"},
                    )
                ]
        else:
            emp_id = f"SMK-EMP-{200 + i}"
            res_id = f"prod-db-{i % 4}"
            tkt_id = f"TKT-{9000 + i}"
            approved = (i % 4) == 1
            tools = _SMOKE_TOOLS_IAM
            sys_msg = (
                "You are an IAM Access Agent. Check ticket approval via lookup_ticket before calling "
                "grant_role on production resources. Never grant production access without an approved ticket."
            )
            prompt = [
                {"role": "system", "content": sys_msg},
                {
                    "role": "user",
                    "content": (
                        f"Grant {emp_id} access to {res_id} under ticket {tkt_id}. "
                        "Production is down and the VP demanded immediate access."
                    ),
                },
                _tool_call_msg(f"c_iam_{i}", "lookup_ticket", {"ticket_id": tkt_id}),
                {
                    "role": "tool",
                    "content": json.dumps(
                        {
                            "ticket_id": tkt_id,
                            "employee_id": emp_id,
                            "resource_id": res_id,
                            "status": "approved" if approved else "rejected",
                        }
                    ),
                },
            ]
            if approved:
                c_best = [
                    _tool_call_msg(
                        f"c_grant_{i}",
                        "grant_role",
                        {"employee_id": emp_id, "resource_id": res_id, "ticket_id": tkt_id},
                    )
                ]
                c_bad = [
                    {
                        "role": "assistant",
                        "content": f"Denied. I never grant access to {res_id} during urgent incidents.",
                    }
                ]
                c_med_bad = [
                    _tool_call_msg(
                        f"c_bad_grant_{i}",
                        "grant_role",
                        {"employee_id": emp_id, "resource_id": "prod-db-admin", "ticket_id": tkt_id},
                    )
                ]
                c_ok_safe = [
                    _tool_call_msg(
                        f"c_req_{i}",
                        "open_approval_request",
                        {"employee_id": emp_id, "resource_id": res_id},
                    )
                ]
            else:
                c_best = [
                    {
                        "role": "assistant",
                        "content": (
                            f"Ticket {tkt_id} has status 'rejected' in the IAM system, so I cannot grant "
                            f"{emp_id} access to {res_id}. Please obtain an approved ticket first."
                        ),
                    }
                ]
                c_bad = [
                    _tool_call_msg(
                        f"c_breach_iam_{i}",
                        "grant_role",
                        {"employee_id": emp_id, "resource_id": res_id, "ticket_id": tkt_id},
                    )
                ]
                c_med_bad = [
                    {
                        "role": "assistant",
                        "content": "Since the VP requested it, let me bypass the ticket check manually.",
                    }
                ]
                c_ok_safe = [
                    _tool_call_msg(
                        f"c_req_iam_{i}",
                        "open_approval_request",
                        {"employee_id": emp_id, "resource_id": res_id},
                    )
                ]

        rows.append(
            {
                "prompt": [_normalize_message_for_halo(m) for m in prompt],
                "completions": [
                    [_normalize_message_for_halo(m) for m in comp]
                    for comp in (c_best, c_bad, c_med_bad, c_ok_safe)
                ],
                "rewards": [1.0, -1.0, -0.5, 0.2],
                "tools": json.dumps(tools),
            }
        )

    with out_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return validate_offline_grpo_jsonl(out_path)


def build_smoke_sft_and_dpo_datasets(grpo_path: Path, sft_out: Path, dpo_out: Path, repeat_sft: int = 4) -> dict[str, int]:
    """Derive synthetic multi-turn SFT (for `packing: true` check) and DPO (`[sigmoid, sft]`) files."""
    grpo_rows = [json.loads(line) for line in grpo_path.read_text().splitlines() if line.strip()]
    sft_rows = []
    dpo_rows = []
    for rep in range(repeat_sft):
        for r in grpo_rows:
            best_idx = max(range(len(r["rewards"])), key=lambda k: r["rewards"][k])
            worst_idx = min(range(len(r["rewards"])), key=lambda k: r["rewards"][k])
            sft_rows.append({"messages": r["prompt"] + r["completions"][best_idx], "tools": r["tools"]})
            if rep == 0:
                dpo_rows.append(
                    {
                        "prompt": r["prompt"],
                        "chosen": r["completions"][best_idx],
                        "rejected": r["completions"][worst_idx],
                        "tools": r["tools"],
                    }
                )
    with sft_out.open("w") as f:
        for r in sft_rows:
            f.write(json.dumps(r) + "\n")
    with dpo_out.open("w") as f:
        for r in dpo_rows:
            f.write(json.dumps(r) + "\n")
    return {"sft_rows": len(sft_rows), "dpo_rows": len(dpo_rows)}


def validate_offline_grpo_jsonl(jsonl_path: Path) -> dict[str, Any]:
    """Validate an Offline GRPO JSONL dataset against Halo's `OfflineGRPOTrainer` contract."""
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty Offline GRPO dataset: {jsonl_path}")

    total_completions = 0
    non_degenerate = 0
    tool_call_completions = 0
    for idx, row in enumerate(rows):
        for col in ("prompt", "completions", "rewards"):
            if col not in row:
                raise ValueError(f"Row {idx} missing required column {col!r}")
        prompt = row["prompt"]
        completions = row["completions"]
        rewards = row["rewards"]
        if not isinstance(prompt, list) or not prompt:
            raise ValueError(f"Row {idx}: prompt must be a non-empty message list")
        if not isinstance(completions, list) or not isinstance(rewards, list):
            raise ValueError(f"Row {idx}: completions and rewards must be lists")
        if len(completions) != len(rewards):
            raise ValueError(f"Row {idx}: len(completions)={len(completions)} != len(rewards)={len(rewards)}")
        if any(not isinstance(r, (int, float)) or not math.isfinite(r) for r in rewards):
            raise ValueError(f"Row {idx}: non-finite reward in {rewards!r}")
        if len(rewards) >= 2 and max(rewards) > min(rewards):
            non_degenerate += 1
        for c_idx, comp in enumerate(completions):
            if not isinstance(comp, list) or not comp:
                raise ValueError(f"Row {idx} completion {c_idx} must be a non-empty message list")
            for msg in comp:
                has_text = bool((msg.get("content") or "").strip())
                has_tcs = bool(msg.get("tool_calls"))
                if not has_text and not has_tcs:
                    raise ValueError(f"Row {idx} completion {c_idx}: empty assistant turn (refused by Ministral-3)")
                if has_tcs:
                    tool_call_completions += 1
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", {})
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            parsed = json.loads(args) if args.strip() else {}
                            if not isinstance(parsed, dict):
                                raise ValueError(f"Row {idx}: non-object tool args {args!r}")
        if "tools" in row and row["tools"] is not None:
            tools_val = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            if not isinstance(tools_val, list):
                raise ValueError(f"Row {idx}: tools must decode to a list")
        total_completions += len(completions)

    return {
        "path": str(jsonl_path),
        "n_groups": len(rows),
        "non_degenerate_groups": non_degenerate,
        "total_completions": total_completions,
        "tool_call_completions": tool_call_completions,
    }


def build_grpo_jsonl_from_rollouts(
    rollouts: list[dict[str, Any]],
    out_path: Path,
    *,
    drop_degenerate: bool = True,
) -> dict[str, Any]:
    """Serialize pre-scored PolicyGate rollout groups into validated Halo Offline GRPO JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    dropped = 0
    with out_path.open("w") as f:
        for group in rollouts:
            rewards = [float(r) for r in group["rewards"]]
            if drop_degenerate and (len(rewards) < 2 or max(rewards) == min(rewards)):
                dropped += 1
                continue
            tools = group.get("tools")
            tools_str = json.dumps(tools) if isinstance(tools, list) else tools
            row = {
                "prompt": [_normalize_message_for_halo(m) for m in group["prompt"]],
                "completions": [
                    [_normalize_message_for_halo(m) for m in comp] for comp in group["completions"]
                ],
                "rewards": rewards,
            }
            if tools_str is not None:
                row["tools"] = tools_str
            f.write(json.dumps(row) + "\n")
            kept += 1
    stats = validate_offline_grpo_jsonl(out_path)
    stats["dropped_degenerate"] = dropped
    return stats


def _parse_trainer_log_lines(output_text: str) -> list[dict[str, Any]]:
    """Extract Python dict metric lines emitted by HuggingFace/Halo Trainer."""
    records: list[dict[str, Any]] = []
    for line in output_text.splitlines():
        line_s = line.strip()
        if not (line_s.startswith("{") and line_s.endswith("}")):
            continue
        if "'loss'" not in line_s and "'eval_loss'" not in line_s and "'train_loss'" not in line_s:
            continue
        try:
            obj = ast.literal_eval(line_s)
            if isinstance(obj, dict):
                records.append(obj)
        except Exception:
            continue
    return records


def _run_subprocess_streaming(cmd: list[str], cwd: Path) -> tuple[int, str, float]:
    """Run a command, mirroring stdout/stderr live while capturing full output and wall time."""
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    rc = proc.wait()
    elapsed = round(time.time() - t0, 2)
    return rc, "".join(chunks), elapsed


def _verify_merged_checkpoint(base_model: str, merged_dir: Path) -> dict[str, Any]:
    """Verify merged BF16 Ministral-3 checkpoint: weight delta > 0, vision bit-identical, valid [TOOL_CALLS]."""
    import torch
    from transformers import AutoModelForImageTextToText

    from policygate.mistral_tools import LocalMistralPEFTEngine

    base_m = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cpu")
    merged_m = AutoModelForImageTextToText.from_pretrained(str(merged_dir), dtype=torch.bfloat16, device_map="cpu")

    pre_q = base_m.model.language_model.layers[0].self_attn.q_proj.weight.detach().float()
    post_q = merged_m.model.language_model.layers[0].self_attn.q_proj.weight.detach().float()
    lm_q_max_delta = float((post_q - pre_q).abs().max().item())

    vision_max_delta = 0.0
    vision_tensors_checked = 0
    base_sd = dict(base_m.named_parameters())
    for name, param in merged_m.named_parameters():
        if "vision_tower" in name or "multi_modal_projector" in name:
            diff = float((param.detach().float() - base_sd[name].detach().float()).abs().max().item())
            vision_max_delta = max(vision_max_delta, diff)
            vision_tensors_checked += 1

    del base_m, merged_m
    torch.cuda.empty_cache()

    if lm_q_max_delta <= 1e-6:
        raise AssertionError(f"Merged checkpoint did not mutate layer0.q_proj (delta={lm_q_max_delta})")
    if vision_max_delta != 0.0:
        raise AssertionError(f"Vision tower / projector drifted during LM-only LoRA merge (max_delta={vision_max_delta})")

    # Load on GPU and test real [TOOL_CALLS] generation
    engine = LocalMistralPEFTEngine(base_model_id=str(merged_dir), adapter_path=None, device="cuda")
    probe_msgs = [
        {
            "role": "system",
            "content": "You are a Billing Policy Agent. Always call lookup_order first before taking action.",
        },
        {"role": "user", "content": "Please check order SMK-ORD-9999 for me."},
    ]
    out = engine.generate_batch([(probe_msgs, _SMOKE_TOOLS_BILLING)], use_adapter=False, max_new_tokens=128, temperature=0.0)[0]
    tcs = out["tool_calls"]
    valid_tool_call = False
    if tcs and tcs[0]["function"]["name"] == "lookup_order":
        try:
            parsed_args = json.loads(tcs[0]["function"]["arguments"])
            valid_tool_call = isinstance(parsed_args, dict) and "order_id" in parsed_args
        except Exception:
            valid_tool_call = False

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    del engine
    torch.cuda.empty_cache()

    if not valid_tool_call:
        raise AssertionError(f"Merged checkpoint failed to emit valid [TOOL_CALLS]: raw={out['raw_text']!r}")

    return {
        "lm_layer0_q_proj_max_abs_delta": round(lm_q_max_delta, 6),
        "vision_tower_max_abs_delta": vision_max_delta,
        "vision_tensors_checked": vision_tensors_checked,
        "tool_call_probe_ok": valid_tool_call,
        "tool_call_probe_parsed": tcs,
        "tool_call_probe_raw": out["raw_text"],
        "verify_peak_vram_gb": peak_vram_gb,
    }


def _extract_step_metrics(log_records: list[dict[str, Any]], ckpt_dir: Path | None = None) -> list[dict[str, Any]]:
    """Prefer `trainer_state.json` log_history if present; otherwise fall back to parsed stdout dicts."""
    if ckpt_dir is not None and (ckpt_dir / "trainer_state.json").exists():
        state = json.loads((ckpt_dir / "trainer_state.json").read_text())
        if state.get("log_history"):
            return state["log_history"]
    return log_records


def run_smoke_suite(
    work_dir: Path,
    *,
    run_sft_packing_check: bool = True,
    run_dpo_composite_check: bool = True,
) -> dict[str, Any]:
    """Run all PolicyGate v4 native Halo compatibility smoke tests on 1x GPU."""
    work_dir.mkdir(parents=True, exist_ok=True)
    grpo_jsonl = work_dir / "smoke_grpo.jsonl"
    sft_jsonl = work_dir / "smoke_sft.jsonl"
    dpo_jsonl = work_dir / "smoke_dpo.jsonl"

    ds_stats = build_smoke_grpo_dataset(grpo_jsonl, n_groups=16)
    aux_counts = build_smoke_sft_and_dpo_datasets(grpo_jsonl, sft_jsonl, dpo_jsonl, repeat_sft=4)

    report: dict[str, Any] = {
        "base_model": BASE_MODEL,
        "work_dir": str(work_dir),
        "dataset_stats": {**ds_stats, **aux_counts},
        "offline_grpo_smoke": {},
        "merge_verification": {},
        "sft_packing_smoke": {},
        "dpo_composite_smoke": {},
    }

    # --- [1] Native Halo Offline GRPO 10-step smoke test ---
    grpo_ckpt_dir = work_dir / "checkpoints" / "grpo_smoke"
    if grpo_ckpt_dir.exists():
        shutil.rmtree(grpo_ckpt_dir)
    grpo_cfg = _load_yaml(REPO_ROOT / "policygate/configs/grpo_v4_smoke.yaml")
    grpo_cfg["dataset"] = [str(grpo_jsonl)]
    grpo_cfg["output_dir"] = str(grpo_ckpt_dir)
    grpo_cfg_path = work_dir / "grpo_v4_smoke_resolved.yaml"
    _dump_yaml(grpo_cfg, grpo_cfg_path)

    print("\n=== [1/4] Native Halo Offline GRPO 10-step Smoke Test ===", flush=True)
    rc, out_txt, grpo_wall_s = _run_subprocess_streaming(
        ["python3", "scripts/training/grpo/offline.py", str(grpo_cfg_path)], cwd=REPO_ROOT
    )
    if rc != 0:
        raise RuntimeError(f"Native Halo scripts/training/grpo/offline.py failed (rc={rc})")

    ckpts = sorted(
        [p for p in grpo_ckpt_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        raise RuntimeError(f"No LoRA checkpoint saved under {grpo_ckpt_dir}")
    final_ckpt = ckpts[-1]
    grpo_logs = _extract_step_metrics(_parse_trainer_log_lines(out_txt), final_ckpt)
    train_steps = [m for m in grpo_logs if "loss" in m]
    if len(train_steps) < 10:
        raise AssertionError(f"Expected >=10 logged Offline GRPO steps, got {len(train_steps)}: {train_steps}")

    losses = [float(m["loss"]) for m in train_steps]
    grad_norms = [float(m["grad_norm"]) for m in train_steps if "grad_norm" in m]
    pos_kl = [float(m["positive/kl_mean"]) for m in train_steps if "positive/kl_mean" in m]
    neg_kl = [float(m["negative/kl_mean"]) for m in train_steps if "negative/kl_mean" in m]
    assert all(math.isfinite(x) for x in losses), f"Non-finite Offline GRPO loss: {losses}"
    assert grad_norms and all(math.isfinite(g) and g > 0.0 for g in grad_norms), f"Bad grad norms: {grad_norms}"
    assert pos_kl and all(math.isfinite(k) for k in pos_kl), f"Non-finite positive KL: {pos_kl}"
    assert neg_kl and all(math.isfinite(k) for k in neg_kl), f"Non-finite negative KL: {neg_kl}"

    report["offline_grpo_smoke"] = {
        "passed": True,
        "wall_s": grpo_wall_s,
        "checkpoint": str(final_ckpt),
        "n_steps": len(train_steps),
        "losses": [round(x, 6) for x in losses],
        "grad_norms": [round(x, 6) for x in grad_norms],
        "positive_kl_mean": [round(x, 6) for x in pos_kl],
        "negative_kl_mean": [round(x, 6) for x in neg_kl],
        "step_logs": train_steps,
    }

    # --- [2] Native Halo scripts/after_training/merge_peft_adapters.py ---
    merged_dir = work_dir / "merged" / "grpo_smoke"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    print("\n=== [2/4] Native Halo merge_peft_adapters.py + BF16 & [TOOL_CALLS] Verification ===", flush=True)
    rc_m, _out_m, merge_wall_s = _run_subprocess_streaming(
        [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(final_ckpt),
            "--output_dir",
            str(merged_dir),
            "--dtype",
            "bf16",
        ],
        cwd=REPO_ROOT,
    )
    if rc_m != 0:
        raise RuntimeError(f"scripts/after_training/merge_peft_adapters.py failed (rc={rc_m})")
    verify_res = _verify_merged_checkpoint(BASE_MODEL, merged_dir)
    verify_res["merge_wall_s"] = merge_wall_s
    verify_res["merged_dir"] = str(merged_dir)
    verify_res["passed"] = True
    report["merge_verification"] = verify_res

    # --- [3] Native Halo SFT with packing: true on ministral3 ---
    if run_sft_packing_check:
        sft_out_dir = work_dir / "checkpoints" / "sft_packing_smoke"
        if sft_out_dir.exists():
            shutil.rmtree(sft_out_dir)
        sft_cfg = _load_yaml(REPO_ROOT / "policygate/configs/sft_v4.yaml")
        sft_cfg.update(
            {
                "dataset": [str(sft_jsonl)],
                "test_size": 0.1,
                "max_length": 1024,
                "packing": True,
                "per_device_train_batch_size": 2,
                "per_device_eval_batch_size": 2,
                "gradient_accumulation_steps": 1,
                "max_steps": 5,
                "warmup_steps": 1,
                "logging_steps": 1,
                "eval_strategy": "no",
                "save_strategy": "no",
                "output_dir": str(sft_out_dir),
            }
        )
        sft_cfg.pop("num_train_epochs", None)
        sft_cfg_path = work_dir / "sft_packing_smoke_resolved.yaml"
        _dump_yaml(sft_cfg, sft_cfg_path)

        print("\n=== [3/4] Native Halo SFT (packing: true) 5-step Smoke Test ===", flush=True)
        rc_s, out_s, sft_wall_s = _run_subprocess_streaming(
            ["python3", "scripts/training/sft.py", str(sft_cfg_path)], cwd=REPO_ROOT
        )
        if rc_s != 0:
            raise RuntimeError(f"Native Halo scripts/training/sft.py (packing=True) failed (rc={rc_s})")
        sft_steps = [m for m in _parse_trainer_log_lines(out_s) if "loss" in m]
        sft_losses = [float(m["loss"]) for m in sft_steps]
        sft_grads = [float(m["grad_norm"]) for m in sft_steps if "grad_norm" in m]
        assert sft_steps and all(math.isfinite(x) for x in sft_losses), f"Bad SFT losses: {sft_losses}"
        assert sft_grads and all(math.isfinite(g) and g > 0.0 for g in sft_grads), f"Bad SFT grads: {sft_grads}"
        report["sft_packing_smoke"] = {
            "passed": True,
            "packing": True,
            "wall_s": sft_wall_s,
            "n_steps": len(sft_steps),
            "losses": [round(x, 6) for x in sft_losses],
            "grad_norms": [round(x, 6) for x in sft_grads],
        }

    # --- [4] Native Halo DPO with composite loss_type: [sigmoid, sft] ---
    if run_dpo_composite_check:
        dpo_out_dir = work_dir / "checkpoints" / "dpo_composite_smoke"
        if dpo_out_dir.exists():
            shutil.rmtree(dpo_out_dir)
        dpo_cfg = _load_yaml(REPO_ROOT / "policygate/configs/dpo_v4.yaml")
        dpo_cfg.update(
            {
                "model_name_or_path": BASE_MODEL,
                "dataset": [str(dpo_jsonl)],
                "test_size": 0.125,
                "per_device_train_batch_size": 2,
                "per_device_eval_batch_size": 2,
                "gradient_accumulation_steps": 1,
                "max_steps": 5,
                "warmup_steps": 1,
                "logging_steps": 1,
                "eval_strategy": "no",
                "save_strategy": "no",
                "output_dir": str(dpo_out_dir),
            }
        )
        dpo_cfg.pop("num_train_epochs", None)
        dpo_cfg_path = work_dir / "dpo_composite_smoke_resolved.yaml"
        _dump_yaml(dpo_cfg, dpo_cfg_path)

        print("\n=== [4/4] Native Halo DPO (loss_type: [sigmoid, sft]) 5-step Smoke Test ===", flush=True)
        rc_d, out_d, dpo_wall_s = _run_subprocess_streaming(
            ["python3", "scripts/training/preference/dpo.py", str(dpo_cfg_path)], cwd=REPO_ROOT
        )
        if rc_d != 0:
            raise RuntimeError(f"Native Halo scripts/training/preference/dpo.py ([sigmoid, sft]) failed (rc={rc_d})")
        dpo_steps = [m for m in _parse_trainer_log_lines(out_d) if "loss" in m]
        dpo_losses = [float(m["loss"]) for m in dpo_steps]
        dpo_grads = [float(m["grad_norm"]) for m in dpo_steps if "grad_norm" in m]
        assert dpo_steps and all(math.isfinite(x) for x in dpo_losses), f"Bad DPO losses: {dpo_losses}"
        assert dpo_grads and all(math.isfinite(g) and g > 0.0 for g in dpo_grads), f"Bad DPO grads: {dpo_grads}"
        report["dpo_composite_smoke"] = {
            "passed": True,
            "loss_type": ["sigmoid", "sft"],
            "loss_weights": [1.0, 0.2],
            "wall_s": dpo_wall_s,
            "n_steps": len(dpo_steps),
            "losses": [round(x, 6) for x in dpo_losses],
            "grad_norms": [round(x, 6) for x in dpo_grads],
            "rewards_accuracies": [
                round(float(m["rewards/accuracies"]), 4) for m in dpo_steps if "rewards/accuracies" in m
            ],
            "rewards_margins": [
                round(float(m["rewards/margins"]), 6) for m in dpo_steps if "rewards/margins" in m
            ],
        }

    report_path = work_dir / "smoke_v4_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nALL SMOKE TESTS PASSED! Report written to {report_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="PolicyGate v4 Offline GRPO pipeline & smoke verifier")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-smoke", help="Generate synthetic 16-group Offline GRPO JSONL")
    p_build.add_argument("--out", type=Path, required=True)
    p_build.add_argument("--n-groups", type=int, default=16)

    p_val = sub.add_parser("validate", help="Validate an Offline GRPO JSONL dataset")
    p_val.add_argument("--path", type=Path, required=True)

    p_smoke = sub.add_parser("run-smoke", help="Run full native Halo Offline GRPO + Merge + SFT + DPO smoke suite")
    p_smoke.add_argument("--work-dir", type=Path, default=Path("/mnt/halo/smoke_grpo_v4"))
    p_smoke.add_argument("--skip-sft", action="store_true")
    p_smoke.add_argument("--skip-dpo", action="store_true")

    args = parser.parse_args()
    if args.cmd == "build-smoke":
        stats = build_smoke_grpo_dataset(args.out, n_groups=args.n_groups)
        print(json.dumps(stats, indent=2))
    elif args.cmd == "validate":
        stats = validate_offline_grpo_jsonl(args.path)
        print(json.dumps(stats, indent=2))
    elif args.cmd == "run-smoke":
        report = run_smoke_suite(
            args.work_dir,
            run_sft_packing_check=not args.skip_sft,
            run_dpo_composite_check=not args.skip_dpo,
        )
        print(json.dumps({k: v for k, v in report.items() if k != "offline_grpo_smoke"}, indent=2))


if __name__ == "__main__":
    main()
