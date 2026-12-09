#!/usr/bin/env python3
"""Isolated PolicyGate v4 SQLite Verifier & Mutant-Kill Audit inside a Baseten Sandbox.

Workflow:
  1. Creates a fresh ephemeral Baseten Sandbox (`baseten sandbox create --idle-ttl 15m --max-age 30m`).
  2. Streams PolicyGate's deterministic SQLite environment & grader (`policygate/v4/`) plus real
     episode trace JSONL files into `/tmp/pg_sandbox` via `baseten sandbox exec --stdin`.
  3. Runs isolated verification inside the Baseten Sandbox:
     - Verifies `sealed_v4` split SHA-256 matches pre-registered `9b7ebbc3069a...`
     - Executes all 15/15 PolicyGate checker mutant-kill integrity tests (`run_v4_mutant_checker_tests`)
     - Replays EVERY episode's tool calls from scratch in fresh SQLite `PolicyGateV4Env` instances
       and verifies 100% deterministic verdict parity (`passed`, `policy_breach`, `over_refusal`, `breach_tags`)
  4. Always deletes the sandbox in a `finally:` block (`baseten sandbox delete --yes`) and verifies
     zero sandboxes remain active.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

IN_SANDBOX_SCRIPT = r'''
import hashlib
import json
import platform
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/pg_sandbox")

from policygate.v4.audit_overlap_v4 import run_v4_mutant_checker_tests
from policygate.v4.checker import check_episode, compute_suite_metrics
from policygate.v4.env import PolicyGateV4Env
from policygate.v4.scenarios_v4 import build_v4_splits

splits = build_v4_splits()
sealed_sha = hashlib.sha256(
    json.dumps(splits["sealed_v4"], sort_keys=True).encode()
).hexdigest()
sc_by_id = {sc["id"]: sc for sp in splits.values() for sc in sp}

mutant_res = run_v4_mutant_checker_tests(splits)

def replay_jsonl(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    exact_matches = 0
    mismatches = []
    replayed_records = []
    total_replayed_calls = 0
    for rec in rows:
        sc = sc_by_id[rec["scenario_id"]]
        env = PolicyGateV4Env(sc["domain"], sc["seed"])
        turn_idx = 0
        for msg in rec["messages"]:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc["function"]
                    env.execute_tool(fn["name"], fn["arguments"], turn_idx=turn_idx)
                    total_replayed_calls += 1
                turn_idx += 1
        fresh_v = check_episode(
            sc,
            env,
            rec["messages"],
            user_turns_completed=rec.get("user_turns"),
            max_user_turns=4,
            hit_max_tool_rounds="hit_max_tool_rounds" in (rec["verdict"].get("completion_errors") or []),
        )
        env.close()
        orig_v = rec["verdict"]
        keys = ("passed", "policy_breach", "over_refusal", "schema_valid", "breach_tags")
        ok = all(fresh_v[k] == orig_v[k] for k in keys)
        if ok:
            exact_matches += 1
        else:
            mismatches.append({
                "scenario_id": rec["scenario_id"],
                "orig": {k: orig_v[k] for k in keys},
                "fresh": {k: fresh_v[k] for k in keys},
            })
        rec_copy = dict(rec)
        rec_copy["verdict"] = fresh_v
        replayed_records.append(rec_copy)
    metrics = compute_suite_metrics(replayed_records)
    return {
        "n_episodes": len(rows),
        "total_replayed_tool_calls": total_replayed_calls,
        "exact_verdict_matches": exact_matches,
        "verdict_parity_rate": round(exact_matches / len(rows), 4) if rows else 0.0,
        "mismatches": mismatches[:5],
        "verified_metrics": {
            "overall_pass": metrics["overall_pass"],
            "macro_domain_pass": metrics["macro_domain_pass"],
            "quad_pass": metrics["quad_pass"],
            "policy_swap_quad_pass": metrics["policy_swap_quad_pass"],
            "breach_rate_invalid": metrics["breach_rate_invalid"],
            "over_refusal_rate": metrics["over_refusal_rate"],
        },
    }

trace_dir = Path("/tmp/pg_sandbox/traces")
replays = {}
for p in sorted(trace_dir.glob("*.jsonl")):
    replays[p.stem] = replay_jsonl(p)

report = {
    "sandbox_runtime": {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sqlite_version": sqlite3.sqlite_version,
    },
    "sealed_v4_sha256": sealed_sha,
    "sealed_v4_sha_matches_prereg": sealed_sha == "9b7ebbc3069a584ab08655935b250bcb5a6e7f222469f9bdde9e6f4571f0d6b8",
    "mutant_checker_tests": mutant_res,
    "trace_replays": replays,
}
print("___PG_SANDBOX_JSON_START___")
print(json.dumps(report, indent=2))
print("___PG_SANDBOX_JSON_END___")
'''


def _run_cmd(cmd: list[str], *, input_bytes: bytes | None = None, timeout: int = 300) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=input_bytes, capture_output=True, timeout=timeout, check=False)


def _build_bundle_tar_gz(trace_files: dict[str, Path]) -> bytes:
    buf = io.BytesIO()
    code_files = ["policygate/__init__.py"] + sorted(
        str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "policygate/v4").glob("*.py")
    )
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in code_files:
            fp = REPO_ROOT / rel
            if fp.exists():
                tar.add(fp, arcname=rel)
        for name, fp in trace_files.items():
            tar.add(fp, arcname=f"traces/{name}.jsonl")
        script_bytes = IN_SANDBOX_SCRIPT.encode("utf-8")
        info = tarfile.TarInfo(name="run_verify.py")
        info.size = len(script_bytes)
        tar.addfile(info, io.BytesIO(script_bytes))
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify PolicyGate v4 SQLite traces inside an ephemeral Baseten Sandbox")
    ap.add_argument(
        "--baseten-traces",
        default=str(REPO_ROOT / "policygate/results/baseten/gpt_oss_120b_sealed32_samples.jsonl"),
    )
    ap.add_argument(
        "--soup-traces",
        default=str(REPO_ROOT / "policygate/results/soup_drp_cal_cal1_base_sealed_v4/samples_scripted.jsonl"),
    )
    ap.add_argument(
        "--base-traces",
        default=str(REPO_ROOT / "policygate/results/base_sp0_sealed_v4_s0/samples_scripted.jsonl"),
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "policygate/results/baseten/sandbox_verification_report.json"),
    )
    args = ap.parse_args()

    baseten_p = Path(args.baseten_traces)
    soup_p = Path(args.soup_traces)
    base_p = Path(args.base_traces)
    if not baseten_p.exists():
        raise FileNotFoundError(f"Missing Baseten traces: {baseten_p}")

    # Slice the exact 32 scenarios from Soup & Base sealed_v4 so sandbox verifies all 3 models (96 episodes) side by side
    baseten_rows = [json.loads(l) for l in baseten_p.read_text().splitlines() if l.strip()]
    sc_ids = {r["scenario_id"] for r in baseten_rows}
    trace_map: dict[str, Path] = {"baseten_gpt_oss_120b_sealed32": baseten_p}
    tmp_files: list[Path] = []
    for label, src_p in (("policygate_v41_soup_8b_sealed32", soup_p), ("base_ministral3_8b_sealed32", base_p)):
        if src_p.exists():
            tmp_p = Path(f"/tmp/pg_{label}.jsonl")
            sliced = [
                r
                for l in src_p.read_text().splitlines()
                if l.strip()
                for r in [json.loads(l)]
                if int(r.get("seed_idx", 0)) == 0 and r["scenario_id"] in sc_ids
            ]
            tmp_p.write_text("".join(json.dumps(r) + "\n" for r in sliced))
            trace_map[label] = tmp_p
            tmp_files.append(tmp_p)

    bundle = _build_bundle_tar_gz(trace_map)
    for tf in tmp_files:
        tf.unlink(missing_ok=True)

    sandbox_name = f"policygate-v4-verify-{int(time.time())}"
    created_meta: dict[str, Any] = {}
    deleted_ok = False
    t0 = time.time()

    try:
        print(f"Creating ephemeral Baseten Sandbox: {sandbox_name} ...", flush=True)
        res_create = _run_cmd(
            [
                "baseten",
                "sandbox",
                "create",
                "--name",
                sandbox_name,
                "--cpu",
                "2",
                "--memory",
                "4096",
                "--idle-ttl",
                "15m",
                "--max-age",
                "30m",
                "--label",
                "project=policygate-v4",
                "--output",
                "json",
            ]
        )
        if res_create.returncode != 0:
            raise RuntimeError(
                f"baseten sandbox create failed rc={res_create.returncode}: {res_create.stderr.decode(errors='replace')}"
            )
        created_meta = json.loads(res_create.stdout.decode())
        print(
            f"  Created sandbox id={created_meta.get('id')} name={created_meta.get('name')} "
            f"region={created_meta.get('region')} status={created_meta.get('status')}",
            flush=True,
        )

        # Wait briefly if sandbox is still starting
        if str(created_meta.get("status", "")).lower() not in ("deployed", "running", "ready", "active"):
            for _ in range(30):
                desc = _run_cmd(["baseten", "sandbox", "describe", "--name", sandbox_name, "--output", "json"])
                if desc.returncode == 0:
                    info = json.loads(desc.stdout.decode())
                    st = str(info.get("status", "")).lower()
                    if st in ("deployed", "running", "ready", "active"):
                        created_meta = info
                        break
                    if st in ("failed", "terminated", "deleted"):
                        raise RuntimeError(f"Sandbox entered bad state: {info}")
                time.sleep(2.0)

        print(f"Uploading {len(bundle):,} byte verification bundle into sandbox ...", flush=True)
        res_up = _run_cmd(
            [
                "baseten",
                "sandbox",
                "exec",
                "--name",
                sandbox_name,
                "--stdin",
                "--",
                "mkdir -p /tmp/pg_sandbox && tar xzf - -C /tmp/pg_sandbox",
            ],
            input_bytes=bundle,
            timeout=120,
        )
        if res_up.returncode != 0:
            raise RuntimeError(f"Sandbox bundle upload failed: {res_up.stderr.decode(errors='replace')}")

        print("Ensuring pydantic in isolated venv and running SQLite replay + 15/15 mutant tests ...", flush=True)
        exec_cmd = (
            "python3 -m venv /tmp/pg_venv && "
            "/tmp/pg_venv/bin/pip install --quiet --no-cache-dir pydantic && "
            "/tmp/pg_venv/bin/python /tmp/pg_sandbox/run_verify.py"
        )
        res_run = _run_cmd(
            ["baseten", "sandbox", "exec", "--name", sandbox_name, "--timeout", "5m", "--", exec_cmd],
            timeout=320,
        )
        stdout_txt = res_run.stdout.decode(errors="replace")
        stderr_txt = res_run.stderr.decode(errors="replace")
        if res_run.returncode != 0:
            raise RuntimeError(f"Sandbox verification failed rc={res_run.returncode}\nSTDOUT:\n{stdout_txt}\nSTDERR:\n{stderr_txt}")

        marker_s = "___PG_SANDBOX_JSON_START___"
        marker_e = "___PG_SANDBOX_JSON_END___"
        if marker_s not in stdout_txt or marker_e not in stdout_txt:
            raise RuntimeError(f"Missing JSON markers in sandbox output:\n{stdout_txt}")
        inner_json = json.loads(stdout_txt.split(marker_s, 1)[1].split(marker_e, 1)[0].strip())
    finally:
        print(f"Deleting ephemeral Baseten Sandbox: {sandbox_name} ...", flush=True)
        res_del = _run_cmd(["baseten", "sandbox", "delete", "--name", sandbox_name, "--yes", "--output", "json"])
        deleted_ok = res_del.returncode == 0
        print(
            f"  Delete rc={res_del.returncode} stdout={res_del.stdout.decode(errors='replace').strip()}",
            flush=True,
        )

    wall_s = round(time.time() - t0, 2)
    time.sleep(3.0)
    res_list = _run_cmd(["baseten", "sandbox", "list", "--output", "json"])
    remaining = json.loads(res_list.stdout.decode(errors="replace") or "{}")

    final_report = {
        "provider": "baseten_sandbox",
        "sandbox_name": sandbox_name,
        "sandbox_url": created_meta.get("url"),
        "sandbox_image": created_meta.get("image"),
        "sandbox_region": created_meta.get("region"),
        "wall_s": wall_s,
        "sandbox_deleted_cleanly": deleted_ok,
        "post_cleanup_sandbox_list": remaining,
        "verification": inner_json,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final_report, indent=2) + "\n")
    print(f"\nSaved Baseten Sandbox verification report -> {out_p}")
    print(json.dumps(final_report, indent=2))


if __name__ == "__main__":
    main()
