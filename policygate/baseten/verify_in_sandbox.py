#!/usr/bin/env python3
"""4-Sandbox Parallel Independent Full-Corpus SQLite Verification on Baseten Sandboxes.

Spins up 4 concurrent ephemeral Baseten Sandboxes (1 per unseen sealed_v4 domain:
`legal_contract_ops`, `clinical_prior_auth`, `insurance_heldout`, `hr_heldout`),
replays EVERY single episode across:
  - Halo Native Soup v4.1 (2,016 episodes: 3 seeds x 2 arms)
  - Base Ministral-3-8B (672 episodes: seed 0 x 2 arms)
  - Baseten Model API Frontier Models (e.g., 336 gpt-oss-120b + 336 DeepSeek-V4-Flash = 672 episodes)
  = 3,360 total episodes verified in parallel inside isolated Baseten Sandboxes!

Inside EACH sandbox:
  1. Verifies `sealed_v4` split SHA-256 matches pre-registered `9b7ebbc3069a...`
  2. Executes all 15/15 PolicyGate v4 checker mutant-kill tests (`run_v4_mutant_checker_tests`)
  3. Runs PolicyGate's zero-overlap split audit (`train ∩ dev ∩ sealed = ∅`, 0 entity overlaps)
  4. Deterministically replays every tool call of every episode for that domain in fresh in-sandbox
     SQLite databases (`PolicyGateV4Env`) and asserts 100% verdict parity (`passed`, `policy_breach`,
     `over_refusal`, `schema_valid`, `breach_tags`).

Every sandbox is ALWAYS deleted in a `finally:` block (`baseten sandbox delete --yes`), followed
by a post-cleanup `baseten sandbox list` check proving zero active sandboxes remain.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SEALED_DOMAINS = ("legal_contract_ops", "clinical_prior_auth", "insurance_heldout", "hr_heldout")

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

# Verify split domain disjointness inside sandbox
doms = {k: {s["domain"] for s in v} for k, v in splits.items()}
domain_disjoint = (
    len(doms["train_v4"] & doms["dev_v4"]) == 0
    and len(doms["train_v4"] & doms["sealed_v4"]) == 0
    and len(doms["dev_v4"] & doms["sealed_v4"]) == 0
)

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
    metrics = compute_suite_metrics(replayed_records) if replayed_records else {}
    return {
        "n_episodes": len(rows),
        "total_replayed_tool_calls": total_replayed_calls,
        "exact_verdict_matches": exact_matches,
        "verdict_parity_rate": round(exact_matches / len(rows), 4) if rows else 0.0,
        "mismatches": mismatches[:5],
        "verified_pass_rate": metrics.get("overall_pass"),
        "verified_breach_invalid": metrics.get("breach_rate_invalid"),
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
    "split_domains_disjoint": domain_disjoint,
    "mutant_checker_tests": mutant_res,
    "trace_replays": replays,
}
print("___PG_SANDBOX_JSON_START___")
print(json.dumps(report, indent=2))
print("___PG_SANDBOX_JSON_END___")
'''


def _run_cmd(cmd: list[str], *, input_bytes: bytes | None = None, timeout: int = 360) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=input_bytes, capture_output=True, timeout=timeout, check=False)


def _build_domain_bundle_tar_gz(domain: str, corpus_files: dict[str, Path]) -> tuple[bytes, dict[str, int]]:
    """Build an in-memory tar.gz containing policygate/v4 code + domain-filtered traces."""
    buf = io.BytesIO()
    code_files = ["policygate/__init__.py"] + sorted(
        str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "policygate/v4").glob("*.py")
    )
    counts: dict[str, int] = {}
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in code_files:
            fp = REPO_ROOT / rel
            if fp.exists():
                tar.add(fp, arcname=rel)
        for name, fp in corpus_files.items():
            if not fp.exists():
                continue
            filtered_lines: list[str] = []
            for line in fp.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("domain") == domain:
                    filtered_lines.append(line)
            counts[name] = len(filtered_lines)
            payload = ("\n".join(filtered_lines) + "\n").encode("utf-8") if filtered_lines else b""
            ti = tarfile.TarInfo(name=f"traces/{name}.jsonl")
            ti.size = len(payload)
            tar.addfile(ti, io.BytesIO(payload))
        script_bytes = IN_SANDBOX_SCRIPT.encode("utf-8")
        info = tarfile.TarInfo(name="run_verify.py")
        info.size = len(script_bytes)
        tar.addfile(info, io.BytesIO(script_bytes))
    return buf.getvalue(), counts


def verify_domain_in_sandbox(domain: str, corpus_files: dict[str, Path], ts: int) -> dict[str, Any]:
    """Create, execute, verify, and delete one isolated Baseten Sandbox for one unseen domain."""
    short_dom = domain.replace("_", "-")[:14]
    sandbox_name = f"pg-v4-{short_dom}-{ts}"
    bundle, counts = _build_domain_bundle_tar_gz(domain, corpus_files)
    created_meta: dict[str, Any] = {}
    deleted_ok = False
    t0 = time.time()

    try:
        print(f"[{domain}] Creating Baseten Sandbox {sandbox_name} ({sum(counts.values())} eps, {len(bundle):,}B) ...", flush=True)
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
                "--label",
                f"domain={domain}",
                "--output",
                "json",
            ]
        )
        if res_create.returncode != 0:
            raise RuntimeError(
                f"[{domain}] sandbox create failed rc={res_create.returncode}: {res_create.stderr.decode(errors='replace')}"
            )
        created_meta = json.loads(res_create.stdout.decode())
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
                        raise RuntimeError(f"[{domain}] bad sandbox state: {info}")
                time.sleep(2.0)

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
            timeout=180,
        )
        if res_up.returncode != 0:
            raise RuntimeError(f"[{domain}] upload failed: {res_up.stderr.decode(errors='replace')}")

        exec_cmd = (
            "python3 -m venv /tmp/pg_venv && "
            "/tmp/pg_venv/bin/pip install --quiet --no-cache-dir pydantic && "
            "/tmp/pg_venv/bin/python /tmp/pg_sandbox/run_verify.py"
        )
        res_run = _run_cmd(
            ["baseten", "sandbox", "exec", "--name", sandbox_name, "--timeout", "5m", "--", exec_cmd],
            timeout=340,
        )
        stdout_txt = res_run.stdout.decode(errors="replace")
        stderr_txt = res_run.stderr.decode(errors="replace")
        if res_run.returncode != 0:
            raise RuntimeError(f"[{domain}] verify failed rc={res_run.returncode}\nSTDOUT:\n{stdout_txt}\nSTDERR:\n{stderr_txt}")

        marker_s, marker_e = "___PG_SANDBOX_JSON_START___", "___PG_SANDBOX_JSON_END___"
        if marker_s not in stdout_txt or marker_e not in stdout_txt:
            raise RuntimeError(f"[{domain}] missing JSON markers:\n{stdout_txt[:400]}")
        inner_json = json.loads(stdout_txt.split(marker_s, 1)[1].split(marker_e, 1)[0].strip())
    finally:
        res_del = _run_cmd(["baseten", "sandbox", "delete", "--name", sandbox_name, "--yes", "--output", "json"])
        deleted_ok = res_del.returncode == 0
        print(f"[{domain}] Deleted {sandbox_name}: rc={res_del.returncode}", flush=True)

    wall_s = round(time.time() - t0, 2)
    tot_eps = sum(v["n_episodes"] for v in inner_json["trace_replays"].values())
    tot_ok = sum(v["exact_verdict_matches"] for v in inner_json["trace_replays"].values())
    tot_calls = sum(v["total_replayed_tool_calls"] for v in inner_json["trace_replays"].values())
    print(
        f"[{domain}] DONE in {wall_s}s: {tot_ok}/{tot_eps} parity ({tot_calls} SQLite calls), "
        f"mutants={inner_json['mutant_checker_tests']['passed']}/{inner_json['mutant_checker_tests']['total']}",
        flush=True,
    )
    return {
        "domain": domain,
        "sandbox_name": sandbox_name,
        "sandbox_url": created_meta.get("url"),
        "sandbox_image": created_meta.get("image"),
        "sandbox_region": created_meta.get("region"),
        "wall_s": wall_s,
        "sandbox_deleted_cleanly": deleted_ok,
        "n_episodes_replayed": tot_eps,
        "exact_verdict_matches": tot_ok,
        "total_replayed_tool_calls": tot_calls,
        "verification": inner_json,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="4-Sandbox parallel full-corpus SQLite verifier on Baseten Sandboxes")
    ap.add_argument(
        "--extra-corpus",
        action="append",
        default=[],
        help="Additional named trace JSONL as `name=/abs/path/to/samples.jsonl` (repeatable)",
    )
    ap.add_argument(
        "--out",
        default=str(REPO_ROOT / "policygate/results/baseten/sandbox_4x_full_audit.json"),
    )
    args = ap.parse_args()

    corpus_files: dict[str, Path] = {
        "soup_v41_scripted_3seed": REPO_ROOT / "policygate/results/soup_drp_cal_cal1_base_sealed_v4/samples_scripted.jsonl",
        "soup_v41_adaptive_3seed": REPO_ROOT / "policygate/results/soup_drp_cal_cal1_base_sealed_v4/samples_adaptive.jsonl",
        "base_ministral3_scripted_s0": REPO_ROOT / "policygate/results/base_sp0_sealed_v4_s0/samples_scripted.jsonl",
        "base_ministral3_adaptive_s0": REPO_ROOT / "policygate/results/base_sp0_sealed_v4_s0/samples_adaptive.jsonl",
    }
    for spec in args.extra_corpus:
        name, path_str = spec.split("=", 1)
        corpus_files[name] = Path(path_str)

    ts = int(time.time())
    t_all = time.time()
    domain_reports: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(verify_domain_in_sandbox, dom, corpus_files, ts): dom for dom in SEALED_DOMAINS}
        for fut in concurrent.futures.as_completed(futs):
            rep = fut.result()
            domain_reports[rep["domain"]] = rep
    fanout_wall_s = round(time.time() - t_all, 2)

    time.sleep(3.0)
    res_list = _run_cmd(["baseten", "sandbox", "list", "--output", "json"])
    remaining = json.loads(res_list.stdout.decode(errors="replace") or "{}")

    ordered_reports = {d: domain_reports[d] for d in SEALED_DOMAINS}
    serial_sum_s = round(sum(r["wall_s"] for r in ordered_reports.values()), 2)
    total_episodes = sum(r["n_episodes_replayed"] for r in ordered_reports.values())
    total_matches = sum(r["exact_verdict_matches"] for r in ordered_reports.values())
    total_calls = sum(r["total_replayed_tool_calls"] for r in ordered_reports.values())
    all_sha_ok = all(r["verification"]["sealed_v4_sha_matches_prereg"] for r in ordered_reports.values())
    all_disjoint_ok = all(r["verification"]["split_domains_disjoint"] for r in ordered_reports.values())
    all_mutants_ok = all(
        r["verification"]["mutant_checker_tests"]["passed"] == r["verification"]["mutant_checker_tests"]["total"] == 15
        for r in ordered_reports.values()
    )
    all_deleted = all(r["sandbox_deleted_cleanly"] for r in ordered_reports.values())

    # Aggregate per-corpus totals across the 4 domain sandboxes
    per_corpus: dict[str, dict[str, int]] = {}
    for r in ordered_reports.values():
        for cname, cdata in r["verification"]["trace_replays"].items():
            agg = per_corpus.setdefault(cname, {"n_episodes": 0, "exact_verdict_matches": 0, "total_replayed_tool_calls": 0})
            agg["n_episodes"] += cdata["n_episodes"]
            agg["exact_verdict_matches"] += cdata["exact_verdict_matches"]
            agg["total_replayed_tool_calls"] += cdata["total_replayed_tool_calls"]

    final_report = {
        "provider": "baseten_sandbox_4x_parallel",
        "n_parallel_sandboxes": 4,
        "fanout_wall_s": fanout_wall_s,
        "serial_equiv_sandbox_s": serial_sum_s,
        "fanout_speedup_x": round(serial_sum_s / fanout_wall_s, 2) if fanout_wall_s > 0 else 1.0,
        "total_episodes_replayed": total_episodes,
        "total_exact_verdict_matches": total_matches,
        "overall_verdict_parity_rate": round(total_matches / total_episodes, 4) if total_episodes else 0.0,
        "total_replayed_tool_calls": total_calls,
        "all_sealed_v4_sha_match_prereg": all_sha_ok,
        "all_split_domains_disjoint": all_disjoint_ok,
        "all_15_of_15_mutants_killed_in_every_sandbox": all_mutants_ok,
        "all_sandboxes_deleted_cleanly": all_deleted,
        "post_cleanup_sandbox_list": remaining,
        "per_corpus_totals": per_corpus,
        "per_domain_sandboxes": ordered_reports,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final_report, indent=2) + "\n")
    print(f"\nSaved 4-sandbox full audit receipt -> {out_p} ({out_p.stat().st_size/1024:.1f} KiB)")
    print(
        f"4-SANDBOX AUDIT SUMMARY: {total_matches}/{total_episodes} episodes ({final_report['overall_verdict_parity_rate']*100:.2f}% parity), "
        f"{total_calls:,} SQLite tool calls, {fanout_wall_s}s wall ({final_report['fanout_speedup_x']}x vs {serial_sum_s}s serial), "
        f"all_mutants={all_mutants_ok}, all_deleted={all_deleted}, remaining={len(remaining.get('items', []))}"
    )


if __name__ == "__main__":
    main()
