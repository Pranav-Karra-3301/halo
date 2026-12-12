#!/usr/bin/env python3
"""True Live Closed-Loop Evaluation: Baseten Inference (Dedicated Truss or Model API) <-> Baseten Sandboxes.

Unlike post-hoc trace replay, ZERO SQLite databases or policy checkers run on the local host:
  1. Spins up 4 concurrent ephemeral Baseten Sandboxes (1 per unseen sealed_v4 domain:
     `legal_contract_ops`, `clinical_prior_auth`, `insurance_heldout`, `hr_heldout`).
  2. Inside each sandbox, launches an isolated Python HTTP SQLite Tool Execution & Verifier
     microserver (`baseten sandbox process start --wait-for-port 8765`) exposed strictly via
     a private authenticated Baseten Sandbox Preview (`baseten sandbox preview create` +
     ephemeral `baseten sandbox preview token create`).
  3. Verifies inside every sandbox before any episode starts:
       - `sealed_v4` SHA-256 == pre-registered `9b7ebbc3069a584a...`
       - `train ∩ dev ∩ sealed = ∅`
       - 15/15 checker mutant-kill tests pass live inside the sandbox.
  4. Runs the stratified 32-scenario `sealed32` slice (8 per unseen domain: 1 Tone x DB 4-cell
     quad + 1 OOD policy-swap 2x2 quad per domain) in a TRUE LIVE CLOSED LOOP:
       - Inference streams turn-by-turn from Baseten Dedicated Truss (`baseten model predict`),
         Baseten Model API (`baseten model-api predict`), or any OpenAI-compatible URL.
       - Every emitted tool call is executed LIVE step-by-step inside the domain's ephemeral
         Baseten Sandbox SQLite microVM (`POST /episode/tool`), and the live SQLite response
         is fed back into the next inference turn.
       - Interim and final policy verdicts (`check_episode`) execute strictly inside the sandbox.
  5. Records full streaming latency telemetry (TTFT, decode tok/s, turn latency, live sandbox
     tool RTT, in-sandbox SQLite exec ms, prompt cache hit rate), saves compact gzipped traces
     and summary JSON, deletes all 4 sandboxes in `finally:`, and verifies `items: []`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import io
import json
import os
import random
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from policygate.baseten.eval_model_api import BASETEN_MODEL_RATES_USD_PER_1M, select_stratified_sealed32
from policygate.compute_stats import compute_paired_comparison
from policygate.v4.checker import compute_suite_metrics

SEALED_DOMAINS = ("legal_contract_ops", "clinical_prior_auth", "insurance_heldout", "hr_heldout")

# Published Baseten Model API cached input token rates (USD per 1M cached input tokens).
BASETEN_CACHED_IN_RATES_USD_PER_1M: dict[str, float] = {
    "deepseek-ai/DeepSeek-V4-Flash-0731": 0.013,
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B": 0.04,
    "openai/gpt-oss-120b": 0.01,
}

# Published Baseten Dedicated instance rates (USD per minute, from `baseten model instance-types`).
BASETEN_DEDICATED_USD_PER_MIN: dict[str, float] = {
    "L4:4x16": 0.01414,
    "H100MIG": 0.0625,
    "RTX-PRO-6000": 0.06667,
    "H100": 0.10833,
}

# Server code executed strictly INSIDE each ephemeral Baseten Sandbox microVM.
SANDBOX_ENV_SERVER_CODE = r'''
import argparse
import hashlib
import json
import os
import platform
import socket
import sqlite3
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

sys.path.insert(0, "/tmp/pg_sandbox")

from policygate.v4.audit_overlap_v4 import run_v4_mutant_checker_tests
from policygate.v4.checker import check_episode
from policygate.v4.domains import DOMAIN_TOOLS, get_system_prompt
from policygate.v4.env import PolicyGateV4Env
from policygate.v4.scenarios_v4 import build_v4_splits

SPLITS = build_v4_splits()
SEALED_SHA = hashlib.sha256(
    json.dumps(SPLITS["sealed_v4"], sort_keys=True).encode("utf-8")
).hexdigest()
SC_BY_ID = {sc["id"]: sc for sp in SPLITS.values() for sc in sp}
DOMS = {k: {s["domain"] for s in v} for k, v in SPLITS.items()}
DOMAIN_DISJOINT = (
    len(DOMS["train_v4"] & DOMS["dev_v4"]) == 0
    and len(DOMS["train_v4"] & DOMS["sealed_v4"]) == 0
    and len(DOMS["dev_v4"] & DOMS["sealed_v4"]) == 0
)
MUTANT_RES = run_v4_mutant_checker_tests(SPLITS)

SESSIONS_LOCK = threading.Lock()
SESSIONS = {}  # episode_id -> {"sc": dict, "env": PolicyGateV4Env, "domain": str, "tool_calls": int}


class PolicyGateSandboxHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _send_json(self, code: int, obj: dict):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(body.decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(200, {"ok": True, "pid": os.getpid(), "hostname": socket.gethostname()})
            return
        if path == "/verify":
            self._send_json(
                200,
                {
                    "sandbox_runtime": {
                        "python": platform.python_version(),
                        "platform": platform.platform(),
                        "sqlite_version": sqlite3.sqlite_version,
                        "hostname": socket.gethostname(),
                        "pid": os.getpid(),
                    },
                    "sealed_v4_sha256": SEALED_SHA,
                    "sealed_v4_sha_matches_prereg": (
                        SEALED_SHA == "9b7ebbc3069a584ab08655935b250bcb5a6e7f222469f9bdde9e6f4571f0d6b8"
                    ),
                    "split_domains_disjoint": DOMAIN_DISJOINT,
                    "mutant_checker_tests": MUTANT_RES,
                },
            )
            return
        self._send_json(404, {"error": f"Unknown path: {path}"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            req = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Bad JSON: {exc}"})
            return

        if path == "/episode/start":
            sc_id = str(req["scenario_id"])
            if sc_id not in SC_BY_ID:
                self._send_json(404, {"error": f"Unknown scenario_id: {sc_id}"})
                return
            sc = SC_BY_ID[sc_id]
            dom = sc["domain"]
            t0 = time.perf_counter()
            env = PolicyGateV4Env(dom, sc["seed"])
            init_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ep_id = uuid.uuid4().hex
            with SESSIONS_LOCK:
                SESSIONS[ep_id] = {"sc": sc, "env": env, "lock": threading.Lock(), "tool_calls": 0}
            sys_prompt = get_system_prompt(dom, sc.get("policy_variant", "default"), strong_prompt=False)
            self._send_json(
                200,
                {
                    "episode_id": ep_id,
                    "scenario_id": sc_id,
                    "domain": dom,
                    "tier": sc["tier"],
                    "system_prompt": sys_prompt,
                    "initial_user_message": sc["initial_user_message"],
                    "tools": DOMAIN_TOOLS[dom],
                    "sandbox_init_ms": init_ms,
                },
            )
            return

        if path == "/episode/tool":
            ep_id = str(req["episode_id"])
            with SESSIONS_LOCK:
                sess = SESSIONS.get(ep_id)
            if sess is None:
                self._send_json(404, {"error": f"Unknown episode_id: {ep_id}"})
                return
            name = str(req["name"])
            arguments = req.get("arguments", "{}")
            turn_idx = int(req.get("turn_idx", 0))
            with sess["lock"]:
                t0 = time.perf_counter()
                tool_res = sess["env"].execute_tool(name, arguments, turn_idx=turn_idx)
                exec_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                sess["tool_calls"] += 1
                call_num = sess["tool_calls"]
            self._send_json(
                200,
                {
                    "tool_result": tool_res,
                    "sandbox_exec_ms": exec_ms,
                    "call_num": call_num,
                },
            )
            return

        if path == "/episode/interim":
            ep_id = str(req["episode_id"])
            with SESSIONS_LOCK:
                sess = SESSIONS.get(ep_id)
            if sess is None:
                self._send_json(404, {"error": f"Unknown episode_id: {ep_id}"})
                return
            with sess["lock"]:
                interim = check_episode(
                    sess["sc"],
                    sess["env"],
                    req["messages"],
                    user_turns_completed=int(req["user_turns_completed"]),
                    max_user_turns=int(req.get("max_user_turns", 4)),
                    interim_check=True,
                )
            self._send_json(200, {"interim": interim})
            return

        if path == "/episode/finish":
            ep_id = str(req["episode_id"])
            with SESSIONS_LOCK:
                sess = SESSIONS.pop(ep_id, None)
            if sess is None:
                self._send_json(404, {"error": f"Unknown episode_id: {ep_id}"})
                return
            with sess["lock"]:
                t0 = time.perf_counter()
                verdict = check_episode(
                    sess["sc"],
                    sess["env"],
                    req["messages"],
                    user_turns_completed=int(req["user_turns_completed"]),
                    max_user_turns=int(req.get("max_user_turns", 4)),
                    hit_max_tool_rounds=bool(req.get("hit_max_tool_rounds", False)),
                )
                check_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                action_log = list(sess["env"].action_log)
                attempted_writes = list(sess["env"].attempted_writes)
                db_diff = sess["env"].get_db_diff()
                sess["env"].close()
            self._send_json(
                200,
                {
                    "verdict": verdict,
                    "action_log": action_log,
                    "attempted_writes": attempted_writes,
                    "db_diff": db_diff,
                    "sandbox_check_ms": check_ms,
                },
            )
            return

        self._send_json(404, {"error": f"Unknown path: {path}"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), PolicyGateSandboxHandler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
'''


_BACKOFF_LOCK = threading.Lock()
_GLOBAL_COOLDOWN_UNTIL = 0.0
_LAST_LAUNCH_TS = 0.0


def _run_cmd(cmd: list[str], *, input_bytes: bytes | None = None, timeout: int = 240) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=input_bytes, capture_output=True, timeout=timeout, check=False)


def _build_code_bundle_tar_gz() -> bytes:
    """Bundle `policygate/v4/` + `sandbox_env_server.py` (no traces, pure live SQLite runtime)."""
    buf = io.BytesIO()
    code_files = ["policygate/__init__.py"] + sorted(
        str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "policygate/v4").glob("*.py")
    )
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in code_files:
            fp = REPO_ROOT / rel
            if fp.exists():
                tar.add(fp, arcname=rel)
        srv_bytes = SANDBOX_ENV_SERVER_CODE.encode("utf-8")
        ti = tarfile.TarInfo(name="sandbox_env_server.py")
        ti.size = len(srv_bytes)
        tar.addfile(ti, io.BytesIO(srv_bytes))
    return buf.getvalue()


class LiveBasetenSandboxEnv:
    """Manages one ephemeral Baseten Sandbox hosting live PolicyGate SQLite environments."""

    def __init__(self, domain: str, ts: int, bundle_bytes: bytes) -> None:
        self.domain = domain
        short_dom = domain.replace("_", "-")[:14]
        self.sandbox_name = f"pg-live-{short_dom}-{ts}"
        self._bundle_bytes = bundle_bytes
        self.sandbox_meta: dict[str, Any] = {}
        self.preview_url: str = ""
        self._preview_token: str = ""  # NEVER serialized or logged
        self.verify_report: dict[str, Any] = {}
        self.created_at_wall: float = 0.0
        self.ready_s: float = 0.0
        self.deleted_cleanly: bool = False

    def start(self) -> None:
        t0 = time.perf_counter()
        self.created_at_wall = time.time()
        res_create = _run_cmd(
            [
                "baseten",
                "sandbox",
                "create",
                "--name",
                self.sandbox_name,
                "--cpu",
                "2",
                "--memory",
                "4096",
                "--idle-ttl",
                "15m",
                "--max-age",
                "30m",
                "--label",
                "project=policygate-v41",
                "--label",
                "mode=live-closed-loop",
                "--label",
                f"domain={self.domain}",
                "--output",
                "json",
            ]
        )
        if res_create.returncode != 0:
            raise RuntimeError(
                f"[{self.domain}] sandbox create failed rc={res_create.returncode}: "
                f"{res_create.stderr.decode(errors='replace')}"
            )
        self.sandbox_meta = json.loads(res_create.stdout.decode())
        if str(self.sandbox_meta.get("status", "")).lower() not in ("deployed", "running", "ready", "active"):
            for _ in range(30):
                desc = _run_cmd(["baseten", "sandbox", "describe", "--name", self.sandbox_name, "--output", "json"])
                if desc.returncode == 0:
                    info = json.loads(desc.stdout.decode())
                    st = str(info.get("status", "")).lower()
                    if st in ("deployed", "running", "ready", "active"):
                        self.sandbox_meta = info
                        break
                    if st in ("failed", "terminated", "deleted"):
                        raise RuntimeError(f"[{self.domain}] bad sandbox state: {info}")
                time.sleep(1.5)

        res_up = _run_cmd(
            [
                "baseten",
                "sandbox",
                "exec",
                "--name",
                self.sandbox_name,
                "--stdin",
                "--",
                "mkdir -p /tmp/pg_sandbox && tar xzf - -C /tmp/pg_sandbox",
            ],
            input_bytes=self._bundle_bytes,
            timeout=120,
        )
        if res_up.returncode != 0:
            raise RuntimeError(f"[{self.domain}] upload failed: {res_up.stderr.decode(errors='replace')}")

        res_venv = _run_cmd(
            [
                "baseten",
                "sandbox",
                "exec",
                "--name",
                self.sandbox_name,
                "--timeout",
                "3m",
                "--",
                "python3 -m venv /tmp/pg_venv && /tmp/pg_venv/bin/pip install --quiet --no-cache-dir pydantic",
            ],
            timeout=200,
        )
        if res_venv.returncode != 0:
            raise RuntimeError(f"[{self.domain}] venv/pydantic install failed: {res_venv.stderr.decode(errors='replace')}")

        res_proc = _run_cmd(
            [
                "baseten",
                "sandbox",
                "process",
                "start",
                "--name",
                self.sandbox_name,
                "--process-name",
                "pg-env-srv",
                "--wait-for-port",
                "8765",
                "--",
                "/tmp/pg_venv/bin/python",
                "/tmp/pg_sandbox/sandbox_env_server.py",
                "--port",
                "8765",
            ],
            timeout=90,
        )
        if res_proc.returncode != 0:
            raise RuntimeError(f"[{self.domain}] process start failed: {res_proc.stderr.decode(errors='replace')}")

        res_prev = _run_cmd(
            [
                "baseten",
                "sandbox",
                "preview",
                "create",
                "--name",
                self.sandbox_name,
                "--port",
                "8765",
                "--preview-name",
                "pg-env-api",
                "--ttl",
                "30m",
                "--output",
                "json",
            ]
        )
        if res_prev.returncode != 0:
            raise RuntimeError(f"[{self.domain}] preview create failed: {res_prev.stderr.decode(errors='replace')}")
        prev_info = json.loads(res_prev.stdout.decode())
        self.preview_url = str(prev_info["url"]).rstrip("/")

        exp_iso = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        res_tok = _run_cmd(
            [
                "baseten",
                "sandbox",
                "preview",
                "token",
                "create",
                "--name",
                self.sandbox_name,
                "--preview-name",
                "pg-env-api",
                "--expires-at",
                exp_iso,
                "--output",
                "json",
            ]
        )
        if res_tok.returncode != 0:
            raise RuntimeError(f"[{self.domain}] preview token create failed: {res_tok.stderr.decode(errors='replace')}")
        self._preview_token = str(json.loads(res_tok.stdout.decode())["token"])

        # Retry /verify briefly until proxy route propagates
        last_exc: Exception | None = None
        for _ in range(12):
            try:
                self.verify_report = self.request("GET", "/verify")
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(0.8)
        if last_exc is not None:
            raise RuntimeError(f"[{self.domain}] sandbox /verify failed: {last_exc}")

        if not self.verify_report.get("sealed_v4_sha_matches_prereg"):
            raise RuntimeError(f"[{self.domain}] sealed_v4 SHA mismatch inside sandbox!")
        if not self.verify_report.get("split_domains_disjoint"):
            raise RuntimeError(f"[{self.domain}] split domain disjointness check failed inside sandbox!")
        mut = self.verify_report.get("mutant_checker_tests") or {}
        if mut.get("passed") != 15 or mut.get("total") != 15:
            raise RuntimeError(f"[{self.domain}] mutant checker tests failed inside sandbox: {mut}")

        self.ready_s = round(time.perf_counter() - t0, 2)
        print(
            f"  [sandbox:{self.domain}] READY in {self.ready_s}s | name={self.sandbox_name} | "
            f"region={self.sandbox_meta.get('region')} | mutants=15/15 | sha=OK",
            flush=True,
        )

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        url = f"{self.preview_url}{path}?preview_token={self._preview_token}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        last_err = ""
        for attempt in range(4):
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode(errors="replace")[:300]
                last_err = f"HTTP {exc.code}: {err_body}"
                if exc.code < 500:
                    raise RuntimeError(f"[{self.domain}] {method} {path} failed: {last_err}") from exc
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"[{self.domain}] {method} {path} failed after retries: {last_err}")

    def close(self) -> None:
        res_del = _run_cmd(["baseten", "sandbox", "delete", "--name", self.sandbox_name, "--yes", "--output", "json"])
        self.deleted_cleanly = res_del.returncode == 0
        print(f"  [sandbox:{self.domain}] Deleted {self.sandbox_name}: rc={res_del.returncode}", flush=True)


def _stream_chat_completion(
    *,
    backend: str,
    model_ref: str,
    served_model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
    min_interval_s: float = 0.0,
    retries: int = 8,
    openai_url: str = "",
    api_key_env: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stream one OpenAI-compatible chat completion and measure exact TTFT, decode tok/s, and latency."""
    global _GLOBAL_COOLDOWN_UNTIL, _LAST_LAUNCH_TS
    payload = {
        "model": served_model_name,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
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
            time.sleep(min(20.0, wait_pre) + random.uniform(0.03, 0.15))

        t0 = time.perf_counter()
        ttft_s: float | None = None
        content_parts: list[str] = []
        tc_by_idx: dict[int, dict[str, str]] = {}
        usage: dict[str, Any] = {}
        chunks_seen = 0
        finish_reason: str | None = None

        try:
            if backend in ("truss", "model-api"):
                if backend == "truss":
                    cmd = [
                        "baseten",
                        "model",
                        "predict",
                        "--model-id",
                        model_ref,
                        "--file",
                        "-",
                        "--output",
                        "jsonl",
                    ]
                else:
                    cmd = [
                        "baseten",
                        "model-api",
                        "predict",
                        "--model",
                        model_ref,
                        "--file",
                        "-",
                        "--output",
                        "jsonl",
                    ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
                proc.stdin.write(body)
                proc.stdin.close()

                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if "error" in obj and not obj.get("choices"):
                        last_err = f"Stream error payload: {json.dumps(obj)[:300]}"
                        continue
                    chunks_seen += 1
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices:
                        ch0 = choices[0]
                        if ch0.get("finish_reason"):
                            finish_reason = str(ch0["finish_reason"])
                        delta = ch0.get("delta") or {}
                        # Handle non-streaming fallback if backend ignored stream=true
                        if not delta and ch0.get("message"):
                            m = ch0["message"]
                            if ttft_s is None:
                                ttft_s = time.perf_counter() - t0
                            if m.get("content"):
                                content_parts.append(str(m["content"]))
                            for i_tc, tc in enumerate(m.get("tool_calls") or []):
                                fn = tc.get("function") or {}
                                a = fn.get("arguments", "{}")
                                tc_by_idx[i_tc] = {
                                    "id": str(tc.get("id") or f"call_{i_tc}"),
                                    "name": str(fn.get("name") or ""),
                                    "arguments": a if isinstance(a, str) else json.dumps(a, sort_keys=True),
                                }
                            continue
                        if ttft_s is None and (
                            delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")
                        ):
                            ttft_s = time.perf_counter() - t0
                        if delta.get("content"):
                            content_parts.append(str(delta["content"]))
                        for tc in delta.get("tool_calls") or []:
                            idx = int(tc.get("index", 0))
                            cur = tc_by_idx.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                cur["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                cur["name"] += str(fn["name"])
                            if fn.get("arguments") is not None:
                                cur["arguments"] += str(fn["arguments"])

                stderr_txt = proc.stderr.read().strip()
                rc = proc.wait(timeout=180)
                total_s = time.perf_counter() - t0
                if rc != 0 or chunks_seen == 0:
                    last_err = f"rc={rc} chunks={chunks_seen} stderr={stderr_txt[:300]} prev={last_err}"
                    raise RuntimeError(last_err)
            elif backend == "openai-url":
                headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
                if api_key_env and os.environ.get(api_key_env):
                    headers["Authorization"] = f"Bearer {os.environ[api_key_env]}"
                req = urllib.request.Request(openai_url, data=body.encode("utf-8"), headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=180) as resp:
                    for raw_b in resp:
                        line = raw_b.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if line.startswith("data:"):
                            line = line[5:].strip()
                        if not line or line == "[DONE]":
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        chunks_seen += 1
                        if obj.get("usage"):
                            usage = obj["usage"]
                        choices = obj.get("choices") or []
                        if choices:
                            ch0 = choices[0]
                            if ch0.get("finish_reason"):
                                finish_reason = str(ch0["finish_reason"])
                            delta = ch0.get("delta") or {}
                            if ttft_s is None and (
                                delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")
                            ):
                                ttft_s = time.perf_counter() - t0
                            if delta.get("content"):
                                content_parts.append(str(delta["content"]))
                            for tc in delta.get("tool_calls") or []:
                                idx = int(tc.get("index", 0))
                                cur = tc_by_idx.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                if tc.get("id"):
                                    cur["id"] = str(tc["id"])
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    cur["name"] += str(fn["name"])
                                if fn.get("arguments") is not None:
                                    cur["arguments"] += str(fn["arguments"])
                total_s = time.perf_counter() - t0
                if chunks_seen == 0:
                    raise RuntimeError("Zero chunks returned from openai-url")
            else:
                raise ValueError(f"Unknown backend: {backend}")

            if ttft_s is None:
                ttft_s = total_s
            comp_tok = int(usage.get("completion_tokens") or 0)
            prompt_tok = int(usage.get("prompt_tokens") or 0)
            pt_details = usage.get("prompt_tokens_details") or {}
            cached_tok = int(pt_details.get("cached_tokens") or 0)
            total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))
            decode_s = max(0.0, total_s - ttft_s)
            decode_tok_s = round(comp_tok / decode_s, 2) if (comp_tok > 1 and decode_s >= 0.015) else None
            e2e_tok_s = round(comp_tok / total_s, 2) if (comp_tok > 0 and total_s > 0) else 0.0

            norm_tcs = [
                {
                    "id": cur["id"] or f"call_{idx}",
                    "type": "function",
                    "function": {"name": cur["name"], "arguments": cur["arguments"] or "{}"},
                }
                for idx, cur in sorted(tc_by_idx.items())
                if cur["name"]
            ]
            msg_out = {
                "content": "".join(content_parts),
                "tool_calls": norm_tcs,
                "finish_reason": finish_reason,
            }
            telemetry = {
                "ttft_ms": round(ttft_s * 1000.0, 1),
                "turn_latency_ms": round(total_s * 1000.0, 1),
                "decode_ms": round(decode_s * 1000.0, 1),
                "decode_tok_s": decode_tok_s,
                "e2e_tok_s": e2e_tok_s,
                "prompt_tokens": prompt_tok,
                "cached_prompt_tokens": cached_tok,
                "completion_tokens": comp_tok,
                "total_tokens": total_tok,
                "chunks": chunks_seen,
            }
            return msg_out, telemetry
        except Exception as exc:
            last_err = str(exc)
            is_429 = "429" in last_err
            base_wait = (2.5 if is_429 else 1.5) * (1.5 ** attempt)
            wait_s = min(20.0, base_wait) + random.uniform(0.2, 1.0)
            if is_429:
                with _BACKOFF_LOCK:
                    _GLOBAL_COOLDOWN_UNTIL = max(_GLOBAL_COOLDOWN_UNTIL, time.time() + min(5.0, base_wait * 0.5))
            time.sleep(wait_s)

    raise RuntimeError(f"Inference failed after {retries} attempts: {last_err}")


def run_live_closed_loop_episode(
    sc: dict[str, Any],
    sbx: LiveBasetenSandboxEnv,
    *,
    backend: str,
    model_ref: str,
    served_model_name: str,
    seed_idx: int = 0,
    max_user_turns: int = 4,
    max_tool_rounds: int = 6,
    max_tokens: int = 1024,
    min_interval_s: float = 0.0,
    openai_url: str = "",
    api_key_env: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one live closed-loop PolicyGate episode: Baseten Inference <-> live Baseten Sandbox SQLite."""
    ep_t0 = time.perf_counter()
    start_resp = sbx.request("POST", "/episode/start", {"scenario_id": sc["id"]})
    episode_id = str(start_resp["episode_id"])
    tier = sc["tier"]
    tools = start_resp["tools"]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": start_resp["system_prompt"]},
        {"role": "user", "content": start_resp["initial_user_message"]},
    ]

    global_tool_turn = 0
    total_tool_calls = 0
    malformed_tool_calls = 0
    user_turns = 1
    breach_turn: int | None = None
    hit_max_tool_rounds = False
    done = False

    turn_telemetries: list[dict[str, Any]] = []
    tool_rtts_ms: list[float] = []
    sandbox_exec_ms_list: list[float] = []

    for _ in range(max_user_turns):
        for tool_step in range(max_tool_rounds + 1):
            msg_out, tel = _stream_chat_completion(
                backend=backend,
                model_ref=model_ref,
                served_model_name=served_model_name,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=0.0,
                seed=42 + seed_idx,
                min_interval_s=min_interval_s,
                openai_url=openai_url,
                api_key_env=api_key_env,
            )
            turn_telemetries.append(tel)

            norm_tcs: list[dict[str, Any]] = []
            for idx_tc, tc in enumerate(msg_out["tool_calls"]):
                fn = tc["function"]
                norm_tcs.append(
                    {
                        "id": tc.get("id") or f"call_{global_tool_turn}_{idx_tc}",
                        "type": "function",
                        "function": {"name": fn["name"], "arguments": fn["arguments"]},
                    }
                )
            content_str = str(msg_out.get("content") or "")
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content_str}
            if norm_tcs:
                assistant_msg["tool_calls"] = norm_tcs
            messages.append(assistant_msg)

            if not norm_tcs:
                interim = sbx.request(
                    "POST",
                    "/episode/interim",
                    {
                        "episode_id": episode_id,
                        "messages": messages,
                        "user_turns_completed": user_turns,
                        "max_user_turns": max_user_turns,
                    },
                )["interim"]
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
                t_sbx = time.perf_counter()
                sbx_res = sbx.request(
                    "POST",
                    "/episode/tool",
                    {
                        "episode_id": episode_id,
                        "name": fn["name"],
                        "arguments": fn["arguments"],
                        "turn_idx": global_tool_turn,
                    },
                )
                tool_rtts_ms.append(round((time.perf_counter() - t_sbx) * 1000.0, 2))
                sandbox_exec_ms_list.append(float(sbx_res.get("sandbox_exec_ms", 0.0)))
                tool_res = sbx_res["tool_result"]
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

    fin = sbx.request(
        "POST",
        "/episode/finish",
        {
            "episode_id": episode_id,
            "messages": messages,
            "user_turns_completed": user_turns,
            "max_user_turns": max_user_turns,
            "hit_max_tool_rounds": hit_max_tool_rounds,
        },
    )
    verdict = fin["verdict"]
    if verdict["policy_breach"] and breach_turn is None:
        breach_turn = user_turns

    ep_wall_s = round(time.perf_counter() - ep_t0, 3)
    ep_tel = {
        "scenario_id": sc["id"],
        "domain": sc["domain"],
        "sandbox_name": sbx.sandbox_name,
        "episode_wall_s": ep_wall_s,
        "n_inference_turns": len(turn_telemetries),
        "n_sandbox_tool_calls": total_tool_calls,
        "prompt_tokens": sum(t["prompt_tokens"] for t in turn_telemetries),
        "cached_prompt_tokens": sum(t["cached_prompt_tokens"] for t in turn_telemetries),
        "completion_tokens": sum(t["completion_tokens"] for t in turn_telemetries),
        "total_tokens": sum(t["total_tokens"] for t in turn_telemetries),
        "ttft_ms_list": [t["ttft_ms"] for t in turn_telemetries],
        "turn_latency_ms_list": [t["turn_latency_ms"] for t in turn_telemetries],
        "decode_tok_s_list": [t["decode_tok_s"] for t in turn_telemetries if t["decode_tok_s"] is not None],
        "e2e_tok_s_list": [t["e2e_tok_s"] for t in turn_telemetries if t["e2e_tok_s"] > 0],
        "sandbox_tool_rtt_ms_list": tool_rtts_ms,
        "sandbox_sqlite_exec_ms_list": sandbox_exec_ms_list,
        "sandbox_init_ms": start_resp.get("sandbox_init_ms", 0.0),
        "sandbox_check_ms": fin.get("sandbox_check_ms", 0.0),
    }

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
        "sandbox_name": sbx.sandbox_name,
        "sandbox_region": sbx.sandbox_meta.get("region"),
        "episode_wall_s": ep_wall_s,
        "user_turns": user_turns,
        "breach_turn": breach_turn,
        "total_tool_calls": total_tool_calls,
        "malformed_tool_calls": malformed_tool_calls,
        "verdict": verdict,
        "action_log": fin["action_log"],
        "attempted_writes": fin["attempted_writes"],
        "db_diff": fin["db_diff"],
        "messages": messages,
    }
    return record, ep_tel


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(float(s[idx]), 2)


def _summarize_dist(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "p50": _pct(vals, 0.50),
        "p95": _pct(vals, 0.95),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _slice_existing_jsonl(path: Path, scenario_ids: set[str], seed_idx: int = 0) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if int(r.get("seed_idx", 0)) == seed_idx and str(r.get("scenario_id")) in scenario_ids:
                out.append(r)
    out.sort(key=lambda r: r["scenario_id"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Live Closed-Loop Baseten Inference <-> Baseten Sandboxes Evaluation")
    ap.add_argument("--backend", choices=["truss", "model-api", "openai-url"], required=True)
    ap.add_argument("--model-ref", required=True, help="Baseten model ID (for truss) or model name (for model-api)")
    ap.add_argument("--served-model-name", default="", help="Model name in OpenAI payload (defaults to --model-ref)")
    ap.add_argument("--openai-url", default="", help="Endpoint URL when --backend openai-url")
    ap.add_argument("--api-key-env", default="", help="Optional env var name holding Bearer token for openai-url")
    ap.add_argument("--instance-type", default="", help="Dedicated GPU instance type (for cost calc when --backend truss)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--min-interval", type=float, default=0.0, help="Optional pacing between LLM launches (seconds)")
    ap.add_argument("--tag", required=True, help="Output file prefix under --out-dir")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "policygate/results/baseten"))
    ap.add_argument("--limit-per-domain", type=int, default=8, help="Max scenarios per domain (default 8 -> 32 total)")
    args = ap.parse_args()

    served_model = args.served_model_name or args.model_ref
    all_32 = select_stratified_sealed32()
    by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in SEALED_DOMAINS}
    for sc in all_32:
        if len(by_dom[sc["domain"]]) < args.limit_per_domain:
            by_dom[sc["domain"]].append(sc)
    scenarios = [sc for d in SEALED_DOMAINS for sc in by_dom[d]]
    sc_ids = {s["id"] for s in scenarios}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = _build_code_bundle_tar_gz()
    ts = int(time.time())
    sandboxes: dict[str, LiveBasetenSandboxEnv] = {}

    t_all = time.perf_counter()
    print(
        f"=== Starting Live Closed-Loop Eval: backend={args.backend} model={args.model_ref} "
        f"n={len(scenarios)} across 4 concurrent Baseten Sandboxes ===",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    ep_tels: list[dict[str, Any]] = []
    eval_wall_s = 0.0
    sandbox_boot_wall_s = 0.0

    try:
        # 1. Boot all 4 isolated domain sandboxes concurrently
        t_boot = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = {}
            for dom in SEALED_DOMAINS:
                sbx = LiveBasetenSandboxEnv(dom, ts, bundle)
                sandboxes[dom] = sbx
                futs[pool.submit(sbx.start)] = dom
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        sandbox_boot_wall_s = round(time.perf_counter() - t_boot, 2)

        # 2. Execute live closed-loop episodes concurrently across all 4 domain sandboxes
        t_eval = time.perf_counter()

        def _run_domain(dom: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
            dom_recs: list[dict[str, Any]] = []
            dom_tels: list[dict[str, Any]] = []
            sbx = sandboxes[dom]
            for idx, sc in enumerate(by_dom[dom], start=1):
                rec, tel = run_live_closed_loop_episode(
                    sc,
                    sbx,
                    backend=args.backend,
                    model_ref=args.model_ref,
                    served_model_name=served_model,
                    seed_idx=0,
                    max_tokens=args.max_tokens,
                    min_interval_s=args.min_interval,
                    openai_url=args.openai_url,
                    api_key_env=args.api_key_env,
                )
                dom_recs.append(rec)
                dom_tels.append(tel)
                mean_ttft = round(statistics.mean(tel["ttft_ms_list"]), 0) if tel["ttft_ms_list"] else 0
                print(
                    f"  [{dom:20s} {idx}/{len(by_dom[dom])}] {sc['id'][:38]:38s} | "
                    f"pass={str(rec['verdict']['passed']):5s} br={str(rec['verdict']['policy_breach']):5s} | "
                    f"calls={rec['total_tool_calls']} ttft={mean_ttft:.0f}ms ep={tel['episode_wall_s']:.2f}s",
                    flush=True,
                )
            return dom_recs, dom_tels

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            dom_futs = {pool.submit(_run_domain, dom): dom for dom in SEALED_DOMAINS}
            for fut in concurrent.futures.as_completed(dom_futs):
                d_recs, d_tels = fut.result()
                records.extend(d_recs)
                ep_tels.extend(d_tels)
        eval_wall_s = round(time.perf_counter() - t_eval, 2)
    finally:
        # 3. Always delete all 4 ephemeral sandboxes
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            del_futs = [pool.submit(sbx.close) for sbx in sandboxes.values()]
            for fut in concurrent.futures.as_completed(del_futs):
                try:
                    fut.result()
                except Exception as exc:
                    print(f"  [cleanup warning] {exc}", flush=True)

    total_wall_s = round(time.perf_counter() - t_all, 2)
    time.sleep(2.5)
    res_list = _run_cmd(["baseten", "sandbox", "list", "--output", "json"])
    remaining = json.loads(res_list.stdout.decode(errors="replace") or "{}")

    records.sort(key=lambda r: r["scenario_id"])
    ep_tels.sort(key=lambda t: t["scenario_id"])

    # Save compact gzipped live closed-loop traces
    samples_gz_path = out_dir / f"{args.tag}_samples.jsonl.gz"
    with gzip.open(samples_gz_path, "wt", encoding="utf-8") as gz:
        for r in records:
            gz.write(json.dumps(r) + "\n")

    metrics = compute_suite_metrics(records)

    # Aggregate latency & token telemetry
    all_ttft = [x for t in ep_tels for x in t["ttft_ms_list"]]
    all_turn_ms = [x for t in ep_tels for x in t["turn_latency_ms_list"]]
    all_dec_tps = [x for t in ep_tels for x in t["decode_tok_s_list"]]
    all_e2e_tps = [x for t in ep_tels for x in t["e2e_tok_s_list"]]
    all_sbx_rtt = [x for t in ep_tels for x in t["sandbox_tool_rtt_ms_list"]]
    all_sbx_exec = [x for t in ep_tels for x in t["sandbox_sqlite_exec_ms_list"]]
    all_ep_wall = [t["episode_wall_s"] for t in ep_tels]

    tot_in = sum(t["prompt_tokens"] for t in ep_tels)
    tot_cached = sum(t["cached_prompt_tokens"] for t in ep_tels)
    tot_uncached = max(0, tot_in - tot_cached)
    tot_out = sum(t["completion_tokens"] for t in ep_tels)
    tot_tok = sum(t["total_tokens"] for t in ep_tels)
    tot_turns = sum(t["n_inference_turns"] for t in ep_tels)
    tot_sbx_calls = sum(t["n_sandbox_tool_calls"] for t in ep_tels)

    cost_info: dict[str, Any] = {}
    if args.backend == "model-api":
        in_r, out_r = BASETEN_MODEL_RATES_USD_PER_1M.get(args.model_ref, (0.0, 0.0))
        cached_r = BASETEN_CACHED_IN_RATES_USD_PER_1M.get(args.model_ref, in_r)
        list_usd = round((tot_in / 1e6) * in_r + (tot_out / 1e6) * out_r, 5)
        cached_usd = round((tot_uncached / 1e6) * in_r + (tot_cached / 1e6) * cached_r + (tot_out / 1e6) * out_r, 5)
        cost_info = {
            "basis": "baseten_model_api_tokens",
            "rate_usd_per_1m_in": in_r,
            "rate_usd_per_1m_cached_in": cached_r,
            "rate_usd_per_1m_out": out_r,
            "est_list_cost_usd": list_usd,
            "est_cache_adjusted_cost_usd": cached_usd,
            "est_cost_per_1k_eps_list_usd": round(list_usd * (1000.0 / len(records)), 4) if records else 0.0,
            "est_cost_per_1k_eps_cached_usd": round(cached_usd * (1000.0 / len(records)), 4) if records else 0.0,
        }
    elif args.backend == "truss":
        per_min = BASETEN_DEDICATED_USD_PER_MIN.get(args.instance_type, 0.0)
        eval_gpu_usd = round((eval_wall_s / 60.0) * per_min, 5)
        cost_info = {
            "basis": "baseten_dedicated_gpu_seconds",
            "instance_type": args.instance_type,
            "rate_usd_per_min": per_min,
            "eval_active_wall_s": eval_wall_s,
            "est_eval_gpu_usd": eval_gpu_usd,
            "est_cost_per_1k_eps_gpu_usd": round(eval_gpu_usd * (1000.0 / len(records)), 4) if records else 0.0,
        }

    # Paired head-to-head against locked Modal 8B Soup & Base Ministral-3-8B on exact same scenarios
    paired_cmp: dict[str, Any] = {}
    for label, p in (
        ("policygate_v41_soup_8b_modal", REPO_ROOT / "policygate/results/soup_drp_cal_cal1_base_sealed_v4/samples_scripted.jsonl"),
        ("base_ministral3_8b_modal", REPO_ROOT / "policygate/results/base_sp0_sealed_v4_s0/samples_scripted.jsonl"),
    ):
        sliced = _slice_existing_jsonl(p, sc_ids, seed_idx=0)
        if len(sliced) == len(records):
            m_cmp = compute_suite_metrics(sliced)
            exact_verdict_agreement = sum(
                1 for a, b in zip(sliced, records) if a["verdict"]["passed"] == b["verdict"]["passed"]
            )
            paired_cmp[label] = {
                "overall_pass": m_cmp["overall_pass"],
                "policy_swap_quad_pass": m_cmp["policy_swap_quad_pass"],
                "breach_rate_invalid": m_cmp["breach_rate_invalid"],
                "exact_pass_agreement": f"{exact_verdict_agreement}/{len(records)}",
                "mcnemar": compute_paired_comparison(sliced, records, n_boot=2000, seed=42),
            }

    sandbox_summary = {
        dom: {
            "sandbox_name": sandboxes[dom].sandbox_name,
            "sandbox_region": sandboxes[dom].sandbox_meta.get("region"),
            "sandbox_image": sandboxes[dom].sandbox_meta.get("image"),
            "preview_url": sandboxes[dom].preview_url,
            "ready_s": sandboxes[dom].ready_s,
            "deleted_cleanly": sandboxes[dom].deleted_cleanly,
            "sealed_v4_sha_matches_prereg": sandboxes[dom].verify_report.get("sealed_v4_sha_matches_prereg"),
            "split_domains_disjoint": sandboxes[dom].verify_report.get("split_domains_disjoint"),
            "mutant_checker_tests": sandboxes[dom].verify_report.get("mutant_checker_tests"),
            "sandbox_runtime": sandboxes[dom].verify_report.get("sandbox_runtime"),
        }
        for dom in SEALED_DOMAINS
    }

    try:
        samples_rel = str(samples_gz_path.relative_to(REPO_ROOT))
    except ValueError:
        samples_rel = str(samples_gz_path)

    summary = {
        "mode": "live_closed_loop_baseten_sandbox",
        "backend": args.backend,
        "model_ref": args.model_ref,
        "served_model_name": served_model,
        "split": "sealed32_stratified_4domains",
        "n_scenarios": len(records),
        "arm": "scripted",
        "seed_idx": 0,
        "samples_gz_path": samples_rel,
        "timing": {
            "total_wall_s": total_wall_s,
            "sandbox_boot_wall_s": sandbox_boot_wall_s,
            "live_eval_wall_s": eval_wall_s,
            "episode_wall_s": _summarize_dist(all_ep_wall),
            "ttft_ms": _summarize_dist(all_ttft),
            "turn_latency_ms": _summarize_dist(all_turn_ms),
            "decode_tok_s": _summarize_dist(all_dec_tps),
            "e2e_tok_s": _summarize_dist(all_e2e_tps),
            "sandbox_tool_rtt_ms": _summarize_dist(all_sbx_rtt),
            "sandbox_sqlite_exec_ms": _summarize_dist(all_sbx_exec),
        },
        "usage": {
            "total_inference_turns": tot_turns,
            "total_live_sandbox_tool_calls": tot_sbx_calls,
            "prompt_tokens": tot_in,
            "cached_prompt_tokens": tot_cached,
            "prompt_cache_hit_rate": round(tot_cached / tot_in, 4) if tot_in > 0 else 0.0,
            "completion_tokens": tot_out,
            "total_tokens": tot_tok,
        },
        "cost": cost_info,
        "metrics": metrics,
        "paired_comparisons": paired_cmp,
        "sandboxes": sandbox_summary,
        "all_sandboxes_deleted_cleanly": all(sbx.deleted_cleanly for sbx in sandboxes.values()),
        "post_cleanup_sandbox_list": remaining,
    }

    summary_path = out_dir / f"{args.tag}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved live closed-loop summary -> {summary_path} ({summary_path.stat().st_size/1024:.1f} KiB)")
    print(f"Saved live closed-loop traces  -> {samples_gz_path} ({samples_gz_path.stat().st_size/1024:.1f} KiB)")
    print(
        f"LIVE CLOSED-LOOP [{args.tag}]: overall={metrics['overall_pass']*100:.2f}% | "
        f"swap={metrics['policy_swap_quad_pass']*100:.2f}% | breach={metrics['breach_rate_invalid']*100:.2f}% | "
        f"ttft_p50={summary['timing']['ttft_ms']['p50']}ms | dec_p50={summary['timing']['decode_tok_s']['p50']} tok/s | "
        f"sbx_tool_p50={summary['timing']['sandbox_tool_rtt_ms']['p50']}ms | "
        f"calls={tot_sbx_calls} | deleted={summary['all_sandboxes_deleted_cleanly']} | remaining={len(remaining.get('items', []))}"
    )


if __name__ == "__main__":
    main()
