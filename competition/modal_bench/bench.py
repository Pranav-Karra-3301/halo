"""Standalone, reproducible Modal runner for the opt-meta Halo Competition track.

Runs unmodified ``scripts/benchmarks/reference/compare.py`` inside the official White Circle Halo
Docker images (``blackwell-1.3.0`` for B200, ``hopper-1.3.0`` for H200/H100) against any public
GitHub fork and branch. Caches Halo git mirrors, HuggingFace weights, and prepared reference datasets
on a Modal Volume v2, records per-call GPU UUID, hostname, GPU-hours, and estimated USD to collision-
free per-call ledger files under ``/vol/ledger/calls/``, and exposes five clean entrypoints:

- ``modal run competition/modal_bench/bench.py::prepare``  — Single CPU-only container warm-up of git
  mirror, HuggingFace checkpoint snapshot (``snapshot_download``), and ``compare.py data`` from
  ``base_commit`` before parallel fan-out.
- ``modal run competition/modal_bench/bench.py::row``      — Single-container official 3-repeat sweep.
- ``modal run competition/modal_bench/bench.py::sweep``    — Runs ``::prepare`` on CPU, pins ``--ref``
  to one commit SHA, then fans all 11 unique shapes across 11 read-only-shared offline-HF GPU
  containers via ``.starmap`` for separate-container replication across distinct GPU UUIDs.
- ``modal run competition/modal_bench/bench.py::rerun``    — Judge verifier: fresh checkouts of
  ``base_commit`` and ``--ref``, 1 discarded warm-up launch per side, then 2 alternating measured pairs
  on ``compare.py measure`` (fixed-batch point), reading ``measure.json`` directly and asserting
  identical ``batch_digests_sha256`` plus finite losses.
- ``modal run competition/modal_bench/bench.py::ablation`` — Runs controlled base-vs-head ablations
  (default no-env vs ``HALO_ADAPTIVE_SINGLE_GPU_GC=1`` plus per-flag head toggles).

Cross-container resume disclosure:
Modal injects a random per-container GPU UUID in ``NVIDIA_VISIBLE_DEVICES`` on startup. Halo's
reference kit hashes every ``NVIDIA_*`` variable into its launch identity, so resumed containers
would otherwise fail to match prior checkpoints. This runner queries and records the real GPU UUID
and hostname into the ledger BEFORE pinning ``NVIDIA_VISIBLE_DEVICES="all"`` on ``row``/``point``
GPU containers, leaving every kit file and hardware check untouched.

Status note:
Verified by committed local unit tests (``competition/modal_bench/test_modal_bench.py``) and live
end-to-end B200 executions of ``::cold_measure`` (413.3 s cold download+data+run on
``GPU-6ef0bf86-d73e-fe08-3685-6c88f64be25f``) and ``::rerun`` (2.1669x on ``4096x1`` with identical
batch digests on ``GPU-e938c87d-18a6-b43a-940b-2607c774c7d4``), recorded in
``competition/artifacts/opt-meta/modal_live_{cold_measure,rerun}_4096x1.json`` and
``modal_live_calls.json``. Earlier official 3-repeat and replication sweeps under
``competition/artifacts/opt-meta/`` ran on the prior development runner documented in
``competition/artifacts/opt-meta/modal_ledger.json``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

from competition.modal_bench.config import (
    ALLOWED_MEASURE_POINTS,
    APP_NAME,
    BLACKWELL_IMAGE_TAG,
    DEFAULT_BASE_COMMIT,
    DEFAULT_EXTRA_ENV,
    DEFAULT_REF,
    DEFAULT_REPO_URL,
    DEFAULT_RERUN_POINT,
    DEFAULT_ROW_ID,
    HOPPER_IMAGE_TAG,
    UNIQUE_ROW_POINTS,
    UPSTREAM_HALO_URL,
    VOLUME_NAME,
)
from competition.modal_bench.ledger import LedgerEntry, estimate_cost_usd, write_call_record

logger = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).resolve().parent

# IMPORTANT: `.entrypoint([])` and `.env(...)` MUST precede `.add_local_dir(...)` so no build step
# runs after a deferred local mount and the official Halo Docker ENTRYPOINT does not hijack Modal startup.
_COMMON_IMAGE_ENV = {
    "PYTHONPATH": "/root",
    "PYTHONDONTWRITEBYTECODE": "1",
    "TRITON_CACHE_DIR": "/tmp/triton-cache",
    "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-cache",
}

# Per human-docs/modal.md: on Modal's legacy Image Builder, Modal downgrades aiohttp/typing_extensions;
# this conditional check is a no-op on Image Builder 2025.06+ and restores Halo's versions on legacy builders.
_LEGACY_BUILDER_FIX = (
    "python -c \"import aiohttp, typing_extensions; assert hasattr(aiohttp, 'SocketFactoryType')\" "
    "|| pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'"
)

BLACKWELL_IMAGE = (
    modal.Image.from_registry(BLACKWELL_IMAGE_TAG, add_python=None)
    .entrypoint([])
    .run_commands(_LEGACY_BUILDER_FIX)
    .env(_COMMON_IMAGE_ENV)
    .add_local_dir(
        _PKG_DIR,
        remote_path="/root/competition/modal_bench",
        ignore=["__pycache__", "*.pyc"],
    )
)

HOPPER_IMAGE = (
    modal.Image.from_registry(HOPPER_IMAGE_TAG, add_python=None)
    .entrypoint([])
    .run_commands(_LEGACY_BUILDER_FIX)
    .env(_COMMON_IMAGE_ENV)
    .add_local_dir(
        _PKG_DIR,
        remote_path="/root/competition/modal_bench",
        ignore=["__pycache__", "*.pyc"],
    )
)

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

VOL_ROOT = Path("/vol")
VOL_HALO_MIRROR = VOL_ROOT / "git" / "halo-competition"
VOL_HF_CACHE = VOL_ROOT / "hf_cache"
VOL_REF_DATA = VOL_ROOT / "ref_root" / "data"
VOL_RUNS = VOL_ROOT / "runs"
VOL_LEDGER_CALLS = VOL_ROOT / "ledger" / "calls"

# Standard single-point ablation matrix for opt-meta.
ABLATION_PROFILES: tuple[tuple[str, str], ...] = (
    ("default_no_adaptive_gc", ""),
    (
        "adaptive_gc_only",
        "HALO_ADAPTIVE_SINGLE_GPU_GC=1,HALO_MUSE_GLIMMER_KERNELS=0,HALO_FUSED_LORA_LINEAR=0,HALO_FUSED_SFT_HEAD_LOSS=0",
    ),
    ("no_head_ce", "HALO_ADAPTIVE_SINGLE_GPU_GC=1,HALO_FUSED_SFT_HEAD_LOSS=0"),
    ("no_fused_lora", "HALO_ADAPTIVE_SINGLE_GPU_GC=1,HALO_FUSED_LORA_LINEAR=0"),
    ("no_glimmer_kernels", "HALO_ADAPTIVE_SINGLE_GPU_GC=1,HALO_MUSE_GLIMMER_KERNELS=0"),
    ("full_stack", "HALO_ADAPTIVE_SINGLE_GPU_GC=1"),
)


def _run_stream(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> tuple[int, str]:
    """Run ``cmd`` streaming stdout/stderr live while capturing the combined tail for diagnostics."""
    sys.stdout.write(f"+ {' '.join(cmd)}\n")
    sys.stdout.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
        if len(tail) > 200:
            tail.pop(0)
    rc = proc.wait()
    output_tail = "".join(tail)
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n--- tail ---\n{output_tail[-2000:]}")
    return rc, output_tail


def _parse_extra_env(extra_env: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw in extra_env.split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid extra_env entry {item!r}; expected KEY=VALUE")
        key, val = item.split("=", 1)
        parsed[key.strip()] = val.strip()
    return parsed


def _query_gpu_uuid() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _prepare_git_checkout(
    repo_url: str,
    ref: str,
    base_commit: str,
    work_dir: Path,
    *,
    read_only_mirror: bool = False,
    bundle_bytes: bytes = b"",
) -> str:
    """Hydrate ``work_dir`` at ``ref`` (from ``bundle_bytes`` or ``repo_url``) with ``base_commit`` reachable."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if not read_only_mirror:
        VOL_HALO_MIRROR.parent.mkdir(parents=True, exist_ok=True)
        if not (VOL_HALO_MIRROR / ".git").exists():
            if VOL_HALO_MIRROR.exists():
                shutil.rmtree(VOL_HALO_MIRROR)
            _run_stream(
                [
                    "git",
                    "clone",
                    "--branch",
                    "competition",
                    "--single-branch",
                    "--depth",
                    "80",
                    UPSTREAM_HALO_URL,
                    str(VOL_HALO_MIRROR),
                ]
            )
        else:
            has_base_mirror = subprocess.run(
                ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"],
                cwd=VOL_HALO_MIRROR,
                capture_output=True,
            )
            if has_base_mirror.returncode != 0:
                _run_stream(["git", "fetch", "origin", "competition", "--depth", "80"], cwd=VOL_HALO_MIRROR)

    if bundle_bytes:
        if (VOL_HALO_MIRROR / ".git").exists():
            shutil.copytree(VOL_HALO_MIRROR, work_dir, symlinks=True)
        else:
            _run_stream(
                [
                    "git",
                    "clone",
                    "--branch",
                    "competition",
                    "--single-branch",
                    "--depth",
                    "80",
                    UPSTREAM_HALO_URL,
                    str(work_dir),
                ]
            )
        bundle_path = Path("/tmp/candidate.bundle")
        bundle_path.write_bytes(bundle_bytes)
        heads_out = subprocess.check_output(["git", "bundle", "list-heads", str(bundle_path)], text=True).strip()
        if not heads_out:
            raise RuntimeError("Empty git bundle supplied via bundle_bytes")
        bundle_ref = heads_out.splitlines()[0].split()[1]
        _run_stream(["git", "fetch", str(bundle_path), bundle_ref], cwd=work_dir)
        _run_stream(["git", "checkout", "--force", "FETCH_HEAD"], cwd=work_dir)
    else:
        clone_cmd = ["git", "clone"]
        if (VOL_HALO_MIRROR / ".git").exists():
            clone_cmd.extend(["--reference-if-able", str(VOL_HALO_MIRROR)])
        clone_cmd.extend([repo_url, str(work_dir)])
        _run_stream(clone_cmd)
        _run_stream(["git", "fetch", "origin", ref], cwd=work_dir)
        _run_stream(["git", "checkout", "--force", "FETCH_HEAD"], cwd=work_dir)

    has_base = subprocess.run(
        ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"],
        cwd=work_dir,
        capture_output=True,
    )
    if has_base.returncode != 0:
        _run_stream(["git", "remote", "add", "halo", UPSTREAM_HALO_URL], cwd=work_dir, check=False)
        _run_stream(["git", "fetch", "halo", base_commit], cwd=work_dir)

    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=work_dir, text=True, capture_output=True, check=True)
    return proc.stdout.strip()


def _is_full_sha(ref: str) -> bool:
    return len(ref) == 40 and all(ch in "0123456789abcdef" for ch in ref.lower())


def _resolve_ref_to_sha(repo_url: str, ref: str) -> str:
    """Resolve a branch/tag ref on ``repo_url`` to one 40-char commit SHA before fanning out."""
    if _is_full_sha(ref):
        return ref.lower()
    out = subprocess.check_output(["git", "ls-remote", repo_url, ref], text=True, timeout=30).strip()
    if not out:
        raise RuntimeError(f"Could not resolve ref {ref!r} on {repo_url}")
    return out.splitlines()[0].split()[0].strip()


def _build_env(
    local_ref_root: Path,
    extra_env: str,
    *,
    is_gpu: bool,
    pin_gpu_visibility: bool,
    offline_hf: bool = False,
    checkout_dir: Path | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if checkout_dir is not None:
        # Put the checked-out Halo tree ahead of site-packages so Halo 1.3.0 in the image is never imported.
        env["PYTHONPATH"] = f"{checkout_dir}:/root"
    if not offline_hf:
        VOL_HF_CACHE.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(VOL_HF_CACHE)
    env["HF_HUB_CACHE"] = str(VOL_HF_CACHE / "hub")
    env["HF_DATASETS_CACHE"] = str(VOL_HF_CACHE / "datasets")
    if offline_hf:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    # scripts/benchmarks/reference/rows.py resolves --root, then REF_ROOT, then HALO_DATA_ROOT.
    env["REF_ROOT"] = str(local_ref_root)
    env["TOKENIZERS_PARALLELISM"] = "false"
    if is_gpu and pin_gpu_visibility:
        # Modal assigns a random container-scoped GPU UUID in NVIDIA_VISIBLE_DEVICES on startup,
        # which Halo's reference kit hashes into launch identity. Pinning to "all" makes reuse of
        # --out deterministic across restarted Modal containers while leaving all kit checks intact.
        env["NVIDIA_VISIBLE_DEVICES"] = "all"
    for key, val in _parse_extra_env(extra_env).items():
        env[key] = val
    return env


def _start_periodic_volume_sync(
    local_out: Path, vol_out: Path, interval_s: int = 120
) -> tuple[threading.Event, threading.Thread]:
    stop = threading.Event()

    def _worker() -> None:
        while not stop.wait(interval_s):
            try:
                _copy_tree(local_out, vol_out)
                cache_volume.commit()
            except Exception as exc:
                logger.warning("Periodic volume commit skipped: %s", exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return stop, thread


def _read_measure_json(out_dir: Path) -> dict[str, Any]:
    """Read ``measure.json`` written by ``compare.py measure`` and fail loudly if missing."""
    measure_path = out_dir / "measure.json"
    if not measure_path.is_file():
        raise RuntimeError(f"Expected {measure_path} from `compare.py measure`, but file was not written")
    data = json.loads(measure_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "rate" not in data:
        raise RuntimeError(f"Malformed measure.json at {measure_path}: missing 'rate'")
    return data


def _execute_bench(
    *,
    mode: str,
    repo_url: str,
    ref: str,
    base_commit: str,
    row_id: str,
    run_name: str,
    points: str,
    repeats: int,
    extra_env: str,
    resume: bool,
    gpu_label: str,
    cpu_cores: float,
    memory_gib: float,
    rerun_point: str,
    rerun_pairs: int,
    read_only_shared: bool,
    bundle_bytes: bytes = b"",
) -> dict[str, Any]:
    """Shared execution core invoked by both Blackwell and Hopper Modal functions."""
    started_at = datetime.now(UTC)
    t0 = time.monotonic()
    container_id = os.environ.get("MODAL_TASK_ID", "unknown")
    hostname = socket.gethostname()
    is_gpu = gpu_label.upper() != "NONE"
    gpu_uuid = _query_gpu_uuid() if is_gpu else "none"

    cache_volume.reload()
    work_dir = Path("/tmp/halo-work")
    local_ref_root = Path("/tmp/halo-ref-root")
    if local_ref_root.exists():
        shutil.rmtree(local_ref_root)
    local_ref_root.mkdir(parents=True, exist_ok=True)

    # Stage cached prepared data under <root>/data/<row_id> unless running a cold-cache timing measurement.
    if mode != "cold_measure":
        _copy_tree(VOL_REF_DATA / row_id, local_ref_root / "data" / row_id)

    head_sha = _prepare_git_checkout(
        repo_url,
        ref,
        base_commit,
        work_dir,
        read_only_mirror=read_only_shared,
        bundle_bytes=bundle_bytes,
    )
    # Scope run_name by GPU type and short commit SHA so B200/H200 runs or moved branches never collide.
    gpu_tag = gpu_label.lower().replace(":", "_")
    base_tag = f"{run_name}_{gpu_tag}_{head_sha[:8]}" if head_sha[:8] not in run_name else run_name
    scoped_run_name = base_tag if resume else f"{base_tag}_{started_at.strftime('%Y%m%dT%H%M%SZ')}"
    local_out = Path("/tmp/ref-out") / scoped_run_name
    vol_out = VOL_RUNS / scoped_run_name

    if resume and vol_out.exists():
        _copy_tree(vol_out, local_out)
    elif local_out.exists():
        shutil.rmtree(local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    # Pin NVIDIA_VISIBLE_DEVICES=all on row/point runs so any preempted container can resume deterministically
    # (real per-container GPU UUID was already queried above via nvidia-smi and recorded into summary/ledger).
    pin_gpu = is_gpu and mode in ("row", "point")
    env = _build_env(
        local_ref_root,
        extra_env,
        is_gpu=is_gpu,
        pin_gpu_visibility=pin_gpu,
        offline_hf=read_only_shared,
        checkout_dir=work_dir,
    )

    if is_gpu:
        _run_stream(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv"], check=False)

    stop_sync: threading.Event | None = None
    sync_thread: threading.Thread | None = None
    if not read_only_shared:
        stop_sync, sync_thread = _start_periodic_volume_sync(local_out, vol_out, interval_s=120)
    summary: dict[str, Any] = {
        "mode": mode,
        "run_name": scoped_run_name,
        "row_id": row_id,
        "head_commit": head_sha,
        "base_commit": base_commit,
        "gpu": gpu_label,
        "gpu_uuid": gpu_uuid,
        "hostname": hostname,
        "container_id": container_id,
        "volume_run_path": None if read_only_shared else f"runs/{scoped_run_name}",
    }
    kit_wall_seconds = 0.0
    launch_seconds = 0.0
    launches = 0
    deferred_error: Exception | None = None

    try:
        if mode == "prepare":
            # Build reference data from base_commit checkout for clean kit provenance, then snapshot model weights.
            base_dir = Path("/tmp/halo-prepare-base")
            if base_dir.exists():
                shutil.rmtree(base_dir)
            _run_stream(["git", "clone", str(work_dir), str(base_dir)])
            _run_stream(["git", "checkout", "--force", base_commit], cwd=base_dir)
            _run_stream(
                [
                    "python",
                    "scripts/benchmarks/reference/compare.py",
                    "data",
                    row_id,
                    "--root",
                    str(local_ref_root),
                ],
                cwd=base_dir,
                env=env,
            )
            # Download the model checkpoint into shared /vol/hf_cache via snapshot_download (resolve_model_dir
            # returns None for training rows, so snapshot_download is required to warm the checkpoint once).
            _run_stream(
                [
                    "python",
                    "-c",
                    (
                        "from huggingface_hub import snapshot_download; "
                        "from scripts.benchmarks.reference.rows import load_rows; "
                        f"row = load_rows()[{row_id!r}]; "
                        "model = row['model']; "
                        "path = snapshot_download(repo_id=model['id'], revision=model.get('revision')); "
                        "print('Prepared model snapshot:', path)"
                    ),
                ],
                cwd=base_dir,
                env=env,
            )

        elif mode in ("row", "point"):
            # Note: `compare.py run` resumes automatically when --out already has prior launches (no --resume flag).
            cmd = [
                "python",
                "scripts/benchmarks/reference/compare.py",
                "run",
                row_id,
                "--base",
                base_commit,
                "--root",
                str(local_ref_root),
                "--out",
                str(local_out),
                "--repeats",
                str(repeats),
            ]
            if points and points != "all":
                cmd.extend(["--points", points])
            rc, tail = _run_stream(cmd, cwd=work_dir, env=env, check=False)
            summary["rc"] = rc

            result_file = local_out / "result.json"
            if result_file.is_file():
                result_data = json.loads(result_file.read_text(encoding="utf-8"))
                kit_wall_seconds = float(result_data.get("wall_seconds") or 0.0)
                launch_seconds = float(result_data.get("launch_seconds") or 0.0)
                launches = int(result_data.get("launches") or 0)
                summary["verdict"] = result_data.get("verdict")
                summary["kit_wall_seconds"] = round(kit_wall_seconds, 1)
                summary["points"] = [
                    {
                        "key": pt["key"],
                        "base_rate": pt["base_rate"],
                        "head_rate": pt["head_rate"],
                        "speedup": pt["speedup"],
                        "base_gib": pt["base_peak_allocated_gib"],
                        "head_gib": pt["head_peak_allocated_gib"],
                    }
                    for pt in result_data.get("points", [])
                ]
                if read_only_shared:
                    summary["result_json"] = result_data
                rep_proc = subprocess.run(
                    ["python", "scripts/benchmarks/reference/compare.py", "report", str(local_out)],
                    cwd=work_dir,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                (local_out / "report.txt").write_text(rep_proc.stdout, encoding="utf-8")
                if rep_proc.returncode != 0 and mode == "row" and rc == 0:
                    deferred_error = RuntimeError(
                        f"compare.py report exited with status {rep_proc.returncode}:\n{rep_proc.stderr[-2000:]}"
                    )
            if rc != 0:
                err_msg = f"compare.py run exited with status {rc}:\n{tail[-2000:]}"
                summary["error"] = err_msg
                if not read_only_shared:
                    deferred_error = RuntimeError(err_msg)

        elif mode == "rerun":
            if rerun_point not in ALLOWED_MEASURE_POINTS:
                raise ValueError(
                    f"rerun_point={rerun_point!r} is not a fixed-batch measure point; "
                    f"allowed: {ALLOWED_MEASURE_POINTS}"
                )
            # Judges' alternating protocol: fresh base & head checkouts, separate scratch roots,
            # 1 discarded warm-up launch per side, then `rerun_pairs` alternating measured pairs.
            base_dir = Path("/tmp/halo-rerun-base")
            head_dir = Path("/tmp/halo-rerun-head")
            for target_dir, target_sha in ((base_dir, base_commit), (head_dir, head_sha)):
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                _run_stream(["git", "clone", str(work_dir), str(target_dir)])
                _run_stream(["git", "checkout", "--force", target_sha], cwd=target_dir)

            # Warm local_ref_root data once from base_commit if cache missed, then clone into separate side roots.
            if not (local_ref_root / "data" / row_id).exists():
                _run_stream(
                    [
                        "python",
                        "scripts/benchmarks/reference/compare.py",
                        "data",
                        row_id,
                        "--root",
                        str(local_ref_root),
                    ],
                    cwd=base_dir,
                    env=env,
                )

            schedule = [("warmup", 0, "base"), ("warmup", 0, "head")] + [
                ("measured", pair_idx, side) for pair_idx in range(1, rerun_pairs + 1) for side in ("base", "head")
            ]
            records: list[dict[str, Any]] = []
            for phase, pair_idx, side in schedule:
                checkout = base_dir if side == "base" else head_dir
                side_root = Path(f"/tmp/rerun-root-{side}")
                _copy_tree(local_ref_root / "data" / row_id, side_root / "data" / row_id)
                side_out = local_out / f"{phase}_{pair_idx}_{side}"
                side_out.mkdir(parents=True, exist_ok=True)
                side_env = env.copy()
                side_env["REF_ROOT"] = str(side_root)
                side_env["PYTHONPATH"] = f"{checkout}:/root"
                t_launch = time.monotonic()
                _run_stream(
                    [
                        "python",
                        "scripts/benchmarks/reference/compare.py",
                        "measure",
                        row_id,
                        "--point",
                        rerun_point,
                        "--root",
                        str(side_root),
                        "--out",
                        str(side_out),
                    ],
                    cwd=checkout,
                    env=side_env,
                )
                dt_launch = round(time.monotonic() - t_launch, 1)
                launch_seconds += dt_launch
                launches += 1
                parsed = _read_measure_json(side_out)
                records.append(
                    {
                        "phase": phase,
                        "pair": pair_idx,
                        "side": side,
                        "commit": base_commit if side == "base" else head_sha,
                        "launch_seconds": dt_launch,
                        "result": parsed,
                    }
                )

            measured = [r for r in records if r["phase"] == "measured"]
            digests = {r["result"].get("batch_digests_sha256") for r in measured}
            digests_match = len(digests) == 1 and None not in digests
            all_finite = all(
                bool(r["result"].get("finite_loss", True)) and math.isfinite(float(r["result"].get("step1_loss", 0.0)))
                for r in measured
            )
            base_rates = [float(r["result"]["rate"]) for r in measured if r["side"] == "base"]
            head_rates = [float(r["result"]["rate"]) for r in measured if r["side"] == "head"]
            base_med = statistics.median(base_rates)
            head_med = statistics.median(head_rates)
            rerun_payload = {
                "row_id": row_id,
                "point": rerun_point,
                "base_commit": base_commit,
                "head_commit": head_sha,
                "extra_env": extra_env,
                "gpu_uuid": gpu_uuid,
                "hostname": hostname,
                "digests_match": digests_match,
                "all_finite_loss": all_finite,
                "batch_digests_sha256": next(iter(digests)) if digests_match else sorted(str(d) for d in digests),
                "base_median_tok_s": round(base_med, 1),
                "head_median_tok_s": round(head_med, 1),
                "speedup": round(head_med / base_med, 4),
                "launches": records,
            }
            (local_out / "rerun.json").write_text(json.dumps(rerun_payload, indent=2) + "\n", encoding="utf-8")
            summary["rerun"] = rerun_payload
            if not digests_match:
                deferred_error = RuntimeError(f"Batch digests diverged across base/head rerun: {digests}")
            elif not all_finite:
                deferred_error = RuntimeError("Non-finite loss observed during base/head rerun")

        elif mode == "cold_measure":
            if rerun_point not in ALLOWED_MEASURE_POINTS:
                raise ValueError(
                    f"rerun_point={rerun_point!r} is not a fixed-batch measure point; "
                    f"allowed: {ALLOWED_MEASURE_POINTS}"
                )
            # Measure exact `run.command` from a genuinely cold HF cache + empty REF_ROOT,
            # while writing downloaded weights into /vol/hf_cache to warm subsequent runs.
            hf_hub_dir = VOL_HF_CACHE / "hub"
            hf_cache_was_empty = not hf_hub_dir.exists() or not any(hf_hub_dir.iterdir())
            cold_out = local_out / "cold"
            cold_out.mkdir(parents=True, exist_ok=True)
            t_cold = time.monotonic()
            _run_stream(
                [
                    "python",
                    "scripts/benchmarks/reference/compare.py",
                    "measure",
                    row_id,
                    "--point",
                    rerun_point,
                    "--root",
                    str(local_ref_root),
                    "--out",
                    str(cold_out),
                ],
                cwd=work_dir,
                env=env,
            )
            cold_wall_s = round(time.monotonic() - t_cold, 1)
            kit_wall_seconds = cold_wall_s
            launch_seconds = cold_wall_s
            launches = 1
            parsed = _read_measure_json(cold_out)
            cold_payload = {
                "row_id": row_id,
                "point": rerun_point,
                "commit": head_sha,
                "base_commit": base_commit,
                "extra_env": extra_env,
                "gpu": gpu_label,
                "gpu_uuid": gpu_uuid,
                "hostname": hostname,
                "hf_cache_was_empty": hf_cache_was_empty,
                "cold_wall_seconds": cold_wall_s,
                "cold_wall_minutes": round(cold_wall_s / 60.0, 2),
                "cold_minutes_ceil": math.ceil(cold_wall_s / 60.0),
                "result": parsed,
            }
            (local_out / "cold_measure.json").write_text(json.dumps(cold_payload, indent=2) + "\n", encoding="utf-8")
            summary["cold_measure"] = cold_payload

        elif mode == "ablation":
            if rerun_point not in ALLOWED_MEASURE_POINTS:
                raise ValueError(
                    f"rerun_point={rerun_point!r} is not a fixed-batch measure point; "
                    f"allowed: {ALLOWED_MEASURE_POINTS}"
                )
            base_dir = Path("/tmp/halo-ablation-base")
            if base_dir.exists():
                shutil.rmtree(base_dir)
            _run_stream(["git", "clone", str(work_dir), str(base_dir)])
            _run_stream(["git", "checkout", "--force", base_commit], cwd=base_dir)

            # Measure unmodified base once at rerun_point so default-on and full-stack speedups are directly comparable.
            base_out = local_out / "base_stock"
            base_env = _build_env(local_ref_root, "", is_gpu=is_gpu, pin_gpu_visibility=False, checkout_dir=base_dir)
            for step_tag in ("warmup", "measured"):
                step_out = base_out / step_tag
                step_out.mkdir(parents=True, exist_ok=True)
                t_launch = time.monotonic()
                _run_stream(
                    [
                        "python",
                        "scripts/benchmarks/reference/compare.py",
                        "measure",
                        row_id,
                        "--point",
                        rerun_point,
                        "--root",
                        str(local_ref_root),
                        "--out",
                        str(step_out),
                    ],
                    cwd=base_dir,
                    env=base_env,
                )
                launch_seconds += round(time.monotonic() - t_launch, 1)
                launches += 1
            base_measured = _read_measure_json(base_out / "measured")
            base_rate = float(base_measured["rate"])

            ablation_results: list[dict[str, Any]] = [
                {
                    "profile": "base_stock",
                    "side": "base",
                    "extra_env": "",
                    "speedup_vs_base": 1.0,
                    "result": base_measured,
                }
            ]
            for label, prof_env in ABLATION_PROFILES:
                prof_out = local_out / label
                prof_out.mkdir(parents=True, exist_ok=True)
                prof_full_env = _build_env(
                    local_ref_root, prof_env, is_gpu=is_gpu, pin_gpu_visibility=False, checkout_dir=work_dir
                )
                # 1 warm-up + 1 measured launch per head profile at rerun_point.
                for step_tag in ("warmup", "measured"):
                    step_out = prof_out / step_tag
                    step_out.mkdir(parents=True, exist_ok=True)
                    t_launch = time.monotonic()
                    _run_stream(
                        [
                            "python",
                            "scripts/benchmarks/reference/compare.py",
                            "measure",
                            row_id,
                            "--point",
                            rerun_point,
                            "--root",
                            str(local_ref_root),
                            "--out",
                            str(step_out),
                        ],
                        cwd=work_dir,
                        env=prof_full_env,
                    )
                    launch_seconds += round(time.monotonic() - t_launch, 1)
                    launches += 1
                parsed = _read_measure_json(prof_out / "measured")
                ablation_results.append(
                    {
                        "profile": label,
                        "side": "head",
                        "extra_env": prof_env,
                        "speedup_vs_base": round(float(parsed["rate"]) / base_rate, 4),
                        "result": parsed,
                    }
                )
            (local_out / "ablation.json").write_text(json.dumps(ablation_results, indent=2) + "\n", encoding="utf-8")
            summary["ablation"] = ablation_results

        else:
            raise ValueError(
                f"Unsupported mode={mode!r}; expected 'prepare', 'row', 'point', 'rerun', 'cold_measure', or 'ablation'"
            )

    finally:
        if stop_sync is not None and sync_thread is not None:
            stop_sync.set()
            sync_thread.join(timeout=10.0)
        container_wall_s = round(time.monotonic() - t0, 1)
        ended_at = datetime.now(UTC)
        recorded_kit_wall = round(kit_wall_seconds, 1) if kit_wall_seconds > 0.0 else container_wall_s
        entry = LedgerEntry(
            run_id=scoped_run_name,
            category=f"modal_{mode}",
            modal_app=APP_NAME,
            function=f"bench.py::{mode}",
            gpu=gpu_label.upper(),
            gpu_count=1 if is_gpu else 0,
            cpu_cores=cpu_cores,
            memory_gib=memory_gib,
            container_id=container_id,
            hostname=hostname,
            gpu_uuid=gpu_uuid,
            started_at_utc=started_at.isoformat(),
            ended_at_utc=ended_at.isoformat(),
            kit_wall_seconds=recorded_kit_wall,
            container_wall_seconds=container_wall_s,
            launch_seconds=round(launch_seconds, 1),
            launches=launches,
            commit=head_sha,
            base_commit=base_commit,
            row=row_id,
            points=rerun_point if mode in ("rerun", "cold_measure", "ablation") else points,
            extra_env=extra_env,
            estimated_gpu_usd=estimate_cost_usd(
                container_wall_s, gpu=gpu_label, gpu_count=1 if is_gpu else 0, cpu_cores=0.0, memory_gib=0.0
            ),
            estimated_total_usd=estimate_cost_usd(
                container_wall_s,
                gpu=gpu_label,
                gpu_count=1 if is_gpu else 0,
                cpu_cores=cpu_cores,
                memory_gib=memory_gib,
            ),
            source_artifact=f"vol://runs/{scoped_run_name}" if not read_only_shared else f"local://{scoped_run_name}",
        )
        if not read_only_shared:
            _copy_tree(local_ref_root / "data" / row_id, VOL_REF_DATA / row_id)
            if not resume and vol_out.exists():
                shutil.rmtree(vol_out)
            _copy_tree(local_out, vol_out)
            write_call_record(VOL_LEDGER_CALLS, entry)
            cache_volume.commit()
        summary["container_wall_seconds"] = container_wall_s
        summary["wall_seconds"] = container_wall_s
        summary["estimated_gpu_usd"] = entry.estimated_gpu_usd
        summary["estimated_total_usd"] = entry.estimated_total_usd
        summary["ledger_entry"] = asdict(entry)

    if deferred_error is not None:
        raise deferred_error
    return summary


@app.function(
    image=BLACKWELL_IMAGE,
    gpu=None,
    cpu=4.0,
    memory=32768,
    volumes={str(VOL_ROOT): cache_volume},
    timeout=45 * 60,
)
def prepare_cache_cpu(
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    run_name: str = "opt_meta_prepare",
) -> dict[str, Any]:
    """CPU-only cache warmer for git mirror, base-commit reference data, and HF model snapshot."""
    return _execute_bench(
        mode="prepare",
        repo_url=repo_url,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        points="all",
        repeats=1,
        extra_env="",
        resume=False,
        gpu_label="NONE",
        cpu_cores=4.0,
        memory_gib=32.0,
        rerun_point=DEFAULT_RERUN_POINT,
        rerun_pairs=1,
        read_only_shared=False,
    )


@app.function(
    image=BLACKWELL_IMAGE,
    gpu="B200",
    cpu=(8.0, 16.0),
    memory=131072,
    volumes={str(VOL_ROOT): cache_volume},
    timeout=8 * 60 * 60,
)
def run_bench_blackwell(
    mode: str,
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    run_name: str = "opt_meta_row",
    points: str = "all",
    repeats: int = 3,
    extra_env: str = DEFAULT_EXTRA_ENV,
    resume: bool = False,
    gpu_label: str = "B200",
    cpu_cores: float = 8.0,
    memory_gib: float = 128.0,
    rerun_point: str = DEFAULT_RERUN_POINT,
    rerun_pairs: int = 2,
    read_only_shared: bool = False,
    bundle_bytes: bytes = b"",
) -> dict[str, Any]:
    """Blackwell (B200) worker using ``public.ecr.aws/whitecircle/halo:blackwell-1.3.0``."""
    return _execute_bench(
        mode=mode,
        repo_url=repo_url,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        points=points,
        repeats=repeats,
        extra_env=extra_env,
        resume=resume,
        gpu_label=gpu_label,
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
        rerun_point=rerun_point,
        rerun_pairs=rerun_pairs,
        read_only_shared=read_only_shared,
        bundle_bytes=bundle_bytes,
    )


@app.function(
    image=HOPPER_IMAGE,
    gpu="H200",
    cpu=(8.0, 16.0),
    memory=131072,
    volumes={str(VOL_ROOT): cache_volume},
    timeout=4 * 60 * 60,
)
def run_bench_hopper(
    mode: str,
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    run_name: str = "opt_meta_hopper",
    points: str = "4096x1,4096xmax",
    repeats: int = 3,
    extra_env: str = DEFAULT_EXTRA_ENV,
    resume: bool = True,
    gpu_label: str = "H200",
    cpu_cores: float = 8.0,
    memory_gib: float = 128.0,
    rerun_point: str = DEFAULT_RERUN_POINT,
    rerun_pairs: int = 2,
    read_only_shared: bool = False,
    bundle_bytes: bytes = b"",
) -> dict[str, Any]:
    """Hopper (H200/H100) worker using ``public.ecr.aws/whitecircle/halo:hopper-1.3.0``."""
    return _execute_bench(
        mode=mode,
        repo_url=repo_url,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        points=points,
        repeats=repeats,
        extra_env=extra_env,
        resume=resume,
        gpu_label=gpu_label,
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
        rerun_point=rerun_point,
        rerun_pairs=rerun_pairs,
        read_only_shared=read_only_shared,
        bundle_bytes=bundle_bytes,
    )


def _worker_for_gpu(gpu: str, *, timeout: int | None = None):
    upper = gpu.upper()
    base_fn = run_bench_hopper if ("H100" in upper or "H200" in upper) else run_bench_blackwell
    opts: dict[str, Any] = {"gpu": gpu}
    if timeout is not None:
        opts["timeout"] = timeout
    return base_fn.with_options(**opts)


def _download_volume_artifacts(volume_run_path: str, local_out: Path, filenames: tuple[str, ...]) -> list[Path]:
    """Fetch summary artifacts from the Modal Volume, raising loudly if any requested artifact is missing."""
    local_out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name in filenames:
        remote_path = f"{volume_run_path}/{name}"
        chunks = list(cache_volume.read_file(remote_path))
        dest = local_out / name
        dest.write_bytes(b"".join(chunks))
        saved.append(dest)
    return saved


@app.local_entrypoint()
def prepare(
    repo: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
) -> None:
    """Populate git mirror, base-commit reference data, and HuggingFace snapshot on a CPU-only container."""
    pinned_sha = _resolve_ref_to_sha(repo, ref)
    summary = prepare_cache_cpu.remote(
        repo_url=repo,
        ref=pinned_sha,
        base_commit=base_commit,
        row_id=row_id,
        run_name="opt_meta_prepare",
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


@app.local_entrypoint()
def row(
    repo: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    gpu: str = "B200",
    points: str = "all",
    repeats: int = 3,
    extra_env: str = DEFAULT_EXTRA_ENV,
    run_name: str = "opt_meta_official_r3",
    out: str = "./modal_out",
    resume: bool = True,
) -> None:
    """Run the official single-container ``compare.py run`` and download ``result.json`` + ``report.txt``."""
    worker = _worker_for_gpu(gpu)
    summary = worker.remote(
        mode="row",
        repo_url=repo,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        points=points,
        repeats=repeats,
        extra_env=extra_env,
        resume=resume,
        gpu_label=gpu,
    )
    out_dir = Path(out).resolve() / summary["run_name"]
    saved = _download_volume_artifacts(summary["volume_run_path"], out_dir, ("result.json", "report.txt"))
    sys.stdout.write(json.dumps({"summary": summary, "downloaded": [str(p) for p in saved]}, indent=2) + "\n")


@app.local_entrypoint()
def sweep(
    repo: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    gpu: str = "B200",
    repeats: int = 3,
    extra_env: str = DEFAULT_EXTRA_ENV,
    run_name: str = "opt_meta_sweep_11x",
    out: str = "./modal_out",
    baseline_result: str = "competition/artifacts/opt-meta/result.json",
) -> None:
    """Warm shared caches once on CPU, pin ``--ref`` to one SHA, then fan all 11 unique shapes across 11
    read-only-shared offline-HF containers via ``.starmap`` for separate-container replication."""
    pinned_sha = _resolve_ref_to_sha(repo, ref)
    prepare_cache_cpu.remote(
        repo_url=repo,
        ref=pinned_sha,
        base_commit=base_commit,
        row_id=row_id,
        run_name=f"{run_name}_prepare",
    )

    worker = _worker_for_gpu(gpu, timeout=2 * 60 * 60)
    t0 = time.monotonic()
    starmap_args = [
        (
            "point",
            repo,
            pinned_sha,
            base_commit,
            row_id,
            f"{run_name}_{pt}",
            pt,
            repeats,
            extra_env,
            False,
            gpu,
            8.0,
            128.0,
            DEFAULT_RERUN_POINT,
            2,
            True,  # read_only_shared=True: HF_HUB_OFFLINE=1 and zero concurrent Volume writes/commits
        )
        for pt in UNIQUE_ROW_POINTS
    ]
    raw_results = list(worker.starmap(starmap_args, return_exceptions=True))
    wall_s = round(time.monotonic() - t0, 1)

    all_points: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    gpu_uuids: set[str] = set()
    total_gpu_s = 0.0
    total_gpu_usd = 0.0
    out_dir = Path(out).resolve() / f"{run_name}_{gpu.lower()}_{pinned_sha[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for pt_name, item in zip(UNIQUE_ROW_POINTS, raw_results, strict=True):
        if isinstance(item, BaseException):
            errors.append({"point": pt_name, "error": repr(item)})
            continue
        total_gpu_s += float(item.get("container_wall_seconds") or item.get("wall_seconds") or 0.0)
        total_gpu_usd += float(item.get("estimated_gpu_usd") or 0.0)
        if item.get("gpu_uuid"):
            gpu_uuids.add(str(item["gpu_uuid"]))
        all_points.extend(item.get("points") or [])
        if isinstance(item.get("result_json"), dict):
            (out_dir / f"{pt_name}_result.json").write_text(
                json.dumps(item["result_json"], indent=2) + "\n", encoding="utf-8"
            )
        if item.get("error"):
            errors.append({"point": pt_name, "error": str(item["error"])})

    gains = [float(p["speedup"]) for p in all_points if p.get("speedup")]
    geomean = math.exp(sum(math.log(g) for g in gains) / len(gains)) if gains else 0.0

    comparison: list[dict[str, Any]] = []
    ref_path = Path(baseline_result)
    if ref_path.is_file():
        ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
        ref_by_key = {pt["key"]: float(pt["speedup"]) for pt in ref_data.get("points", [])}
        for pt in all_points:
            key = pt["key"]
            if key in ref_by_key:
                delta_pct = abs(float(pt["speedup"]) - ref_by_key[key]) / ref_by_key[key] * 100.0
                comparison.append(
                    {
                        "key": key,
                        "single_container_speedup": round(ref_by_key[key], 4),
                        "sweep_container_speedup": round(float(pt["speedup"]), 4),
                        "delta_pct": round(delta_pct, 2),
                    }
                )

    payload = {
        "run_name": run_name,
        "head_commit": pinned_sha,
        "base_commit": base_commit,
        "gpu": gpu,
        "containers": len(UNIQUE_ROW_POINTS),
        "distinct_gpu_uuids": sorted(gpu_uuids),
        "wall_seconds": wall_s,
        "total_gpu_seconds": round(total_gpu_s, 1),
        "total_gpu_hours": round(total_gpu_s / 3600.0, 3),
        "total_estimated_gpu_usd": round(total_gpu_usd, 2),
        "geomean_speedup_replication": round(geomean, 4),
        "errors": errors,
        "points": all_points,
        "separate_container_comparison": comparison,
    }
    (out_dir / "sweep_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    if errors:
        raise RuntimeError(f"{len(errors)} sweep point(s) failed: {errors}")


@app.local_entrypoint()
def rerun(
    repo: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    point: str = DEFAULT_RERUN_POINT,
    pairs: int = 2,
    gpu: str = "B200",
    extra_env: str = DEFAULT_EXTRA_ENV,
    run_name: str = "opt_meta_judge_rerun",
    out: str = "./modal_out",
    bundle: str = "",
) -> None:
    """Judge verifier: fresh base/head checkouts, 1 discarded warm-up/side, 2 alternating pairs on ``measure``."""
    bundle_bytes = Path(bundle).read_bytes() if bundle else b""
    worker = _worker_for_gpu(gpu, timeout=60 * 60)
    summary = worker.remote(
        mode="rerun",
        repo_url=repo,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        extra_env=extra_env,
        resume=False,
        gpu_label=gpu,
        rerun_point=point,
        rerun_pairs=pairs,
        bundle_bytes=bundle_bytes,
    )
    out_dir = Path(out).resolve() / summary["run_name"]
    saved = _download_volume_artifacts(summary["volume_run_path"], out_dir, ("rerun.json",))
    if "ledger_entry" in summary:
        call_path = out_dir / "ledger_call.json"
        call_path.write_text(json.dumps(summary["ledger_entry"], indent=2) + "\n", encoding="utf-8")
        saved.append(call_path)
    sys.stdout.write(json.dumps({"summary": summary, "downloaded": [str(p) for p in saved]}, indent=2) + "\n")


@app.local_entrypoint()
def cold_measure(
    repo: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    point: str = DEFAULT_RERUN_POINT,
    gpu: str = "B200",
    extra_env: str = DEFAULT_EXTRA_ENV,
    run_name: str = "opt_meta_cold_measure",
    out: str = "./modal_out",
    bundle: str = "",
) -> None:
    """Time exact ``run.command`` from cold cache (56 GB download + data prep + 25 steps) and warm Volume."""
    bundle_bytes = Path(bundle).read_bytes() if bundle else b""
    worker = _worker_for_gpu(gpu, timeout=60 * 60)
    summary = worker.remote(
        mode="cold_measure",
        repo_url=repo,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        extra_env=extra_env,
        resume=False,
        gpu_label=gpu,
        rerun_point=point,
        bundle_bytes=bundle_bytes,
    )
    out_dir = Path(out).resolve() / summary["run_name"]
    saved = _download_volume_artifacts(summary["volume_run_path"], out_dir, ("cold_measure.json",))
    if "ledger_entry" in summary:
        call_path = out_dir / "ledger_call.json"
        call_path.write_text(json.dumps(summary["ledger_entry"], indent=2) + "\n", encoding="utf-8")
        saved.append(call_path)
    sys.stdout.write(json.dumps({"summary": summary, "downloaded": [str(p) for p in saved]}, indent=2) + "\n")


@app.local_entrypoint()
def ablation(
    repo: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    point: str = DEFAULT_RERUN_POINT,
    gpu: str = "B200",
    run_name: str = "opt_meta_ablation",
    out: str = "./modal_out",
) -> None:
    """Run controlled single-point ablations (no-env baseline and per-flag toggles)."""
    worker = _worker_for_gpu(gpu, timeout=60 * 60)
    summary = worker.remote(
        mode="ablation",
        repo_url=repo,
        ref=ref,
        base_commit=base_commit,
        row_id=row_id,
        run_name=run_name,
        extra_env="",
        resume=False,
        gpu_label=gpu,
        rerun_point=point,
    )
    out_dir = Path(out).resolve() / summary["run_name"]
    saved = _download_volume_artifacts(summary["volume_run_path"], out_dir, ("ablation.json",))
    sys.stdout.write(json.dumps({"summary": summary, "downloaded": [str(p) for p in saved]}, indent=2) + "\n")
