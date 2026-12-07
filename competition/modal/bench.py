"""Standalone, reproducible Modal runner for the opt-meta Halo Competition track.

Runs unmodified ``scripts/benchmarks/reference/compare.py`` inside the official White Circle Halo
Docker images against any public GitHub fork and branch, caches Halo mirrors, HuggingFace weights,
and prepared reference datasets on a Modal Volume v2, records per-call GPU-hours and estimated USD
to a JSONL ledger, and supports three workflows:

- ``modal run competition/modal/bench.py::row``    — Full single-container official 3-repeat sweep.
- ``modal run competition/modal/bench.py::sweep``  — 11-container parallel ``.starmap`` fan-out across
  all 11 unique shapes for rapid iteration and cross-host replication against the single-container run.
- ``modal run competition/modal/bench.py::rerun``  — One-command <$2 judge verifier alternating
  ``base, head, base, head`` on ``run.command`` from fresh checkouts and verifying ``batch_digests_sha256``.

Cross-container resume disclosure:
Modal assigns a unique per-container GPU UUID in ``NVIDIA_VISIBLE_DEVICES`` on every container start.
Halo's reference kit hashes ``NVIDIA_VISIBLE_DEVICES`` into its launch identity, so preempted or
resumed containers would otherwise fail to match earlier checkpoints. This runner pins
``NVIDIA_VISIBLE_DEVICES="all"`` on GPU containers so ``compare.py --resume`` works cleanly across
container restarts without altering any kit file, kernel, or hardware check.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

logger = logging.getLogger(__name__)

try:
    from competition.modal.ledger import LedgerEntry, append_jsonl_record, estimate_cost_usd
except ImportError:
    from ledger import LedgerEntry, append_jsonl_record, estimate_cost_usd  # type: ignore[no-redef]

APP_NAME = "halo-opt-meta-bench"
VOLUME_NAME = "halo-opt-meta-cache"
DEFAULT_REPO_URL = "https://github.com/Pranav-Karra-3301/halo.git"
UPSTREAM_HALO_URL = "https://github.com/whitecircle/halo.git"
DEFAULT_BASE_COMMIT = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
DEFAULT_REF = "opt-meta"
DEFAULT_ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"
DEFAULT_EXTRA_ENV = "HALO_ADAPTIVE_SINGLE_GPU_GC=1"
DEFAULT_RERUN_POINT = "4096x1"

# The 11 unique shapes of muse-glimmer-30b-sft-lora-1gpu (32768x1 and 32768xmax share one point).
UNIQUE_ROW_POINTS: tuple[str, ...] = (
    "1024x1",
    "1024xmax",
    "2048x1",
    "2048xmax",
    "4096x1",
    "4096xmax",
    "8192x1",
    "8192xmax",
    "16384x1",
    "16384xmax",
    "32768x1",
)

BLACKWELL_IMAGE = modal.Image.from_registry(
    "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    add_python=None,
).add_local_file(
    Path(__file__).with_name("ledger.py"),
    remote_path="/root/ledger.py",
)

HOPPER_IMAGE = modal.Image.from_registry(
    "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    add_python=None,
).add_local_file(
    Path(__file__).with_name("ledger.py"),
    remote_path="/root/ledger.py",
)

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

VOL_ROOT = Path("/vol")
VOL_HALO_MIRROR = VOL_ROOT / "git" / "halo.git"
VOL_HF_CACHE = VOL_ROOT / "hf_cache"
VOL_REF_DATA = VOL_ROOT / "ref_data"
VOL_RUNS = VOL_ROOT / "runs"
VOL_LEDGER = VOL_ROOT / "ledger" / "opt-meta.jsonl"


def _image_for_gpu(gpu: str) -> modal.Image:
    upper = gpu.upper()
    if "H100" in upper or "H200" in upper:
        return HOPPER_IMAGE
    return BLACKWELL_IMAGE


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True) -> str:
    sys.stdout.write(f"+ {' '.join(cmd)}\n")
    sys.stdout.flush()
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if proc.stdout:
        sys.stdout.write(proc.stdout)
        sys.stdout.flush()
    if proc.stderr:
        sys.stderr.write(proc.stderr)
        sys.stderr.flush()
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout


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


def _prepare_git_checkout(repo_url: str, ref: str, base_commit: str, work_dir: Path) -> str:
    """Clone ``repo_url`` at ``ref`` and ensure ``base_commit`` is reachable from the checkout."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    VOL_HALO_MIRROR.parent.mkdir(parents=True, exist_ok=True)
    if not VOL_HALO_MIRROR.exists():
        _run(["git", "clone", "--mirror", UPSTREAM_HALO_URL, str(VOL_HALO_MIRROR)])
    else:
        _run(["git", "--git-dir", str(VOL_HALO_MIRROR), "fetch", "--prune", "origin"], check=False)

    _run(["git", "clone", "--reference-if-able", str(VOL_HALO_MIRROR), repo_url, str(work_dir)])
    _run(["git", "fetch", "origin", ref], cwd=work_dir)
    _run(["git", "checkout", "--force", "FETCH_HEAD"], cwd=work_dir)

    has_base = subprocess.run(
        ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"],
        cwd=work_dir,
        capture_output=True,
    )
    if has_base.returncode != 0:
        _run(["git", "remote", "add", "halo", UPSTREAM_HALO_URL], cwd=work_dir, check=False)
        _run(["git", "fetch", "halo", base_commit], cwd=work_dir)

    return _run(["git", "rev-parse", "HEAD"], cwd=work_dir).strip()


def _base_env(local_ref_root: Path, extra_env: str, *, is_gpu: bool) -> dict[str, str]:
    env = os.environ.copy()
    VOL_HF_CACHE.mkdir(parents=True, exist_ok=True)
    env["HF_HOME"] = str(VOL_HF_CACHE)
    env["HF_HUB_CACHE"] = str(VOL_HF_CACHE / "hub")
    env["HF_DATASETS_CACHE"] = str(VOL_HF_CACHE / "datasets")
    env["HALO_REF_ROOT"] = str(local_ref_root)
    env["TOKENIZERS_PARALLELISM"] = "false"
    if is_gpu:
        # Modal assigns a random container-scoped GPU UUID in NVIDIA_VISIBLE_DEVICES on every
        # startup, which Halo's reference kit hashes into its launch identity. Pinning to "all"
        # makes `compare.py --resume` deterministic across restarted/preempted Modal containers.
        env["NVIDIA_VISIBLE_DEVICES"] = "all"
    for key, val in _parse_extra_env(extra_env).items():
        env[key] = val
    return env


def _sync_dir(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", f"{src}/", f"{dst}/"], check=False)


def _start_periodic_volume_sync(
    local_out: Path, vol_out: Path, interval_s: int = 60
) -> tuple[threading.Event, threading.Thread]:
    stop = threading.Event()

    def _worker() -> None:
        while not stop.wait(interval_s):
            _sync_dir(local_out, vol_out)
            try:
                cache_volume.commit()
            except Exception as exc:
                logger.warning("Periodic volume commit skipped: %s", exc)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    return stop, thread


@app.function(
    image=BLACKWELL_IMAGE,
    gpu="B200",
    cpu=(8.0, 16.0),
    memory=131072,
    volumes={str(VOL_ROOT): cache_volume},
    retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
    timeout=8 * 60 * 60,
)
def run_bench(
    mode: str,
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
    base_commit: str = DEFAULT_BASE_COMMIT,
    row_id: str = DEFAULT_ROW_ID,
    run_name: str = "opt_meta_row",
    points: str = "all",
    repeats: int = 3,
    extra_env: str = DEFAULT_EXTRA_ENV,
    resume: bool = True,
    gpu_label: str = "B200",
    cpu_cores: float = 8.0,
    memory_gib: float = 128.0,
    rerun_point: str = DEFAULT_RERUN_POINT,
    rerun_pairs: int = 2,
) -> dict[str, Any]:
    """Single configurable Modal worker used via ``.with_options(gpu=..., image=...)``.

    Writes all benchmark outputs directly into the mounted Modal Volume under
    ``/vol/runs/<run_name>`` and appends an auditable JSONL record to ``/vol/ledger/opt-meta.jsonl``.
    """
    started_at = datetime.now(UTC)
    t0 = time.monotonic()
    container_id = os.environ.get("MODAL_TASK_ID", "unknown")
    is_gpu = gpu_label.upper() != "NONE"

    cache_volume.reload()
    work_dir = Path("/tmp/halo-work")
    local_ref_root = Path("/tmp/halo-ref-root")
    local_out = Path("/tmp/ref-out") / run_name
    vol_out = VOL_RUNS / run_name

    # Stage cached prepared data from Volume to local NVMe and restore any prior resume state.
    _sync_dir(VOL_REF_DATA / row_id, local_ref_root / row_id)
    if resume and vol_out.exists():
        _sync_dir(vol_out, local_out)
    local_out.mkdir(parents=True, exist_ok=True)

    head_sha = _prepare_git_checkout(repo_url, ref, base_commit, work_dir)
    env = _base_env(local_ref_root, extra_env, is_gpu=is_gpu)

    if is_gpu:
        _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], check=False)

    stop_sync, sync_thread = _start_periodic_volume_sync(local_out, vol_out, interval_s=60)
    summary: dict[str, Any] = {
        "mode": mode,
        "run_name": run_name,
        "row_id": row_id,
        "head_commit": head_sha,
        "base_commit": base_commit,
        "gpu": gpu_label,
        "volume_run_path": f"runs/{run_name}",
    }
    launch_seconds = 0.0
    launches = 0

    try:
        if mode in ("row", "point"):
            cmd = [
                "python",
                "scripts/benchmarks/reference/compare.py",
                "run",
                row_id,
                "--base",
                base_commit,
                "--out",
                str(local_out),
                "--repeats",
                str(repeats),
            ]
            if points and points != "all":
                cmd.extend(["--points", points])
            if resume:
                cmd.append("--resume")
            _run(cmd, cwd=work_dir, env=env)

            result_file = local_out / "result.json"
            if result_file.is_file():
                result_data = json.loads(result_file.read_text(encoding="utf-8"))
                launch_seconds = float(result_data.get("launch_seconds") or 0.0)
                launches = int(result_data.get("launches") or 0)
                summary["verdict"] = result_data.get("verdict")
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
            report_txt = _run(
                ["python", "scripts/benchmarks/reference/compare.py", "report", str(local_out)],
                cwd=work_dir,
                env=env,
                check=False,
            )
            (local_out / "report.txt").write_text(report_txt, encoding="utf-8")

        elif mode == "rerun":
            # Judges' alternating protocol: base, head, base, head from fresh checkouts on one GPU.
            base_dir = Path("/tmp/halo-rerun-base")
            head_dir = Path("/tmp/halo-rerun-head")
            for target_dir, target_sha in ((base_dir, base_commit), (head_dir, head_sha)):
                if target_dir.exists():
                    shutil.rmtree(target_dir)
                _run(["git", "clone", str(work_dir), str(target_dir)])
                _run(["git", "checkout", "--force", target_sha], cwd=target_dir)

            records: list[dict[str, Any]] = []
            for pair_idx in range(1, rerun_pairs + 1):
                for side, checkout in (("base", base_dir), ("head", head_dir)):
                    side_scratch = Path(f"/tmp/rerun-scratch-{side}-{pair_idx}")
                    side_scratch.mkdir(parents=True, exist_ok=True)
                    side_env = env.copy()
                    side_env["HALO_REF_ROOT"] = str(local_ref_root)
                    t_launch = time.monotonic()
                    out_txt = _run(
                        [
                            "python",
                            "scripts/benchmarks/reference/compare.py",
                            "measure",
                            row_id,
                            "--point",
                            rerun_point,
                            "--out",
                            str(side_scratch),
                        ],
                        cwd=checkout,
                        env=side_env,
                    )
                    dt_launch = round(time.monotonic() - t_launch, 1)
                    launch_seconds += dt_launch
                    launches += 1
                    parsed_line = _extract_last_json_object(out_txt)
                    records.append(
                        {
                            "pair": pair_idx,
                            "side": side,
                            "commit": base_commit if side == "base" else head_sha,
                            "launch_seconds": dt_launch,
                            "result": parsed_line,
                        }
                    )

            digests = {r["result"].get("batch_digests_sha256") for r in records if isinstance(r["result"], dict)}
            base_rates = [float(r["result"]["rate"]) for r in records if r["side"] == "base" and r["result"]]
            head_rates = [float(r["result"]["rate"]) for r in records if r["side"] == "head" and r["result"]]
            base_med = statistics.median(base_rates) if base_rates else 0.0
            head_med = statistics.median(head_rates) if head_rates else 0.0
            rerun_payload = {
                "row_id": row_id,
                "point": rerun_point,
                "base_commit": base_commit,
                "head_commit": head_sha,
                "extra_env": extra_env,
                "digests_match": len(digests) == 1 and None not in digests,
                "batch_digests_sha256": next(iter(digests)) if len(digests) == 1 else sorted(str(d) for d in digests),
                "base_median_tok_s": round(base_med, 1),
                "head_median_tok_s": round(head_med, 1),
                "speedup": round(head_med / base_med, 4) if base_med > 0 else 0.0,
                "launches": records,
            }
            (local_out / "rerun.json").write_text(json.dumps(rerun_payload, indent=2), encoding="utf-8")
            summary["rerun"] = rerun_payload

        else:
            raise ValueError(f"Unsupported mode={mode!r}; expected 'row', 'point', or 'rerun'")

    finally:
        stop_sync.set()
        sync_thread.join(timeout=10.0)
        wall_seconds = round(time.monotonic() - t0, 1)
        ended_at = datetime.now(UTC)
        _sync_dir(local_ref_root / row_id, VOL_REF_DATA / row_id)
        _sync_dir(local_out, vol_out)
        entry = LedgerEntry(
            run_id=run_name,
            category=f"modal_{mode}",
            function=f"run_bench::{mode}",
            gpu=gpu_label.upper(),
            gpu_count=1 if is_gpu else 0,
            cpu_cores=cpu_cores,
            memory_gib=memory_gib,
            container_id=container_id,
            started_at_utc=started_at.isoformat(),
            ended_at_utc=ended_at.isoformat(),
            wall_seconds=wall_seconds,
            launch_seconds=round(launch_seconds, 1),
            launches=launches,
            commit=head_sha,
            base_commit=base_commit,
            row=row_id,
            points=rerun_point if mode == "rerun" else points,
            extra_env=extra_env,
            estimated_usd=estimate_cost_usd(
                wall_seconds,
                gpu=gpu_label,
                gpu_count=1 if is_gpu else 0,
                cpu_cores=cpu_cores,
                memory_gib=memory_gib,
            ),
            source_artifact=f"vol://runs/{run_name}",
        )
        append_jsonl_record(VOL_LEDGER, entry)
        cache_volume.commit()
        summary["wall_seconds"] = wall_seconds
        summary["estimated_usd"] = entry.estimated_usd

    return summary


def _extract_last_json_object(text: str) -> dict[str, Any]:
    """Parse the last JSON object printed by ``compare.py measure``."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].startswith("{"):
            candidate = "\n".join(lines[idx:])
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    return {}


def _download_volume_artifacts(volume_run_path: str, local_out: Path, filenames: tuple[str, ...]) -> list[Path]:
    """Fetch small summary artifacts from the Modal Volume rather than returning tarballs."""
    local_out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name in filenames:
        remote_path = f"{volume_run_path}/{name}"
        try:
            chunks = list(cache_volume.read_file(remote_path))
        except Exception:
            continue
        dest = local_out / name
        dest.write_bytes(b"".join(chunks))
        saved.append(dest)
    return saved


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
    worker = run_bench.with_options(gpu=gpu, image=_image_for_gpu(gpu))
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
    out_dir = Path(out).resolve() / run_name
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
    """Fan all 11 unique shapes out across 11 parallel GPU containers via ``.starmap`` for cross-host replication.

    The official manifest result always comes from the single-container ``::row`` run; ``::sweep``
    measures iteration speedup (wall clock ~25-35 min vs ~3.5 h serial) and cross-host stability.
    """
    worker = run_bench.with_options(gpu=gpu, image=_image_for_gpu(gpu), timeout=2 * 60 * 60)
    t0 = time.monotonic()
    starmap_args = [
        (
            "point",
            repo,
            ref,
            base_commit,
            row_id,
            f"{run_name}_{pt}",
            pt,
            repeats,
            extra_env,
            True,
            gpu,
        )
        for pt in UNIQUE_ROW_POINTS
    ]
    results = list(worker.starmap(starmap_args))
    wall_s = round(time.monotonic() - t0, 1)

    all_points: list[dict[str, Any]] = []
    total_gpu_s = 0.0
    total_usd = 0.0
    for item in results:
        total_gpu_s += float(item.get("wall_seconds") or 0.0)
        total_usd += float(item.get("estimated_usd") or 0.0)
        all_points.extend(item.get("points") or [])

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
                        "sweep_host_speedup": round(float(pt["speedup"]), 4),
                        "delta_pct": round(delta_pct, 2),
                    }
                )

    payload = {
        "run_name": run_name,
        "gpu": gpu,
        "containers": len(UNIQUE_ROW_POINTS),
        "wall_seconds": wall_s,
        "total_gpu_seconds": round(total_gpu_s, 1),
        "total_gpu_hours": round(total_gpu_s / 3600.0, 3),
        "total_estimated_usd": round(total_usd, 2),
        "geomean_speedup_replication": round(geomean, 4),
        "points": all_points,
        "cross_host_comparison": comparison,
    }
    out_dir = Path(out).resolve() / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sweep_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")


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
) -> None:
    """One-command <$2 judge verifier: clones base + ref fresh and runs alternating base/head checks."""
    worker = run_bench.with_options(gpu=gpu, image=_image_for_gpu(gpu), timeout=45 * 60)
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
    )
    out_dir = Path(out).resolve() / run_name
    saved = _download_volume_artifacts(summary["volume_run_path"], out_dir, ("rerun.json",))
    sys.stdout.write(json.dumps({"summary": summary, "downloaded": [str(p) for p in saved]}, indent=2) + "\n")
