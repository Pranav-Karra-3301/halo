"""Minimal, budget-tracked Modal runner for private opt-hf-sft development and preview sweeps.

Runs inside ``public.ecr.aws/whitecircle/halo:blackwell-1.3.0`` against the shared ``halo-runs`` volume
using local git bundles so private branch ``opt-hf-sft`` never touches any public remote.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-opt-hf-sft"
VOLUME_NAME = "halo-runs"
BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
UPSTREAM_HALO_URL = "https://github.com/whitecircle/halo.git"
BASE_COMMIT = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
ROW_ID = "qwen3-4b-sft-lora-1gpu"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"

# Modal published rates (2026-12): B200 $7.4916/hr, CPU $0.04716/core-hr, RAM $0.007992/GiB-hr.
B200_USD_PER_SEC = 0.002081
CPU_USD_PER_SEC = 0.0000131
MEM_USD_PER_SEC = 0.00000222

_LEGACY_BUILDER_FIX = (
    "python -c \"import aiohttp, typing_extensions; assert hasattr(aiohttp, 'SocketFactoryType')\" "
    "|| pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'"
)

IMAGE = (
    modal.Image.from_registry(BLACKWELL_IMAGE_TAG, add_python=None)
    .entrypoint([])
    .run_commands(_LEGACY_BUILDER_FIX)
    .env(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRITON_CACHE_DIR": "/tmp/triton-cache",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-cache",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME)

VOL_ROOT = Path("/vol")
VOL_HF = VOL_ROOT / "hf"
VOL_MIRROR = VOL_ROOT / "git" / "halo-competition"
VOL_REF_DATA = VOL_ROOT / "ref-data" / "qwen3-4b-4a6c0a60"
VOL_PREVIEW_OUT = VOL_ROOT / "ref-results" / "opt-hf-sft"


def _run_stream(
    cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True
) -> tuple[int, str]:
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
        if len(tail) > 250:
            tail.pop(0)
    rc = proc.wait()
    joined = "".join(tail)
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n--- tail ---\n{joined[-3000:]}")
    return rc, joined


def _cost_usd(wall_s: float, *, b200: bool, cpu: float, mem_gib: float) -> dict[str, float]:
    gpu = wall_s * B200_USD_PER_SEC if b200 else 0.0
    comp = wall_s * (cpu * CPU_USD_PER_SEC + mem_gib * MEM_USD_PER_SEC)
    return {
        "wall_seconds": round(wall_s, 2),
        "gpu_hours": round(wall_s / 3600.0, 4) if b200 else 0.0,
        "gpu_usd": round(gpu, 4),
        "total_usd": round(gpu + comp, 4),
    }


def _hydrate_repo(work_dir: Path, bundle_bytes: bytes, base_commit: str) -> str:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if not (VOL_MIRROR / ".git").exists():
        VOL_MIRROR.parent.mkdir(parents=True, exist_ok=True)
        if VOL_MIRROR.exists():
            shutil.rmtree(VOL_MIRROR)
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
                str(VOL_MIRROR),
            ]
        )
    shutil.copytree(VOL_MIRROR, work_dir, symlinks=True)
    if bundle_bytes:
        bundle_path = Path("/tmp/opt-hf-sft.bundle")
        bundle_path.write_bytes(bundle_bytes)
        heads = subprocess.check_output(["git", "bundle", "list-heads", str(bundle_path)], text=True).strip()
        bundle_ref = heads.splitlines()[0].split()[1]
        _run_stream(["git", "fetch", str(bundle_path), bundle_ref], cwd=work_dir)
        _run_stream(["git", "checkout", "--force", "FETCH_HEAD"], cwd=work_dir)
    has_base = subprocess.run(
        ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"], cwd=work_dir, capture_output=True
    )
    if has_base.returncode != 0:
        _run_stream(["git", "remote", "add", "halo", UPSTREAM_HALO_URL], cwd=work_dir, check=False)
        _run_stream(["git", "fetch", "halo", base_commit], cwd=work_dir)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work_dir, text=True).strip()


def _base_env(work_dir: Path, ref_root: Path, *, offline: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_dir)
    env["HF_HOME"] = str(VOL_HF)
    env["HF_HUB_CACHE"] = str(VOL_HF / "hub")
    env["HF_DATASETS_CACHE"] = str(VOL_HF / "datasets")
    env["REF_ROOT"] = str(ref_root)
    env["HALO_DATA_ROOT"] = str(ref_root)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    return env


@app.function(image=IMAGE, cpu=8.0, memory=32768, timeout=1800, volumes={"/vol": vol})
def prepare_cpu_remote(bundle_bytes: bytes) -> dict[str, Any]:
    t0 = time.monotonic()
    vol.reload()
    work_dir = Path("/tmp/halo-work")
    sha = _hydrate_repo(work_dir, bundle_bytes, BASE_COMMIT)

    ref_root = Path("/tmp/ref-root")
    ref_root.mkdir(parents=True, exist_ok=True)
    if (VOL_REF_DATA / "data" / ROW_ID).exists():
        shutil.copytree(VOL_REF_DATA / "data" / ROW_ID, ref_root / "data" / ROW_ID, dirs_exist_ok=True)

    env = _base_env(work_dir, ref_root, offline=False)

    # 1. Inspect Transformers modeling_qwen3.py and Qwen3-4B config
    inspect_code = f"""
import inspect, json
import torch, transformers, peft, trl
from huggingface_hub import snapshot_download
from transformers.models.qwen3 import modeling_qwen3

print("VERSIONS:", dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__, trl=trl.__version__))
snap = snapshot_download("{MODEL_ID}", revision="{MODEL_REV}")
print("MODEL_SNAPSHOT:", snap)
cfg = json.loads((__import__("pathlib").Path(snap) / "config.json").read_text())
print("MODEL_CONFIG:", json.dumps(cfg, indent=2))
print("=== modeling_qwen3.py ===")
print(inspect.getsource(modeling_qwen3))
"""
    proc = subprocess.run([sys.executable, "-c", inspect_code], cwd=work_dir, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Inspect failed:\n{proc.stdout}\n{proc.stderr}")
    qwen3_dump = proc.stdout

    # 2. Build canonical reference data from base_commit if missing
    _run_stream(
        [sys.executable, "scripts/benchmarks/reference/compare.py", "data", ROW_ID, f"--root={ref_root}"],
        cwd=work_dir,
        env=env,
    )
    VOL_REF_DATA.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ref_root / "data" / ROW_ID, VOL_REF_DATA / "data" / ROW_ID, dirs_exist_ok=True)
    vol.commit()

    return {
        "head_sha": sha,
        "cost": _cost_usd(time.monotonic() - t0, b200=False, cpu=8.0, mem_gib=32.0),
        "inspect_out": qwen3_dump,
    }


@app.function(image=IMAGE, cpu=8.0, memory=32768, timeout=1200, volumes={"/vol": vol})
def test_cpu_remote(
    bundle_bytes: bytes, test_paths: list[str], format_check_paths: list[str] | None = None
) -> dict[str, Any]:
    t0 = time.monotonic()
    vol.reload()
    work_dir = Path("/tmp/halo-work")
    sha = _hydrate_repo(work_dir, bundle_bytes, BASE_COMMIT)
    env = _base_env(work_dir, Path("/tmp/ref-root"), offline=True)

    _run_stream(["ruff", "check", "halo/", "tests/", "competition/modal_hf_sft.py"], cwd=work_dir, env=env)
    if format_check_paths:
        _run_stream(["ruff", "format", "--check", *format_check_paths], cwd=work_dir, env=env)
    _run_stream([sys.executable, "-m", "pytest", "-m", "cpu", "-q", *test_paths], cwd=work_dir, env=env)

    return {
        "head_sha": sha,
        "cost": _cost_usd(time.monotonic() - t0, b200=False, cpu=8.0, mem_gib=32.0),
    }


@app.function(image=IMAGE, gpu="B200", cpu=8.0, memory=65536, timeout=1800, volumes={"/vol": vol})
def verify_gpu_remote(
    bundle_bytes: bytes,
    script_source: str = "",
    gpu_tests: list[str] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    vol.reload()
    work_dir = Path("/tmp/halo-work")
    sha = _hydrate_repo(work_dir, bundle_bytes, BASE_COMMIT)
    ref_root = Path("/tmp/ref-root")
    ref_root.mkdir(parents=True, exist_ok=True)
    if (VOL_REF_DATA / "data" / ROW_ID).exists():
        shutil.copytree(VOL_REF_DATA / "data" / ROW_ID, ref_root / "data" / ROW_ID, dirs_exist_ok=True)
    env = _base_env(work_dir, ref_root, offline=True)

    tails: list[str] = []
    if gpu_tests:
        _, t = _run_stream([sys.executable, "-m", "pytest", "-v", *gpu_tests], cwd=work_dir, env=env)
        tails.append(t[-2500:])
    if script_source:
        verify_path = Path("/tmp/verify_gpu_run.py")
        verify_path.write_text(script_source, encoding="utf-8")
        _, t = _run_stream([sys.executable, str(verify_path)], cwd=work_dir, env=env)
        tails.append(t[-2500:])
    return {
        "head_sha": sha,
        "cost": _cost_usd(time.monotonic() - t0, b200=True, cpu=8.0, mem_gib=64.0),
        "tail": "\n".join(tails)[-4000:],
    }


def _sync_dir_to_volume(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("datasets-cache", "output"),
    )
    vol.commit()


@app.function(image=IMAGE, gpu="B200", cpu=8.0, memory=65536, timeout=21600, volumes={"/vol": vol})
def preview_gpu_remote(
    bundle_bytes: bytes,
    points: str = "all",
    run_name: str = "preview1",
    mode: str = "preview",
    repeats: int = 1,
    sync_interval_s: int = 120,
) -> dict[str, Any]:
    """Run either a relaxed preview (``mode='preview'``) or an official ``compare.py run`` (``mode='official'``) with
    a 6h timeout and incremental background ``vol.commit()`` checkpoints so preemptions/restarts resume per point."""
    t0 = time.monotonic()
    vol.reload()
    work_dir = Path("/tmp/halo-work")
    sha = _hydrate_repo(work_dir, bundle_bytes, BASE_COMMIT)

    ref_root = Path("/tmp/ref-root")
    if ref_root.exists():
        shutil.rmtree(ref_root)
    ref_root.mkdir(parents=True, exist_ok=True)
    if not (VOL_REF_DATA / "data" / ROW_ID).exists():
        raise RuntimeError(f"Missing prepared ref data at {VOL_REF_DATA / 'data' / ROW_ID}; run prepare_cpu first")
    shutil.copytree(VOL_REF_DATA / "data" / ROW_ID, ref_root / "data" / ROW_ID, dirs_exist_ok=True)

    subdir = "official" if mode == "official" else "previews"
    out_dir = ref_root / subdir / f"{ROW_ID}_{run_name}_{sha[:12]}"
    vol_out = VOL_PREVIEW_OUT / f"{run_name}_{sha[:12]}"
    if vol_out.exists():
        shutil.copytree(vol_out, out_dir, dirs_exist_ok=True)

    env = _base_env(work_dir, ref_root, offline=True)
    # Pin NVIDIA_VISIBLE_DEVICES to "all" so resumed launches share the same kit identity.
    env["NVIDIA_VISIBLE_DEVICES"] = "all"

    if mode == "official":
        cmd = [
            sys.executable,
            "scripts/benchmarks/reference/compare.py",
            "run",
            ROW_ID,
            f"--base={BASE_COMMIT}",
            f"--repeats={repeats}",
            f"--points={points}",
            f"--root={ref_root}",
            f"--out={out_dir}",
        ]
    else:
        cmd = [
            sys.executable,
            "competition/relaxed_repeats.py",
            "preview",
            "run",
            ROW_ID,
            f"--base={BASE_COMMIT}",
            f"--repeats={repeats}",
            f"--points={points}",
            f"--root={ref_root}",
            f"--out={out_dir}",
        ]

    stop_sync = threading.Event()

    def _periodic_sync() -> None:
        while not stop_sync.wait(sync_interval_s):
            try:
                _sync_dir_to_volume(out_dir, vol_out)
            except Exception as exc:  # pragma: no cover - best-effort incremental backup
                sys.stderr.write(f"[modal_hf_sft] incremental vol.commit warning: {exc}\n")

    sync_thread = threading.Thread(target=_periodic_sync, daemon=True)
    sync_thread.start()
    try:
        # preview always exits 1 because preview verdicts set pass=False; validate result.json directly.
        rc, tail = _run_stream(cmd, cwd=work_dir, env=env, check=False)
    finally:
        stop_sync.set()
        sync_thread.join(timeout=30)
        _sync_dir_to_volume(out_dir, vol_out)

    result_path = out_dir / "result.json"
    if not result_path.is_file():
        raise RuntimeError(f"Run ({mode}) exited {rc} without writing {result_path}\n--- tail ---\n{tail[-3000:]}")

    result_json = json.loads(result_path.read_text(encoding="utf-8"))
    report_proc = subprocess.run(
        [sys.executable, "scripts/benchmarks/reference/compare.py", "report", str(out_dir)],
        cwd=work_dir,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    report_txt = report_proc.stdout + report_proc.stderr

    (vol_out / "report.txt").write_text(report_txt, encoding="utf-8")
    vol.commit()

    return {
        "head_sha": sha,
        "returncode": rc,
        "cost": _cost_usd(time.monotonic() - t0, b200=True, cpu=8.0, mem_gib=64.0),
        "result": result_json,
        "report": report_txt,
        "tail": tail[-3000:],
    }


def _make_local_bundle(repo_root: Path) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".bundle", delete=False) as tf:
        bundle_path = Path(tf.name)
    try:
        subprocess.run(
            ["git", "bundle", "create", str(bundle_path), "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        )
        return bundle_path.read_bytes()
    finally:
        bundle_path.unlink(missing_ok=True)


@app.local_entrypoint()
def prepare_cpu(dump_path: str = "/tmp/qwen3_inspect.txt") -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bundle = _make_local_bundle(repo_root)
    res = prepare_cpu_remote.remote(bundle)
    Path(dump_path).write_text(res["inspect_out"], encoding="utf-8")
    sys.stdout.write(f"[prepare_cpu] sha={res['head_sha'][:12]} cost={res['cost']} wrote {dump_path}\n")


@app.local_entrypoint()
def test_cpu(
    tests: str = "tests/cpu/conventions/",
    format_check: str = "",
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bundle = _make_local_bundle(repo_root)
    paths = [t.strip() for t in tests.split(",") if t.strip()]
    fmt_paths = [p.strip() for p in format_check.split(",") if p.strip()] or None
    res = test_cpu_remote.remote(bundle, paths, fmt_paths)
    sys.stdout.write(f"[test_cpu] sha={res['head_sha'][:12]} cost={res['cost']} PASSED\n")


@app.local_entrypoint()
def verify_gpu(script: str = "", gpu_tests: str = "") -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bundle = _make_local_bundle(repo_root)
    src = Path(script).read_text(encoding="utf-8") if script else ""
    test_list = [t.strip() for t in gpu_tests.split(",") if t.strip()] or None
    res = verify_gpu_remote.remote(bundle, src, test_list)
    sys.stdout.write(f"[verify_gpu] sha={res['head_sha'][:12]} cost={res['cost']}\n")


@app.local_entrypoint()
def preview_gpu(
    points: str = "all",
    run_name: str = "preview1",
    out_dir: str = "/tmp/opt_hf_sft_preview",
    mode: str = "preview",
    repeats: int = 1,
) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    bundle = _make_local_bundle(repo_root)
    res = preview_gpu_remote.remote(bundle, points=points, run_name=run_name, mode=mode, repeats=repeats)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res["result"], indent=2), encoding="utf-8")
    (out / "report.txt").write_text(res["report"], encoding="utf-8")
    (out / "cost.json").write_text(json.dumps(res["cost"], indent=2), encoding="utf-8")
    sys.stdout.write(res["report"] + "\n")
    sys.stdout.write(f"[preview_gpu] mode={mode} sha={res['head_sha'][:12]} cost={res['cost']} saved to {out}\n")
