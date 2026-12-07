"""Standalone Modal CPU-to-B200 preparation and SFT handoff workflow for the Halo opt-hf submission.

Demonstrates right-sized Modal compute economics:
  1. Verifies every container imports the submitted Halo checkout (not the base image copy) via SHA-256 file digests.
  2. Benchmarks CPU-only dataset preparation over pinned FineWeb-Edu (100k rows, Qwen/Qwen3-4B-Instruct-2507) across
     elastic 4-, 8-, and 16-core containers with explicit cold vs warm startup, stage timings, peak RSS, and billed
     cost per billion input tokens.
  3. Publishes checksummed packed Arrow datasets (`train/`, `metadata.json`, `manifest_sha256.json`) to a shared Modal
     Volume (`halo-runs`).
  4. Hands off the Volume artifact directly into a short NVIDIA B200 Halo SFT LoRA run (`scripts/training/sft.py`),
     verifying checksums before GPU allocation and measuring time-to-first-training-batch with zero runtime tokenization.

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/modal/opt_hf_modal_app.py
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import selectors
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

logger = logging.getLogger(__name__)

# Published Modal baseline per-second rates (https://modal.com/pricing):
#   CPU: $0.0000131 / physical core-sec ($0.04716 / core-hr)
#   RAM: $0.00000222 / GiB-sec ($0.007992 / GiB-hr)
#   B200 GPU: $0.002081 / GPU-sec ($7.49 / GPU-hr; current Modal list rate, up from $0.001736 baseline)
MODAL_USD_PER_CORE_SEC = 0.0000131
MODAL_USD_PER_GIB_SEC = 0.00000222
MODAL_USD_PER_B200_SEC = 0.002081

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
SAMPLE_FILE_SHA256 = "6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf"
PREP_CONFIG_REL = "scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml"
DEFAULT_SAMPLE_VOL_PATH = "/mnt/halo/ref-data/data/samples/HuggingFaceFW--fineweb-edu-87f09149ef47-100000.parquet"
WORKFLOW_VOL_ROOT = "/mnt/halo/modal-workflow-opt-hf"
VERIFIED_REL_FILES = (
    "halo/data/preprocessed/text_tokenization.py",
    "halo/data/preprocessed/bfd_packing.py",
    "halo/data/preprocessed/gigatoken_bulk.py",
    "halo/data/preprocessed/prepare_dataset_tool.py",
    "halo/data/preprocessed/preparation.py",
    "halo/data/preprocessed/tokenization.py",
    "halo/model_loading/tokenizer_backend.py",
    "halo/env.py",
)

REMOTE_REPO = "/workspace/halo-submission"
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(REMOTE_REPO)

app = modal.App("halo-opt-hf-modal-workflow")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HALO_DATA_ROOT": "/mnt/halo",
            "PYTHONPATH": REMOTE_REPO,
            "TRITON_CACHE_DIR": "/tmp/triton-cache",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-cache",
        }
    )
)
if modal.is_local():
    image = image.add_local_dir(
        str(REPO_ROOT),
        remote_path=REMOTE_REPO,
        copy=False,
        ignore=[
            ".git",
            ".venv",
            "__pycache__",
            "*.pyc",
            "competition/artifacts",
            "competition/writeup",
            "checkpoints",
            ".pytest_cache",
            ".ruff_cache",
        ],
    )

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

# Per-container process state to distinguish cold container boot (call 0) from warm reuse (call >= 1).
_CONTAINER_CALL_COUNT = 0
_CONTAINER_BOOT_TS = time.time()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _local_checkout_digests(root: Path) -> dict[str, str]:
    return {rel: _sha256_file(root / rel) for rel in VERIFIED_REL_FILES}


def _verify_submitted_checkout(expected_digests: dict[str, str]) -> dict[str, Any]:
    """Ensure Python imports Halo from REMOTE_REPO (both in-process and in child subprocesses) with matching SHA-256."""
    remote_root = Path(REMOTE_REPO).resolve()
    if not (remote_root / VERIFIED_REL_FILES[0]).is_file():
        raise FileNotFoundError(f"Submitted checkout missing expected file under {remote_root}")

    # Move REMOTE_REPO strictly to sys.path[0] (ahead of image site-packages) and clear any cached base-image halo import.
    sys.path = [str(remote_root), *[p for p in sys.path if p != str(remote_root)]]
    for name in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]:
        del sys.modules[name]
    importlib.invalidate_caches()

    mod = importlib.import_module("halo.data.preprocessed.text_tokenization")
    mod_file = str(Path(mod.__file__).resolve())
    expected_prefix = str(remote_root)
    if not mod_file.startswith(expected_prefix):
        raise RuntimeError(
            f"Imported Halo from {mod_file} instead of submitted checkout under {expected_prefix}; "
            "container would measure stock Halo 1.3.0 instead of the submission."
        )

    # Also verify child subprocess import resolution (identical to prepare_dataset.py and sft.py).
    child_env = {**os.environ, "PYTHONPATH": str(remote_root)}
    child_file = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import pathlib, halo.data.preprocessed.text_tokenization as m; print(pathlib.Path(m.__file__).resolve())",
        ],
        cwd=str(remote_root),
        env=child_env,
        text=True,
    ).strip()
    if not child_file.startswith(expected_prefix):
        raise RuntimeError(f"Child subprocess imported Halo from {child_file} instead of {expected_prefix}.")

    actual_digests = _local_checkout_digests(remote_root)
    if actual_digests != expected_digests:
        raise RuntimeError(f"Checkout digest mismatch:\n  expected={expected_digests}\n  actual={actual_digests}")
    return {
        "imported_module_file": mod_file,
        "subprocess_module_file": child_file,
        "verified_digests": actual_digests,
        "cpu_affinity": len(os.sched_getaffinity(0)),
        "os_cpu_count": os.cpu_count(),
    }


def _ensure_sample_parquet(sample_path: Path) -> tuple[Path, float]:
    """Locate cached 100k FineWeb-Edu Parquet on the Modal Volume, or build it once via the pinned reference kit."""
    t0 = time.perf_counter()
    volume.reload()
    if sample_path.exists():
        actual_sha = _sha256_file(sample_path)
        if actual_sha != SAMPLE_FILE_SHA256:
            raise ValueError(
                f"Cached FineWeb-Edu Parquet digest mismatch at {sample_path}: expected {SAMPLE_FILE_SHA256}, got {actual_sha}"
            )
        return sample_path, round(time.perf_counter() - t0, 4)

    ref_root = Path("/mnt/halo/ref-data")
    ref_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            f"{REMOTE_REPO}/scripts/benchmarks/reference/compare.py",
            "data",
            "qwen3-4b-data-processing-cpu16",
            f"--root={ref_root}",
        ],
        cwd=REMOTE_REPO,
        check=True,
    )
    volume.commit()
    if not sample_path.exists():
        raise FileNotFoundError(f"Expected FineWeb-Edu sample at {sample_path} after reference data build.")
    return sample_path, round(time.perf_counter() - t0, 4)


def _compute_dataset_manifest(dataset_dir: Path) -> dict[str, Any]:
    """Compute file-level SHA-256 checksums and exact packed token/row stats for a baked dataset."""
    from datasets import load_from_disk  # noqa: PLC0415

    train_ds = load_from_disk(str(dataset_dir / "train"))
    tbl = train_ds.data.table.combine_chunks()
    input_ids_col = tbl.column("input_ids").combine_chunks()
    total_tokens = int(len(input_ids_col.values))

    table_hash = hashlib.sha256()
    for col_name in tbl.column_names:
        col = tbl.column(col_name).combine_chunks()
        table_hash.update(col_name.encode())
        table_hash.update(str(col.type).encode())
        for buf in col.buffers():
            if buf is not None:
                table_hash.update(memoryview(buf))

    files: dict[str, dict[str, Any]] = {}
    for p in sorted(dataset_dir.rglob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            rel = str(p.relative_to(dataset_dir))
            files[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}

    manifest = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "packed_rows": int(len(train_ds)),
        "total_tokens": total_tokens,
        "arrow_schema": str(tbl.schema.remove_metadata()),
        "table_sha256": table_hash.hexdigest(),
        "files": files,
    }
    (dataset_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _verify_dataset_manifest(dataset_dir: Path) -> dict[str, Any]:
    """Verify every file listed in manifest_sha256.json before launching GPU training."""
    manifest_path = dataset_dir / "manifest_sha256.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing checksum manifest at {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    for rel, info in manifest["files"].items():
        target = dataset_dir / rel
        if not target.exists():
            raise FileNotFoundError(f"Missing artifact file listed in manifest: {target}")
        actual = _sha256_file(target)
        if actual != info["sha256"]:
            raise ValueError(f"Checksum mismatch for {target}: expected {info['sha256']}, got {actual}")
    return manifest


def _parse_prepare_stage_seconds(stderr_text: str) -> dict[str, float]:
    """Extract load, tokenize+pack, and save durations from prepare_dataset.py INFO timestamps."""
    ts_re = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})\s+INFO\s+(.*)$")
    marks: dict[str, float] = {}
    for line in stderr_text.splitlines():
        m = ts_re.match(line.strip())
        if not m:
            continue
        dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f").replace(tzinfo=UTC)
        t = dt.timestamp()
        msg = m.group(2)
        if "Loading tokenizer from" in msg and "load_start" not in marks:
            marks["load_start"] = t
        elif "Tokenizing and packing train split" in msg and "bake_start" not in marks:
            marks["bake_start"] = t
        elif "[tokenizing and packing train] Main (rank 0) completed" in msg:
            marks["bake_end"] = t
        elif "Preprocessing Complete" in msg:
            marks["save_end"] = t
    out: dict[str, float] = {}
    if "load_start" in marks and "bake_start" in marks:
        out["load_s"] = round(max(0.0, marks["bake_start"] - marks["load_start"]), 4)
    if "bake_start" in marks and "bake_end" in marks:
        out["tokenize_pack_s"] = round(max(0.0, marks["bake_end"] - marks["bake_start"]), 4)
    if "bake_end" in marks and "save_end" in marks:
        out["write_s"] = round(max(0.0, marks["save_end"] - marks["bake_end"]), 4)
    if "load_start" in marks and "save_end" in marks:
        out["inside_bake_s"] = round(max(0.0, marks["save_end"] - marks["load_start"]), 4)
    return out


def _execute_cpu_bake(
    *,
    cores: int,
    memory_gib: int,
    backend_mode: str,
    publish_subdir: str,
    expected_digests: dict[str, str],
    caller_submit_ts: float,
    publish_to_volume: bool,
) -> dict[str, Any]:
    global _CONTAINER_CALL_COUNT
    enter_ts = time.time()
    call_idx = _CONTAINER_CALL_COUNT
    _CONTAINER_CALL_COUNT += 1
    warmth = "cold" if call_idx == 0 else "warm"
    submit_to_enter_s = round(max(0.0, enter_ts - caller_submit_ts), 4)

    t_container_start = time.perf_counter()
    checkout_info = _verify_submitted_checkout(expected_digests)
    sample_path, fetch_stage_s = _ensure_sample_parquet(Path(DEFAULT_SAMPLE_VOL_PATH))

    # Stage Parquet onto local container NVMe so every core count measures pure CPU scaling, not network FS jitter.
    t_copy0 = time.perf_counter()
    local_sample = Path("/tmp/modal-wf-fineweb-100k.parquet")
    if not local_sample.exists():
        shutil.copy2(sample_path, local_sample)
    local_copy_s = round(time.perf_counter() - t_copy0, 4)

    local_out = Path(f"/tmp/modal-wf-out-{publish_subdir}")
    if local_out.exists():
        shutil.rmtree(local_out)

    env = os.environ.copy()
    env["PYTHONPATH"] = REMOTE_REPO
    env["HALO_DATASET_NUM_PROC"] = str(cores)
    env.pop("HALO_BULK_GIGATOKEN", None)
    if backend_mode == "bulk_gigatoken":
        env["HALO_BULK_GIGATOKEN"] = "1"
    elif backend_mode != "pure_hf":
        raise ValueError(f"Unsupported backend_mode={backend_mode!r}")

    cmd = [
        sys.executable,
        f"{REMOTE_REPO}/scripts/before_training/prepare_dataset.py",
        f"{REMOTE_REPO}/{PREP_CONFIG_REL}",
        f"--input={local_sample}",
        f"--output={local_out}",
        f"--model_name_or_path={MODEL_ID}",
        "--overwrite=true",
    ]
    t_bake0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    # Drain pipes before wait4 so a verbose run never deadlocks on pipe buffers, then collect child rusage.
    sel = selectors.DefaultSelector()
    if proc.stdout is None or proc.stderr is None:
        raise RuntimeError("Subprocess pipes were not attached for prepare_dataset.py.")
    sel.register(proc.stdout, selectors.EVENT_READ, stdout_chunks)
    sel.register(proc.stderr, selectors.EVENT_READ, stderr_chunks)
    while sel.get_map():
        for key, _ in sel.select():
            chunk = key.fileobj.read(65536)
            if not chunk:
                sel.unregister(key.fileobj)
            else:
                key.data.append(chunk)
    _, status, rusage = os.wait4(proc.pid, 0)
    bake_wall_s = round(time.perf_counter() - t_bake0, 4)
    rc = os.waitstatus_to_exitcode(status)
    stderr_text = "".join(stderr_chunks)
    if rc != 0:
        raise RuntimeError(f"prepare_dataset.py failed ({rc}):\n{stderr_text[-3000:]}")

    peak_rss_kb = int(rusage.ru_maxrss)
    stages = _parse_prepare_stage_seconds(stderr_text)

    t_pub0 = time.perf_counter()
    manifest = _compute_dataset_manifest(local_out)
    vol_dest = Path(WORKFLOW_VOL_ROOT) / publish_subdir
    if publish_to_volume:
        vol_dest.parent.mkdir(parents=True, exist_ok=True)
        if vol_dest.exists():
            shutil.rmtree(vol_dest)
        shutil.copytree(local_out, vol_dest)
        volume.commit()
    publish_commit_s = round(time.perf_counter() - t_pub0, 4)

    container_active_s = round(time.perf_counter() - t_container_start, 4)
    rate_usd_per_sec = cores * MODAL_USD_PER_CORE_SEC + memory_gib * MODAL_USD_PER_GIB_SEC
    billed_bake_usd = bake_wall_s * rate_usd_per_sec
    billed_container_usd = container_active_s * rate_usd_per_sec
    total_tokens = manifest["total_tokens"]
    usd_per_1b_tokens_bake = billed_bake_usd * (1_000_000_000.0 / total_tokens)
    usd_per_1b_tokens_e2e = billed_container_usd * (1_000_000_000.0 / total_tokens)
    inside_s = stages.get("inside_bake_s", bake_wall_s)
    usd_per_1b_tokens_inside = (inside_s * rate_usd_per_sec) * (1_000_000_000.0 / total_tokens)

    return {
        "cores": cores,
        "memory_gib": memory_gib,
        "backend_mode": backend_mode,
        "warmth": warmth,
        "container_call_index": call_idx,
        "submit_to_enter_s": submit_to_enter_s,
        "volume_reload_s": fetch_stage_s,
        "local_stage_copy_s": local_copy_s,
        "bake_wall_s": bake_wall_s,
        "stages": stages,
        "publish_commit_s": publish_commit_s,
        "container_active_s": container_active_s,
        "peak_rss_mb": round(peak_rss_kb / 1024.0, 1),
        "packed_rows": manifest["packed_rows"],
        "total_tokens": total_tokens,
        "tokens_per_sec_bake_wall": round(total_tokens / bake_wall_s, 1),
        "tokens_per_sec_inside_bake": round(total_tokens / inside_s, 1) if inside_s > 0 else 0.0,
        "table_sha256": manifest["table_sha256"],
        "volume_artifact_path": str(vol_dest) if publish_to_volume else "",
        "rate_usd_per_sec": round(rate_usd_per_sec, 8),
        "rate_usd_per_hr": round(rate_usd_per_sec * 3600.0, 4),
        "billed_bake_usd": round(billed_bake_usd, 6),
        "billed_container_usd": round(billed_container_usd, 6),
        "usd_per_1b_tokens_inside_bake": round(usd_per_1b_tokens_inside, 4),
        "usd_per_1b_tokens_bake_wall": round(usd_per_1b_tokens_bake, 4),
        "usd_per_1b_tokens_container_e2e": round(usd_per_1b_tokens_e2e, 4),
        "checkout_verified": checkout_info,
    }


@app.function(image=image, cpu=(4.0, 4.0), memory=16384, volumes={"/mnt/halo": volume}, timeout=20 * 60)
def bake_cpu4(
    backend_mode: str,
    publish_subdir: str,
    expected_digests: dict[str, str],
    caller_submit_ts: float,
    publish_to_volume: bool = False,
) -> dict[str, Any]:
    return _execute_cpu_bake(
        cores=4,
        memory_gib=16,
        backend_mode=backend_mode,
        publish_subdir=publish_subdir,
        expected_digests=expected_digests,
        caller_submit_ts=caller_submit_ts,
        publish_to_volume=publish_to_volume,
    )


@app.function(image=image, cpu=(8.0, 8.0), memory=32768, volumes={"/mnt/halo": volume}, timeout=20 * 60)
def bake_cpu8(
    backend_mode: str,
    publish_subdir: str,
    expected_digests: dict[str, str],
    caller_submit_ts: float,
    publish_to_volume: bool = False,
) -> dict[str, Any]:
    return _execute_cpu_bake(
        cores=8,
        memory_gib=32,
        backend_mode=backend_mode,
        publish_subdir=publish_subdir,
        expected_digests=expected_digests,
        caller_submit_ts=caller_submit_ts,
        publish_to_volume=publish_to_volume,
    )


@app.function(image=image, cpu=(16.0, 16.0), memory=32768, volumes={"/mnt/halo": volume}, timeout=20 * 60)
def bake_cpu16(
    backend_mode: str,
    publish_subdir: str,
    expected_digests: dict[str, str],
    caller_submit_ts: float,
    publish_to_volume: bool = True,
) -> dict[str, Any]:
    return _execute_cpu_bake(
        cores=16,
        memory_gib=32,
        backend_mode=backend_mode,
        publish_subdir=publish_subdir,
        expected_digests=expected_digests,
        caller_submit_ts=caller_submit_ts,
        publish_to_volume=publish_to_volume,
    )


@app.function(
    image=image,
    gpu="B200",
    cpu=(8.0, 8.0),
    memory=65536,
    volumes={"/mnt/halo": volume},
    timeout=25 * 60,
)
def train_b200_handoff(
    volume_artifact_path: str,
    expected_table_sha256: str,
    expected_digests: dict[str, str],
    caller_submit_ts: float,
    max_steps: int = 5,
) -> dict[str, Any]:
    """Mount the Volume's checksummed packed dataset on a B200 and run a short Halo SFT LoRA job."""
    enter_ts = time.time()
    submit_to_enter_s = round(max(0.0, enter_ts - caller_submit_ts), 4)
    t_start = time.perf_counter()

    checkout_info = _verify_submitted_checkout(expected_digests)

    t_vol0 = time.perf_counter()
    volume.reload()
    dataset_dir = Path(volume_artifact_path)
    manifest = _verify_dataset_manifest(dataset_dir)
    if manifest["table_sha256"] != expected_table_sha256:
        raise ValueError(
            f"Volume dataset table_sha256 mismatch: expected {expected_table_sha256}, got {manifest['table_sha256']}"
        )
    verify_manifest_s = round(time.perf_counter() - t_vol0, 4)

    # Copy baked Arrow artifact to local NVMe for fast mmap reads during B200 training.
    local_ds = Path("/tmp/modal-wf-b200-dataset")
    if local_ds.exists():
        shutil.rmtree(local_ds)
    t_stage0 = time.perf_counter()
    shutil.copytree(dataset_dir, local_ds)
    stage_dataset_s = round(time.perf_counter() - t_stage0, 4)

    cfg_path = Path("/tmp/modal-wf-b200-sft.yaml")
    out_dir = Path("/tmp/modal-wf-b200-ckpt")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cfg_yaml = f"""# Ephemeral B200 SFT handoff config consuming pre-baked FineWeb-Edu packed dataset.
model_name_or_path: {MODEL_ID}
dataset: {local_ds}
train_on_completions_only: false
use_peft: true
lora_r: 32
lora_alpha: 64
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
per_device_train_batch_size: 2
gradient_accumulation_steps: 2
max_steps: {max_steps}
learning_rate: 1.0e-04
lr_scheduler_type: cosine
warmup_steps: 1
max_length: 4096
packing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
output_dir: {out_dir}
eval_strategy: "no"
save_strategy: "no"
logging_steps: 1
logging_first_step: true
disable_tqdm: true
report_to: none
dataloader_num_workers: 2
seed: 42
"""
    cfg_path.write_text(cfg_yaml)

    env = os.environ.copy()
    env["PYTHONPATH"] = REMOTE_REPO
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    t_sft0 = time.perf_counter()
    first_step_ts: float | None = None
    step_logs: list[dict[str, Any]] = []
    combined_lines: list[str] = []

    proc = subprocess.Popen(
        [sys.executable, f"{REMOTE_REPO}/scripts/training/sft.py", str(cfg_path)],
        cwd=REMOTE_REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if proc.stdout is None:
        raise RuntimeError("Subprocess stdout was not attached for sft.py.")
    loss_re = re.compile(r"""['"]loss['"]\s*[:=]\s*['"]?([0-9eE.+-]+)['"]?""")
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\n")
        combined_lines.append(line)
        m = loss_re.search(line)
        if m:
            now = time.perf_counter()
            if first_step_ts is None:
                first_step_ts = now
            step_logs.append(
                {
                    "step": len(step_logs) + 1,
                    "loss": float(m.group(1)),
                    "elapsed_from_sft_launch_s": round(now - t_sft0, 4),
                }
            )
    rc = proc.wait()
    sft_wall_s = round(time.perf_counter() - t_sft0, 4)
    if rc != 0:
        raise RuntimeError(f"B200 SFT handoff failed (rc={rc}):\n" + "\n".join(combined_lines[-80:]))

    gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    container_active_s = round(time.perf_counter() - t_start, 4)
    rate_usd_per_sec = MODAL_USD_PER_B200_SEC + 8 * MODAL_USD_PER_CORE_SEC + 64 * MODAL_USD_PER_GIB_SEC
    billed_usd = container_active_s * rate_usd_per_sec
    skipped_tok = any(
        "detected pre-processed dataset" in ln.lower() or "pre-processed" in ln.lower() for ln in combined_lines
    )

    return {
        "gpu_name": gpu_name,
        "submit_to_enter_s": submit_to_enter_s,
        "verify_manifest_s": verify_manifest_s,
        "stage_dataset_s": stage_dataset_s,
        "time_to_first_training_batch_s": round(first_step_ts - t_sft0, 4) if first_step_ts is not None else None,
        "sft_wall_s": sft_wall_s,
        "container_active_s": container_active_s,
        "max_steps": max_steps,
        "tokens_trained": max_steps * 2 * 2 * 4096,
        "step_logs": step_logs,
        "zero_runtime_tokenization_detected": skipped_tok,
        "rate_usd_per_sec": round(rate_usd_per_sec, 8),
        "rate_usd_per_hr": round(rate_usd_per_sec * 3600.0, 4),
        "billed_usd": round(billed_usd, 6),
        "dataset_table_sha256": manifest["table_sha256"],
        "checkout_verified": checkout_info,
    }


@app.local_entrypoint()
def main(
    output_json: str = "modal_workflow_ledger.json",
    run_sft_handoff: bool = True,
    sft_only: bool = False,
    max_steps: int = 5,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    expected_digests = _local_checkout_digests(REPO_ROOT)
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    logger.info("Verified local checkout SHA: %s", git_sha)
    logger.info("Pinned image: %s", HALO_IMAGE)

    out_path = Path(output_json).resolve()
    if sft_only:
        existing = json.loads(out_path.read_text())
        canonical_sha = existing["canonical_table_sha256"]
        published_path = next(
            r["volume_artifact_path"] for r in existing["cpu_scaling_runs"] if r["volume_artifact_path"]
        )
        logger.info("Refreshing NVIDIA B200 SFT handoff (%d steps) from %s...", max_steps, published_path)
        sft_res = train_b200_handoff.remote(
            volume_artifact_path=published_path,
            expected_table_sha256=canonical_sha,
            expected_digests=expected_digests,
            caller_submit_ts=time.time(),
            max_steps=max_steps,
        )
        logger.info(
            "  B200 (%s): verify=%ss TTFB=%ss sft_wall=%ss losses=%s billed=$%s",
            sft_res["gpu_name"],
            sft_res["verify_manifest_s"],
            sft_res["time_to_first_training_batch_s"],
            sft_res["sft_wall_s"],
            [s["loss"] for s in sft_res["step_logs"]],
            sft_res["billed_usd"],
        )
        existing["b200_sft_handoff"] = sft_res
        existing["workflow_total_billed_usd"] = round(
            sum(r["billed_container_usd"] for r in existing["cpu_scaling_runs"]) + sft_res["billed_usd"], 6
        )
        out_path.write_text(json.dumps(existing, indent=2) + "\n")
        logger.info("Updated Modal workflow ledger at %s", out_path)
        return

    cpu_runs: list[dict[str, Any]] = []

    # 1. Elastic CPU scaling at 4, 8, and 16 cores (cold + warm per tier) using verified bulk gigatoken.
    #    Publish from the cost-optimal 4-core tier (warm) so downstream B200 SFT consumes the cheapest CPU artifact.
    tiers = [
        (4, bake_cpu4, True),
        (8, bake_cpu8, False),
        (16, bake_cpu16, False),
    ]
    for cores, fn, publish in tiers:
        for pass_idx, label in enumerate(("cold", "warm")):
            should_publish = publish and (pass_idx == 1)
            logger.info("Running CPU-%d (%s, bulk_gigatoken, publish=%s)...", cores, label, should_publish)
            res = fn.remote(
                backend_mode="bulk_gigatoken",
                publish_subdir=f"prepared-cpu{cores}",
                expected_digests=expected_digests,
                caller_submit_ts=time.time(),
                publish_to_volume=should_publish,
            )
            cpu_runs.append(res)
            logger.info(
                "  warmth=%s submit->enter=%ss bake_wall=%ss inside=%ss rss=%sMB $/1B(inside)=$%s $/1B(wall)=$%s sha=%s",
                res["warmth"],
                res["submit_to_enter_s"],
                res["bake_wall_s"],
                res["stages"].get("inside_bake_s"),
                res["peak_rss_mb"],
                res["usd_per_1b_tokens_inside_bake"],
                res["usd_per_1b_tokens_bake_wall"],
                res["table_sha256"][:12],
            )

    # 2. Default pure-HF comparison on the warm 16-CPU container for apples-to-apples Modal cost attribution.
    logger.info("Running CPU-16 (warm, pure_hf default) for Modal cost comparison...")
    pure_hf_res = bake_cpu16.remote(
        backend_mode="pure_hf",
        publish_subdir="prepared-cpu16-pure-hf",
        expected_digests=expected_digests,
        caller_submit_ts=time.time(),
        publish_to_volume=False,
    )
    cpu_runs.append(pure_hf_res)
    logger.info(
        "  pure_hf warmth=%s bake_wall=%ss inside=%ss rss=%sMB $/1B(wall)=$%s sha=%s",
        pure_hf_res["warmth"],
        pure_hf_res["bake_wall_s"],
        pure_hf_res["stages"].get("inside_bake_s"),
        pure_hf_res["peak_rss_mb"],
        pure_hf_res["usd_per_1b_tokens_bake_wall"],
        pure_hf_res["table_sha256"][:12],
    )

    # Verify every CPU tier and both backends emitted the exact same packed Arrow table SHA-256.
    shas = {r["table_sha256"] for r in cpu_runs}
    if len(shas) != 1:
        raise RuntimeError(f"Packed dataset SHA-256 diverged across CPU tiers/backends: {shas}")
    canonical_sha = next(iter(shas))
    published_path = next(r["volume_artifact_path"] for r in cpu_runs if r["volume_artifact_path"])
    logger.info("All %d CPU runs matched bit-exact table_sha256=%s", len(cpu_runs), canonical_sha)
    logger.info("Published checksummed Volume artifact: %s", published_path)

    # 3. Hand off the Volume artifact directly into an NVIDIA B200 Halo SFT run.
    sft_res: dict[str, Any] | None = None
    if run_sft_handoff:
        logger.info("Launching NVIDIA B200 SFT handoff (%d steps) from %s...", max_steps, published_path)
        sft_res = train_b200_handoff.remote(
            volume_artifact_path=published_path,
            expected_table_sha256=canonical_sha,
            expected_digests=expected_digests,
            caller_submit_ts=time.time(),
            max_steps=max_steps,
        )
        logger.info(
            "  B200 (%s): verify=%ss TTFB=%ss sft_wall=%ss losses=%s billed=$%s",
            sft_res["gpu_name"],
            sft_res["verify_manifest_s"],
            sft_res["time_to_first_training_batch_s"],
            sft_res["sft_wall_s"],
            [s["loss"] for s in sft_res["step_logs"]],
            sft_res["billed_usd"],
        )

    ledger = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_sha,
        "halo_image": HALO_IMAGE,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "pricing_rates_usd_per_sec": {
            "cpu_core": MODAL_USD_PER_CORE_SEC,
            "memory_gib": MODAL_USD_PER_GIB_SEC,
            "b200_gpu": MODAL_USD_PER_B200_SEC,
            "source": "https://modal.com/pricing",
        },
        "canonical_table_sha256": canonical_sha,
        "cpu_scaling_runs": cpu_runs,
        "b200_sft_handoff": sft_res,
        "workflow_total_billed_usd": round(
            sum(r["billed_container_usd"] for r in cpu_runs) + (sft_res["billed_usd"] if sft_res else 0.0), 6
        ),
    }

    out_path = Path(output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(ledger, indent=2) + "\n")
    logger.info("Wrote Modal workflow ledger to %s", out_path)
