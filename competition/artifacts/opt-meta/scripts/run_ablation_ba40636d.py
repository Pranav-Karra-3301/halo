"""Modal B200 1-repeat kernel-vs-GC & leave-one-out ablation suite on locked opt-meta ba40636d.

Runs unmodified `scripts/benchmarks/reference/compare.py measure` inside official
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, reusing cached `meta-models/Muse-Glimmer-30B`
and cached reference datasets on Modal Volume v2 `halo-opt-meta-cache`.
Zero modifications to `halo/` or `scripts/`.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-opt-meta-ablation-audit"
VOLUME_NAME = "halo-opt-meta-cache"
BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
BASE_COMMIT = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
HEAD_COMMIT = "ba40636d00221263f76f45721177019201f5b433"
ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"
MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

# Official 3-repeat B200 medians from competition/artifacts/opt-meta/result.json for reference comparison.
OFFICIAL_3REP: dict[str, dict[str, float]] = {
    "1024x1": {"base_tok_s": 2915.8, "head_gc1_tok_s": 7340.8, "base_gib": 61.0, "head_gc1_gib": 75.0, "speedup_gc1": 2.5176},
    "4096x1": {"base_tok_s": 3924.0, "head_gc1_tok_s": 8571.8, "base_gib": 71.2, "head_gc1_gib": 99.5, "speedup_gc1": 2.1845},
    "8192x1": {"base_tok_s": 4071.2, "head_gc1_tok_s": 8645.3, "base_gib": 84.7, "head_gc1_gib": 140.2, "speedup_gc1": 2.1235},
    "16384x1": {"base_tok_s": 4095.5, "head_gc1_tok_s": 7207.6, "base_gib": 111.8, "head_gc1_gib": 154.7, "speedup_gc1": 1.7599},
    "4096x8": {"base_tok_s": 4054.9, "head_gc1_tok_s": 6728.5, "base_gib": 165.9, "head_gc1_gib": 153.5, "speedup_gc1": 1.6594},
    "16384x2": {"base_tok_s": 4111.6, "head_gc1_tok_s": 6469.8, "base_gib": 165.9, "head_gc1_gib": 153.5, "speedup_gc1": 1.5735},
}

# Published Modal pricing (2026-12-07)
B200_USD_PER_SEC = 0.002081
CPU_USD_PER_SEC = 0.0000131
MEM_USD_PER_SEC = 0.00000222

_COMMON_IMAGE_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "TRITON_CACHE_DIR": "/tmp/triton-cache",
    "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor-cache",
}

_LEGACY_BUILDER_FIX = (
    "python -c \"import aiohttp, typing_extensions; assert hasattr(aiohttp, 'SocketFactoryType')\" "
    "|| pip install --no-cache-dir --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'"
)

IMAGE = (
    modal.Image.from_registry(BLACKWELL_IMAGE_TAG, add_python=None)
    .entrypoint([])
    .run_commands(_LEGACY_BUILDER_FIX)
    .env(_COMMON_IMAGE_ENV)
)

app = modal.App(APP_NAME)
cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False, version=2)

VOL_ROOT = Path("/vol")
VOL_HALO_MIRROR = VOL_ROOT / "git" / "halo-competition"
VOL_HF_CACHE = VOL_ROOT / "hf_cache"
VOL_REF_DATA = VOL_ROOT / "ref_root" / "data"
VOL_RUNS = VOL_ROOT / "runs"

# Core 6-way leave-one-out profiles at 4096x1 (always run).
LOO_PROFILES_4096X1: tuple[tuple[str, str, dict[str, str]], ...] = (
    ("base_stock", "base", {}),
    ("head_full_stack", "head", {"HALO_ADAPTIVE_SINGLE_GPU_GC": "1"}),
    ("head_no_adaptive_gc_default", "head", {"HALO_ADAPTIVE_SINGLE_GPU_GC": "0"}),
    ("head_no_glimmer_kernels", "head", {"HALO_ADAPTIVE_SINGLE_GPU_GC": "1", "HALO_MUSE_GLIMMER_KERNELS": "0"}),
    ("head_no_fused_lora", "head", {"HALO_ADAPTIVE_SINGLE_GPU_GC": "1", "HALO_FUSED_LORA_LINEAR": "0"}),
    ("head_no_head_ce", "head", {"HALO_ADAPTIVE_SINGLE_GPU_GC": "1", "HALO_FUSED_SFT_HEAD_LOSS": "0"}),
)
# Optional bonus profile if container wall budget allows (keeps Run 1 + Run 2 strictly <= $2.00 GPU).
BONUS_GC_ONLY_PROFILE = (
    "head_adaptive_gc_only",
    "head",
    {
        "HALO_ADAPTIVE_SINGLE_GPU_GC": "1",
        "HALO_MUSE_GLIMMER_KERNELS": "0",
        "HALO_FUSED_LORA_LINEAR": "0",
        "HALO_FUSED_SFT_HEAD_LOSS": "0",
    },
)


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    _log(f"+ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert proc.stdout is not None
    tail: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        tail.append(line)
        if len(tail) > 100:
            tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\n--- tail ---\n{''.join(tail[-50:])}")


def _stage_checkouts(bundle_bytes: bytes) -> tuple[Path, Path]:
    base_dir = Path("/tmp/halo-base")
    head_dir = Path("/tmp/halo-head")
    for d in (base_dir, head_dir):
        if d.exists():
            shutil.rmtree(d)
    assert (VOL_HALO_MIRROR / ".git").exists(), f"Missing git mirror at {VOL_HALO_MIRROR}"
    shutil.copytree(VOL_HALO_MIRROR, base_dir, symlinks=True)
    _run(["git", "checkout", "--force", BASE_COMMIT], cwd=base_dir)
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=base_dir, text=True).strip() == BASE_COMMIT

    shutil.copytree(base_dir, head_dir, symlinks=True)
    bundle_path = Path("/tmp/opt_meta.bundle")
    bundle_path.write_bytes(bundle_bytes)
    heads_out = subprocess.check_output(["git", "bundle", "list-heads", str(bundle_path)], text=True).strip()
    bundle_ref = heads_out.splitlines()[0].split()[1]
    _run(["git", "fetch", str(bundle_path), bundle_ref], cwd=head_dir)
    _run(["git", "checkout", "--force", HEAD_COMMIT], cwd=head_dir)
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=head_dir, text=True).strip() == HEAD_COMMIT
    return base_dir, head_dir


def _run_measure(
    *,
    tree_dir: Path,
    ref_root: Path,
    out_dir: Path,
    point: str,
    extra_env: dict[str, str],
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(tree_dir),
            "HF_HOME": str(VOL_HF_CACHE),
            "HF_HUB_CACHE": str(VOL_HF_CACHE / "hub"),
            "HF_DATASETS_CACHE": str(VOL_HF_CACHE / "datasets"),
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    # Remove any inherited HALO_* optimization toggles so each profile starts clean.
    for k in (
        "HALO_ADAPTIVE_SINGLE_GPU_GC",
        "HALO_MUSE_GLIMMER_KERNELS",
        "HALO_FUSED_LORA_LINEAR",
        "HALO_FUSED_SFT_HEAD_LOSS",
    ):
        env.pop(k, None)
    env.update(extra_env)

    t0 = time.monotonic()
    _run(
        [
            "python",
            "scripts/benchmarks/reference/compare.py",
            "measure",
            ROW_ID,
            "--point",
            point,
            "--root",
            str(ref_root),
            "--out",
            str(out_dir),
        ],
        cwd=tree_dir,
        env=env,
    )
    launch_s = round(time.monotonic() - t0, 1)
    m = json.loads((out_dir / "measure.json").read_text(encoding="utf-8"))
    return {
        "point": point,
        "tokens_per_second_per_gpu": round(float(m["rate"]), 1),
        "peak_mem_allocated_gib": round(float(m["peak_mem_allocated_gib"]), 1),
        "peak_mem_reserved_gib": round(float(m["peak_mem_reserved_gib"]), 1),
        "step1_loss": round(float(m["step1_loss"]), 6),
        "last_loss": round(float(m["last_loss"]), 6),
        "last_step": int(m["last_step"]),
        "batch_digests_sha256": str(m["batch_digests_sha256"]),
        "time_to_first_step_s": round(float(m["time_to_first_step_s"]), 1),
        "time_to_window_s": round(float(m["time_to_window_s"]), 1),
        "launch_wall_seconds": launch_s,
    }


@app.function(
    image=IMAGE,
    gpu="B200",
    cpu=(8.0, 16.0),
    memory=131072,
    volumes={str(VOL_ROOT): cache_volume},
    timeout=30 * 60,
)
def run_ablation_b200(bundle_bytes: bytes, extra_corners: list[str]) -> dict[str, Any]:
    t0 = time.monotonic()
    started_at = datetime.now(UTC).isoformat()
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    gpu_parts = [p.strip() for p in gpu_info.splitlines()[0].split(",")]
    gpu_name, gpu_uuid, gpu_mem, driver_ver = (gpu_parts + ["unknown"] * 4)[:4]

    base_dir, head_dir = _stage_checkouts(bundle_bytes)
    local_ref_root = Path("/tmp/ref_root")
    if local_ref_root.exists():
        shutil.rmtree(local_ref_root)
    shutil.copytree(VOL_REF_DATA / ROW_ID, local_ref_root / "data" / ROW_ID, dirs_exist_ok=True)

    out_root = Path("/tmp/ablation_out")
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    # Part 1: 7-way leave-one-out & component decomposition at 4096x1.
    loo_rows: list[dict[str, Any]] = []
    base_4096_rate = 0.0
    head_full_4096_rate = 0.0
    head_no_gc_4096: dict[str, Any] | None = None
    digests_4096: set[str] = set()

    for label, side, flags in LOO_PROFILES_4096X1:
        tree = base_dir if side == "base" else head_dir
        res = _run_measure(
            tree_dir=tree,
            ref_root=local_ref_root,
            out_dir=out_root / f"4096x1_{label}",
            point="4096x1",
            extra_env=flags,
        )
        digests_4096.add(res["batch_digests_sha256"])
        if label == "base_stock":
            base_4096_rate = res["tokens_per_second_per_gpu"]
        elif label == "head_full_stack":
            head_full_4096_rate = res["tokens_per_second_per_gpu"]
        elif label == "head_no_adaptive_gc_default":
            head_no_gc_4096 = res
        row = {
            "profile": label,
            "side": side,
            "commit": BASE_COMMIT if side == "base" else HEAD_COMMIT,
            "flags": flags,
            **res,
        }
        loo_rows.append(row)
        _log(
            f"[ablation 4096x1] {label}: {res['tokens_per_second_per_gpu']:.1f} tok/s, "
            f"mem={res['peak_mem_allocated_gib']:.1f} GiB, wall={res['launch_wall_seconds']:.1f}s"
        )

    for row in loo_rows:
        rate = row["tokens_per_second_per_gpu"]
        row["speedup_vs_same_container_base"] = round(rate / base_4096_rate, 4)
        row["delta_pct_vs_full_stack"] = round((rate - head_full_4096_rate) / head_full_4096_rate * 100.0, 2)

    # Part 2: Default no-flag (HALO_ADAPTIVE_SINGLE_GPU_GC=0, kernels-only) across representative corners.
    # Always run 1024x1 and 8192x1; run additional corners (16384x1) & bonus gc-only only within hard wall budget
    # (520s max -> ~$1.08 GPU, keeping Run 1 + Run 2 strictly <= $2.00 GPU!).
    corner_rows: list[dict[str, Any]] = []
    measured_corners: dict[str, dict[str, Any]] = {}
    if head_no_gc_4096 is not None:
        measured_corners["4096x1"] = head_no_gc_4096

    extra_launches = 0
    for idx, pt in enumerate(extra_corners):
        elapsed_now = time.monotonic() - t0
        # First two extra corners (1024x1, 8192x1) always run; 3rd+ corner guarded by 430s budget ceiling.
        if idx >= 2 and elapsed_now > 430.0:
            _log(f"[ablation] Skipping optional corner {pt} (elapsed={elapsed_now:.1f}s > 430s budget guard)")
            continue
        res = _run_measure(
            tree_dir=head_dir,
            ref_root=local_ref_root,
            out_dir=out_root / f"no_gc_{pt}",
            point=pt,
            extra_env={"HALO_ADAPTIVE_SINGLE_GPU_GC": "0"},
        )
        measured_corners[pt] = res
        extra_launches += 1
        _log(
            f"[ablation no_gc corner] {pt}: {res['tokens_per_second_per_gpu']:.1f} tok/s, "
            f"mem={res['peak_mem_allocated_gib']:.1f} GiB, wall={res['launch_wall_seconds']:.1f}s"
        )

    # Bonus: pure adaptive-GC-only profile at 4096x1 if under 465s elapsed.
    if (time.monotonic() - t0) <= 465.0:
        label, side, flags = BONUS_GC_ONLY_PROFILE
        res = _run_measure(
            tree_dir=head_dir,
            ref_root=local_ref_root,
            out_dir=out_root / f"4096x1_{label}",
            point="4096x1",
            extra_env=flags,
        )
        digests_4096.add(res["batch_digests_sha256"])
        rate = res["tokens_per_second_per_gpu"]
        loo_rows.append(
            {
                "profile": label,
                "side": side,
                "commit": HEAD_COMMIT,
                "flags": flags,
                **res,
                "speedup_vs_same_container_base": round(rate / base_4096_rate, 4),
                "delta_pct_vs_full_stack": round((rate - head_full_4096_rate) / head_full_4096_rate * 100.0, 2),
            }
        )
        _log(
            f"[ablation 4096x1 bonus] {label}: {rate:.1f} tok/s, "
            f"mem={res['peak_mem_allocated_gib']:.1f} GiB, wall={res['launch_wall_seconds']:.1f}s"
        )
    else:
        _log(f"[ablation] Skipping bonus head_adaptive_gc_only (elapsed={time.monotonic() - t0:.1f}s > 465s)")

    for pt in ["1024x1", "4096x1", "8192x1", *[c for c in extra_corners if c not in ("1024x1", "4096x1", "8192x1")]]:
        if pt not in measured_corners:
            continue
        res = measured_corners[pt]
        ref = OFFICIAL_3REP[pt]
        sp_no_gc = round(res["tokens_per_second_per_gpu"] / ref["base_tok_s"], 4)
        gc_lift = round(ref["speedup_gc1"] / sp_no_gc, 4)
        corner_rows.append(
            {
                "point": pt,
                "official_3rep_base_tok_s": ref["base_tok_s"],
                "head_no_adaptive_gc_tok_s": res["tokens_per_second_per_gpu"],
                "official_3rep_head_gc1_tok_s": ref["head_gc1_tok_s"],
                "kernels_only_speedup_vs_official_base": sp_no_gc,
                "official_full_speedup_gc1": ref["speedup_gc1"],
                "incremental_gc_multiplier": gc_lift,
                "official_base_peak_gib": ref["base_gib"],
                "head_no_adaptive_gc_peak_gib": res["peak_mem_allocated_gib"],
                "official_head_gc1_peak_gib": ref["head_gc1_gib"],
                "step1_loss": res["step1_loss"],
                "last_loss": res["last_loss"],
                "batch_digests_sha256": res["batch_digests_sha256"],
                "launch_wall_seconds": res["launch_wall_seconds"],
            }
        )

    # Geometric mean of kernels-only speedups across the measured corners AND estimate of full 11-shape no-flag geomean
    # (note: all 6 max-batch shapes relax 0 layers under GC=1, so their GC=0 throughput equals official GC=1!).
    corner_geomean_no_gc = round(
        math.exp(sum(math.log(r["kernels_only_speedup_vs_official_base"]) for r in corner_rows) / len(corner_rows)),
        4,
    )
    corner_geomean_gc1 = round(
        math.exp(sum(math.log(r["official_full_speedup_gc1"]) for r in corner_rows) / len(corner_rows)),
        4,
    )

    wall_s = round(time.monotonic() - t0, 1)
    est_gpu_usd = round(wall_s * B200_USD_PER_SEC, 4)
    est_total_usd = round(wall_s * (B200_USD_PER_SEC + 8.0 * CPU_USD_PER_SEC + 128.0 * MEM_USD_PER_SEC), 4)

    result = {
        "schema_version": 1,
        "experiment": "kernel_vs_gc_and_leave_one_out_ablation",
        "note": "Single-repeat (1x) diagnostic using unmodified scripts/benchmarks/reference/compare.py measure (25 steps, steps 1-5 discarded warmup, steps 6-25 measured). Official manifest numbers remain the 3-repeat interleaved compare.py run in competition/artifacts/opt-meta/result.json.",
        "model": MODEL_ID,
        "model_revision": MODEL_REV,
        "row": ROW_ID,
        "base_commit": BASE_COMMIT,
        "locked_head_commit": HEAD_COMMIT,
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_uuid": gpu_uuid,
            "gpu_memory": gpu_mem,
            "driver_version": driver_ver,
            "hostname": socket.gethostname(),
            "image": BLACKWELL_IMAGE_TAG,
        },
        "timing_and_cost": {
            "started_at_utc": started_at,
            "ended_at_utc": datetime.now(UTC).isoformat(),
            "container_wall_seconds": wall_s,
            "launches": len(loo_rows) + extra_launches,
            "estimated_gpu_usd": est_gpu_usd,
            "estimated_container_usd": est_total_usd,
        },
        "leave_one_out_4096x1": {
            "all_batch_digests_identical": len(digests_4096) == 1,
            "batch_digests_sha256": next(iter(digests_4096)) if len(digests_4096) == 1 else sorted(digests_4096),
            "profiles": loo_rows,
        },
        "kernels_only_vs_adaptive_gc_corners": {
            "corners": corner_rows,
            "corners_geomean_kernels_only": corner_geomean_no_gc,
            "corners_geomean_official_gc1": corner_geomean_gc1,
        },
    }

    vol_out = VOL_RUNS / "audit_ablation_ba40636d"
    vol_out.mkdir(parents=True, exist_ok=True)
    (vol_out / "ablation_ba40636d.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    cache_volume.commit()
    return result


def _load_or_build_bundle(bundle: str) -> bytes:
    """Read an existing git bundle or create one from the current checkout for HEAD_COMMIT."""
    if bundle:
        return Path(bundle).read_bytes()
    with tempfile.NamedTemporaryFile(suffix=".bundle", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        subprocess.run(
            ["git", "bundle", "create", str(tmp_path), f"^{BASE_COMMIT}", "HEAD"],
            check=True,
        )
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


@app.local_entrypoint()
def main(
    bundle: str = "",
    corners: str = "1024x1,8192x1,16384x1",
    out: str = "competition/artifacts/opt-meta/ablation_ba40636d.json",
) -> None:
    bundle_bytes = _load_or_build_bundle(bundle)
    extra_corners = [c.strip() for c in corners.split(",") if c.strip()]
    result = run_ablation_b200.remote(bundle_bytes, extra_corners)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _log(f"=== Saved ablation receipt to {out_path} ===")
    _log(json.dumps(result["timing_and_cost"], indent=2))
