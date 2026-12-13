"""Anonymous, hash-checked reproduction on one stock Halo Hopper image.

This file imports only the standard library before verifying the source and pins.
Fresh training and all evaluation use the original measured entry points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PIN = HERE / "release.json"
SOURCE = json.loads((HERE / "source.json").read_text())
CFG = json.loads((WORK / "band_study/settings.json").read_text())
DATA = json.loads((WORK / "band_study/digests.json").read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path, obj):
    with path.open("x") as f:
        f.write(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def source_check(halo):
    checks = SOURCE["source_sha256"]
    if SOURCE["halo"] != CFG["commit"]:
        raise ValueError("Base revision mismatch")
    for name, h in checks.items():
        if sha(WORK / name) != h:
            raise ValueError(f"Unexpected study source: {name}")
    files = sorted((halo / "halo").rglob("*.py"))
    lines = "".join(f"{p.relative_to(halo).as_posix()} {sha(p)}\n" for p in files)
    if hashlib.sha256(lines.encode()).hexdigest() != SOURCE["halo_digest"]:
        raise ValueError(f"Use the stock Halo source at {SOURCE['halo']}, or supply --halo-root")
    return {
        "halo": SOURCE["halo"],
        "halo_files_checked": len(files),
        "study_files_checked": len(checks),
        "source_inventory": sha(HERE / "source.json"),
    }


def pins():
    if not PIN.is_file():
        raise ValueError("Public release pins are absent. No anonymous release has been prepared.")
    lock = json.loads(PIN.read_text())
    if lock.get("source_inventory") != sha(HERE / "source.json"):
        raise ValueError("Source pins do not match these files")
    for name in ("adapter", "dataset"):
        entry = lock[name]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", entry["repo"]) or not re.fullmatch(
            "[0-9a-f]{40}", entry["revision"]
        ):
            raise ValueError("Use an immutable public repository revision")
    if set(lock["adapter"]["files"]) != {"adapter_config.json", "adapter_model.safetensors"}:
        raise ValueError("Wrong adapter file inventory")
    if any(not re.fullmatch("[0-9a-f]{64}", v) for v in lock["adapter"]["files"].values()):
        raise ValueError("Invalid adapter digest")
    return lock


def stage_file(spec, filename, digest, kind, dest):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(spec["repo"], filename, revision=spec["revision"], repo_type=kind, token=False))
    if sha(path) != digest:
        raise ValueError(f"Public checksum mismatch: {filename}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
    if sha(dest) != digest:
        raise OSError(f"Staged checksum mismatch: {filename}")


def stage(lock, out, splits, needs_adapter):
    from huggingface_hub import snapshot_download

    # Certificate of a complete offline cache, including root metadata. The stock
    # Halo loader checks all root files when huggingface_hub 2.5.0 is offline.
    model = Path(snapshot_download(CFG["model"], revision=CFG["revision"], token=False))
    if sha(model / "model.safetensors") != CFG["weights_sha256"]:
        raise ValueError("Gemma weights differ from the frozen base")
    snapshot_download(
        CFG["model"], revision=CFG["revision"], token=False, local_files_only=True, ignore_patterns=["*/*"]
    )
    for split in splits:
        name = f"{split}.parquet"
        stage_file(lock["dataset"], "data/" + name, DATA["files"][name], "dataset", out / "data" / name)
    if needs_adapter:
        for name, digest in lock["adapter"]["files"].items():
            stage_file(lock["adapter"], name, digest, "model", out / "adapter" / name)
    record(
        out / "staged.json",
        {
            "base_revision": CFG["revision"],
            "weights_sha256": CFG["weights_sha256"],
            "dataset_splits": list(splits),
            "adapter_downloaded": needs_adapter,
            "pins": lock,
        },
    )


def run_worker(args):
    from band_study.evaluate import evaluate
    from band_study.replay import verify

    out = args.out
    data = out / "data"
    model = CFG["model"] if args.model == "base" else out / "adapter"
    if args.action == "score":
        metrics = evaluate(data, out / "score", model, args.seed)
        print(json.dumps(metrics, indent=2))
    elif args.action == "pair":
        root = out / "evaluation"
        root.mkdir()
        for seed in CFG["seeds"]:
            for name in ("base", "adapter", "control"):
                evaluate(
                    data,
                    root / f"{seed}-{name}",
                    CFG["model"] if name == "base" else out / "adapter",
                    seed,
                    shuffled=name == "control",
                )
        summary = verify(data, root, pilot=False)
        record(root / "summary.json", summary)
        print(json.dumps(summary, indent=2))
    elif args.action == "regression":
        from retention import run

        run(out / "adapter", out / "retention.json")
    else:
        raise ValueError("Invalid worker mode")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=["source", "fetch", "score", "pair", "train", "retrain-eval", "regression"]
    )
    ap.add_argument("--halo-root", type=Path, default=WORK, help="Stock Halo checkout, if separate")
    ap.add_argument("--out", type=Path, help="New output directory")
    ap.add_argument("--model", choices=["base", "adapter"])
    ap.add_argument("--seed", type=int, choices=CFG["seeds"])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.halo_root = args.halo_root.resolve()
    info = source_check(args.halo_root)
    if args.action == "source":
        print(json.dumps(info, indent=2))
        return
    if args.out is None:
        ap.error("--out is required")
    if args.action == "score":
        if args.model is None or args.seed is None:
            ap.error("score requires both --model and --seed")
    elif args.model is not None or args.seed is not None:
        ap.error("--model and --seed apply to a single score only")
    args.out = args.out.resolve()
    if args.worker:
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise ValueError("Worker requires a fully staged offline cache")
        run_worker(args)
        return
    if args.out.exists():
        raise ValueError("Use a fresh output directory")
    lock = pins()
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True)
    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_ENDPOINT",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        HF_HOME=str(out / "cache"),
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        HALO_TORCH_NUM_THREADS="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
    )
    splits = {
        "fetch": ["train", "validation", "test"],
        "train": ["train", "validation"],
        "retrain-eval": ["train", "validation", "test"],
        "score": ["test"],
        "pair": ["test"],
        "regression": [],
    }[args.action]
    need_adapter = args.action in {"fetch", "pair", "regression"} or args.model == "adapter"
    stage(lock, out, splits, need_adapter)
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(args.halo_root), str(WORK))),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )

    def invoke(*parts):
        subprocess.run([sys.executable, "-u", *map(str, parts)], env=env, cwd=WORK, check=True)

    if args.action in {"train", "retrain-eval", "fetch"}:
        invoke("-m", "band_study.preflight", "--data", out / "data", "--require-halo", "--all")
    if args.action in {"train", "retrain-eval"}:
        invoke("-m", "band_study.train", "--data", out / "data", "--out", out / "training")
        if args.action == "retrain-eval":
            invoke(
                "-m",
                "band_study.evaluate",
                "--data",
                out / "data",
                "--paired",
                out / "training",
                "--out",
                out / "evaluation",
            )
    elif args.action != "fetch":
        extra = ["--seed", args.seed, "--model", args.model] if args.action == "score" else []
        invoke(HERE / "public.py", args.action, "--halo-root", args.halo_root, "--out", out, "--worker", *extra)
    record(out / "complete.json", {"action": args.action, "duration_seconds": time.monotonic() - start, **info})


if __name__ == "__main__":
    main()
