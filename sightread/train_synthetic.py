"""Recreate the training input and call stock Halo SFT. Run with python -m sightread.train_synthetic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from datasets import load_dataset, load_from_disk
from huggingface_hub import snapshot_download
import yaml

DATA = "pranavkarra/scorelens-olimpic-synthetic"
REV = "335e403390a284c6c5e9d0814b9158a2a2e6aaa8"
MANIFEST = "1435afa51b346db5d73e79992bb0bd51a9b4e6f1d46f11919aeed01dbb86cccb"
ROOT = Path(__file__).resolve().parent.parent
TRAINER = Path("scripts/training/sft.py")
TEMPLATE = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(folder, src):
    if src is None:
        src = Path(snapshot_download(DATA, repo_type="dataset", revision=REV, token=False,
                                     allow_patterns=["manifest.json", "data/*.parquet"]))
    manifest = src / "manifest.json"
    if sha(manifest) != MANIFEST:
        raise ValueError("Dataset manifest changed")
    expected = json.loads(manifest.read_text())
    for name, value in expected["sha256"].items():
        if sha(src / name) != value:
            raise ValueError(f"Data mismatch in {name}")
    files = {s: [str(src / f) for f in sorted(expected["sha256"]) if f.startswith(f"data/{s}-")]
             for s in ("train", "test")}
    data = load_dataset("parquet", data_files=files, cache_dir=str(folder / "cache"))
    arrow = folder / "arrow"
    data.save_to_disk(str(arrow))
    restored = load_from_disk(str(arrow))
    if {s: len(rows) for s, rows in restored.items()} != {"train": 7500, "test": 160}:
        raise ValueError("Unexpected dataset split")
    for rows in restored.values():
        for row in (rows[0], rows[-1]):
            if len(row["images"]) != 1 or row["images"][0].width < 1 or row["messages"][-1]["role"] != "assistant":
                raise ValueError("Invalid example")
    cfg = yaml.safe_load((ROOT / "sightread/configs/scorelens_synthetic.yaml").read_text())
    if cfg["dataset"] != [DATA]:
        raise ValueError("Unexpected dataset ID")
    cfg["dataset"] = [str(arrow)]
    mounted = folder / "mounted.yaml"
    mounted.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return mounted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/scorelens-synthetic"))
    parser.add_argument("--data", type=Path, help="Optional previously downloaded dataset snapshot")
    parser.add_argument("--prepare-only", action="store_true", help="Validate inputs and set up Arrow without a GPU")
    args = parser.parse_args()
    if sha(ROOT / TRAINER) != "77ce469efdbdd446fb1e58dd77cf4c66588f73695d74aa0f7275aabb32b64165":
        raise ValueError("Stock Halo 1.3.1 trainer required")
    if sha(ROOT / TEMPLATE) != "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56":
        raise ValueError("Unexpected prompt template")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    mounted = prepare(folder, args.data)
    cmd = [sys.executable, str(TRAINER), str(mounted), f"--output_dir={folder / 'train'}", "--report_to=none"]
    print("Launch", cmd, flush=True)
    if not args.prepare_only:
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   TOKENIZERS_PARALLELISM="false", CUDA_DEVICE_MAX_CONNECTIONS="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)


if __name__ == "__main__":
    main()
