"""Supplement to the 32-system result. Run from the submission root on a fresh output path."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

MODEL = "meta-models/Muse-Glimmer-30B"
BASE = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER = "pranavkarra/scorelens-olimpic-30b-lora"
REVISION = "c93fe3e956b2689747c57c11345999c2914c5192"
FILES = {
    "adapter_config.json": "682fdd2f20ee5c7d9df9bd19dec5f51e375300f036fc6fb727b93a45c7a34e68",
    "adapter_model.safetensors": "5ce3ac1fc6c71fd4667fb296b5df124c9e618d367ad1f85cb1d85c683e175fed",
}
IDS = Path("sightread/reproduce_32_ids.json")
GOLD = "d0dde930cd712c226e34b9515d487eac51502832632deed5badd6088029d43ec"
SEEDS = (42, 43, 44)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(2**22), b""):
            h.update(block)
    return h.hexdigest()


def adapter():
    from huggingface_hub import hf_hub_download
    paths = set()
    for name, expected in FILES.items():
        path = Path(hf_hub_download(ADAPTER, name, revision=REVISION, token=False))
        if digest(path) != expected:
            raise ValueError(f"Adapter mismatch in {name}")
        paths.add(path.parent)
    if len(paths) != 1:
        raise ValueError("Adapter files must share a directory")
    return paths.pop()


def command(output, seed, path=None):
    args = [sys.executable, "-m", "sightread.eval_omr", "--model", MODEL, "--base-revision", BASE,
            "--eval-dataset", "zzsi/olimpic", "--split", "test", "--filter-source", "scanned",
            "--sample-ids-file", str(IDS), "--prompt-mode", "zero_shot_lmx", "--force-user-channel", "always",
            "--batch-size", "16", "--max-new-tokens", "1536", "--temperature", "0.0", "--seed", str(seed)]
    if path is not None:
        args += ["--adapter", str(path), "--merge-adapter"]
    return args + ["--out-json", str(output)]


def validate(output, seed, path):
    info = json.loads(output.read_text())
    required = {"model_path": MODEL, "base_revision": BASE, "adapter_path": str(path) if path else None,
                "merge_adapter": path is not None, "backend": "hf", "prompt_mode": "zero_shot_lmx",
                "force_user_channel": True, "n_evaluated": 32}
    if any(info[k] != v for k, v in required.items()):
        raise ValueError("Wrong model or prompt settings")
    if info["decoding"] != dict(do_sample=False, temperature=0.0, max_new_tokens=1536, batch_size=16, seed=seed):
        raise ValueError("Wrong decoding settings")
    predictions = output.parent / info["predictions_jsonl"]
    rows = sorted([json.loads(l) for l in predictions.read_text().splitlines()], key=lambda r: r["idx"])
    labels = [(r["score_id"], r["page_system"], r["gt_lmx"]) for r in rows]
    if [r["idx"] for r in rows] != list(range(32)) or any(r["fingerprint"] != info["fingerprint"] for r in rows):
        raise ValueError("Missing or mixed results")
    if hashlib.sha256(json.dumps(labels, separators=(",", ":")).encode()).hexdigest() != GOLD:
        raise ValueError("Check the pinned labels and order")
    f1 = statistics.fmean(r["metrics"]["note_event_f1"] for r in rows)
    if not 0 <= f1 <= 1 or abs(f1 - info["metrics"]["note_event_f1"]) > 0.000051:
        raise ValueError("Unexpected F1")
    return f1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=False)
    path = adapter()
    totals = {"base": [], "tuned": []}
    for seed in SEEDS:
        folder = root / str(seed)
        folder.mkdir()
        for side, weights in (("base", None), ("tuned", path)):
            output = folder / f"{side}_32.json"
            print(f"Starting {seed} {side}", flush=True)
            subprocess.run(command(output, seed, weights), check=True)
            score = validate(output, seed, weights)
            totals[side].append(score)
            print(f"Checked {seed} {side} F1 {score}", flush=True)
    means = {side: statistics.fmean(scores) for side, scores in totals.items()}
    (root / "means.json").write_text(json.dumps(means, indent=2) + "\n")
    print(json.dumps(means), flush=True)


if __name__ == "__main__":
    main()
