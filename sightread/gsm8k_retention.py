"""Supplementary ScoreLens text check. Run from the submitted Halo repository root.

    python sightread/gsm8k_retention.py --out retention.json

Use Halo blackwell-1.3.1 on one B200. No training or benchmark edits. A clean run
fetches public revisions. Optional cache directories must contain the same files.
The default is three paired greedy evaluations of one trained adapter. The metric
is numeric answer accuracy on the fixed first 100 GSM8K main test items. No
conclusion about other capabilities or independent training seeds follows.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

BASE = "meta-models/Muse-Glimmer-30B"
BASE_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER = "pranavkarra/scorelens-olimpic-30b-lora"
ADAPTER_REV = "c93fe3e956b2689747c57c11345999c2914c5192"
DATASET = "openai/gsm8k"
DATA_REV = "740312add88f781978c0658806c59bc2815b9866"
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
SEEDS = (42, 43, 44)
SIDES = ("base", "adapter")
PINS = {
  "adapter": {
    "adapter_config.json": [
      1326,
      "682fdd2f20ee5c7d9df9bd19dec5f51e375300f036fc6fb727b93a45c7a34e68"
    ],
    "adapter_model.safetensors": [
      770617520,
      "5ce3ac1fc6c71fd4667fb296b5df124c9e618d367ad1f85cb1d85c683e175fed"
    ]
  },
  "base": {
    "chat_template.jinja": [
      10621,
      "6e2d6302b04857dd1f43cdfff79bfc23832802e7"
    ],
    "config.json": [
      5109,
      "190826dc834c13c86b8dc68e775a888a852d7c34"
    ],
    "generation_config.json": [
      202,
      "b69a50a4239f42707d54a479e0143b8ee56c8bcc"
    ],
    "model-00001-of-00002.safetensors": [
      49950112952,
      "8eef61530e1283642c77ce2e6721feb5c6f348fa055c00e90f2844a136372694"
    ],
    "model-00002-of-00002.safetensors": [
      9603322320,
      "b58cc2144ba1ba1af4420f67f4ca3ced7f09298510b80464cc75018a0be14381"
    ],
    "model.safetensors.index.json": [
      132674,
      "00b257ef0c8bce1b001a6266f6b1f66f4fe16a6b"
    ],
    "processor_config.json": [
      1084,
      "ec9a07be13ea1dadf7395131871753b13f406c26"
    ],
    "tokenizer.json": [
      28129897,
      "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
    ],
    "tokenizer_config.json": [
      79936,
      "fe7f0bb90fb0d0288e3a505974ae0e4baf1d3e61"
    ]
  },
  "source": {
    "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja": "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56",
    "sightread/__init__.py": "3981e19e843861bd225cd33b2c3d555bcfc7d457273f4847bb8baf527b118473",
    "sightread/eval_omr.py": "bbd6154cfcc452e0c72f0e4d4b911949c68ee6d79d13350ee7ac7c0384f7afc9",
    "sightread/eval_regressions.py": "f0c23cab9dfdf6058a0f12dc71201d926d4d6ae6aeff878ba67c75879c92f064",
    "sightread/preprocess.py": "25092b4c94898c8e5c71dcd09ccb441572628e70fb2744c9189c72f2ae7f0b77",
    "sightread/prompts.py": "ad46ff2331576a0d1d917ae7556e5d05343245b35f586dc729138feb8c2d253c",
    "sightread/verifier.py": "c3e8db1b1d130579986e54f08f622b0f49c9ddba51973d150b63be68a0a1ce23"
  },
  "test_parquet": "main/test-00000-of-00001.parquet",
  "test_sha256": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
}


def require(cond, message):
    if not cond:
        raise ValueError(message)


def digest(path, git=False):
    size = path.stat().st_size
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as f:
        while block := f.read(8 * 1024**2):
            h.update(block)
    return h.hexdigest()


def verify_source(root):
    for name, sha in PINS["source"].items():
        require(digest(root / name) == sha, "Source mismatch in " + name)


def checked_model(which, repo, revision, source, dest):
    """Limit the loader to the files pinned in this script. Never execute remote code."""
    from huggingface_hub import hf_hub_download
    dest.mkdir()
    for name, (size, expected) in PINS[which].items():
        src = source / name if source else None
        if not src or not src.is_file():
            if source and size > 5_000_000:
                raise ValueError("Missing large file in supplied cache")
            src = Path(hf_hub_download(repo, name, revision=revision, token=False))
        require(src.stat().st_size == size, "Model file size mismatch")
        require(digest(src, git=len(expected) == 40) == expected, "Model file checksum mismatch")
        (dest / name).symlink_to(src.resolve(strict=True))


def verify_selection():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    f = Path(hf_hub_download(DATASET, PINS["test_parquet"], repo_type="dataset",
                            revision=DATA_REV, token=False))
    require(digest(f) == PINS["test_sha256"], "GSM8K file mismatch")
    cols = ["question", "answer"]
    exact = pq.read_table(f, columns=cols).slice(0, 100).to_pylist()
    selected = load_dataset(DATASET, "main", revision=DATA_REV, split="test[:100]")
    require(len(exact) == len(selected) == 100, "Wrong sample size")
    for i, row in enumerate(exact):
        require(all(row[k] == selected[i][k] and row[k] for k in cols), "Test selection mismatch")


def score(root, weights, side, seed):
    import torch
    from transformers import set_seed
    from sightread import eval_regressions as ev
    from sightread.eval_omr import _load_hf_model_and_processor
    require(ev.PINNED_REGRESSION_REVISIONS[DATASET] == DATA_REV, "Mismatched data revision")
    set_seed(seed)
    # Same neutral template, user channel, greedy generation, and numeric parser.
    base = str(weights / "base")
    adapter = str(weights / "adapter") if side == "adapter" else None
    require(side in SIDES, "Unknown model")
    model, proc = _load_hf_model_and_processor(base, root / TEMPLATE,
                                              adapter_path=adapter, merge_adapter=True)
    require(not model.training and model.dtype == torch.bfloat16, "Unexpected precision or mode")
    result = ev.run_gsm8k_100(model, proc, n_samples=100, batch_size=25, max_new_tokens=384)
    # Only the aggregate escapes this function.
    n, hits, acc = result["n"], result["correct"], result["accuracy"]
    require(n == 100 and type(hits) is int and 0 <= hits <= n and acc == hits / n,
            "Invalid aggregate")
    return dict(n=n, correct=hits, accuracy=acc)


def summary(rows):
    require([r["seed"] for r in rows] == list(SEEDS), "Incomplete paired repeats")
    values = {}
    for side in SIDES:
        for r in rows:
            m = r[side]
            require(set(m) == {"n", "correct", "accuracy"} and m["n"] == 100
                    and type(m["correct"]) is int and 0 <= m["correct"] <= m["n"]
                    and m["accuracy"] == m["correct"] / 100, "Invalid measurement")
        values[side] = round(sum(r[side]["correct"] for r in rows) / 300, 8)
    difference = sum(r["adapter"]["correct"] - r["base"]["correct"] for r in rows)
    values["change_percentage_points"] = round(difference / len(rows), 6)
    return values


def save(out, data):
    temp = out.with_name(out.name + ".pending")
    with temp.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temp.replace(out)


def run(args):
    root = Path.cwd()
    verify_source(root)
    if args.check:
        print("Verified submitted source pins.")
        return
    out = args.out.absolute()
    require(not out.exists() and not out.is_symlink() and not out.with_name(out.name + ".pending").exists(),
            "Select a new output file")
    sys.path.insert(0, str(root))
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")
    started = time.monotonic()
    report = dict(schema="scorelens-gsm8k-v1", status="started", base=BASE, base_revision=BASE_REV,
                  adapter=ADAPTER, adapter_revision=ADAPTER_REV, dataset=DATASET, revision=DATA_REV,
                  selection="main test[:100]", test_parquet_sha256=PINS["test_sha256"],
                  harness_sha256=digest(Path(__file__)), source_sha256=PINS["source"],
                  metric="numeric answer accuracy", neutral_prompt=True, greedy=True, batch_size=25,
                  max_new_tokens=384, precision="bfloat16", planned_seeds=list(SEEDS), pairs=[])
    save(out, report)
    with tempfile.TemporaryDirectory(prefix="scorelens-retention-") as d:
        weights = Path(d)
        import torch
        require(torch.cuda.device_count() == 1 and "B200" in torch.cuda.get_device_name(0),
                "One visible B200 is required")
        report["gpu"] = torch.cuda.get_device_name(0)
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            verify_selection()
            checked_model("base", BASE, BASE_REV, args.base_dir, weights / "base")
            checked_model("adapter", ADAPTER, ADAPTER_REV, args.adapter_dir, weights / "adapter")
        report["status"] = "inputs_verified"
        save(out, report)
        print("Verified data, order, model weights and source pins.", flush=True)
        for seed in SEEDS:
            pair = {"seed": seed}
            report["pairs"].append(pair)
            for side in SIDES:
                with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
                    pair[side] = score(root, weights, side, seed)
                gc.collect()
                torch.cuda.empty_cache()
                report.update(status="partial", elapsed_seconds=round(time.monotonic() - started, 3))
                save(out, report)
                print(seed, side, pair[side]["correct"], "of 100", flush=True)
    report.update(status="complete", means=summary(report["pairs"]),
                  elapsed_seconds=round(time.monotonic() - started, 3))
    save(out, report)
    print(json.dumps(report["means"], allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("retention.json"))
    parser.add_argument("--check", action="store_true")
    run(parser.parse_args())
