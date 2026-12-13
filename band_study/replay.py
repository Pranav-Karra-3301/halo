"""CPU result replay. No generation and no access to the old model or its scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from band_study.data import CFG, DIGESTS, load
from band_study.evaluate import assignment
from band_study.score import score, summarize


def verify(data, out, pilot):
    split = "validation" if pilot else "test"
    refs = load(data, split).to_pylist()
    names = ["base", "adapter", "control"]
    seeds = CFG["seeds"][:1] if pilot else CFG["seeds"]
    metrics = {name: [] for name in names}
    records = []
    adapter_hashes = set()
    hardwares = set()
    for seed in seeds:
        for name in names:
            root = out / f"{seed}-{name}"
            meta = json.loads((root / "metrics.json").read_text())
            guessed = [json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()]
            order = assignment(len(refs), seed, name == "control")
            expected = {
                "model": "base" if name == "base" else "adapter",
                "revision": CFG["revision"],
                "dataset_sha256": DIGESTS["files"][split + ".parquet"],
                "seed": seed,
                "split": split,
                "generation": CFG["generation"],
                "n": len(refs),
                "shuffled": name == "control",
            }
            for key, value in expected.items():
                if meta[key] != value:
                    raise ValueError(f"{seed} {name} mismatch in {key}")
            if name != "base":
                adapter_hashes.add(meta["adapter_sha256"])
            elif meta["adapter_sha256"] is not None:
                raise ValueError("Base loaded an adapter")
            hardwares.add(meta["hardware"])
            checked = []
            for r, pred, j in zip(refs, guessed, order, strict=True):
                if r["id"] != pred["id"] or r["patch"] != pred["patch"] or refs[j]["id"] != pred["input_id"]:
                    raise ValueError("Identity mismatch")
                calculated = score(r["abc"], pred["output"])
                if calculated != pred["metrics"]:
                    raise ValueError("Per-item score mismatch")
                checked.append(calculated)
            if summarize(checked) != meta["metrics"]:
                raise ValueError("Score mismatch")
            for patch in sorted({r["patch"] for r in refs}):
                group = [metric for r, metric in zip(refs, checked, strict=True) if r["patch"] == patch]
                if summarize(group) != meta["by_patch"][patch]:
                    raise ValueError("Subgroup score mismatch")
            records.append(meta)
            metrics[name].append(checked)
    if len(adapter_hashes) != 1 or None in adapter_hashes or len(hardwares) != 1:
        raise ValueError("Mixed measurements")
    # Cluster by composition, averaging repeat seeds inside each clip before resampling.
    rng = np.random.default_rng(1701)
    sample = rng.integers(0, len(refs), size=(10000, len(refs)))
    total = {name: summarize([m for run in vals for m in run]) for name, vals in metrics.items()}
    paired = {}
    for metric in ("note_f1", "note_offset_f1", "instrument_f1"):
        arrays = {
            name: np.asarray([[r[metric] for r in run] for run in vals]).mean(axis=0)
            for name, vals in metrics.items()
        }
        for against in ("base", "control"):
            delta = arrays["adapter"] - arrays[against]
            paired[f"{metric}_vs_{against}"] = {
                "mean": float(delta.mean()),
                "ci95": np.quantile(delta[sample].mean(axis=1), [0.025, 0.975]).tolist(),
            }
    return {
        "pilot": pilot,
        "n_compositions": len(refs),
        "repeats": len(seeds),
        "mean_by_condition": total,
        "paired": paired,
        "records": records,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pilot", action="store_true")
    opts = ap.parse_args()
    print(json.dumps(verify(opts.data, opts.out, opts.pilot), indent=2))
