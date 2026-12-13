"""Unit checks on validation fixtures, without model weights or holdout access."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from band_study.data import CFG, DIGESTS, load
from band_study.evaluate import assignment
from band_study.replay import verify
from band_study.score import match, score, summarize
from gemma_scribe.abc_codec import NoteEvent


def check(root):
    sample = {"Piano": [NoteEvent(0, 0.25, 61), NoteEvent(0.5, 0.75, 62)]}
    assert match(sample, sample) == 2
    assert match(sample, {"Guitar": sample["Piano"]}) == 0
    assert match(sample, {"Piano": [NoteEvent(0.051, 0.25, 61)]}) == 0
    assert match(sample, {"Piano": [NoteEvent(0.05, 0.25, 61)]}) == 1
    assert match(sample, {"Piano": [NoteEvent(0, 0.4, 61)]}, check_duration=True) == 0
    assert match(sample, {"Piano": [NoteEvent(0, 0.4, 61), NoteEvent(0, 0.25, 61)]}) == 1
    assert match(sample, {"Piano": [NoteEvent(0, 0.25, 60)]}) == 0
    assert match(sample, {"Piano": [NoteEvent(0, 0.25, 61), NoteEvent(0.06, 0.25, 61)]}) == 1
    rows = load(root, "validation").to_pylist()
    seed = CFG["seeds"][0]
    for s in CFG["seeds"]:
        for n in [128, 192]:
            order = assignment(n, s, True)
            assert sorted(order) == list(range(n)) and all(i != j for i, j in enumerate(order))
    with tempfile.TemporaryDirectory(prefix="validation-fixture-") as stage:
        out = Path(stage)
        for name in ("base", "adapter", "control"):
            path = out / f"{seed}-{name}"
            path.mkdir()
            shuffled = name == "control"
            order = assignment(len(rows), seed, shuffled)
            meta = {
                "model": "base" if name == "base" else "adapter",
                "revision": CFG["revision"],
                "dataset_sha256": DIGESTS["files"]["validation.parquet"],
                "seed": seed,
                "split": "validation",
                "generation": CFG["generation"],
                "n": len(rows),
                "shuffled": shuffled,
                "hardware": "SIMULATED CPU FIXTURES ONLY",
                "adapter_sha256": None if name == "base" else "TEST",
            }
            metrics = []
            with (path / "predictions.jsonl").open("x") as f:
                for row, j in zip(rows, order, strict=True):
                    response = rows[j]["abc"] if name != "base" else "NONE"
                    item = score(row["abc"], response)
                    metrics.append(item)
                    f.write(
                        json.dumps(
                            {
                                "id": row["id"],
                                "input_id": rows[j]["id"],
                                "patch": row["patch"],
                                "output": response,
                                "metrics": item,
                            }
                        )
                        + "\n"
                    )
            meta["metrics"] = summarize(metrics)
            meta["by_patch"] = {"default": meta["metrics"]}
            (path / "metrics.json").write_text(json.dumps(meta))
        replay = verify(root, out, True)
        assert replay["mean_by_condition"]["adapter"]["note_f1"] == 1
        assert replay["mean_by_condition"]["base"]["note_f1"] == 0
        assert replay["mean_by_condition"]["control"]["note_f1"] < 1
        corrupt = out / f"{seed}-adapter" / "predictions.jsonl"
        original = corrupt.read_text()
        for tampered in [
            original.replace('"note_f1": 1.0', '"note_f1": 0.8', 1),
            original[original.index("\n") + 1 :],
            original.replace(rows[0]["id"], rows[1]["id"], 1),
        ]:
            corrupt.write_text(tampered)
            try:
                verify(root, out, True)
            except ValueError:
                continue
            raise AssertionError("Tamper test did not fail")
    print(
        "Passed eight matching tests, six derangement checks, one CPU-only reference replay and three tamper tests."
    )
    print("Validation fixtures only. No predictions made or retained. No holdout loaded.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    check(ap.parse_args().data)
