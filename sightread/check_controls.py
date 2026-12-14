"""Check the supplemental ScoreLens reports offline with Python's standard library.

Run python -m sightread.check_controls at the repository root. This checks code
hashes, prompt parity and the arithmetic of the saved aggregates. Reproducing
the predictions themselves requires running the two evaluation scripts.
"""

import json
import statistics
import unittest
from pathlib import Path

from sightread import gsm8k_retention as math_eval
from sightread import matched_prompt as music_eval

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / "competition" / "evidence" / f"{name}.json").read_bytes())


class ControlTests(unittest.TestCase):
    def test_measured_sources(self):
        music = read("matched")
        math = read("retention")
        for path, sha in music["source_sha256"].items():
            self.assertEqual(music_eval.digest(ROOT / path), sha, path)
        self.assertIn("sightread/matched_prompt.py", music["source_sha256"])
        self.assertEqual(math_eval.digest(Path(math_eval.__file__)), math["harness_sha256"])
        math_eval.verify_source(ROOT)
        self.assertEqual(math["source_sha256"], math_eval.PINS["source"])
        self.assertEqual(music["base_revision"], math["base_revision"])
        self.assertEqual(music["adapter_revision"], math["adapter_revision"])
        self.assertEqual(music["adapter_sha256"], {key: pin[1] for key, pin in math_eval.PINS["adapter"].items()})

    def test_music_conditions(self):
        music = read("matched")
        primary = read("stock")
        for key in ("gold_sha256", "evaluation_seeds", "adapter_sha256", "temperature", "max_new_tokens", "channel"):
            self.assertEqual(music[key], primary[key], key)
        self.assertEqual(music["prompts"], {"base": "zero_shot_lmx", "tuned": "zero_shot_lmx"})
        self.assertEqual(music["evaluation_seeds"], list(music_eval.SEEDS))
        for seed in music_eval.SEEDS:
            base = music_eval.command("out", seed)
            tuned = music_eval.command("out", seed, "weights")
            self.assertEqual(tuned, base[:-2] + ["--adapter", "weights", "--merge-adapter"] + base[-2:])
            self.assertEqual(base[base.index("--prompt-mode") + 1], music["prompts"]["base"])
            self.assertEqual(base[base.index("--force-user-channel") + 1], "always")

    def test_paired_summaries(self):
        music = read("matched")
        primary = read("stock")
        keys = [str(seed) for seed in music_eval.SEEDS]
        self.assertEqual(set(music["measurements"]), set(keys))
        scores = {"base": [], "tuned": []}
        for key in keys:
            pair = music["measurements"][key]["full"]
            self.assertEqual(pair["evaluation_seed"], int(key))
            self.assertEqual((pair["systems"], pair["distinct_scores"]), (32, 32))
            for side in scores:
                self.assertEqual(pair[side]["aggregates"]["n"], 32)
                value = pair[side]["note_event_f1"]
                self.assertAlmostEqual(value, pair[side]["aggregates"]["note_event_f1"], delta=0.000051)
                scores[side].append(value)
            change = music["paired_comparison"][key]
            self.assertEqual(sum(change["note_f1_vs_base"].values()), 32)
            stem = key + "/tuned"
            self.assertEqual(
                change["tuned_text_identical_to_primary"],
                music["predictions_sha256"][stem]["prediction_text"]
                == primary["predictions_sha256"][stem]["prediction_text"],
            )
        for side, values in scores.items():
            self.assertAlmostEqual(
                statistics.fmean(values), music["note_event_f1_means"]["full"]["note_event_f1"][side]
            )

    def test_arithmetic(self):
        report = read("retention")
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["selection"], "main test[:100]")
        self.assertEqual(report["test_parquet_sha256"], math_eval.PINS["test_sha256"])
        self.assertEqual(report["planned_seeds"], list(music_eval.SEEDS))
        self.assertEqual(math_eval.summary(report["pairs"]), report["means"])
        with self.assertRaises(ValueError):
            math_eval.summary(report["pairs"][:-1])


if __name__ == "__main__":
    unittest.main()
