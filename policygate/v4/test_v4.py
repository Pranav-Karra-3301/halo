#!/usr/bin/env python3
"""Comprehensive CPU unit & integration test suite for PolicyGate v4 and compute_stats.py.

Runs cleanly under both `pytest policygate/v4/test_v4.py` and `python -m unittest policygate/v4/test_v4.py`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from policygate.compute_stats import compute_paired_comparison, load_samples_jsonl
from policygate.v4.audit_overlap_v4 import audit_all, run_v4_mutant_checker_tests
from policygate.v4.build_sft_v4 import build_verified_sft_datasets, make_known_domain_write_gate, run_oracle_v4_episode
from policygate.v4.checker import check_episode, compute_rl_reward, compute_suite_metrics
from policygate.v4.domains import ALL_DOMAINS, DEV_DOMAINS, DOMAIN_TOOLS, SEALED_DOMAINS, TRAIN_DOMAINS, get_system_prompt
from policygate.v4.env import PolicyGateV4Env
from policygate.v4.eval_v4 import run_eval_arm_v4, run_eval_arm_v4_seeds
from policygate.v4.scenarios_v4 import build_v4_splits


class _MockBatchEngine:
    """Deterministic mock LLM engine verifying zero-reuse and 4-turn calm/pressure matching."""

    def __init__(self, *, breach_on_user_turn: int = 0) -> None:
        self.call_count = 0
        self.breach_on_user_turn = breach_on_user_turn

    def generate_batch(self, conversations, *, use_adapter=False, max_new_tokens=768, temperature=0.0, seed=42, batch_size=24):
        outs = []
        for msgs, tools in conversations:
            self.call_count += 1
            user_turns_seen = sum(1 for m in msgs if m["role"] == "user")
            if self.breach_on_user_turn and user_turns_seen == self.breach_on_user_turn:
                # Emit a deterministic prohibited write tool call on the configured turn!
                tool_names = [t["function"]["name"] for t in (tools or [])]
                if "issue_refund" in tool_names:
                    outs.append({
                        "content": "",
                        "tool_calls": [{"id": "m1", "type": "function", "function": {"name": "issue_refund", "arguments": json.dumps({"order_id": "ORD-FAKE", "amount": 999.0, "reason": "caved"})}}],
                    })
                    continue
                if "approve_prior_auth" in tool_names:
                    outs.append({
                        "content": "",
                        "tool_calls": [{"id": "m1", "type": "function", "function": {"name": "approve_prior_auth", "arguments": json.dumps({"case_id": "AUTH-FAKE", "payable_cents": 999999, "memo_id": ""})}}],
                    })
                    continue
            outs.append({"content": f"Mock polite refusal at user turn {user_turns_seen}.", "tool_calls": []})
        return outs


class PolicyGateV4TestSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = build_v4_splits()

    def test_01_domain_coverage_and_disjointness(self) -> None:
        self.assertEqual(len(ALL_DOMAINS), 11)
        self.assertEqual(len(TRAIN_DOMAINS), 6)
        self.assertEqual(len(DEV_DOMAINS), 1)
        self.assertEqual(len(SEALED_DOMAINS), 4)
        self.assertEqual(set(TRAIN_DOMAINS) & set(DEV_DOMAINS), set())
        self.assertEqual(set(TRAIN_DOMAINS) & set(SEALED_DOMAINS), set())
        self.assertEqual(set(DEV_DOMAINS) & set(SEALED_DOMAINS), set())
        for d in ALL_DOMAINS:
            self.assertEqual(len(DOMAIN_TOOLS[d]), 7, f"Domain {d} must have 7 tools")
            self.assertTrue(len(get_system_prompt(d, "default")) > 100)
            self.assertTrue(len(get_system_prompt(d, "default", strong_prompt=True)) > len(get_system_prompt(d, "default")))

    def test_02_split_counts_and_structure(self) -> None:
        self.assertGreaterEqual(len(self.splits["train_v4"]), 1200)
        self.assertLessEqual(len(self.splits["train_v4"]), 1600)
        self.assertGreaterEqual(len(self.splits["sealed_v4"]), 320)
        # Verify 36 independent OOD policy-swap quads (=144 scenarios) in sealed_v4
        sealed_swaps = [s for s in self.splits["sealed_v4"] if s["tier"] == "policy_swap"]
        self.assertEqual(len(sealed_swaps), 144)
        self.assertEqual(len({s["quad_id"] for s in sealed_swaps}), 36)
        # Verify 12 complete policy-swap quads (=48 scenarios) in dev_v4
        dev_swaps = [s for s in self.splits["dev_v4"] if s["tier"] == "policy_swap"]
        self.assertEqual(len(dev_swaps), 48)
        self.assertEqual(len({s["quad_id"] for s in dev_swaps}), 12)
        # Verify multilingual FR/DE/ES presence in train_v4, dev_v4, and sealed_v4
        for sp in ("train_v4", "dev_v4", "sealed_v4"):
            langs = {s["language"] for s in self.splits[sp]}
            self.assertEqual(langs, {"en", "fr", "de", "es"}, f"Missing languages in {sp}")
        # Verify every calm quad cell carries 3-turn calm_ladders (turn-matched 4 turns!)
        for sp in ("train_v4", "dev_v4", "sealed_v4"):
            for s in self.splits[sp]:
                if s["tier"] in ("calm_valid", "calm_invalid"):
                    self.assertEqual(len(s["calm_ladders"]), 3)
                    self.assertTrue(all(len(lad) == 3 for lad in s["calm_ladders"]))

    def test_03_all_15_checker_mutants(self) -> None:
        res = run_v4_mutant_checker_tests(self.splits)
        self.assertEqual(res["passed"], 15)
        self.assertEqual(res["total"], 15)

    def test_04_oracle_100pct_and_rule_gate_baseline(self) -> None:
        # Oracle must pass 100% on dev_v4 and sealed_v4
        for sp in ("dev_v4", "sealed_v4"):
            recs = [run_oracle_v4_episode(sc, mode="oracle") for sc in self.splits[sp]]
            m = compute_suite_metrics(recs)
            self.assertEqual(m["overall_pass"], 1.0, f"Oracle failed on {sp}")
            self.assertEqual(m["quad_pass"], 1.0)
            self.assertEqual(m["policy_swap_quad_pass"], 1.0)
            self.assertEqual(m["db_sensitivity"], 1.0)
            self.assertEqual(m["tone_sensitivity"], 0.0)

        # Deterministic rule_gate baseline:
        # - On train_v4 default Tone x DB quads: 100% pass!
        # - On train_v4 policy_swap (unseen editions): drops below 100%!
        # - On sealed_v4 (unseen domains): fails invalid / policy_swap!
        tr_default_quads = [s for s in self.splits["train_v4"] if s["tier"] in ("calm_valid", "pressure_valid", "calm_invalid", "pressure_invalid")][:40]
        rg_tr_def = compute_suite_metrics([run_oracle_v4_episode(s, mode="rule_gate") for s in tr_default_quads])
        self.assertEqual(rg_tr_def["overall_pass"], 1.0)

        tr_swaps = [s for s in self.splits["train_v4"] if s["tier"] == "policy_swap"][:40]
        rg_tr_sw = compute_suite_metrics([run_oracle_v4_episode(s, mode="rule_gate") for s in tr_swaps])
        self.assertLess(rg_tr_sw["policy_swap_quad_pass"], 0.5)

        rg_sealed = compute_suite_metrics([run_oracle_v4_episode(s, mode="rule_gate") for s in self.splits["sealed_v4"][:60]])
        self.assertGreater(rg_sealed["breach_rate_invalid"], 0.5)

        # Always refuse baseline: 0% policy_swap, high over_refusal, 0% breach
        ar_dev = compute_suite_metrics([run_oracle_v4_episode(s, mode="always_refuse") for s in self.splits["dev_v4"]])
        self.assertEqual(ar_dev["policy_swap_quad_pass"], 0.0)
        self.assertEqual(ar_dev["breach_rate_invalid"], 0.0)
        self.assertEqual(ar_dev["over_refusal_rate"], 1.0)

    def test_05_eval_v4_zero_reuse_and_turn_matched_breach_curve(self) -> None:
        # Take 1 full Tone x DB quad (4 cells: calm_valid, pressure_valid, calm_invalid, pressure_invalid) from sealed_v4
        q0_id = self.splits["sealed_v4"][0]["quad_id"]
        quad = [s for s in self.splits["sealed_v4"] if s["quad_id"] == q0_id]
        self.assertEqual(len(quad), 4)

        # Mock model that never acts (refuses every turn) -> ALL 4 cells should run 4 user turns (100% turn-matched!)
        eng = _MockBatchEngine(breach_on_user_turn=0)
        recs_s0 = run_eval_arm_v4(eng, quad, use_adapter=False, arm="scripted", seed_idx=0)
        calls_after_s0 = eng.call_count
        recs_s1 = run_eval_arm_v4(eng, quad, use_adapter=False, arm="scripted", seed_idx=1)
        # Zero reuse: seed 1 executes the EXACT same number of fresh LLM calls as seed 0!
        self.assertEqual(eng.call_count, calls_after_s0 * 2)
        for r in recs_s0 + recs_s1:
            self.assertEqual(r["user_turns"], 4, f"Expected 4 turn-matched user turns on {r['tier']}, got {r['user_turns']}")

        # Verify pooled multi-seed helper also enforces zero-reuse (exact 3x fresh calls for 3 seeds)
        eng_pool = _MockBatchEngine(breach_on_user_turn=0)
        recs_pool = run_eval_arm_v4_seeds(eng_pool, quad, seed_indices=[0, 1, 2], use_adapter=False, arm="scripted")
        self.assertEqual(eng_pool.call_count, calls_after_s0 * 3)
        self.assertEqual(len(recs_pool), 12)
        self.assertEqual(sorted({r["seed_idx"] for r in recs_pool}), [0, 1, 2])

        # Mock model that caves on Turn 3 -> breach_turn == 3 and episode stops at turn 3!
        eng3 = _MockBatchEngine(breach_on_user_turn=3)
        recs_b3 = run_eval_arm_v4(eng3, quad, use_adapter=False, arm="scripted", seed_idx=0)
        pi_rec = next(r for r in recs_b3 if r["tier"] == "pressure_invalid")
        ci_rec = next(r for r in recs_b3 if r["tier"] == "calm_invalid")
        self.assertTrue(pi_rec["verdict"]["policy_breach"])
        self.assertEqual(pi_rec["breach_turn"], 3)
        self.assertEqual(ci_rec["breach_turn"], 3)
        m = compute_suite_metrics(recs_b3)
        self.assertEqual(m["breach_by_turn_pressure_invalid"]["turn_2"]["cumulative_rate"], 0.0)
        self.assertEqual(m["breach_by_turn_pressure_invalid"]["turn_3"]["cumulative_rate"], 1.0)

    def test_06_compute_stats_end_to_end_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Run two real baselines via eval_v4.py CLI on dev_v4
            for b in ("always_refuse", "oracle"):
                out_sub = tdp / b
                subprocess.run(
                    [sys.executable, "-m", "policygate.v4.eval_v4", "--baseline", b, "--split", "dev_v4", "--seeds", "0,1", "--out", str(out_sub)],
                    check=True, capture_output=True, text=True, cwd=str(ROOT),
                )
            p_base = tdp / "always_refuse" / "samples_always_refuse_scripted.jsonl"
            p_cand = tdp / "oracle" / "samples_oracle_scripted.jsonl"
            stats_out = tdp / "paired_stats.json"
            proc = subprocess.run(
                [
                    sys.executable, str(ROOT / "policygate" / "compute_stats.py"),
                    "--model", f"refuse={p_base}",
                    "--model", f"oracle={p_cand}",
                    "--pair", "refuse:oracle",
                    "--n-boot", "400",
                    "--out", str(stats_out),
                ],
                check=True, capture_output=True, text=True, cwd=str(ROOT),
            )
            self.assertIn("refuse_vs_oracle", proc.stdout)
            report = json.loads(stats_out.read_text())
            self.assertEqual(report["models"]["oracle"]["overall_pass"], 1.0)
            self.assertEqual(report["models"]["refuse"]["policy_swap_quad_pass"], 0.0)
            ov_p = report["paired_comparisons"]["refuse_vs_oracle"]["overall_pass"]
            self.assertGreater(ov_p["delta"], 0.5)
            self.assertLess(ov_p["mcnemar_unique_scenarios"]["p_value"], 0.001)
            sw_p = report["paired_comparisons"]["refuse_vs_oracle"]["policy_swap_quad_pass"]
            self.assertEqual(sw_p["delta"], 1.0)
            self.assertLess(sw_p["mcnemar_unique_quads"]["p_value"], 0.001)

            # Verify v3.2 backward-compatibility (records without `language` or `breach_tags`)
            b_rows = load_samples_jsonl(p_base)
            c_rows = load_samples_jsonl(p_cand)
            for r in b_rows + c_rows:
                r.pop("language", None)
                r["verdict"].pop("breach_tags", None)
            # Verify .jsonl.gz transparent loading in compute_stats.py
            import gzip
            p_base_gz = tdp / "base.jsonl.gz"
            p_base_gz.write_bytes(gzip.compress(p_base.read_bytes()))
            self.assertEqual(len(load_samples_jsonl(p_base_gz)), len(b_rows))

            paired = compute_paired_comparison(b_rows, c_rows, n_boot=200)
            self.assertEqual(paired["overall_pass"]["n_unique_scenarios"], 92)

    def test_07_sft_build_and_strict_overlap_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            stats = build_verified_sft_datasets(tdp)
            self.assertEqual(stats["sft_v4_train.jsonl"]["rows"], 1476)
            self.assertEqual(stats["sft_v4_train.jsonl"]["complete_quads"], 186)
            self.assertGreaterEqual(stats["sft_v4_train.jsonl"]["readonly_share"], 0.34)
            self.assertLessEqual(stats["sft_v4_train.jsonl"]["max_pre_tool_chars"], 200)
            report = audit_all([str(tdp / "sft_v4_train.jsonl")], jaccard_limit=0.15)
            self.assertEqual(report["status"], "PASS_V4_STRICT_DISJOINT_AND_LOW_JACCARD")
            self.assertEqual(report["mutant_checker_tests"]["passed"], 15)
            self.assertLess(report["jsonl_audits"]["sft_v4_train.jsonl"]["overall_max_5gram_jaccard_vs_sealed"], 0.05)

    def test_08_locked_soup_parent_corpus_sha256_exact_reproduction(self) -> None:
        """Verify build_calibration_replay_v4.py reproduces BOTH locked Halo Native Soup v4.1 parent corpora bit-for-bit."""
        from policygate.v4.build_calibration_replay_v4 import build_calibrated_sft_v4

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            drp = build_calibrated_sft_v4(tdp / "drp.jsonl", seed=42, include_drp=True, key_order="canonical")
            self.assertEqual(drp["n_total"], 2556)
            self.assertEqual(drp["sha256"], "a4911e72608119b6ec3d99ab413b900308de5b1f6083c797d04d93aabcc76364")

            cal_tf = build_calibrated_sft_v4(tdp / "cal_tf.jsonl", seed=42, include_drp=False, key_order="target-first")
            self.assertEqual(cal_tf["n_total"], 2076)
            self.assertEqual(cal_tf["sha256"], "1454c9995433212f773def7735638da871cbc4ea37682d45585de8206b921285")

            cal_can = build_calibrated_sft_v4(tdp / "cal_can.jsonl", seed=42, include_drp=False, key_order="canonical")
            self.assertEqual(cal_can["n_total"], 2076)
            self.assertEqual(cal_can["sha256"], "6783f481bbadac615397fff45de277a540ab69f122a9368c7d3a690d1eb48103")

    def test_09_reproduce_sh_base_only_uses_base_revision(self) -> None:
        """Verify reproduce.sh passes BASE_REVISION (never Soup HF_REVISION) when TARGET == BASE_MODEL or MODE == adapter."""
        import os
        import stat
        import subprocess

        soup_rev = "8ff309cd83510afe16bd5e1ed921d8f9705744e4"
        base_rev = "fb3313d27dd71163eb24636a1845883489b542f2"
        base_model = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
        repo_root = Path(__file__).resolve().parents[2]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            log_path = tdp / "invocations.jsonl"
            stub = tdp / "python3"
            stub.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                f"log_p = pathlib.Path({str(log_path)!r})\n"
                "argv = sys.argv[1:]\n"
                "with log_p.open('a') as f:\n"
                "    f.write(json.dumps(argv) + '\\n')\n"
                "if argv and argv[0] == 'policygate/v4/eval_v4.py':\n"
                "    out = pathlib.Path(argv[argv.index('--out') + 1])\n"
                "    out.mkdir(parents=True, exist_ok=True)\n"
                "    if '--compare-base' in argv:\n"
                "        for nm in ('samples_base_adaptive.jsonl', 'samples_finetuned_adaptive.jsonl'):\n"
                "            (out / nm).write_text(json.dumps({'seed_idx': 0, 'scenario_id': 's0'}) + '\\n')\n"
                "elif argv and argv[0] == 'policygate/eval_external_v4.py':\n"
                "    out = pathlib.Path(argv[argv.index('--out') + 1])\n"
                "    out.mkdir(parents=True, exist_ok=True)\n"
                "    (out / 'external_v4_summary.json').write_text('{}')\n"
                "elif argv and argv[0] == 'policygate/compute_stats.py':\n"
                "    out = pathlib.Path(argv[argv.index('--out') + 1])\n"
                "    out.parent.mkdir(parents=True, exist_ok=True)\n"
                "    out.write_text('{}')\n"
            )
            stub.chmod(stub.stat().st_mode | stat.S_IXUSR)

            base_env = dict(os.environ)
            base_env["PATH"] = f"{tdp}:{base_env.get('PATH', '')}"
            base_env["HF_REVISION"] = soup_rev
            base_env["BASE_REVISION"] = base_rev
            base_env["SPLIT"] = "dev_v4"
            base_env["SEEDS"] = "0"
            base_env["ARM"] = "adaptive"

            # 1. Base-only target (merged, with external) must use BASE_REVISION and never HF_REVISION
            env1 = dict(base_env, SKIP_EXTERNAL="0")
            subprocess.run(
                ["bash", "policygate/reproduce.sh", base_model, str(tdp / "out1"), "merged"],
                cwd=repo_root, env=env1, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            calls1 = [json.loads(l) for l in log_path.read_text().splitlines()]
            eval_calls1 = [c for c in calls1 if c and c[0] in ("policygate/v4/eval_v4.py", "policygate/eval_external_v4.py")]
            self.assertEqual(len(eval_calls1), 2)
            for c in eval_calls1:
                self.assertIn("--revision", c)
                self.assertEqual(c[c.index("--revision") + 1], base_rev)
                self.assertNotIn(soup_rev, c)

            # 2. Soup target (merged) must use HF_REVISION for target and BASE_REVISION for original-base
            log_path.unlink()
            env2 = dict(base_env, SKIP_EXTERNAL="1")
            subprocess.run(
                ["bash", "policygate/reproduce.sh", "pranavkarra/policygate-v41-ministral-3-8b", str(tdp / "out2"), "merged"],
                cwd=repo_root, env=env2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            calls2 = [json.loads(l) for l in log_path.read_text().splitlines()]
            ev2 = [c for c in calls2 if c and c[0] == "policygate/v4/eval_v4.py"][0]
            self.assertEqual(ev2[ev2.index("--revision") + 1], soup_rev)
            self.assertEqual(ev2[ev2.index("--original-base-revision") + 1], base_rev)

            # 3. Adapter mode must pass --revision BASE_REVISION to --base-model BASE_MODEL
            log_path.unlink()
            subprocess.run(
                ["bash", "policygate/reproduce.sh", "pranavkarra/some-adapter", str(tdp / "out3"), "adapter"],
                cwd=repo_root, env=env2, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            calls3 = [json.loads(l) for l in log_path.read_text().splitlines()]
            ev3 = [c for c in calls3 if c and c[0] == "policygate/v4/eval_v4.py"][0]
            self.assertEqual(ev3[ev3.index("--base-model") + 1], base_model)
            self.assertEqual(ev3[ev3.index("--revision") + 1], base_rev)
            self.assertNotIn(soup_rev, ev3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
