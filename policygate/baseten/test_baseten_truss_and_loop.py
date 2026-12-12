#!/usr/bin/env python3
"""CPU unit & local-socket integration tests for PolicyGate's Baseten Truss config and Live Sandbox Loop."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from policygate.baseten.eval_live_sandbox_loop import SANDBOX_ENV_SERVER_CODE, _build_code_bundle_tar_gz


class BasetenTrussAndLiveLoopTests(unittest.TestCase):
    def test_01_truss_config_valid_and_pinned(self) -> None:
        cfg_path = REPO_ROOT / "policygate/baseten/truss/config.yaml"
        self.assertTrue(cfg_path.exists(), "Missing Truss config.yaml")
        raw = cfg_path.read_text(encoding="utf-8")
        cfg = yaml.safe_load(raw)
        self.assertEqual(cfg["model_name"], "policygate-v41-ministral-3-8b")
        self.assertEqual(cfg["base_image"]["image"], "vllm/vllm-openai:v0.32.0")
        self.assertEqual(cfg["resources"]["instance_type"], "H100MIG")
        self.assertEqual(cfg["docker_server"]["predict_endpoint"], "/v1/chat/completions")
        self.assertEqual(cfg["docker_server"]["readiness_endpoint"], "/health")
        self.assertEqual(cfg["docker_server"]["liveness_endpoint"], "/health")
        self.assertTrue(cfg["docker_server"]["no_build_with_start_script"])
        self.assertIn("--tool-call-parser mistral", cfg["docker_server"]["start_command"])
        self.assertIn("--enable-auto-tool-choice", cfg["docker_server"]["start_command"])
        self.assertEqual(cfg["environment_variables"]["VLLM_ENFORCE_STRICT_TOOL_CALLING"], "0")
        weights = cfg["weights"]
        self.assertEqual(len(weights), 1)
        self.assertEqual(
            weights[0]["source"],
            "hf://pranavkarra/policygate-v41-ministral-3-8b@8ff309cd83510afe16bd5e1ed921d8f9705744e4",
        )
        self.assertEqual(weights[0]["mount_location"], "/models/policygate-v41")
        # Zero secrets/tokens in config
        self.assertNotIn("secrets", cfg)
        self.assertNotIn("hf_", raw.lower())
        self.assertNotIn("api_key", raw.lower())

    def test_02_deploy_script_enforces_scale_to_zero(self) -> None:
        script = (REPO_ROOT / "policygate/baseten/deploy_truss.sh").read_text(encoding="utf-8")
        self.assertIn('MIN_REPLICA="${MIN_REPLICA:-0}"', script)
        self.assertIn('MAX_REPLICA="${MAX_REPLICA:-1}"', script)
        self.assertIn('SCALE_DOWN_DELAY="${SCALE_DOWN_DELAY:-120}"', script)
        self.assertIn('INSTANCE_TYPE="${INSTANCE_TYPE:-H100MIG}"', script)
        self.assertIn("--min-replica", script)
        self.assertIn("--scale-down-delay", script)

    def test_03_bundle_contains_server_and_v4_code(self) -> None:
        import io
        import tarfile

        blob = _build_code_bundle_tar_gz()
        self.assertGreater(len(blob), 10_000)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
            names = set(tar.getnames())
        self.assertIn("sandbox_env_server.py", names)
        self.assertIn("policygate/v4/env.py", names)
        self.assertIn("policygate/v4/checker.py", names)
        self.assertIn("policygate/v4/scenarios_v4.py", names)

    def test_04_sandbox_env_server_syntax_and_zero_token_leaks(self) -> None:
        compile(SANDBOX_ENV_SERVER_CODE, "sandbox_env_server.py", "exec")
        baseten_res_dir = REPO_ROOT / "policygate/results/baseten"
        for p in baseten_res_dir.glob("live_sandbox32_*_summary.json"):
            txt = p.read_text(encoding="utf-8")
            self.assertNotIn("preview_token", txt)
            data = json.loads(txt)
            self.assertEqual(data["mode"], "live_closed_loop_baseten_sandbox")
            self.assertEqual(data["n_scenarios"], 32)
            self.assertTrue(data["all_sandboxes_deleted_cleanly"])
            self.assertEqual(data["post_cleanup_sandbox_list"].get("items"), [])
            for dom_info in data["sandboxes"].values():
                self.assertTrue(dom_info["sealed_v4_sha_matches_prereg"])
                self.assertTrue(dom_info["split_domains_disjoint"])
                self.assertEqual(dom_info["mutant_checker_tests"], {"passed": 15, "total": 15})
                self.assertTrue(dom_info["deleted_cleanly"])


if __name__ == "__main__":
    unittest.main()
