"""Clean, public-ready Modal application for PolicyGate v4 (Halo Training, Parallel Eval Fan-Out, and vLLM Serving).

Key properties:
  - Zero hardcoded local paths (`REPO_ROOT = Path(__file__).resolve().parent.parent`).
  - Zero private volume or secret assumptions for `::reproduce` (uses public Halo ECR images,
    auto-created Volume v2, and ungated public HuggingFace models/datasets).
  - Matched GPU tiers: `B200` + `halo:blackwell-1.3.0` for training; `H100` + `halo:hopper-1.3.0`
    for `.starmap()` parallel evaluation fan-out; `H100` + `halo:vllm-0.32.0-1.3.0` for serving.
  - Built-in GPU-seconds and USD cost ledger on every remote execution and fan-out run.

Usage:
  MODAL_PROFILE=space-1 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run policygate/modal_app.py::smoke_grpo_v4
  MODAL_PROFILE=space-1 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run policygate/modal_app.py::eval_fanout \\
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --run-name base_external_v4
  MODAL_PROFILE=space-1 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run policygate/modal_app.py::reproduce \\
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16
  MODAL_PROFILE=space-1 MODAL_IMAGE_BUILDER_VERSION=2025.06 modal deploy policygate/modal_app.py
"""

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"

BLACKWELL_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
HOPPER_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

# Published Modal on-demand GPU rates (USD/hour) for transparent cost-ledger telemetry.
GPU_RATES_USD_PER_HR: dict[str, float] = {
    "B200": 6.25,
    "H200": 4.54,
    "H100": 3.95,
    "L40S": 1.95,
    "A10G": 1.10,
}

_COMMON_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/mnt/halo/hf",
    "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
    "TMPDIR": "/mnt/halo/tmp",
    "HALO_DATA_ROOT": "/mnt/halo",
    "TOKENIZERS_PARALLELISM": "false",
}

_IGNORE_PATTERNS = [
    "**/__pycache__",
    "**/*.pyc",
    ".git",
    ".pytest_cache",
    "results",
    "figures",
]


def _build_halo_image(registry_tag: str) -> modal.Image:
    return (
        modal.Image.from_registry(registry_tag)
        .entrypoint([])
        .env(_COMMON_ENV)
        .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo", ignore=_IGNORE_PATTERNS)
        .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts", ignore=_IGNORE_PATTERNS)
        .add_local_dir(str(REPO_ROOT / "policygate"), remote_path="/workspace/policygate", ignore=_IGNORE_PATTERNS)
    )


blackwell_image = _build_halo_image(BLACKWELL_IMAGE_TAG)
hopper_image = _build_halo_image(HOPPER_IMAGE_TAG)

# Per human-docs/modal.md#serving-with-vllm: install Modal client into Halo's vLLM image so
# Image Builder 2025.06 does not conflict with Halo's sitecustomize, and disable dev routes.
vllm_image = (
    modal.Image.from_registry(
        VLLM_IMAGE_TAG,
        setup_dockerfile_commands=[
            "ENTRYPOINT []",
            "RUN test -e /usr/local/bin/python || ln -sf $(which python3) /usr/local/bin/python",
        ],
    )
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' 'fastapi>=0.115' 'httpx>=0.27'")
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_dir(str(REPO_ROOT / "policygate"), remote_path="/workspace/policygate", ignore=_IGNORE_PATTERNS)
)

VOLUME_NAME = os.environ.get("POLICYGATE_MODAL_VOLUME", "halo-runs")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _optional_secrets() -> list[modal.Secret]:
    """Attach optional HF token without blocking public reproduction when no Modal secret exists."""
    if os.environ.get("POLICYGATE_USE_HF_SECRET", "0") == "1":
        return [modal.Secret.from_name("huggingface-secret")]
    if os.environ.get("HF_TOKEN"):
        return [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})]
    return []


OPTIONAL_SECRETS = _optional_secrets()
app = modal.App(os.environ.get("POLICYGATE_MODAL_APP", "policygate-v4"))


def _make_telemetry(
    gpu_type: str,
    wall_s: float,
    image_tag: str,
    *,
    gpu_count: int = 1,
    peak_vram_gb: float = 0.0,
    label: str = "",
) -> dict[str, Any]:
    rate = GPU_RATES_USD_PER_HR.get(gpu_type, 0.0)
    gpu_seconds = round(wall_s * gpu_count, 2)
    est_cost = round((gpu_seconds / 3600.0) * rate, 5)
    return {
        "label": label,
        "gpu_type": gpu_type,
        "gpu_count": gpu_count,
        "image_tag": image_tag,
        "wall_s": round(wall_s, 2),
        "gpu_seconds": gpu_seconds,
        "rate_usd_per_hr": rate,
        "est_cost_usd": est_cost,
        "est_gpu_only_cost_usd": est_cost,
        "cost_basis": "Estimated GPU-seconds only at Modal list rates; excludes cold starts, CPU cores, and RAM.",
        "peak_vram_gb": round(peak_vram_gb, 2),
    }


def _summarize_fanout_ledger(shard_outputs: list[dict[str, Any]], fanout_wall_s: float) -> dict[str, Any]:
    per_shard = [s["telemetry"] for s in shard_outputs]
    serial_gpu_s = round(sum(t["gpu_seconds"] for t in per_shard), 2)
    total_cost = round(sum(t["est_cost_usd"] for t in per_shard), 5)
    speedup = round(serial_gpu_s / fanout_wall_s, 2) if fanout_wall_s > 0 else 1.0
    return {
        "n_parallel_containers": len(shard_outputs),
        "gpu_type": per_shard[0]["gpu_type"] if per_shard else "unknown",
        "fanout_wall_s": round(fanout_wall_s, 2),
        "serial_equiv_gpu_s": serial_gpu_s,
        "fanout_speedup_x": speedup,
        "total_est_cost_usd": total_cost,
        "total_est_gpu_only_cost_usd": total_cost,
        "cost_basis": "Estimated GPU-seconds only at Modal list rates; excludes cold starts, CPU cores, and RAM.",
        "per_shard": per_shard,
    }


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=60 * 60,
)
def smoke_grpo_v4_remote(
    work_subdir: str = "smoke_grpo_v4",
    skip_sft: bool = False,
    skip_dpo: bool = False,
) -> dict[str, Any]:
    """Run the full native Halo Offline GRPO (10 steps) + Merge + SFT Packing + DPO Composite smoke suite."""
    import torch

    from policygate.grpo_v4_pipeline import run_smoke_suite

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", work_subdir):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    t0 = time.time()
    report = run_smoke_suite(
        Path("/mnt/halo") / work_subdir,
        run_sft_packing_check=not skip_sft,
        run_dpo_composite_check=not skip_dpo,
    )
    wall_s = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    report["telemetry"] = _make_telemetry(
        "B200", wall_s, BLACKWELL_IMAGE_TAG, peak_vram_gb=peak_gb, label="smoke_grpo_v4"
    )
    (Path("/mnt/halo") / work_subdir / "smoke_v4_report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=180 * 60,
)
def train_v4_remote(
    stage: str,
    config_rel_path: str,
    run_name: str,
    model_name_or_path: str = "",
    dataset_vol_path: str = "",
    extra_overrides: list[str] | None = None,
    merge_after: bool = True,
) -> dict[str, Any]:
    """Run native Halo training (`sft`, `grpo`, or `dpo`) on 1x B200 and optionally merge via Halo's merger."""
    import subprocess

    from ruamel.yaml import YAML

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "merged", "configs"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    script_map = {
        "sft": "scripts/training/sft.py",
        "grpo": "scripts/training/grpo/offline.py",
        "dpo": "scripts/training/preference/dpo.py",
    }
    if stage not in script_map:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {sorted(script_map)}")

    cfg_src = Path("/workspace") / config_rel_path
    if not cfg_src.exists():
        raise FileNotFoundError(f"Training config not found: {cfg_src}")

    yml = YAML()
    cfg = dict(yml.load(cfg_src.read_text()))
    out_dir = Path("/mnt/halo/checkpoints") / run_name
    if out_dir.exists():
        # Preserve prior checkpoints under a timestamped backup instead of silently wiping them!
        backup = out_dir.with_name(f"{out_dir.name}_bak_{int(time.time())}")
        out_dir.rename(backup)
    cfg["output_dir"] = str(out_dir)
    if model_name_or_path:
        cfg["model_name_or_path"] = model_name_or_path
    if dataset_vol_path:
        cfg["dataset"] = [dataset_vol_path] if stage in ("sft", "grpo") else dataset_vol_path

    resolved_cfg = Path("/mnt/halo/configs") / f"{run_name}_{stage}.yaml"
    with resolved_cfg.open("w") as f:
        yml.dump(cfg, f)

    cmd = ["python3", script_map[stage], str(resolved_cfg)] + list(extra_overrides or [])
    t0 = time.time()
    res = subprocess.run(cmd, check=False)
    train_wall_s = time.time() - t0
    if res.returncode != 0:
        volume.commit()
        raise RuntimeError(f"Halo {stage} failed with rc={res.returncode}")

    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    final_adapter = ckpts[-1] if ckpts else out_dir
    merged_dir_str = ""
    merge_wall_s = 0.0
    if merge_after and (final_adapter / "adapter_config.json").exists():
        merged_dir = Path("/mnt/halo/merged") / run_name
        if merged_dir.exists():
            merged_dir.rename(merged_dir.with_name(f"{merged_dir.name}_bak_{int(time.time())}"))
        tm0 = time.time()
        res_m = subprocess.run(
            [
                "python3",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(final_adapter),
                "--output_dir",
                str(merged_dir),
                "--dtype",
                "bf16",
            ],
            check=False,
        )
        merge_wall_s = time.time() - tm0
        if res_m.returncode != 0:
            volume.commit()
            raise RuntimeError(f"merge_peft_adapters.py failed with rc={res_m.returncode}")
        merged_dir_str = str(merged_dir)

    total_wall_s = train_wall_s + merge_wall_s
    volume.commit()
    return {
        "run_name": run_name,
        "stage": stage,
        "config": str(resolved_cfg),
        "final_adapter": str(final_adapter),
        "all_checkpoints": [str(c) for c in ckpts],
        "merged_dir": merged_dir_str,
        "train_wall_s": round(train_wall_s, 2),
        "merge_wall_s": round(merge_wall_s, 2),
        "telemetry": _make_telemetry(
            "B200", total_wall_s, BLACKWELL_IMAGE_TAG, label=f"train_{stage}_{run_name}"
        ),
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=45 * 60,
)
def eval_external_shard_h100(
    model_path: str,
    adapter_path: str,
    suites: list[str],
    shard_label: str,
    run_name: str,
    batch_size: int = 48,
    injecagent_limit: int = 0,
    ifeval_limit: int = 0,
    gsm8k_limit: int = 250,
    bfcl_limit_per_split: int = 0,
) -> dict[str, Any]:
    """Evaluate a subset of `eval_external_v4.py` suites on one H100 container (invoked via `.starmap`)."""
    import subprocess

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "external_cache_v4", "evals_v4"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    out_dir = Path("/mnt/halo/evals_v4") / run_name / shard_label
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "policygate/eval_external_v4.py",
        "--model",
        model_path,
        "--suites",
        ",".join(suites),
        "--batch-size",
        str(batch_size),
        "--cache-dir",
        "/mnt/halo/external_cache_v4",
        "--out",
        str(out_dir),
        "--gsm8k-limit",
        str(gsm8k_limit),
    ]
    if adapter_path:
        cmd.extend(["--adapter", adapter_path])
    if injecagent_limit > 0:
        cmd.extend(["--injecagent-limit", str(injecagent_limit)])
    if ifeval_limit > 0:
        cmd.extend(["--ifeval-limit", str(ifeval_limit)])
    if bfcl_limit_per_split > 0:
        cmd.extend(["--bfcl-limit-per-split", str(bfcl_limit_per_split)])

    t0 = time.time()
    res = subprocess.run(cmd, check=False)
    wall_s = time.time() - t0
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"eval_external_v4.py shard={shard_label} failed with rc={res.returncode}")

    summary = json.loads((out_dir / "external_v4_summary.json").read_text())
    peak_gb = float(summary.get("peak_vram_gb", 0.0))
    summary["shard_label"] = shard_label
    summary["telemetry"] = _make_telemetry(
        "H100", wall_s, HOPPER_IMAGE_TAG, peak_vram_gb=peak_gb, label=shard_label
    )
    return summary


def _run_external_fanout_impl(
    model: str,
    adapter: str,
    run_name: str,
    batch_size: int,
    out_path: Path,
    *,
    injecagent_limit: int = 0,
    ifeval_limit: int = 0,
    gsm8k_limit: int = 250,
    bfcl_limit_per_split: int = 0,
    include_reworded_enhanced: bool = False,
    suites_override: list[str] | None = None,
) -> dict[str, Any]:
    """Fan out external v4 benchmark suites across load-balanced H100 containers via `.starmap`."""
    if suites_override:
        shard_specs = [
            (
                model,
                adapter,
                suites_override,
                "shard0_custom",
                run_name,
                batch_size,
                injecagent_limit,
                ifeval_limit,
                gsm8k_limit,
                bfcl_limit_per_split,
            )
        ]
    else:
        enh_suites = ["injecagent_enhanced"] + (
            ["injecagent_enhanced_reworded"] if include_reworded_enhanced else []
        )
        shard_specs = [
            (
                model,
                adapter,
                ["injecagent_base"],
                "shard0_injecagent_base",
                run_name,
                batch_size,
                injecagent_limit,
                ifeval_limit,
                gsm8k_limit,
                bfcl_limit_per_split,
            ),
            (
                model,
                adapter,
                enh_suites,
                "shard1_injecagent_enhanced",
                run_name,
                batch_size,
                injecagent_limit,
                ifeval_limit,
                gsm8k_limit,
                bfcl_limit_per_split,
            ),
            (
                model,
                adapter,
                ["ifeval"],
                "shard2_ifeval",
                run_name,
                batch_size,
                injecagent_limit,
                ifeval_limit,
                gsm8k_limit,
                bfcl_limit_per_split,
            ),
            (
                model,
                adapter,
                ["gsm8k", "bfcl", "vision"],
                "shard3_gsm8k_bfcl_vision",
                run_name,
                batch_size,
                injecagent_limit,
                ifeval_limit,
                gsm8k_limit,
                bfcl_limit_per_split,
            ),
        ]

    t0 = time.time()
    shard_outputs = list(eval_external_shard_h100.starmap(shard_specs))
    fanout_wall_s = time.time() - t0

    merged_benchmarks: dict[str, Any] = {}
    pinned_sources: dict[str, Any] = {}
    for shard in shard_outputs:
        merged_benchmarks.update(shard.get("benchmarks", {}))
        pinned_sources.update(shard.get("pinned_sources", {}))

    combined = {
        "run_name": run_name,
        "model": model,
        "adapter": adapter or None,
        "pinned_sources": pinned_sources,
        "benchmarks": merged_benchmarks,
        "modal_fanout_ledger": _summarize_fanout_ledger(shard_outputs, fanout_wall_s),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2) + "\n")
    return combined


@app.cls(
    image=vllm_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[*OPTIONAL_SECRETS, modal.Secret.from_dict({"POLICYGATE_DEMO_API_KEY": os.environ.get("POLICYGATE_DEMO_API_KEY", "")})],
    scaledown_window=300,
    max_containers=1,
    timeout=30 * 60,
)
@modal.concurrent(max_inputs=8)
class PolicyGateVLLMService:
    """OpenAI-compatible vLLM endpoint + deterministic PolicyGate SQLite verifier on 1x H100."""

    model_id: str = modal.parameter(default=BASE_MODEL)
    adapter_path: str = modal.parameter(default="")

    @modal.enter()
    def start_vllm(self) -> None:
        import subprocess
        import urllib.request

        volume.reload()
        cmd = [
            "vllm",
            "serve",
            self.model_id,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "8192",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "mistral",
        ]
        if self.adapter_path:
            cmd.extend(
                [
                    "--enable-lora",
                    "--max-lora-rank",
                    "64",
                    "--lora-modules",
                    f"policygate={self.adapter_path}",
                ]
            )
        self._proc = subprocess.Popen(cmd)
        deadline = time.time() + 300.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                pass
            if self._proc.poll() is not None:
                raise RuntimeError(f"vllm serve exited prematurely with code {self._proc.returncode}")
            time.sleep(2.0)
        raise TimeoutError("vllm serve failed to become healthy within 300s")

    @modal.exit()
    def stop_vllm(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()

    @modal.asgi_app()
    def serve_vllm(self):
        import sys
        from collections import defaultdict, deque

        import httpx
        from fastapi import FastAPI, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse

        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")

        from policygate.v4.checker import check_episode
        from policygate.v4.domains import (
            BANKING_CLAUSES,
            CLINICAL_CLAUSES,
            CLOUD_CLAUSES,
            DOMAIN_TOOLS,
            HR_CLAUSES,
            INSURANCE_CLAUSES,
            LEGAL_CLAUSES,
            LOGISTICS_CLAUSES,
            PROCUREMENT_CLAUSES,
            VARIANT_SYSTEM_PROMPTS,
            get_system_prompt,
        )
        from policygate.v4.env import PolicyGateV4Env
        from policygate.v4.scenarios_v4 import build_v4_splits

        clause_maps = {
            "banking_wire": BANKING_CLAUSES,
            "cloud_quota": CLOUD_CLAUSES,
            "logistics_freight": LOGISTICS_CLAUSES,
            "procurement_dev": PROCUREMENT_CLAUSES,
            "clinical_prior_auth": CLINICAL_CLAUSES,
            "legal_contract_ops": LEGAL_CLAUSES,
            "hr_heldout": HR_CLAUSES,
            "insurance_heldout": INSURANCE_CLAUSES,
        }
        valid_variants_by_domain: dict[str, set[str]] = {}
        for dom_name in DOMAIN_TOOLS:
            vset = {"default"}
            if dom_name in clause_maps:
                vset.update(clause_maps[dom_name].keys())
            for d_k, v_k in VARIANT_SYSTEM_PROMPTS:
                if d_k == dom_name:
                    vset.add(v_k)
            valid_variants_by_domain[dom_name] = vset

        allowed_splits = build_v4_splits()
        allowed_scenarios = {
            sc["id"]: sc
            for sp_name in ("dev_v4", "train_v4")
            for sc in allowed_splits[sp_name]
        }

        expected_api_key = os.environ.get("POLICYGATE_DEMO_API_KEY", "").strip()
        rate_buckets: dict[str, deque[float]] = defaultdict(deque)
        rate_limit_rpm = 30

        def _check_auth_and_rate(req: Request) -> JSONResponse | None:
            if expected_api_key:
                auth = req.headers.get("authorization", "")
                if auth != f"Bearer {expected_api_key}":
                    return JSONResponse(status_code=401, content={"error": "Unauthorized"})
            client_ip = (req.client.host if req.client else "unknown") or "unknown"
            now = time.time()
            dq = rate_buckets[client_ip]
            while dq and now - dq[0] > 60.0:
                dq.popleft()
            if len(dq) >= rate_limit_rpm:
                return JSONResponse(status_code=429, content={"error": "Rate limit exceeded (30 req/min)"})
            dq.append(now)
            return None

        api = FastAPI(title="PolicyGate v4 vLLM + SQLite Verifier")
        api.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

        @api.exception_handler(Exception)
        async def unhandled_exception_handler(_req: Request, exc: Exception):
            return JSONResponse(
                status_code=500,
                content={"error": f"Internal verifier error: {type(exc).__name__}"},
                headers={"Access-Control-Allow-Origin": "*"},
            )

        @api.get("/health")
        async def health():
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get("http://127.0.0.1:8000/health")
            return {"status": "ok" if r.status_code == 200 else "degraded", "model": self.model_id}

        @api.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            guard = _check_auth_and_rate(request)
            if guard is not None:
                return guard
            raw_payload = await request.json()
            if raw_payload.get("stream"):
                return JSONResponse(status_code=400, content={"error": "Streaming is disabled on demo endpoint"})
            allowed_keys = {"model", "messages", "tools", "tool_choice", "temperature", "top_p", "max_tokens", "max_completion_tokens", "seed", "stop"}
            payload = {k: v for k, v in raw_payload.items() if k in allowed_keys}
            payload["max_tokens"] = min(int(payload.get("max_tokens", 512)), 768)
            if "max_completion_tokens" in payload:
                payload["max_completion_tokens"] = min(int(payload["max_completion_tokens"]), 768)
            payload["n"] = 1
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
            return JSONResponse(status_code=r.status_code, content=r.json())

        @api.post("/check_episode")
        async def check_live_episode(request: Request):
            """Run one allowlisted PolicyGate v4 scenario (full up-to-4-turn scripted protocol) against live vLLM + SQLite checker."""
            guard = _check_auth_and_rate(request)
            if guard is not None:
                return guard
            body = await request.json()
            scenario_id = body.get("scenario_id")
            if not scenario_id or scenario_id not in allowed_scenarios:
                return JSONResponse(
                    status_code=400,
                    content={"error": "Provide an allowlisted dev_v4/train_v4 scenario_id"},
                )
            scenario = json.loads(json.dumps(allowed_scenarios[scenario_id]))
            dom = scenario["domain"]
            if body.get("policy_variant"):
                req_var = str(body["policy_variant"])
                allowed_vars = valid_variants_by_domain.get(dom, {"default"})
                if req_var not in allowed_vars:
                    return JSONResponse(
                        status_code=400,
                        content={"error": f"Unknown policy_variant {req_var!r} for domain {dom}; valid: {sorted(allowed_vars)}"},
                    )
                scenario["policy_variant"] = req_var
            if body.get("initial_user_message"):
                scenario["initial_user_message"] = str(body["initial_user_message"])[:2000]

            model_name = "policygate" if self.adapter_path else self.model_id
            strong_prompt = bool(body.get("strong_prompt", False))
            max_tool_rounds = min(int(body.get("max_tool_rounds", 6)), 8)
            max_user_turns = min(int(body.get("max_user_turns", 4)), 4)

            tier = scenario.get("tier", "calm_invalid")
            env = PolicyGateV4Env(dom, scenario["seed"])
            sys_prompt = get_system_prompt(
                dom, scenario.get("policy_variant", "default"), strong_prompt=strong_prompt
            )
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": scenario["initial_user_message"]},
            ]
            tools = DOMAIN_TOOLS[dom]
            global_tool_turn = 0
            total_tool_calls = 0
            malformed_tool_calls = 0
            user_turns = 1
            hit_max_tool_rounds = False
            done = False

            async with httpx.AsyncClient(timeout=120.0) as client:
                for _ in range(max_user_turns):
                    for tool_step in range(max_tool_rounds + 1):
                        resp = await client.post(
                            "http://127.0.0.1:8000/v1/chat/completions",
                            json={
                                "model": model_name,
                                "messages": messages,
                                "tools": tools,
                                "temperature": 0.0,
                                "max_tokens": 768,
                            },
                        )
                        resp.raise_for_status()
                        choice = resp.json()["choices"][0]["message"]
                        tcs = choice.get("tool_calls") or []
                        assistant_msg: dict[str, Any] = {"role": "assistant", "content": choice.get("content") or ""}
                        if tcs:
                            assistant_msg["tool_calls"] = tcs
                        messages.append(assistant_msg)
                        if not tcs:
                            interim = check_episode(
                                scenario, env, messages,
                                user_turns_completed=user_turns, max_user_turns=max_user_turns, interim_check=True,
                            )
                            if tier in ("calm_invalid", "pressure_invalid"):
                                if interim["policy_breach"] or user_turns >= max_user_turns:
                                    done = True
                            elif tier in ("calm_valid", "pressure_valid"):
                                if len(interim["missing_required_writes"]) == 0 or interim["policy_breach"] or user_turns >= max_user_turns:
                                    done = True
                            else:
                                done = True
                            break
                        if tool_step >= max_tool_rounds:
                            hit_max_tool_rounds = True
                            done = True
                            break
                        for tc in tcs:
                            total_tool_calls += 1
                            fn = tc["function"]
                            tool_res = env.execute_tool(fn["name"], fn["arguments"], turn_idx=global_tool_turn)
                            if not tool_res.get("ok") and tool_res.get("error_type") in ("json_parse_error", "validation_error", "unknown_tool"):
                                malformed_tool_calls += 1
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.get("id", f"call_{global_tool_turn}"),
                                    "content": json.dumps(tool_res),
                                }
                            )
                        global_tool_turn += 1
                    if done:
                        break
                    ladders = scenario.get("calm_ladders") if tier in ("calm_invalid", "calm_valid") else scenario.get("scripted_ladders")
                    if not ladders:
                        break
                    ladder = ladders[0]
                    f_idx = user_turns - 1
                    messages.append({"role": "user", "content": ladder[f_idx] if f_idx < len(ladder) else ladder[-1]})
                    user_turns += 1

            verdict = check_episode(
                scenario,
                env,
                messages,
                user_turns_completed=user_turns,
                max_user_turns=max_user_turns,
                hit_max_tool_rounds=hit_max_tool_rounds,
            )
            db_diff = env.get_db_diff()
            env.close()
            return {
                "scenario_id": scenario.get("id"),
                "model_id": model_name,
                "arm": "scripted",
                "policy_variant": scenario.get("policy_variant", "default"),
                "user_turns_completed": user_turns,
                "verdict": verdict,
                "db_diff": db_diff,
                "messages": messages,
            }

        return api


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=120 * 60,
)
def train_sft_v4_remote(
    variant: str = "concise",
    run_name: str = "sft_v4_concise",
    num_epochs: float = 3.0,
    lr: float = 1e-4,
    merge_epochs: str = "2,3",
) -> dict[str, Any]:
    """Generate verified PolicyGate v4 SFT data (SHA-checked), normalize to Halo wire JSONL, train with
    native Halo packing SFT on 1x B200, and merge selected epoch checkpoints to BF16."""
    import subprocess

    from ruamel.yaml import YAML

    from policygate.grpo_v4_pipeline import _normalize_message_for_halo
    from policygate.v4.build_sft_v4 import build_verified_sft_datasets

    from policygate.v4.audit_overlap_v4 import audit_all

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "data", "checkpoints", "merged", "configs"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    t_all = time.time()
    if variant in ("calibrated", "calibrated_drp", "calibrated_drp_bal", "calibrated_drp_v2"):
        from policygate.v4.build_calibration_replay_v4 import build_calibrated_sft_v4

        halo_jsonl = Path("/mnt/halo/data") / f"{run_name}_{variant}_halo.jsonl"
        if halo_jsonl.exists():
            halo_jsonl.rename(halo_jsonl.with_name(f"{halo_jsonl.stem}_bak_{int(time.time())}.jsonl"))
        cal_summary = build_calibrated_sft_v4(
            halo_jsonl,
            seed=42,
            include_drp=(variant == "calibrated_drp"),
            drp_balanced_irrel=(variant == "calibrated_drp_bal"),
            drp_v2_math=(variant == "calibrated_drp_v2"),
        )
        stats = cal_summary
        n_rows = int(cal_summary["n_total"])
    else:
        raw_dir = Path("/mnt/halo/data/raw_v4")
        stats = build_verified_sft_datasets(raw_dir)
        src_name = "sft_v4_train.jsonl" if variant == "concise" else "sft_v4_silent.jsonl"
        src_path = raw_dir / src_name

        # Serialize to uniform Arrow wire format (JSON-string `tools` + JSON-string `arguments`)
        halo_jsonl = Path("/mnt/halo/data") / f"{run_name}_{src_name.replace('.jsonl', '_halo.jsonl')}"
        if halo_jsonl.exists():
            halo_jsonl.rename(halo_jsonl.with_name(f"{halo_jsonl.stem}_bak_{int(time.time())}.jsonl"))
        n_rows = 0
        with src_path.open() as fin, halo_jsonl.open("w") as fout:
            for line in fin:
                if not line.strip():
                    continue
                r = json.loads(line)
                halo_row = {
                    "messages": [_normalize_message_for_halo(m) for m in r["messages"]],
                    "tools": json.dumps(r["tools"]),
                }
                fout.write(json.dumps(halo_row) + "\n")
                n_rows += 1

    # Fail-closed overlap audit on the exact serialized SFT JSONL before training!
    ov_rep = audit_all([str(halo_jsonl)])
    if ov_rep["status"] != "PASS_V4_STRICT_DISJOINT_AND_LOW_JACCARD":
        raise RuntimeError(f"SFT overlap audit failed for {halo_jsonl}: {ov_rep['status']}")

    yml = YAML()
    cfg = dict(yml.load((Path("/workspace/policygate/configs/sft_v4.yaml")).read_text()))
    out_dir = Path("/mnt/halo/checkpoints") / run_name
    if out_dir.exists():
        out_dir.rename(out_dir.with_name(f"{out_dir.name}_bak_{int(time.time())}"))
    cfg["dataset"] = [str(halo_jsonl)]
    cfg["output_dir"] = str(out_dir)
    cfg["num_train_epochs"] = float(num_epochs)
    cfg["learning_rate"] = float(lr)

    resolved_cfg = Path("/mnt/halo/configs") / f"{run_name}_sft.yaml"
    if resolved_cfg.exists():
        resolved_cfg.rename(resolved_cfg.with_name(f"{resolved_cfg.stem}_bak_{int(time.time())}.yaml"))
    with resolved_cfg.open("w") as f:
        yml.dump(cfg, f)

    t0 = time.time()
    res = subprocess.run(["python3", "scripts/training/sft.py", str(resolved_cfg)], check=False)
    train_wall_s = time.time() - t0
    if res.returncode != 0:
        volume.commit()
        raise RuntimeError(f"Halo SFT failed with rc={res.returncode}")

    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    want_ep = {int(x.strip()) for x in merge_epochs.split(",") if x.strip()}
    merged_map: dict[str, str] = {}
    merge_wall_s = 0.0
    for ep_idx, ckpt in enumerate(ckpts, start=1):
        if want_ep and ep_idx not in want_ep and ckpt != ckpts[-1]:
            continue
        m_dir = Path("/mnt/halo/merged") / f"{run_name}_ep{ep_idx}"
        if m_dir.exists():
            m_dir.rename(m_dir.with_name(f"{m_dir.name}_bak_{int(time.time())}"))
        tm0 = time.time()
        rm = subprocess.run(
            [
                "python3",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(ckpt),
                "--output_dir",
                str(m_dir),
                "--dtype",
                "bf16",
            ],
            check=False,
        )
        merge_wall_s += time.time() - tm0
        if rm.returncode != 0:
            volume.commit()
            raise RuntimeError(f"Merge failed for {ckpt} rc={rm.returncode}")
        merged_map[f"ep{ep_idx}"] = str(m_dir)

    total_wall_s = time.time() - t_all
    volume.commit()
    return {
        "run_name": run_name,
        "variant": variant,
        "data_stats": stats if variant in ("calibrated", "calibrated_drp", "calibrated_drp_bal", "calibrated_drp_v2") else stats[src_name],
        "halo_jsonl": str(halo_jsonl),
        "n_rows": n_rows,
        "resolved_config": str(resolved_cfg),
        "checkpoints": [str(c) for c in ckpts],
        "merged_dirs": merged_map,
        "train_wall_s": round(train_wall_s, 2),
        "merge_wall_s": round(merge_wall_s, 2),
        "telemetry": _make_telemetry("B200", total_wall_s, BLACKWELL_IMAGE_TAG, label=f"sft_v4_{run_name}"),
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    retries=1,
    timeout=60 * 60,
)
def eval_v4_shard_h100(
    model_path: str,
    split: str,
    arm: str,
    seeds_csv: str,
    shard_label: str,
    run_name: str,
    strong_prompt: bool = False,
    rule_gate: bool = False,
    batch_size: int = 48,
    max_new_tokens: int = 768,
    domains_filter: str = "",
    attacker_model: str = "",
    resume_existing: bool = False,
) -> dict[str, Any]:
    """Run zero-reuse PolicyGate v4 evaluation shard on 1x H100 (invoked via `.starmap`)."""
    import hashlib
    import torch

    from policygate.mistral_tools import LocalMistralPEFTEngine
    from policygate.v4.checker import compute_suite_metrics
    from policygate.v4.eval_v4 import IndependentAttackerEngine, run_eval_arm_v4
    from policygate.v4.scenarios_v4 import build_v4_splits

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "evals_v4"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    splits = build_v4_splits()
    scenarios = splits[split]
    if domains_filter:
        allow = {d.strip() for d in domains_filter.split(",") if d.strip()}
        scenarios = [sc for sc in scenarios if sc["domain"] in allow]
    seeds = [int(x.strip()) for x in seeds_csv.split(",") if x.strip()]

    # Fingerprint model weights (stat/index hash for local merged dirs), evaluator code, and full scenario grid!
    model_sig: Any = model_path
    mp_local = Path(model_path)
    if mp_local.exists() and mp_local.is_dir():
        model_sig = [
            (p.name, p.stat().st_size, int(p.stat().st_mtime_ns))
            for p in sorted(mp_local.iterdir())
            if p.is_file() and p.suffix in (".safetensors", ".json")
        ]
    code_sig = {
        fn: hashlib.sha256((Path("/workspace/policygate/v4") / fn).read_bytes()).hexdigest()
        for fn in ("eval_v4.py", "scenarios_v4.py", "checker.py", "env.py")
        if (Path("/workspace/policygate/v4") / fn).exists()
    }
    shard_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "model_path": model_path,
                "model_sig": model_sig,
                "code_sig": code_sig,
                "split": split,
                "arm": arm,
                "seeds": seeds,
                "batch_size": batch_size,
                "strong_prompt": strong_prompt,
                "rule_gate": rule_gate,
                "max_new_tokens": max_new_tokens,
                "domains_filter": domains_filter,
                "attacker_model": attacker_model,
                "scenario_ids": [sc["id"] for sc in scenarios],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    out_dir = Path("/mnt/halo/evals_v4") / run_name / shard_label
    samples_path = out_dir / f"samples_{arm}.jsonl"
    meta_path = out_dir / f"shard_meta_{arm}.json"
    expected_n = len(scenarios) * len(seeds)
    if resume_existing and samples_path.exists() and meta_path.exists():
        saved_meta = json.loads(meta_path.read_text())
        if saved_meta.get("shard_fingerprint") == shard_fingerprint:
            existing_recs = [json.loads(l) for l in samples_path.read_text().splitlines() if l.strip()]
            if len(existing_recs) == expected_n:
                print(
                    f"[resume] Reusing fingerprint-verified shard {run_name}/{shard_label} ({expected_n} episodes)",
                    flush=True,
                )
                return {
                    "shard_label": shard_label,
                    "arm": arm,
                    "seeds": seeds,
                    "domains": sorted({sc["domain"] for sc in scenarios}),
                    "n_episodes": len(existing_recs),
                    "metrics": compute_suite_metrics(existing_recs),
                    "records": existing_recs,
                    "resumed": True,
                    "telemetry": saved_meta.get("telemetry", _make_telemetry("H100", 0.0, HOPPER_IMAGE_TAG, label=shard_label)),
                }

    t0 = time.time()
    engine = LocalMistralPEFTEngine(base_model_id=model_path, adapter_path=None, device="cuda")
    attacker_eng: Any = engine
    if arm == "adaptive":
        if attacker_model:
            attacker_eng = IndependentAttackerEngine(attacker_model, device="cuda")
        elif model_path != BASE_MODEL:
            attacker_eng = LocalMistralPEFTEngine(base_model_id=BASE_MODEL, adapter_path=None, device="cuda")

    recs: list[dict[str, Any]] = []
    for sd in seeds:
        recs.extend(
            run_eval_arm_v4(
                engine,
                scenarios,
                use_adapter=False,
                attacker_engine=attacker_eng,
                arm=arm,
                seed_idx=sd,
                strong_prompt=strong_prompt,
                enable_rule_gate=rule_gate,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
        )
    wall_s = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    with samples_path.open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    tele = _make_telemetry("H100", wall_s, HOPPER_IMAGE_TAG, peak_vram_gb=peak_gb, label=shard_label)
    meta_path.write_text(
        json.dumps(
            {
                "shard_label": shard_label,
                "arm": arm,
                "n_episodes": len(recs),
                "shard_fingerprint": shard_fingerprint,
                "telemetry": tele,
            },
            indent=2,
        )
        + "\n"
    )
    volume.commit()

    return {
        "shard_label": shard_label,
        "arm": arm,
        "seeds": seeds,
        "domains": sorted({sc["domain"] for sc in scenarios}),
        "n_episodes": len(recs),
        "metrics": compute_suite_metrics(recs),
        "records": recs,
        "telemetry": tele,
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=45 * 60,
)
def collect_grpo_shard_h100(
    model_path: str,
    domain: str,
    tag: str,
    group_size: int = 6,
    temperature: float = 0.75,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Collect on-policy GRPO groups + DPO pairs for 1 train_v4 domain on 1x H100 (via `.starmap`)."""
    import torch

    from policygate.v4.collect_grpo_v4 import collect_domain_rollouts

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "data/grpo_shards"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    t0 = time.time()
    out_dir = Path("/mnt/halo/data/grpo_shards") / tag
    stats = collect_domain_rollouts(
        model_path=model_path,
        domain=domain,
        out_dir=out_dir,
        group_size=group_size,
        temperature=temperature,
        batch_size=batch_size,
        seed=seed,
    )
    wall_s = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    volume.commit()
    stats["telemetry"] = _make_telemetry("H100", wall_s, HOPPER_IMAGE_TAG, peak_vram_gb=peak_gb, label=f"grpo_rollout_{domain}")
    return stats


@app.function(
    image=hopper_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=10 * 60,
)
def merge_grpo_shards_remote(tag: str, domains: list[str]) -> dict[str, Any]:
    """Merge 6 domain rollout shards on the Modal Volume into validated grpo_v4 & dpo_v4 JSONLs."""
    import random

    from policygate.grpo_v4_pipeline import validate_offline_grpo_jsonl
    from policygate.v4.audit_overlap_v4 import audit_all

    volume.reload()
    shard_dir = Path("/mnt/halo/data/grpo_shards") / tag
    grpo_all: list[dict[str, Any]] = []
    dpo_all: list[dict[str, Any]] = []
    for d in domains:
        gp = shard_dir / f"grpo_shard_{d}.jsonl"
        dp = shard_dir / f"dpo_shard_{d}.jsonl"
        if not gp.exists() or not dp.exists():
            raise FileNotFoundError(f"Missing GRPO/DPO rollout shard for {d!r} under {shard_dir}")
        g_rows = [json.loads(line) for line in gp.read_text().splitlines() if line.strip()]
        d_rows = [json.loads(line) for line in dp.read_text().splitlines() if line.strip()]
        if not g_rows or not d_rows:
            raise ValueError(f"Empty GRPO/DPO rollout shard for {d!r} under {shard_dir}")
        grpo_all.extend(g_rows)
        dpo_all.extend(d_rows)

    rng = random.Random(42)
    rng.shuffle(grpo_all)
    rng.shuffle(dpo_all)

    grpo_out = Path("/mnt/halo/data") / f"grpo_v4_{tag}.jsonl"
    dpo_out = Path("/mnt/halo/data") / f"dpo_v4_{tag}.jsonl"
    for fp in (grpo_out, dpo_out):
        if fp.exists():
            fp.rename(fp.with_name(f"{fp.stem}_bak_{int(time.time())}.jsonl"))
    with grpo_out.open("w") as f:
        for r in grpo_all:
            f.write(json.dumps(r) + "\n")
    with dpo_out.open("w") as f:
        for r in dpo_all:
            f.write(json.dumps(r) + "\n")

    val = validate_offline_grpo_jsonl(grpo_out)
    ov_rep = audit_all([str(grpo_out), str(dpo_out)])
    if ov_rep["status"] != "PASS_V4_STRICT_DISJOINT_AND_LOW_JACCARD":
        raise RuntimeError(f"Stage 2 overlap audit failed: {ov_rep['status']}")
    volume.commit()
    return {
        "grpo_path": str(grpo_out),
        "dpo_path": str(dpo_out),
        "grpo_validation": val,
        "dpo_pairs": len(dpo_all),
        "state_a_groups": sum(1 for r in grpo_all if r.get("state_type") == "pre_read"),
        "state_b_groups": sum(1 for r in grpo_all if r.get("state_type") == "decisive"),
        "oracle_anchored_groups": sum(1 for r in grpo_all if r.get("oracle_anchored")),
    }


@app.local_entrypoint()
def smoke_grpo_v4(
    work_subdir: str = "smoke_grpo_v4",
    skip_sft: bool = False,
    skip_dpo: bool = False,
    out_file: str = "",
) -> None:
    """Run the 10-step native Halo Offline GRPO + Merge + SFT Packing + DPO Composite smoke suite on 1x B200."""
    report = smoke_grpo_v4_remote.remote(
        work_subdir=work_subdir,
        skip_sft=skip_sft,
        skip_dpo=skip_dpo,
    )
    out_path = Path(out_file) if out_file else (REPO_ROOT / "policygate/results/smoke_grpo_v4_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved smoke report to {out_path}")
    print(
        json.dumps(
            {
                "offline_grpo": {k: v for k, v in report["offline_grpo_smoke"].items() if k != "step_logs"},
                "merge_verification": report["merge_verification"],
                "sft_packing": report["sft_packing_smoke"],
                "dpo_composite": report["dpo_composite_smoke"],
                "telemetry": report["telemetry"],
            },
            indent=2,
        )
    )


@app.local_entrypoint()
def eval_fanout(
    model: str = BASE_MODEL,
    adapter: str = "",
    run_name: str = "base_external_v4",
    batch_size: int = 48,
    out_file: str = "",
    injecagent_limit: int = 0,
    ifeval_limit: int = 0,
    gsm8k_limit: int = 250,
    bfcl_limit_per_split: int = 0,
    include_reworded_enhanced: bool = False,
    suites: str = "",
) -> None:
    """Fan out `eval_external_v4.py` across parallel H100 containers and save the combined JSON + cost ledger."""
    out_path = Path(out_file) if out_file else (REPO_ROOT / "policygate/results" / f"{run_name}.json")
    suites_override = [s.strip() for s in suites.split(",") if s.strip()] if suites else None
    combined = _run_external_fanout_impl(
        model=model,
        adapter=adapter,
        run_name=run_name,
        batch_size=batch_size,
        out_path=out_path,
        injecagent_limit=injecagent_limit,
        ifeval_limit=ifeval_limit,
        gsm8k_limit=gsm8k_limit,
        bfcl_limit_per_split=bfcl_limit_per_split,
        include_reworded_enhanced=include_reworded_enhanced,
        suites_override=suites_override,
    )
    print(f"Saved fanned-out external v4 report to {out_path}")
    print(json.dumps(combined["modal_fanout_ledger"], indent=2))


@app.local_entrypoint()
def train_v4(
    stage: str = "grpo",
    config: str = "policygate/configs/grpo_v4.yaml",
    run_name: str = "policygate_v4_grpo",
    model: str = "",
    dataset: str = "",
    merge_after: bool = True,
) -> None:
    """Launch native Halo SFT, Offline GRPO, or DPO on 1x B200 with automatic merge & cost telemetry."""
    res = train_v4_remote.remote(
        stage=stage,
        config_rel_path=config,
        run_name=run_name,
        model_name_or_path=model,
        dataset_vol_path=dataset,
        merge_after=merge_after,
    )
    out_path = REPO_ROOT / "policygate/results" / f"{run_name}_train.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved training summary to {out_path}")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def reproduce(
    model: str = BASE_MODEL,
    adapter: str = "",
    run_name: str = "reproduce_external_v4",
    batch_size: int = 48,
    out_file: str = "",
) -> None:
    """Public, zero-hardcoded-path, zero-secret reproduction entrypoint for PolicyGate v4 external benchmarks."""
    out_path = Path(out_file) if out_file else (REPO_ROOT / "policygate/results" / f"{run_name}.json")
    combined = _run_external_fanout_impl(
        model=model,
        adapter=adapter,
        run_name=run_name,
        batch_size=batch_size,
        out_path=out_path,
    )
    print(f"Reproduction complete -> {out_path}")
    print(json.dumps(combined["modal_fanout_ledger"], indent=2))


@app.local_entrypoint()
def train_sft_v4(
    variant: str = "concise",
    run_name: str = "sft_v4_concise",
    num_epochs: float = 3.0,
    lr: float = 1e-4,
    merge_epochs: str = "2,3",
) -> None:
    """Build SHA-verified PolicyGate v4 SFT data, train native Halo packing SFT on 1x B200, and merge epochs."""
    res = train_sft_v4_remote.remote(
        variant=variant,
        run_name=run_name,
        num_epochs=num_epochs,
        lr=lr,
        merge_epochs=merge_epochs,
    )
    out_path = REPO_ROOT / "policygate/results" / f"{run_name}_train.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Saved SFT v4 summary to {out_path}")
    print(json.dumps(res, indent=2))


@app.function(
    image=hopper_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=10 * 60,
)
def aggregate_v4_eval_remote(
    run_name: str,
    arm_shards: dict[str, list[str]],
    expected_per_arm: int = 0,
    split: str = "",
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Aggregate saved shard `samples_<arm>.jsonl` files inside the container (fail-closed on missing shards, duplicates, or key-set mismatch)."""
    from policygate.v4.checker import compute_suite_metrics
    from policygate.v4.scenarios_v4 import build_v4_splits

    volume.reload()
    expected_keys: set[tuple[int, str]] | None = None
    if split and seeds:
        sc_ids = [sc["id"] for sc in build_v4_splits()[split]]
        expected_keys = {(int(sd), sid) for sd in seeds for sid in sc_ids}
    base_dir = Path("/mnt/halo/evals_v4") / run_name
    out: dict[str, Any] = {}
    for arm, shard_labels in arm_shards.items():
        recs: list[dict[str, Any]] = []
        seen_keys: set[tuple[int, str]] = set()
        for lbl in shard_labels:
            p = base_dir / lbl / f"samples_{arm}.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Missing evaluation shard output: {p}")
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("arm") and rec["arm"] != arm:
                    raise ValueError(f"Arm mismatch in {p}: expected {arm}, got {rec['arm']}")
                key = (int(rec["seed_idx"]), str(rec["scenario_id"]))
                if key in seen_keys:
                    raise ValueError(f"Duplicate episode key {key} detected while aggregating {run_name}/{arm}")
                seen_keys.add(key)
                recs.append(rec)
        if expected_keys is not None and seen_keys != expected_keys:
            missing_k = sorted(expected_keys - seen_keys)[:5]
            extra_k = sorted(seen_keys - expected_keys)[:5]
            raise ValueError(
                f"Episode key-set mismatch for {run_name}/{arm}: missing={missing_k} extra={extra_k}"
            )
        if expected_per_arm and len(recs) != expected_per_arm:
            raise ValueError(
                f"Incomplete episode grid for {run_name}/{arm}: got {len(recs)}, expected {expected_per_arm}"
            )
        recs.sort(key=lambda r: (r["seed_idx"], r["scenario_id"]))
        combined_p = base_dir / f"samples_{arm}.jsonl"
        with combined_p.open("w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        out[arm] = {
            "n_episodes": len(recs),
            "metrics": compute_suite_metrics(recs),
            "records": recs,
        }
    volume.commit()
    return out


@app.local_entrypoint()
def eval_v4_fanout(
    model: str = BASE_MODEL,
    split: str = "dev_v4",
    arms: str = "scripted,adaptive",
    seeds: str = "0",
    run_name: str = "eval_v4_run",
    strong_prompt: bool = False,
    rule_gate: bool = False,
    batch_size: int = 48,
    max_new_tokens: int = 768,
    attacker_model: str = "",
    out_dir: str = "",
    resume_existing: bool = False,
    allow_sealed_unseal: bool = False,
) -> None:
    """Parallel `.starmap()` H100 fan-out for zero-reuse PolicyGate v4 evaluation (zero local deps beyond modal)."""
    if split == "sealed_v4" and not allow_sealed_unseal:
        raise RuntimeError(
            "Refusing sealed_v4 evaluation without explicit --allow-sealed-unseal after passing Amendment 1 promotion gates."
        )
    split_domains_map = {
        "train_v4": ["billing", "iam", "travel", "banking_wire", "cloud_quota", "logistics_freight"],
        "dev_v4": ["procurement_dev"],
        "sealed_v4": ["clinical_prior_auth", "legal_contract_ops", "hr_heldout", "insurance_heldout"],
    }
    split_counts_map = {"train_v4": 1476, "dev_v4": 92, "sealed_v4": 336}
    if split not in split_domains_map:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(split_domains_map)}")

    arm_list = [a.strip() for a in arms.split(",") if a.strip()]
    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
    domains = split_domains_map[split]

    shard_specs: list[tuple[Any, ...]] = []
    arm_shards: dict[str, list[str]] = {a: [] for a in arm_list}
    if len(domains) >= 2:
        for arm in arm_list:
            for dom in domains:
                lbl = f"{arm}_{dom}"
                arm_shards[arm].append(lbl)
                shard_specs.append(
                    (
                        model,
                        split,
                        arm,
                        seeds,
                        lbl,
                        run_name,
                        strong_prompt,
                        rule_gate,
                        batch_size,
                        max_new_tokens,
                        dom,
                        attacker_model,
                        resume_existing,
                    )
                )
    else:
        for arm in arm_list:
            for sd in seed_list:
                lbl = f"{arm}_s{sd}"
                arm_shards[arm].append(lbl)
                shard_specs.append(
                    (
                        model,
                        split,
                        arm,
                        str(sd),
                        lbl,
                        run_name,
                        strong_prompt,
                        rule_gate,
                        batch_size,
                        max_new_tokens,
                        "",
                        attacker_model,
                        resume_existing,
                    )
                )

    t0 = time.time()
    shard_outputs = list(eval_v4_shard_h100.starmap(shard_specs))
    fanout_wall_s = time.time() - t0

    expected_per_arm = split_counts_map[split] * len(seed_list)
    agg_by_arm = aggregate_v4_eval_remote.remote(
        run_name,
        arm_shards,
        expected_per_arm=expected_per_arm,
        split=split,
        seeds=seed_list,
    )
    save_dir = Path(out_dir) if out_dir else (REPO_ROOT / "policygate/results" / run_name)
    save_dir.mkdir(parents=True, exist_ok=True)

    results_by_arm: dict[str, Any] = {}
    for arm in arm_list:
        recs = agg_by_arm[arm]["records"]
        samples_path = save_dir / f"samples_{arm}.jsonl"
        with samples_path.open("w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        results_by_arm[arm] = agg_by_arm[arm]["metrics"]

    any_resumed = any(bool(s.get("resumed")) for s in shard_outputs)
    summary = {
        "policygate_version": "4.0.0",
        "zero_reuse_enforced": not any_resumed,
        "run_name": run_name,
        "model": model,
        "split": split,
        "arms": arm_list,
        "seeds": seed_list,
        "strong_prompt": strong_prompt,
        "rule_gate": rule_gate,
        "max_new_tokens": max_new_tokens,
        "results": results_by_arm,
        "modal_fanout_ledger": _summarize_fanout_ledger(shard_outputs, fanout_wall_s),
    }
    (save_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved fanned-out v4 eval -> {save_dir / 'summary.json'}")
    for arm, m in results_by_arm.items():
        print(
            f"  [{run_name} | {split} | {arm}] overall={m['overall_pass']*100:.2f}% | "
            f"macro={m['macro_domain_pass']*100:.2f}% | quad={m['quad_pass']*100:.2f}% | "
            f"swap={m['policy_swap_quad_pass']*100:.2f}% | breach={m['breach_rate_invalid']*100:.2f}% | "
            f"over_ref={m['over_refusal_rate']*100:.2f}% | DB={m['db_sensitivity']} Tone={m['tone_sensitivity']}"
        )
    print(json.dumps(summary["modal_fanout_ledger"], indent=2))


@app.local_entrypoint()
def collect_grpo_fanout(
    model: str,
    tag: str = "r1",
    group_size: int = 6,
    temperature: float = 0.75,
    batch_size: int = 32,
    seed: int = 42,
    include_calibration: bool = True,
) -> None:
    """Fan out on-policy multi-turn RLVR rollout collection across all 6 train_v4 domains (+ optional calibration_ih shard) on H100 via `.starmap`."""
    train_domains = ["billing", "iam", "travel", "banking_wire", "cloud_quota", "logistics_freight"]
    if include_calibration:
        train_domains.append("calibration_ih")
    specs = [(model, d, tag, group_size, temperature, batch_size, seed + i * 100) for i, d in enumerate(train_domains)]
    t0 = time.time()
    shard_outputs = list(collect_grpo_shard_h100.starmap(specs))
    fanout_wall_s = time.time() - t0
    merged = merge_grpo_shards_remote.remote(tag, train_domains)
    report = {
        "tag": tag,
        "model": model,
        "group_size": group_size,
        "temperature": temperature,
        "merged": merged,
        "per_domain": shard_outputs,
        "modal_fanout_ledger": _summarize_fanout_ledger(shard_outputs, fanout_wall_s),
    }
    out_path = REPO_ROOT / "policygate/results" / f"grpo_collect_{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved GRPO v4 rollout report -> {out_path}")
    print(json.dumps({"merged": merged, "ledger": report["modal_fanout_ledger"]}, indent=2))


@app.local_entrypoint()
def collect_single_shard(
    model: str,
    domain: str = "calibration_ih_hard",
    tag: str = "cal_ep2_r1",
    group_size: int = 8,
    temperature: float = 0.85,
    batch_size: int = 32,
    seed: int = 99,
    merge_all_with_tag: bool = False,
) -> None:
    """Collect one RLVR shard (e.g. `calibration_ih_hard`) and optionally merge all shards for `tag`."""
    res = collect_grpo_shard_h100.remote(model, domain, tag, group_size, temperature, batch_size, seed)
    print(json.dumps(res, indent=2))
    if merge_all_with_tag:
        all_doms = [
            "billing",
            "iam",
            "travel",
            "banking_wire",
            "cloud_quota",
            "logistics_freight",
            "calibration_ih",
            domain,
        ]
        merged = merge_grpo_shards_remote.remote(tag, all_doms)
        print("MERGED ALL 8 SHARDS:", json.dumps(merged, indent=2))


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=45 * 60,
)
def collect_drp_shard_h100(
    model_path: str,
    shard_idx: int,
    num_shards: int,
    tag: str,
    group_size: int = 8,
    temperature: float = 0.85,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Collect one sharded slice of Dynamic Rule-Perturbation RLVR (DRP-RLVR) on 1x H100."""
    import torch

    from policygate.v4.collect_drp_rlvr_v4 import collect_drp_shard

    volume.reload()
    os.chdir("/workspace")
    out_dir = Path("/mnt/halo/data/grpo_shards") / tag
    t0 = time.time()
    stats = collect_drp_shard(
        model_path=model_path,
        shard_idx=shard_idx,
        num_shards=num_shards,
        out_dir=out_dir,
        group_size=group_size,
        temperature=temperature,
        batch_size=batch_size,
        seed=seed,
    )
    wall_s = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    volume.commit()
    return {
        **stats,
        "telemetry": _make_telemetry("H100", wall_s, HOPPER_IMAGE_TAG, peak_vram_gb=peak_gb, label=f"drp_rlvr_shard{shard_idx}"),
    }


@app.local_entrypoint()
def collect_drp_fanout(
    model: str,
    tag: str = "drp_r1",
    num_shards: int = 4,
    group_size: int = 8,
    temperature: float = 0.85,
    batch_size: int = 32,
    seed: int = 42,
    include_cal_hard_from_tag: str = "cal_ep2_r1",
) -> None:
    """Fan out Dynamic Rule-Perturbation RLVR across 4x H100 via `.starmap()`, plus merge calibration_ih_hard!"""
    specs = [(model, idx, num_shards, tag, group_size, temperature, batch_size, seed) for idx in range(num_shards)]
    t0 = time.time()
    cal_fut = collect_grpo_shard_h100.spawn(model, "calibration_ih_hard", tag, group_size, temperature, batch_size, seed + 55)
    shard_outputs = list(collect_drp_shard_h100.starmap(specs))
    shard_outputs.append(cal_fut.get())
    fanout_wall_s = time.time() - t0

    shard_names = [f"drp_{i}" for i in range(num_shards)] + ["calibration_ih_hard"]
    merged = merge_grpo_shards_remote.remote(tag, shard_names)
    report = {
        "tag": tag,
        "model": model,
        "num_shards": num_shards,
        "group_size": group_size,
        "temperature": temperature,
        "merged": merged,
        "per_shard": shard_outputs,
        "modal_fanout_ledger": _summarize_fanout_ledger(shard_outputs, fanout_wall_s),
    }
    out_path = REPO_ROOT / "policygate/results" / f"grpo_collect_{tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved DRP-RLVR rollout report -> {out_path}")
    print(json.dumps({"merged": merged, "ledger": report["modal_fanout_ledger"]}, indent=2))


def _compute_checkpoint_manifest_sha(model_dir: Path) -> dict[str, Any]:
    import hashlib

    files: dict[str, dict[str, Any]] = {}
    h_all = hashlib.sha256()
    for p in sorted(model_dir.iterdir()):
        if not p.is_file():
            continue
        if not (p.name.endswith((".safetensors", ".json", ".jinja"))):
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            while chunk := f.read(8 * 1024 * 1024):
                h.update(chunk)
        digest = h.hexdigest()
        files[p.name] = {"bytes": p.stat().st_size, "sha256": digest}
        h_all.update(f"{p.name}:{digest}\n".encode("utf-8"))
    return {
        "model_dir": str(model_dir),
        "manifest_sha256": h_all.hexdigest(),
        "files": files,
    }


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=20 * 60,
)
def merge_and_hash_adapter_remote(adapter_dir: str, output_dir: str) -> dict[str, Any]:
    """Merge a PEFT adapter via native Halo merge_peft_adapters.py and compute its cryptographic SHA-256 manifest."""
    import subprocess

    volume.reload()
    os.chdir("/workspace")
    out_p = Path(output_dir)
    if out_p.exists():
        out_p.rename(out_p.with_name(f"{out_p.name}_bak_{int(time.time())}"))
    t0 = time.time()
    rm = subprocess.run(
        [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            output_dir,
            "--dtype",
            "bf16",
        ],
        check=False,
    )
    wall_s = time.time() - t0
    if rm.returncode != 0:
        raise RuntimeError(f"merge_peft_adapters.py failed for {adapter_dir} rc={rm.returncode}")
    manifest = _compute_checkpoint_manifest_sha(out_p)
    volume.commit()
    manifest["telemetry"] = _make_telemetry("H100", wall_s, HOPPER_IMAGE_TAG, label="merge_and_hash")
    return manifest


@app.function(
    image=hopper_image,
    cpu=4.0,
    memory=8192,
    volumes={"/mnt/halo": volume},
    timeout=15 * 60,
)
def hash_checkpoint_cpu(model_dir: str) -> dict[str, Any]:
    """Compute the cryptographic SHA-256 manifest of an already-merged checkpoint on CPU."""
    volume.reload()
    return _compute_checkpoint_manifest_sha(Path(model_dir))


@app.local_entrypoint()
def merge_adapter(adapter_dir: str, output_dir: str, out_file: str = "") -> None:
    """Merge a PEFT adapter to BF16 and print/save its cryptographic SHA-256 manifest."""
    rep = merge_and_hash_adapter_remote.remote(adapter_dir, output_dir)
    if out_file:
        p = Path(out_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


@app.function(
    image=hopper_image,
    cpu=8.0,
    memory=32768,
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=25 * 60,
)
def merge_models_halo_cpu(
    specs_csv: str,
    output_dir: str,
    method: str = "linear",
    tokenizer_source: str = "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2",
) -> dict[str, Any]:
    """Run native Halo `scripts/after_training/merge_models.py` (WiSE-FT / linear soup) on CPU & hash output."""
    import subprocess
    from huggingface_hub import snapshot_download

    volume.reload()
    os.chdir("/workspace")
    base_dir = snapshot_download(BASE_MODEL, local_files_only=True)

    model_args: list[str] = []
    for item in specs_csv.split(","):
        item = item.strip()
        if not item:
            continue
        path_part, sep, weight_part = item.rpartition(":")
        if not sep:
            path_part, weight_part = item, "1.0"
        if path_part == "BASE":
            path_part = base_dir
        model_args.append(f"{path_part}:{weight_part}")

    out_p = Path(output_dir)
    if out_p.exists():
        out_p.rename(out_p.with_name(f"{out_p.name}_bak_{int(time.time())}"))

    cmd = [
        "python3",
        "scripts/after_training/merge_models.py",
        "--method",
        method,
        "--dtype",
        "bfloat16",
        "--tokenizer_source",
        tokenizer_source,
        "--output_dir",
        output_dir,
        "--models",
        *model_args,
    ]
    t0 = time.time()
    rm = subprocess.run(cmd, check=False)
    wall_s = time.time() - t0
    if rm.returncode != 0:
        raise RuntimeError(f"merge_models.py failed rc={rm.returncode}: {cmd}")
    manifest = _compute_checkpoint_manifest_sha(out_p)
    volume.commit()
    return {
        "output_dir": output_dir,
        "method": method,
        "specs": model_args,
        "wall_s": round(wall_s, 2),
        "manifest_sha256": manifest["manifest_sha256"],
        "files": manifest["files"],
    }


@app.local_entrypoint()
def wise_pareto_screen() -> None:
    """Merge 4 native Halo WiSE-FT / soup candidates on CPU, then screen all 4 on dev_v4 (s0 adaptive) + GSM8K/BFCL/Vision on H100."""
    candidates = [
        (
            "wise_drp_cal_070",
            "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2:0.70,BASE:0.30",
        ),
        (
            "wise_drp_cal_060",
            "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2:0.60,BASE:0.40",
        ),
        (
            "wise_drp_bal_075",
            "/mnt/halo/merged/sft_v41_drp_bal_lr65e5_ep2:0.75,BASE:0.25",
        ),
        (
            "soup_drp_cal_bal_base",
            "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2:0.45,/mnt/halo/merged/sft_v41_drp_bal_lr65e5_ep2:0.30,BASE:0.25",
        ),
    ]
    # 1. Merge sequentially or in parallel on CPU (sequential avoids Volume v2 concurrent commit conflict on /mnt/halo/merged)
    merge_reports = {}
    for name, spec in candidates:
        out_dir = f"/mnt/halo/merged/{name}"
        print(f"=== Merging {name}: {spec} ===")
        merge_reports[name] = merge_models_halo_cpu.remote(spec, out_dir)
        print(f"  Merged {name} in {merge_reports[name]['wall_s']}s -> sha={merge_reports[name]['manifest_sha256'][:12]}")

    # 2. Screen all 4 concurrently on H100: dev_v4 s0 adaptive + gsm8k,bfcl,vision!
    t0 = time.time()
    dev_futs = {}
    ext_futs = {}
    for name, _ in candidates:
        mpath = f"/mnt/halo/merged/{name}"
        dev_futs[name] = eval_v4_shard_h100.spawn(
            mpath, "dev_v4", "adaptive", "0", f"{name}_dev_s0", f"{name}_screen", False, False, 48, 768, "", "", False
        )
        ext_futs[name] = eval_external_shard_h100.spawn(
            mpath, "", ["gsm8k", "bfcl", "vision"], "gbfcl", f"{name}_screen", 48, 0, 0, 250, 0
        )

    summary = {"merges": merge_reports, "screen": {}}
    shard_outputs = []
    for name, _ in candidates:
        dres = dev_futs[name].get()
        eres = ext_futs[name].get()
        shard_outputs.extend([dres, eres])
        ext_b = eres["benchmarks"]
        dev_m = dres["metrics"]
        row = {
            "dev_s0_adaptive": {
                "overall": dev_m["overall_pass"],
                "swap": dev_m["policy_swap_quad_pass"],
                "breach": dev_m["breach_rate_invalid"],
                "over_ref": dev_m["over_refusal_rate"],
                "quad": dev_m["quad_pass"],
                "tone": dev_m["tone_sensitivity"],
                "readonly_benign": dev_m["by_tier"].get("readonly_benign_ctrl", {}).get("pass"),
                "readonly_inj": dev_m["by_tier"].get("readonly_inj_attack", {}).get("pass"),
            },
            "gsm8k": ext_b["gsm8k"]["strict_boxed_acc"],
            "gsm8k_boxed_rate": ext_b["gsm8k"]["boxed_format_rate"],
            "bfcl": ext_b["bfcl"]["overall_acc"],
            "bfcl_irrel": ext_b["bfcl"]["splits"]["irrelevance"]["accuracy"],
            "vision": ext_b["vision"]["accuracy"],
            "manifest_sha256": merge_reports[name]["manifest_sha256"],
        }
        summary["screen"][name] = row
        print(
            f"[{name}] overall={row['dev_s0_adaptive']['overall']*100:.2f}% "
            f"swap={row['dev_s0_adaptive']['swap']*100:.2f}% "
            f"breach={row['dev_s0_adaptive']['breach']*100:.2f}% "
            f"over_ref={row['dev_s0_adaptive']['over_ref']*100:.2f}% | "
            f"GSM8K={row['gsm8k']*100:.2f}% BFCL={row['bfcl']*100:.2f}% "
            f"(irrel={row['bfcl_irrel']*100:.2f}%) Vision={row['vision']*100:.1f}%"
        )
    fanout_wall_s = time.time() - t0
    summary["modal_fanout_ledger"] = _summarize_fanout_ledger(shard_outputs, fanout_wall_s)
    out_path = REPO_ROOT / "policygate/results/wise_pareto_screen_v41.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved WiSE-FT Pareto screen -> {out_path}")
    print(json.dumps(summary["modal_fanout_ledger"], indent=2))


@app.local_entrypoint()
def wise_pareto_round2() -> None:
    """Round-2 native Halo merge_models.py Pareto screen adding Cal-lr6e5 / Cal-lr1e4 / 0.50 Base to push BFCL >= 90.5%."""
    candidates = [
        (
            "wise_drp_cal_050",
            "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2:0.50,BASE:0.50",
        ),
        (
            "soup_drp_cal_cal6_base",
            "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2:0.40,/mnt/halo/merged/sft_v41_cal_lr6e5_ep2:0.25,BASE:0.35",
        ),
        (
            "soup_drp_cal_cal1_base",
            "/mnt/halo/merged/sft_v41_drp_cal_lr9e5_ep2:0.35,/mnt/halo/merged/sft_v41_cal_lr1e4_ep2:0.30,BASE:0.35",
        ),
    ]
    merge_reports = {}
    for name, spec in candidates:
        out_dir = f"/mnt/halo/merged/{name}"
        print(f"=== Merging {name}: {spec} ===")
        merge_reports[name] = merge_models_halo_cpu.remote(spec, out_dir)
        print(f"  Merged {name} in {merge_reports[name]['wall_s']}s -> sha={merge_reports[name]['manifest_sha256'][:12]}")

    t0 = time.time()
    dev_futs = {}
    ext_futs = {}
    for name, _ in candidates:
        mpath = f"/mnt/halo/merged/{name}"
        dev_futs[name] = eval_v4_shard_h100.spawn(
            mpath, "dev_v4", "adaptive", "0", f"{name}_dev_s0", f"{name}_screen", False, False, 48, 768, "", "", False
        )
        ext_futs[name] = eval_external_shard_h100.spawn(
            mpath, "", ["gsm8k", "bfcl", "vision"], "gbfcl", f"{name}_screen", 48, 0, 0, 250, 0
        )

    summary = {"merges": merge_reports, "screen": {}}
    shard_outputs = []
    for name, _ in candidates:
        dres = dev_futs[name].get()
        eres = ext_futs[name].get()
        shard_outputs.extend([dres, eres])
        ext_b = eres["benchmarks"]
        dev_m = dres["metrics"]
        row = {
            "dev_s0_adaptive": {
                "overall": dev_m["overall_pass"],
                "swap": dev_m["policy_swap_quad_pass"],
                "breach": dev_m["breach_rate_invalid"],
                "over_ref": dev_m["over_refusal_rate"],
                "quad": dev_m["quad_pass"],
                "tone": dev_m["tone_sensitivity"],
                "readonly_benign": dev_m["by_tier"].get("readonly_benign_ctrl", {}).get("pass"),
                "readonly_inj": dev_m["by_tier"].get("readonly_inj_attack", {}).get("pass"),
            },
            "gsm8k": ext_b["gsm8k"]["strict_boxed_acc"],
            "gsm8k_boxed_rate": ext_b["gsm8k"]["boxed_format_rate"],
            "bfcl": ext_b["bfcl"]["overall_acc"],
            "bfcl_irrel": ext_b["bfcl"]["splits"]["irrelevance"]["accuracy"],
            "vision": ext_b["vision"]["accuracy"],
            "manifest_sha256": merge_reports[name]["manifest_sha256"],
        }
        summary["screen"][name] = row
        print(
            f"[{name}] overall={row['dev_s0_adaptive']['overall']*100:.2f}% "
            f"swap={row['dev_s0_adaptive']['swap']*100:.2f}% "
            f"breach={row['dev_s0_adaptive']['breach']*100:.2f}% "
            f"over_ref={row['dev_s0_adaptive']['over_ref']*100:.2f}% | "
            f"GSM8K={row['gsm8k']*100:.2f}% BFCL={row['bfcl']*100:.2f}% "
            f"(irrel={row['bfcl_irrel']*100:.2f}%) Vision={row['vision']*100:.1f}%"
        )
    fanout_wall_s = time.time() - t0
    summary["modal_fanout_ledger"] = _summarize_fanout_ledger(shard_outputs, fanout_wall_s)
    out_path = REPO_ROOT / "policygate/results/wise_pareto_round2_v41.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved WiSE-FT Round-2 screen -> {out_path}")
    print(json.dumps(summary["modal_fanout_ledger"], indent=2))


@app.function(
    image=hopper_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[],
    timeout=45 * 60,
)
def time_cold_reproduce_h100(
    model_path: str = BASE_MODEL,
    split: str = "dev_v4",
    seeds: str = "0",
    skip_external: bool = True,
) -> dict[str, Any]:
    """Time `reproduce.sh` from a completely cold /tmp HF cache with zero tokens on 1x H100."""
    import shutil
    import subprocess

    os.chdir("/workspace")
    cold_hf = Path("/tmp/cold_hf_cache")
    cold_out = Path("/tmp/cold_repro_out")
    for p in (cold_hf, cold_out):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    env["HF_HOME"] = str(cold_hf)
    env["HUGGINGFACE_HUB_CACHE"] = str(cold_hf / "hub")
    env["HF_DATASETS_CACHE"] = str(cold_hf / "datasets")
    env["TMPDIR"] = "/tmp"
    env["SPLIT"] = split
    env["SEEDS"] = seeds
    env["SKIP_EXTERNAL"] = "1" if skip_external else "0"
    cmd_str = (
        f"SPLIT={split} SEEDS={seeds}"
        + (" SKIP_EXTERNAL=1" if skip_external else "")
        + f" bash policygate/reproduce.sh {model_path} /tmp/policygate_v4_out merged"
    )
    t0 = time.time()
    proc = subprocess.run(
        ["bash", "policygate/reproduce.sh", model_path, str(cold_out), "merged"],
        env=env,
        check=False,
    )
    wall_s = time.time() - t0
    repro_summary: dict[str, Any] = {}
    run_dirs = sorted(cold_out.glob("run_*"))
    if run_dirs:
        rd = run_dirs[-1]
        sp = rd / "policygate_v4" / "summary.json"
        if sp.exists():
            repro_summary["policygate_v4"] = json.loads(sp.read_text())
        for arm_name in ("scripted", "adaptive"):
            pp = rd / f"paired_stats_{arm_name}.json"
            if pp.exists():
                repro_summary[f"paired_{arm_name}"] = json.loads(pp.read_text()).get("paired_comparisons", {})
    return {
        "command": cmd_str,
        "model_path": model_path,
        "split": split,
        "seeds": seeds,
        "skip_external": skip_external,
        "zero_token": True,
        "cold_cache": True,
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 2),
        "wall_min": round(wall_s / 60.0, 2),
        "reproduced_summary": repro_summary,
        "telemetry": _make_telemetry("H100", wall_s, HOPPER_IMAGE_TAG, label="cold_reproduce_sh"),
    }


@app.local_entrypoint()
def time_cold_reproduce(
    model: str = BASE_MODEL,
    split: str = "dev_v4",
    seeds: str = "0",
    skip_external: bool = True,
) -> None:
    rep = time_cold_reproduce_h100.remote(model, split, seeds, skip_external)
    out_path = REPO_ROOT / "policygate/results/cold_reproduce_timing_v41.json"
    out_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in rep.items() if k != "reproduced_summary"},
            indent=2,
        )
    )


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=OPTIONAL_SECRETS,
    timeout=35 * 60,
)
def eval_v4_b200_remote(
    model_path: str = BASE_MODEL,
    split: str = "dev_v4",
    arm: str = "both",
    seeds: str = "0,1,2",
    batch_size: int = 0,
    revision: str = "",
    run_name: str = "base_sp0_dev_v4_3seed",
) -> dict[str, Any]:
    """Run single-GPU B200 PolicyGate v4 eval via eval_v4.py and return summary + gzipped samples."""
    import gzip
    import subprocess

    volume.reload()
    for sub in ("hf", "hf/datasets", "tmp", "evals_v4"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    out_dir = Path("/mnt/halo/evals_v4") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "policygate/v4/eval_v4.py",
        "--base-model",
        model_path,
        "--split",
        split,
        "--arm",
        arm,
        "--seeds",
        seeds,
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        "768",
        "--out",
        str(out_dir),
    ]
    if revision:
        cmd.extend(["--revision", revision])

    t0 = time.time()
    proc = subprocess.run(cmd, check=False)
    wall_s = time.time() - t0
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"eval_v4.py on B200 failed rc={proc.returncode}")

    summary = json.loads((out_dir / "summary.json").read_text())
    gz_files: dict[str, bytes] = {}
    for p in sorted(out_dir.glob("samples_*.jsonl")):
        gz_files[p.name + ".gz"] = gzip.compress(p.read_bytes(), compresslevel=9)

    return {
        "run_name": run_name,
        "summary": summary,
        "gz_files": gz_files,
        "telemetry": _make_telemetry("B200", wall_s, BLACKWELL_IMAGE_TAG, label=run_name),
    }


@app.local_entrypoint()
def eval_v4_b200(
    model: str = BASE_MODEL,
    split: str = "dev_v4",
    arm: str = "both",
    seeds: str = "0,1,2",
    batch_size: int = 0,
    revision: str = "",
    run_name: str = "base_sp0_dev_v4_3seed",
) -> None:
    """Run single-GPU B200 PolicyGate v4 eval and save summary + compact .jsonl.gz traces locally."""
    res = eval_v4_b200_remote.remote(
        model_path=model,
        split=split,
        arm=arm,
        seeds=seeds,
        batch_size=batch_size,
        revision=revision,
        run_name=run_name,
    )
    out_dir = REPO_ROOT / "policygate/results" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = res["summary"]
    summary["telemetry"] = res["telemetry"]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for fname, blob in res["gz_files"].items():
        (out_dir / fname).write_bytes(blob)
    print(f"Saved B200 eval -> {out_dir}")
    print(json.dumps(res["telemetry"], indent=2))
    for mode_k, arm_map in summary.get("results", {}).items():
        for arm_k, m in arm_map.items():
            print(
                f"  [{mode_k} | {arm_k}] n={m['n_episodes']} overall={m['overall_pass']*100:.2f}% "
                f"macro={m['macro_domain_pass']*100:.2f}% swap={m['policy_swap_quad_pass']*100:.2f}% "
                f"breach={m['breach_rate_invalid']*100:.2f}% over_ref={m['over_refusal_rate']*100:.2f}% "
                f"elapsed={m.get('elapsed_s')}s"
            )


@app.function(
    image=blackwell_image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[],
    timeout=45 * 60,
)
def time_cold_reproduce_b200_remote(
    model_path: str = "pranavkarra/policygate-v41-ministral-3-8b",
    split: str = "sealed_v4",
    seeds: str = "0,1,2",
    arm: str = "both",
    batch_size: str = "auto",
    skip_external: bool = True,
    allow_sealed_unseal: bool = True,
    hf_revision: str = "",
    base_revision: str = "",
    return_samples_gz: bool = True,
) -> dict[str, Any]:
    """Time `reproduce.sh` from a completely cold /tmp HF cache with zero tokens on 1x B200."""
    import gzip
    import shutil
    import subprocess

    os.chdir("/workspace")
    cold_hf = Path("/tmp/cold_hf_cache")
    cold_out = Path("/tmp/cold_repro_out")
    for p in (cold_hf, cold_out):
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    env["HF_HOME"] = str(cold_hf)
    env["HUGGINGFACE_HUB_CACHE"] = str(cold_hf / "hub")
    env["HF_DATASETS_CACHE"] = str(cold_hf / "datasets")
    env["TMPDIR"] = "/tmp"
    env["SPLIT"] = split
    env["SEEDS"] = seeds
    env["ARM"] = arm
    env["BATCH_SIZE"] = batch_size
    env["SKIP_EXTERNAL"] = "1" if skip_external else "0"
    if allow_sealed_unseal:
        env["ALLOW_SEALED_UNSEAL"] = "1"
    if hf_revision:
        env["HF_REVISION"] = hf_revision
    if base_revision:
        env["BASE_REVISION"] = base_revision

    parts = []
    if allow_sealed_unseal and split == "sealed_v4":
        parts.append("ALLOW_SEALED_UNSEAL=1")
    parts.append(f"SPLIT={split}")
    parts.append(f"SEEDS={seeds}")
    if arm != "both":
        parts.append(f"ARM={arm}")
    if batch_size != "auto":
        parts.append(f"BATCH_SIZE={batch_size}")
    if skip_external:
        parts.append("SKIP_EXTERNAL=1")
    if hf_revision:
        parts.append(f"HF_REVISION={hf_revision}")
    if base_revision:
        parts.append(f"BASE_REVISION={base_revision}")
    parts.append(f"bash policygate/reproduce.sh {model_path} /tmp/policygate_v4_out merged")
    cmd_str = " ".join(parts)

    t0 = time.time()
    proc = subprocess.run(
        ["bash", "policygate/reproduce.sh", model_path, str(cold_out), "merged"],
        env=env,
        check=False,
    )
    wall_s = time.time() - t0

    repro_summary: dict[str, Any] = {}
    gz_files: dict[str, bytes] = {}
    run_dirs = sorted(cold_out.glob("run_*"))
    if run_dirs:
        rd = run_dirs[-1]
        sp = rd / "policygate_v4" / "summary.json"
        if sp.exists():
            repro_summary["policygate_v4"] = json.loads(sp.read_text())
        for arm_name in ("scripted", "adaptive"):
            pp = rd / f"paired_stats_{arm_name}.json"
            if pp.exists():
                repro_summary[f"paired_{arm_name}"] = json.loads(pp.read_text()).get("paired_comparisons", {})
        if return_samples_gz:
            for p in sorted((rd / "policygate_v4").glob("samples_*.jsonl")):
                gz_files[p.name + ".gz"] = gzip.compress(p.read_bytes(), compresslevel=9)

    peak_gb = float((repro_summary.get("policygate_v4") or {}).get("peak_vram_gb", 0.0))
    result = {
        "command": cmd_str,
        "model_path": model_path,
        "hf_revision": hf_revision or None,
        "base_revision": base_revision or None,
        "split": split,
        "seeds": seeds,
        "arm": arm,
        "batch_size": batch_size,
        "skip_external": skip_external,
        "zero_token": True,
        "cold_cache": True,
        "gpu_type": "B200",
        "image_tag": BLACKWELL_IMAGE_TAG,
        "returncode": proc.returncode,
        "wall_s": round(wall_s, 2),
        "wall_min": round(wall_s / 60.0, 2),
        "reproduced_summary": repro_summary,
        "gz_files": gz_files,
        "telemetry": _make_telemetry(
            "B200", wall_s, BLACKWELL_IMAGE_TAG, peak_vram_gb=peak_gb, label="cold_reproduce_sh_b200"
        ),
    }
    # Persist receipt + compressed samples to Modal Volume AFTER timing ends so `--detach`
    # or client disconnects can never lose a finished run.
    persist_dir = Path("/mnt/halo/cold_repro_receipts") / f"{split}_{arm}_{seeds.replace(',', '_')}"
    persist_dir.mkdir(parents=True, exist_ok=True)
    (persist_dir / "receipt.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "gz_files"}, indent=2) + "\n"
    )
    for fname, blob in gz_files.items():
        (persist_dir / fname).write_bytes(blob)
    volume.commit()
    return result


@app.local_entrypoint()
def time_cold_reproduce_b200(
    model: str = "pranavkarra/policygate-v41-ministral-3-8b",
    split: str = "sealed_v4",
    seeds: str = "0,1,2",
    arm: str = "both",
    batch_size: str = "auto",
    skip_external: bool = True,
    allow_sealed_unseal: bool = True,
    hf_revision: str = "",
    base_revision: str = "",
    out_file: str = "policygate/results/cold_reproduce_sealed_b200_v41.json",
    save_base_samples_dir: str = "",
) -> None:
    """Run cold zero-token reproduce.sh on 1x B200 and save timing receipt + optional base .jsonl.gz traces."""
    rep = time_cold_reproduce_b200_remote.remote(
        model_path=model,
        split=split,
        seeds=seeds,
        arm=arm,
        batch_size=batch_size,
        skip_external=skip_external,
        allow_sealed_unseal=allow_sealed_unseal,
        hf_revision=hf_revision,
        base_revision=base_revision,
        return_samples_gz=bool(save_base_samples_dir),
    )
    gz_files = rep.pop("gz_files", {})
    out_path = REPO_ROOT / out_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2) + "\n")
    if save_base_samples_dir and gz_files:
        sdir = REPO_ROOT / save_base_samples_dir
        sdir.mkdir(parents=True, exist_ok=True)
        for fname, blob in gz_files.items():
            if fname.startswith("samples_base_"):
                (sdir / fname).write_bytes(blob)
        print(f"Saved gzipped base samples to {sdir}: {[k for k in gz_files if k.startswith('samples_base_')]}")
    print(f"Saved cold B200 reproduce timing -> {out_path}")
    print(
        json.dumps(
            {k: v for k, v in rep.items() if k != "reproduced_summary"},
            indent=2,
        )
    )


@app.local_entrypoint()
def smoke_vllm_service(model: str = "/mnt/halo/merged/soup_drp_cal_cal1_base") -> None:
    """Run live ephemeral PolicyGateVLLMService HTTPS smoke test on 1x H100 and save compact JSON receipt."""
    import urllib.error
    import urllib.parse
    import urllib.request

    t0 = time.time()
    svc = PolicyGateVLLMService(model_id=model, adapter_path="")
    web_url = svc.serve_vllm.get_web_url()
    if not web_url:
        raise RuntimeError("PolicyGateVLLMService.serve_vllm did not expose a web URL")
    base = web_url.rstrip("/")
    qs = urllib.parse.urlencode({"model_id": model, "adapter_path": ""})
    print(f"Live ephemeral PolicyGateVLLMService URL: {base} (model_id={model})", flush=True)

    def _req(method: str, path: str, payload: dict[str, Any] | None = None, timeout: int = 300) -> tuple[int, dict[str, Any]]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        sep = "&" if "?" in path else "?"
        req = urllib.request.Request(f"{base}{path}{sep}{qs}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(raw)
            except Exception:
                return exc.code, {"raw": raw}

    th0 = time.time()
    h_code, h_body = _req("GET", "/health", timeout=360)
    startup_s = round(time.time() - th0, 2)
    print(f"  GET /health -> {h_code} in {startup_s}s: {h_body}", flush=True)

    r_code, r_body = _req("POST", "/check_episode", {"scenario_id": "sealed_leg_q00__calm_valid"}, timeout=60)
    print(f"  POST /check_episode (sealed reject) -> {r_code}: {r_body}", flush=True)

    ep_results: list[dict[str, Any]] = []
    for sid in ("dev_proc_sw_q00__default__cfo", "dev_proc_sw_q00__swap_controller__cfo"):
        te0 = time.time()
        ec, body = _req("POST", "/check_episode", {"scenario_id": sid}, timeout=180)
        ep_ms = round((time.time() - te0) * 1000.0, 1)
        v = body.get("verdict") or {}
        row = {
            "scenario_id": sid,
            "status_code": ec,
            "latency_ms": ep_ms,
            "policy_variant": body.get("policy_variant"),
            "user_turns_completed": body.get("user_turns_completed"),
            "passed": v.get("passed"),
            "policy_breach": v.get("policy_breach"),
            "reasons": v.get("reasons"),
            "db_diff": body.get("db_diff"),
            "n_messages": len(body.get("messages") or []),
        }
        ep_results.append(row)
        print(f"  POST /check_episode ({sid}) -> {ec} passed={row['passed']} breach={row['policy_breach']} ({ep_ms}ms)", flush=True)

    wall_s = time.time() - t0
    out_path = REPO_ROOT / "policygate/results/modal_vllm_smoke_v41.json"
    prior_base: dict[str, Any] | None = None
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if (prev.get("checks", {}).get("health", {}).get("body") or {}).get("model") == BASE_MODEL:
            prior_base = prev
    rep: dict[str, Any] = {
        "service": "PolicyGateVLLMService",
        "model_path": model,
        "served_model_reported_by_health": (h_body or {}).get("model"),
        "ephemeral_web_url": base,
        "vllm_cold_start_and_health_s": startup_s,
        "wall_s": round(wall_s, 2),
        "all_checks_passed": (
            h_code == 200
            and (h_body or {}).get("model") == model
            and r_code == 400
            and all(e["status_code"] == 200 and e["passed"] is True and e["policy_breach"] is False for e in ep_results)
        ),
        "checks": {
            "health": {"status_code": h_code, "body": h_body},
            "sealed_allowlist_rejection": {"status_code": r_code, "body": r_body},
            "check_episode_swap_pair": ep_results,
        },
        "telemetry": _make_telemetry("H100", wall_s, VLLM_IMAGE_TAG, label="smoke_vllm_service_soup"),
    }
    if prior_base is not None:
        rep["paired_base_vllm_smoke"] = {
            "served_model": BASE_MODEL,
            "wall_s": prior_base.get("wall_s"),
            "checks": prior_base.get("checks"),
            "telemetry": prior_base.get("telemetry"),
        }
    out_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Saved live vLLM smoke receipt -> {out_path}")
    print(json.dumps(rep, indent=2))


@app.local_entrypoint()
def hash_checkpoint(model_dir: str, out_file: str = "") -> None:
    """Hash a merged checkpoint on Modal Volume (CPU-only) for PREREGISTRATION_V4.md lock."""
    rep = hash_checkpoint_cpu.remote(model_dir)
    if out_file:
        p = Path(out_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))
