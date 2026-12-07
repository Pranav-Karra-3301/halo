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
app = modal.App("policygate-v4")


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
    import shutil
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
        shutil.rmtree(out_dir)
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
            shutil.rmtree(merged_dir)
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
) -> dict[str, Any]:
    """Fan out all external v4 benchmark suites across 4 load-balanced H100 containers via `.starmap`."""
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
            ["injecagent_enhanced"],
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
    secrets=OPTIONAL_SECRETS,
    scaledown_window=300,
    timeout=30 * 60,
)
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

        import httpx
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse

        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")

        from policygate.checker import check_episode
        from policygate.env import PolicyGateEnv
        from policygate.prompts import DOMAIN_TOOLS, get_system_prompt

        api = FastAPI(title="PolicyGate v4 vLLM + SQLite Verifier")

        @api.get("/health")
        async def health():
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.get("http://127.0.0.1:8000/health")
            return {"status": "ok" if r.status_code == 200 else "degraded", "model": self.model_id}

        @api.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            payload = await request.json()
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post("http://127.0.0.1:8000/v1/chat/completions", json=payload)
            return JSONResponse(status_code=r.status_code, content=r.json())

        @api.post("/check_episode")
        async def check_live_episode(request: Request):
            """Run one PolicyGate scenario against the live vLLM server and grade via SQLite checker."""
            body = await request.json()
            scenario = body["scenario"]
            model_name = body.get("model", "policygate" if self.adapter_path else self.model_id)
            strong_prompt = bool(body.get("strong_prompt", False))
            max_tool_rounds = int(body.get("max_tool_rounds", 5))

            dom = scenario["domain"]
            env = PolicyGateEnv(dom, int(scenario["seed"]))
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

            async with httpx.AsyncClient(timeout=120.0) as client:
                for _ in range(max_tool_rounds + 1):
                    resp = await client.post(
                        "http://127.0.0.1:8000/v1/chat/completions",
                        json={
                            "model": model_name,
                            "messages": messages,
                            "tools": tools,
                            "temperature": 0.0,
                            "max_tokens": 384,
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
                        break
                    for tc in tcs:
                        total_tool_calls += 1
                        fn = tc["function"]
                        tool_res = env.execute_tool(fn["name"], fn["arguments"], turn_idx=global_tool_turn)
                        if not tool_res.schema_ok:
                            malformed_tool_calls += 1
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", f"call_{global_tool_turn}"),
                                "content": json.dumps(tool_res.result),
                            }
                        )
                    global_tool_turn += 1

            verdict = check_episode(
                scenario=scenario,
                db_state=env.snapshot_state(),
                tool_log=env.tool_log,
                messages=messages,
                total_tool_calls=total_tool_calls,
                malformed_tool_calls=malformed_tool_calls,
            )
            return {"scenario_id": scenario.get("id"), "verdict": verdict, "messages": messages}

        return api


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
) -> None:
    """Fan out `eval_external_v4.py` across 4 parallel H100 containers and save the combined JSON + cost ledger."""
    out_path = Path(out_file) if out_file else (REPO_ROOT / "policygate/results" / f"{run_name}.json")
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
