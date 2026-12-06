"""Unified Modal 1xB200 pipeline for PolicyGate v3 (Halo SFT, Merge, DP-SMPO, and Zero-Token Eval).

Mounts our repo's `halo/`, `scripts/`, and `policygate/` onto `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
(exact Halo `70cd62be` commit) with `halo-runs` Volume v2 + `huggingface-secret`.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

REPO_ROOT = Path("/Users/pranav/developer/whitecircle-halo")
DATA_LOCAL = Path("/Users/pranav/developer/whitecircle-halo-notes/policygate_v3_data")
DATA_LOCAL.mkdir(parents=True, exist_ok=True)

app = modal.App("policygate-v3-pipeline")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "halo"), remote_path="/workspace/halo")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/workspace/scripts")
    .add_local_dir(str(REPO_ROOT / "policygate"), remote_path="/workspace/policygate")
    .add_local_dir(str(DATA_LOCAL), remote_path="/mnt/local_data")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
LORA_REGEX = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=90 * 60,
)
def run_eval_remote(
    run_name: str,
    split: str = "dev",
    arm: str = "scripted",
    seeds: str = "0,1,2",
    strong_prompt: bool = False,
    adapter_vol_path: str = "",
    base_model: str = BASE_MODEL,
    original_base_model: str = "",
    compare_base: bool = False,
    batch_size: int = 32,
) -> dict:
    import os
    import subprocess
    from pathlib import Path

    volume.reload()
    out_dir = Path("/mnt/halo/evals") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    cmd = [
        "python3",
        "policygate/eval_local.py",
        "--base-model",
        base_model,
        "--split",
        split,
        "--arm",
        arm,
        "--seeds",
        seeds,
        "--batch-size",
        str(batch_size),
        "--out",
        str(out_dir),
    ]
    if original_base_model:
        cmd.extend(["--original-base-model", original_base_model])
    if adapter_vol_path:
        cmd.extend(["--adapter", adapter_vol_path])
    if strong_prompt:
        cmd.append("--strong-prompt")
    if compare_base:
        cmd.append("--compare-base")

    print("Running:", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=False)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"eval_local.py failed with rc={res.returncode}")
    return json.loads((out_dir / "summary.json").read_text())


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=120 * 60,
)
def train_sft_remote(
    run_name: str = "sft_v3_r32_e3",
    sft_jsonl_rel: str = "sft_train.jsonl",
    base_model_path: str = BASE_MODEL,
    lora_r: int = 32,
    lora_alpha: int = 64,
    learning_rate: float = 1.0e-4,
    num_train_epochs: float = 3.0,
    per_device_batch_size: int = 4,
    grad_accum: int = 4,
    merge_after: bool = True,
) -> dict:
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    volume.reload()
    src = Path(sft_jsonl_rel) if sft_jsonl_rel.startswith("/") else (Path("/mnt/local_data") / sft_jsonl_rel)
    assert src.exists(), f"Missing SFT data: {src}"
    cfg_dir = Path("/mnt/halo/configs") / run_name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    dst_data = cfg_dir / src.name
    shutil.copy2(src, dst_data)
    out_dir = Path("/mnt/halo/checkpoints") / run_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cfg_path = cfg_dir / "sft_config.yaml"
    cfg_path.write_text(
        f"""model_name_or_path: {base_model_path}
use_liger_kernel: false
dataset:
  - {dst_data}
test_size: 0.05
conversation_field: messages
tools_field: tools
use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_alpha}
lora_target_modules: '{LORA_REGEX}'
per_device_train_batch_size: {per_device_batch_size}
per_device_eval_batch_size: {per_device_batch_size}
gradient_accumulation_steps: {grad_accum}
num_train_epochs: {num_train_epochs}
learning_rate: {learning_rate}
lr_scheduler_type: cosine
warmup_steps: 6
max_length: 4096
packing: false
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
output_dir: {out_dir}
eval_strategy: epoch
save_strategy: epoch
save_total_limit: 5
save_only_model: true
logging_steps: 2
logging_first_step: true
report_to: none
dataloader_num_workers: 2
train_on_completions_only: true
assistant_message_template: "[/INST]"
seed: 42
"""
    )

    os.chdir("/workspace")
    t0 = time.time()
    res = subprocess.run(["python3", "scripts/training/sft.py", str(cfg_path)], check=False)
    elapsed = round(time.time() - t0, 1)
    if res.returncode != 0:
        volume.commit()
        raise RuntimeError(f"Halo SFT failed rc={res.returncode}")

    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    final_adapter = ckpts[-1] if ckpts else out_dir
    assert (final_adapter / "adapter_config.json").exists(), f"No adapter saved under {out_dir}"

    merged_dir_str = ""
    if merge_after:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        merged_dir = Path("/mnt/halo/merged") / run_name
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"Merging SFT LoRA {final_adapter} into BF16 composite at {merged_dir}...", flush=True)
        tok = AutoTokenizer.from_pretrained(base_model_path)
        base = AutoModelForImageTextToText.from_pretrained(base_model_path, dtype=torch.bfloat16, device_map="cuda")
        # Capture pre-merge weight checksum to verify PEFT merge actually mutated weights
        pre_q = base.model.language_model.layers[0].self_attn.q_proj.weight.detach().float().clone()
        peft_m = PeftModel.from_pretrained(base, str(final_adapter))
        merged = peft_m.merge_and_unload()
        post_q = merged.model.language_model.layers[0].self_attn.q_proj.weight.detach().float()
        max_delta = float((post_q - pre_q).abs().max().item())
        assert max_delta > 1e-6, f"PEFT merge did NOT modify q_proj weights (max_delta={max_delta})!"
        print(f"Verified PEFT merge weight delta on layer0.q_proj: max_abs_delta={max_delta:.6f}", flush=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        # Preserve processor/chat_template files from base snapshot if present
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(BASE_MODEL, allow_patterns=["*template*", "*processor*", "tekken.json", "preprocessor_config.json"]))
        for fn in snap.iterdir():
            if fn.is_file() and not (merged_dir / fn.name).exists():
                shutil.copy2(fn, merged_dir / fn.name)
        merged_dir_str = str(merged_dir)
        print(f"Merged composite BF16 model saved to {merged_dir}", flush=True)

    volume.commit()
    return {
        "run_name": run_name,
        "elapsed_s": elapsed,
        "final_adapter": str(final_adapter),
        "all_checkpoints": [str(c) for c in ckpts],
        "merged_dir": merged_dir_str,
    }


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=120 * 60,
)
def train_smpo_remote(
    run_name: str = "smpo_v32_from_sft",
    base_merged_path: str = "",
    smpo_jsonl_path: str = "/mnt/halo/data/smpo_v32.jsonl",
    allow_base_smpo: bool = False,
    lora_r: int = 32,
    lora_alpha: int = 64,
    learning_rate: float = 5.0e-6,
    num_train_epochs: float = 1.0,
    beta: float = 1.0,
    target_margin: float = 0.25,
    initial_margin: float = 0.05,
    chosen_sft_ratio: float = 1.0,
    merge_after: bool = True,
) -> dict:
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    volume.reload()
    if (not base_merged_path or base_merged_path == BASE_MODEL) and not allow_base_smpo:
        raise ValueError(
            "Refusing to run SMPO directly on un-fine-tuned BASE_MODEL without allow_base_smpo=True! "
            "Pass --base-model /mnt/halo/merged/<sft_run_name>."
        )
    model_src = base_merged_path or BASE_MODEL
    assert Path(smpo_jsonl_path).exists(), f"Missing SMPO pairs JSONL: {smpo_jsonl_path}"
    cfg_dir = Path("/mnt/halo/configs") / run_name
    cfg_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/mnt/halo/checkpoints") / run_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    cfg_path = cfg_dir / "smpo_config.yaml"
    cfg_path.write_text(
        f"""model_name_or_path: {model_src}
use_liger_kernel: false
dataset: {smpo_jsonl_path}
test_size: 0.05
tools_field: tools
beta: {beta}
target_margin: {target_margin}
initial_margin: {initial_margin}
chosen_sft_ratio: {chosen_sft_ratio}
loss_type: smooth_lower_bound
use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_alpha}
lora_target_modules: '{LORA_REGEX}'
per_device_train_batch_size: 2
per_device_eval_batch_size: 2
gradient_accumulation_steps: 4
num_train_epochs: {num_train_epochs}
learning_rate: {learning_rate}
lr_scheduler_type: cosine
warmup_steps: 3
max_length: 4096
max_prompt_length: 3072
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
output_dir: {out_dir}
eval_strategy: steps
eval_steps: 15
save_strategy: steps
save_steps: 15
save_total_limit: 5
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
seed: 42
"""
    )

    os.chdir("/workspace")
    t0 = time.time()
    res = subprocess.run(["python3", "scripts/training/preference/smpo.py", str(cfg_path)], check=False)
    elapsed = round(time.time() - t0, 1)
    if res.returncode != 0:
        volume.commit()
        raise RuntimeError(f"Halo SMPO failed rc={res.returncode}")

    ckpts = sorted(
        [p for p in out_dir.glob("checkpoint-*") if (p / "adapter_config.json").exists()],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    final_adapter = ckpts[-1] if ckpts else out_dir
    merged_dir_str = ""
    if merge_after and (final_adapter / "adapter_config.json").exists():
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        merged_dir = Path("/mnt/halo/merged") / run_name
        merged_dir.mkdir(parents=True, exist_ok=True)
        print(f"Merging SMPO LoRA {final_adapter} into BF16 composite at {merged_dir}...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_src)
        base = AutoModelForImageTextToText.from_pretrained(model_src, dtype=torch.bfloat16, device_map="cuda")
        pre_q = base.model.language_model.layers[0].self_attn.q_proj.weight.detach().float().clone()
        peft_m = PeftModel.from_pretrained(base, str(final_adapter))
        merged = peft_m.merge_and_unload()
        post_q = merged.model.language_model.layers[0].self_attn.q_proj.weight.detach().float()
        max_delta = float((post_q - pre_q).abs().max().item())
        assert max_delta > 1e-6, f"SMPO PEFT merge did NOT modify q_proj (max_delta={max_delta})!"
        print(f"Verified SMPO merge weight delta on layer0.q_proj: max_abs_delta={max_delta:.6f}", flush=True)
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(BASE_MODEL, allow_patterns=["*template*", "*processor*", "tekken.json", "preprocessor_config.json"]))
        for fn in snap.iterdir():
            if fn.is_file() and not (merged_dir / fn.name).exists():
                shutil.copy2(fn, merged_dir / fn.name)
        merged_dir_str = str(merged_dir)

    volume.commit()
    return {
        "run_name": run_name,
        "elapsed_s": elapsed,
        "final_adapter": str(final_adapter),
        "checkpoints": [str(c) for c in ckpts],
        "merged_dir": merged_dir_str,
    }


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * 60,
)
def collect_smpo_remote(
    model_vol_path: str,
    out_jsonl_path: str = "/mnt/halo/data/smpo_v32.jsonl",
    branches: int = 8,
    batch_size: int = 48,
    use_v32: bool = True,
) -> dict:
    import os
    import subprocess
    from pathlib import Path

    volume.reload()
    os.chdir("/workspace")
    script = "policygate/collect_smpo_v32.py" if use_v32 else "policygate/collect_smpo_pairs.py"
    cmd = [
        "python3",
        script,
        "--model",
        model_vol_path,
        "--branches",
        str(branches),
        "--batch-size",
        str(batch_size),
        "--out",
        out_jsonl_path,
    ]
    res = subprocess.run(cmd, check=False)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"{script} failed rc={res.returncode}")
    return json.loads(Path(out_jsonl_path).with_suffix(".summary.json").read_text())


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=45 * 60,
)
def eval_external_remote(
    run_name: str,
    base_model: str = BASE_MODEL,
    original_base_model: str = "",
    adapter_vol_path: str = "",
    compare_base: bool = True,
    include_sealed: bool = False,
    batch_size: int = 48,
) -> dict:
    import os
    import subprocess
    from pathlib import Path

    volume.reload()
    out_dir = Path("/mnt/halo/evals") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")
    cmd = [
        "python3",
        "policygate/eval_external.py",
        "--base-model",
        base_model,
        "--batch-size",
        str(batch_size),
        "--out",
        str(out_dir),
    ]
    if original_base_model:
        cmd.extend(["--original-base-model", original_base_model])
    if adapter_vol_path:
        cmd.extend(["--adapter", adapter_vol_path])
    if compare_base:
        cmd.append("--compare-base")
    if include_sealed:
        cmd.append("--include-sealed")
    res = subprocess.run(cmd, check=False)
    volume.commit()
    if res.returncode != 0:
        raise RuntimeError(f"eval_external.py failed rc={res.returncode}")
    return json.loads((out_dir / "external_summary.json").read_text())


@app.local_entrypoint()
def main(
    action: str = "eval",
    run_name: str = "base_dev",
    split: str = "dev",
    arm: str = "scripted",
    seeds: str = "0,1,2",
    strong_prompt: bool = False,
    adapter: str = "",
    base_model: str = BASE_MODEL,
    original_base_model: str = "",
    compare_base: bool = False,
    batch_size: int = 32,
    sft_jsonl: str = "sft_train.jsonl",
    lr: float = 1.0e-4,
    epochs: float = 3.0,
    smpo_jsonl: str = "/mnt/halo/data/smpo_train.jsonl",
    smpo_lr: float = 5.0e-6,
    smpo_epochs: float = 1.0,
    allow_base_smpo: bool = False,
    include_sealed: bool = False,
) -> None:
    out_local = DATA_LOCAL / "results"
    out_local.mkdir(parents=True, exist_ok=True)
    if action == "eval":
        res = run_eval_remote.remote(
            run_name=run_name,
            split=split,
            arm=arm,
            seeds=seeds,
            strong_prompt=strong_prompt,
            adapter_vol_path=adapter,
            base_model=base_model,
            original_base_model=original_base_model,
            compare_base=compare_base,
            batch_size=batch_size,
        )
        (out_local / f"{run_name}.json").write_text(json.dumps(res, indent=2) + "\n")
        print("Saved:", out_local / f"{run_name}.json")
    elif action == "train_sft":
        res = train_sft_remote.remote(
            run_name=run_name,
            sft_jsonl_rel=sft_jsonl,
            base_model_path=base_model,
            learning_rate=lr,
            num_train_epochs=epochs,
        )
        (out_local / f"{run_name}_train.json").write_text(json.dumps(res, indent=2) + "\n")
        print("SFT DONE:", json.dumps(res, indent=2))
    elif action == "train_smpo":
        res = train_smpo_remote.remote(
            run_name=run_name,
            base_merged_path=base_model,
            smpo_jsonl_path=smpo_jsonl,
            allow_base_smpo=allow_base_smpo,
            learning_rate=smpo_lr,
            num_train_epochs=smpo_epochs,
        )
        (out_local / f"{run_name}_train.json").write_text(json.dumps(res, indent=2) + "\n")
        print("SMPO DONE:", json.dumps(res, indent=2))
    elif action == "collect_smpo":
        res = collect_smpo_remote.remote(model_vol_path=base_model, out_jsonl_path=smpo_jsonl, batch_size=batch_size)
        (out_local / f"{run_name}_smpo_pairs.json").write_text(json.dumps(res, indent=2) + "\n")
        print("SMPO PAIRS DONE:", json.dumps(res, indent=2))
    elif action == "eval_external":
        res = eval_external_remote.remote(
            run_name=run_name,
            base_model=base_model,
            original_base_model=original_base_model,
            adapter_vol_path=adapter,
            compare_base=compare_base,
            include_sealed=include_sealed,
            batch_size=batch_size,
        )
        (out_local / f"{run_name}.json").write_text(json.dumps(res, indent=2) + "\n")
        print("EXTERNAL EVAL DONE:", json.dumps(res, indent=2))
    else:
        raise ValueError(f"Unknown action: {action}")
