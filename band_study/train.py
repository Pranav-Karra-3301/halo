"""One fresh Gemma checkpoint. Direct stock Halo SFT trainer with an audio-specific collator."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

from band_study.data import CFG, AudioCollator, file_digest, load


def train(root, out, pilot, resume_from=None, wait_for_commit=False):
    import torch
    from datasets import Dataset
    from halo.configs.script_arguments import ModelArguments
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.entrypoints.data_setup import disable_trl_dataset_prep
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.parallel.peft_setup import (
        configure_adapter_training,
        split_expert_lora_targets,
    )
    from halo.runtime.process_group import init_distributed
    from halo.trainers.sft import DistributedSFTTrainer
    from transformers import AutoProcessor, set_seed
    from trl import SFTConfig

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Training protocol requires one visible GPU")
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    options = dict(CFG["sft"])
    from band_study.checkpoints import callback, verify

    resume_step = None
    if resume_from is not None:
        if pilot:
            raise ValueError("No resumable short pilot")
        resume_step = verify(resume_from, require_ack=wait_for_commit)
        if resume_step >= options["max_steps"]:
            raise ValueError("Do not continue beyond the prescribed horizon")

    if pilot:
        options["max_steps"] = CFG["pilot_steps"]
        options["save_strategy"] = "no"
    set_seed(options["seed"])
    init_distributed()
    pc = ParallelismConfig()
    if pc.world_size != 1:
        raise RuntimeError("Single GPU protocol")
    cfg = ModelArguments(model_name_or_path=CFG["model"], model_revision=CFG["revision"], **CFG["adapter"])
    pc.expert_lora = split_expert_lora_targets(cfg)
    model, _ = load_distributed_model(
        model_name_or_path=cfg.model_name_or_path,
        revision=cfg.model_revision,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="sdpa",
        use_liger_kernel=False,
        reset_sinks=False,
    )
    proc = AutoProcessor.from_pretrained(CFG["model"], revision=CFG["revision"], token=False)
    proc.tokenizer.padding_side = "right"
    adapters = configure_adapter_training(
        SimpleNamespace(freeze_layers_patterns=None, unfreeze_layers_patterns=None), model, cfg, "CAUSAL_LM"
    )
    if adapters is None:
        raise ValueError("Missing adapters")
    args = SFTConfig(output_dir=str(out / "working"), **options)
    disable_trl_dataset_prep(args)
    dataset = Dataset(load(root, "train").select(["abc", "audio_sha256", "pcm16le", "sample_rate"]))
    trainer = DistributedSFTTrainer(
        model=model,
        args=args,
        processing_class=proc,
        train_dataset=dataset,
        data_collator=AudioCollator(proc),
        parallelism_config=pc,
        peft_config=adapters,
    )
    names = [name for name, p in trainer.model.named_parameters() if p.requires_grad]
    for part in ("audio_tower", "language_model", "embed_audio"):
        if not any(f".{part}." in name for name in names):
            raise ValueError(f"No trainable {part}")
    if not all("lora_" in name or "embed_audio.modules_to_save." in name for name in names):
        raise ValueError("Unexpected trainable parameter")
    (out / "trainable.json").write_text(json.dumps(names, indent=2) + "\n")
    if not pilot:
        trainer.add_callback(callback(wait_for_commit))
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    if result.global_step != options["max_steps"] or not math.isfinite(result.training_loss):
        raise ValueError("Incomplete training")
    history = trainer.state.log_history
    if any("loss" in h and not math.isfinite(h["loss"]) for h in history):
        raise FloatingPointError("Non-finite loss")
    # Save a standard PEFT artifact. The model is still the loaded, trained Halo trainer model.
    target = out / "adapter"
    trained = trainer.accelerator.unwrap_model(trainer.model)
    trained.save_pretrained(target, safe_serialization=True)
    weights = target / "adapter_model.safetensors"
    from safetensors import safe_open

    with safe_open(weights, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for part in ("audio_tower", "language_model", "embed_audio"):
            if not any(f".{part}." in key for key in keys):
                raise RuntimeError(f"Missing saved {part}")
        for k in keys:
            if not torch.isfinite(f.get_tensor(k)).all():
                raise FloatingPointError(f"Non-finite saved tensor {k}")
        for part in ("audio_tower", "language_model"):
            if not any(f".{part}." in k and "lora_B" in k and f.get_tensor(k).count_nonzero() for k in keys):
                raise RuntimeError(f"Unchanged {part} LoRA")
    trainer.state.save_to_json(str(out / "trainer_state.json"))
    stats = {
        "pilot": pilot,
        "base": CFG["model"],
        "revision": CFG["revision"],
        "seed": options["seed"],
        "actual_steps": result.global_step,
        "target_steps": options["max_steps"],
        "training_loss": result.training_loss,
        "resumed_from_step": resume_step,
        "save_steps": options["save_steps"] if not pilot else None,
        "hardware": torch.cuda.get_device_name(0),
        "seconds": time.perf_counter() - start,
        "adapter_hashes": {p.name: file_digest(p) for p in sorted(target.iterdir()) if p.is_file()},
    }
    (out / "training.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    from halo.entrypoints.script import with_distributed_teardown

    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--resume-from", type=Path, help="A complete periodic checkpoint from this exact recipe")
    p.add_argument("--wait-for-commit", action="store_true", help="Require an external storage acknowledgment")
    args = p.parse_args()
    with_distributed_teardown(train)(args.data, args.out, args.pilot, args.resume_from, args.wait_for_commit)
