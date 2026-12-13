"""Preparation check on CPU only. It never loads holdout data or evaluates the model."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import re
from pathlib import Path

from band_study.data import CFG, AudioCollator, inputs, load, text
from band_study.score import score


def processor(path):
    from transformers import AutoProcessor

    if path:
        return AutoProcessor.from_pretrained(str(path), local_files_only=True)
    return AutoProcessor.from_pretrained(CFG["model"], revision=CFG["revision"], token=False)


def check(proc, table, all_rows=False):
    import torch

    proc.tokenizer.padding_side = "right"
    collate = AudioCollator(proc)
    max_len, max_target, rows_checked = 0, 0, 0
    for i in range(0, len(table) if all_rows else 16, 8):
        rows = table.slice(i, 8).to_pylist()
        batch = collate(rows)
        raw = inputs(proc, rows)
        for idx, row in enumerate(rows):
            valid = batch["attention_mask"][idx].bool()
            prompt = raw["input_ids"][idx, raw["attention_mask"][idx].bool()]
            target = batch["labels"][idx, valid]
            supervised = target.ne(-100)
            reference = text(proc, row["abc"])[len(text(proc)) :]
            decoded = proc.tokenizer.decode(target[supervised], skip_special_tokens=False)
            if not torch.equal(prompt, batch["input_ids"][idx, valid][~supervised]) or reference != decoded:
                raise ValueError("Changing the answer changed the masked prompt")
            if not torch.equal(batch["input_features"][idx], raw["input_features"][idx]):
                raise ValueError("Changing the answer changed the audio")
            max_target = max(max_target, int(supervised.sum()))
            rows_checked += 1
        max_len = max(max_len, batch["labels"].shape[1])
        if i == 0:
            if torch.equal(batch["input_features"][0], batch["input_features"][1]):
                raise ValueError("Swapping clips left features unchanged")
            if not all(score(r["abc"], r["abc"])["note_f1"] == 1 for r in rows):
                raise ValueError("Self-score is not perfect")
            if not all(score(r["abc"], "NONE")["note_f1"] == 0 for r in rows):
                raise ValueError("Empty score received credit")
            if not all(score(r["abc"], "invalid!")["valid"] == 0 for r in rows):
                raise ValueError("Invalid prediction accepted")
    if max_target >= CFG["generation"]["max_new_tokens"]:
        raise ValueError("Generation budget smaller than reference")
    return {"checked": rows_checked, "max_input_and_target": max_len, "max_target": max_target}


def check_names(path):
    import torch
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    cfg = (
        Gemma4Config.from_pretrained(str(path), local_files_only=True)
        if path
        else Gemma4Config.from_pretrained(CFG["model"], revision=CFG["revision"], token=False)
    )
    cfg._attn_implementation = {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
    pattern = re.compile(CFG["adapter"]["lora_target_modules"])
    with torch.device("meta"):
        model = Gemma4ForConditionalGeneration(cfg)
    matches = [
        name for name, m in model.named_modules() if pattern.fullmatch(name) and isinstance(m, torch.nn.Linear)
    ]
    groups = {
        k: sum(f".{k}." in name for name in matches) for k in ("language_model", "audio_tower", "vision_tower")
    }
    if not groups["audio_tower"] or not groups["language_model"] or groups["vision_tower"]:
        raise ValueError("No matching LoRA paths")
    if not any(name.endswith(".embed_audio") for name, m in model.named_modules()):
        raise ValueError("Audio bridge missing")
    return groups


def required_imports():
    from halo.configs.script_arguments import ModelArguments
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.entrypoints.data_setup import disable_trl_dataset_prep
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.model_loading.parallel.peft_setup import configure_adapter_training
    from halo.trainers.sft import DistributedSFTTrainer
    from trl import SFTConfig

    names = [
        ModelArguments,
        ParallelismConfig,
        disable_trl_dataset_prep,
        load_distributed_model,
        configure_adapter_training,
        DistributedSFTTrainer,
        SFTConfig,
    ]
    ModelArguments(model_name_or_path=CFG["model"], model_revision=CFG["revision"], **CFG["adapter"])
    return [m.__name__ for m in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--processor", type=Path)
    ap.add_argument("--require-halo", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    stats = {
        "versions": {
            k: importlib.metadata.version(k)
            for k in ("numpy", "torch", "transformers", "torchvision", "pyarrow")
        }
    }
    if args.require_halo:
        stats["halo_imports"] = required_imports()
    proc = processor(args.processor)
    stats["adapters_on_meta_device"] = check_names(args.processor)
    for split in ("train", "validation"):
        stats[split] = check(proc, load(args.data, split), all_rows=args.all)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
