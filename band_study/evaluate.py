"""A single public scoring path, identical on the original Gemma and the fresh adapter."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

from band_study.data import CFG, DIGESTS, file_digest, inputs, load
from band_study.score import score, summarize


def assignment(n, seed, shuffled):
    order = list(range(n))
    if not shuffled:
        return order
    # Uniform random derangement, including across timbres and tempi.
    rng = random.Random(seed + 4521)
    while True:
        rng.shuffle(order)
        if all(i != j for i, j in enumerate(order)):
            return order


def model_for(model_arg):
    import torch
    from transformers import Gemma4ForConditionalGeneration

    model = Gemma4ForConditionalGeneration.from_pretrained(
        CFG["model"],
        revision=CFG["revision"],
        token=False,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation={"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"},
    )
    if str(model_arg) != CFG["model"]:
        from peft import PeftModel

        path = Path(model_arg)
        if not (path / "adapter_model.safetensors").is_file():
            raise ValueError("Expected local PEFT directory (download public adapter before evaluation)")
        cfg = json.loads((path / "adapter_config.json").read_text())
        if cfg.get("base_model_name_or_path") != CFG["model"]:
            raise ValueError("Wrong adapter base")
        model = PeftModel.from_pretrained(model, str(path), is_trainable=False)
    return model.eval()


def sample(model, proc, batch):
    import torch

    x = inputs(proc, batch)
    ids = x["input_ids"]
    if torch.max(torch.sum(x["attention_mask"], dim=1)) > CFG["sft"]["max_length"]:
        raise ValueError("Oversized prompt")
    kwargs = {k: v.to("cuda", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k, v in x.items()}
    with torch.inference_mode():
        output = model.generate(**kwargs, **CFG["generation"], pad_token_id=proc.tokenizer.pad_token_id)
    return proc.tokenizer.batch_decode(output[:, ids.shape[1] :], skip_special_tokens=True)


def evaluate(data, out, model, seed, *, pilot=False, shuffled=False):
    import torch
    from transformers import AutoProcessor, set_seed

    if torch.cuda.device_count() != 1:
        raise RuntimeError("One visible GPU required")
    if seed not in CFG["seeds"]:
        raise ValueError("Use one of the fixed evaluation seeds")
    start = time.perf_counter()
    split = "validation" if pilot else "test"
    rows = load(data, split).to_pylist()
    order = assignment(len(rows), seed, shuffled)
    out.mkdir(exist_ok=False, parents=True)
    proc = AutoProcessor.from_pretrained(CFG["model"], revision=CFG["revision"], token=False)
    proc.tokenizer.padding_side = "left"
    set_seed(seed)
    policy = model_for(model)
    set_seed(seed)
    # Discard all labels and metadata from the generator's input.
    feed = [{k: rows[j][k] for k in ("sample_rate", "pcm16le", "audio_sha256")} for j in order]
    bs = CFG["batch_size"]
    torch.cuda.synchronize()
    ready = time.perf_counter()
    predictions = []
    with (out / "predictions.jsonl").open("x") as f:
        for i in range(0, len(rows), bs):
            responses = sample(policy, proc, feed[i : i + bs])
            for j, output in enumerate(responses, start=i):
                ref = rows[j]
                row = {
                    "id": ref["id"],
                    "patch": ref["patch"],
                    "input_id": rows[order[j]]["id"],
                    "output": output,
                    "metrics": score(ref["abc"], output),
                }
                f.write(json.dumps(row) + "\n")
                predictions.append(row)
            f.flush()
            print(f"Generated {len(predictions)} / {len(rows)}", flush=True)
    torch.cuda.synchronize()
    stop = time.perf_counter()
    if [r["id"] for r in predictions] != [r["id"] for r in rows]:
        raise ValueError("Prediction order or count mismatch")
    stats = {
        "model": "base" if str(model) == CFG["model"] else "adapter",
        "adapter_sha256": None
        if str(model) == CFG["model"]
        else file_digest(Path(model) / "adapter_model.safetensors"),
        "revision": CFG["revision"],
        "split": split,
        "seed": seed,
        "shuffled": shuffled,
        "n": len(rows),
        "hardware": torch.cuda.get_device_name(0),
        "generation_seconds": stop - ready,
        "wall_seconds": stop - start,
        "dataset_sha256": DIGESTS["files"][split + ".parquet"],
        "generation": CFG["generation"],
        "metrics": summarize([r["metrics"] for r in predictions]),
        "by_patch": {
            patch: summarize([r["metrics"] for r in predictions if r["patch"] == patch])
            for patch in sorted({r["patch"] for r in predictions})
        },
    }
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    # Avoid intermediate test score readout until all pre-specified runs have completed.
    print(f"Completed {split} seed {seed} in {stop - start:.1f}s", flush=True)
    del policy
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def paired(data, out, trained, *, pilot=False):
    meta = json.loads((trained / "training.json").read_text())
    adapter = trained / "adapter"
    if meta["pilot"] != pilot or meta["actual_steps"] != (
        CFG["pilot_steps"] if pilot else CFG["sft"]["max_steps"]
    ):
        raise ValueError("Training run and evaluation stage differ")
    for name, sha in meta["adapter_hashes"].items():
        if file_digest(adapter / name) != sha:
            raise ValueError("Adapter changed")
    out.mkdir(exist_ok=False, parents=True)
    seeds = CFG["seeds"][:1] if pilot else CFG["seeds"]
    for seed in seeds:
        for name in ("base", "adapter", "control"):
            evaluate(
                data,
                out / f"{seed}-{name}",
                CFG["model"] if name == "base" else adapter,
                seed,
                pilot=pilot,
                shuffled=name == "control",
            )
    from band_study.replay import verify

    summary = verify(data, out, pilot=pilot)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pilot", action="store_true", help="Validation only")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paired", type=Path, help="Training output directory")
    mode.add_argument("--model", help="Base Hub ID or local adapter directory")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--shuffled", action="store_true")
    args = ap.parse_args()
    if args.paired:
        if args.seed is not None or args.shuffled:
            ap.error("Paired command always uses the complete frozen protocol")
        paired(args.data, args.out, args.paired, pilot=args.pilot)
    else:
        if args.seed is None:
            ap.error("Specify a seed for a single run")
        evaluate(args.data, args.out, args.model, args.seed, pilot=args.pilot, shuffled=args.shuffled)
