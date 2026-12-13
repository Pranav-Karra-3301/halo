"""Supplementary arithmetic and text-transformation checks, separate from the music result."""

from __future__ import annotations

import gc
import json
import random
import time


def items():
    rng = random.Random(51047)
    output = []
    # 48 fixed English prompts. Exact match after stripping outer whitespace.
    for i in range(16):
        a, b = rng.randrange(112, 950), rng.randrange(14, 99)
        expr, answer = (f"{a} + {b}", a + b) if i % 2 == 0 else (f"{a} - {b}", a - b)
        output.append(("arithmetic", f"Calculate {expr}. Reply with the integer only.", str(answer)))
    alphabet = "abcdefghjkmnpqrstuvwxyz"
    for _ in range(16):
        word = "".join(rng.choices(alphabet, k=7))
        output.append(("uppercase", f"Return only the uppercase version of {word}.", word.upper()))
    for _ in range(16):
        ns = rng.sample(range(10, 96), 5)
        raw = " ".join(map(str, ns))
        prompt = f"Sort these integers in ascending order. Use a single space between integers and no other text.\n{raw}"
        output.append(("sorting", prompt, " ".join(map(str, sorted(ns)))))
    if len({prompt for _, prompt, _ in output}) != 48:
        raise ValueError("Repeated prompts")
    return output


def run(adapter, out):
    import torch
    from transformers import AutoProcessor, set_seed

    from band_study.data import CFG, file_digest
    from band_study.evaluate import model_for

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Use a single GPU for paired retention checks")
    processor = AutoProcessor.from_pretrained(CFG["model"], revision=CFG["revision"], token=False)
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    questions = items()
    results = {}
    for side, model in (("base", CFG["model"]), ("adapter", adapter)):
        start = time.monotonic()
        set_seed(42)
        net = model_for(model)
        answers = []
        for offset in range(0, len(questions), 8):
            group = questions[offset : offset + 8]
            texts = [
                processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for _, prompt, _ in group
            ]
            batch = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                output = net.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=48,
                    use_cache=True,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                )
            answers += tokenizer.batch_decode(
                output[:, batch["input_ids"].shape[1] :], skip_special_tokens=True
            )
        if len(answers) != len(questions):
            raise ValueError("Missing generated answers")
        rows = [
            {
                "kind": kind,
                "prompt": prompt,
                "expected": expected,
                "raw": response,
                "correct": response.strip() == expected,
            }
            for (kind, prompt, expected), response in zip(questions, answers, strict=True)
        ]
        by_group = {}
        for kind in ("arithmetic", "uppercase", "sorting", "all"):
            subset = [r["correct"] for r in rows if r["kind"] == kind or kind == "all"]
            by_group[kind] = {"correct": sum(subset), "n": len(subset), "accuracy": sum(subset) / len(subset)}
        results[side] = {"rows": rows, "by_group": by_group, "seconds": time.monotonic() - start}
        del net
        gc.collect()
        torch.cuda.empty_cache()
    delta = {
        k: v["accuracy"] - results["base"]["by_group"][k]["accuracy"]
        for k, v in results["adapter"]["by_group"].items()
    }
    serialized = {
        "seed": 42,
        "deterministic_greedy": True,
        "revision": CFG["revision"],
        "adapter_sha256": file_digest(adapter / "adapter_model.safetensors"),
        "adapter_minus_base": delta,
        "results": results,
    }
    with out.open("x") as f:
        f.write(json.dumps(serialized, indent=2) + "\n")
    print(json.dumps({"retention_deltas": delta}))


def main():
    """A local check on the freshly fitted full adapter, before any Hub upload."""
    import argparse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from band_study.data import CFG, file_digest

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--trained", type=Path, required=True, help="Training folder containing training.json and adapter/"
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Use a new output path")
    trained = json.loads((args.trained / "training.json").read_text())
    if (
        trained["pilot"]
        or trained["revision"] != CFG["revision"]
        or trained["actual_steps"] != CFG["sft"]["max_steps"]
    ):
        raise ValueError("Expected the full training receipt")
    for name, digest in trained["adapter_hashes"].items():
        if file_digest(args.trained / "adapter" / name) != digest:
            raise ValueError("Unexpected adapter digest")
    run(args.trained / "adapter", args.out)


if __name__ == "__main__":
    main()
