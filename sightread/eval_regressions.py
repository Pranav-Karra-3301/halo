"""General-Capability Preservation Regression Suite (200 items: 100 Text + 100 VLM OCR/DocQA).

Replaces Gate-1's trivial 20-item trivia quiz with two pinned public benchmarks evaluated under a
strictly NEUTRAL system prompt (testing both LLM reasoning AND vision-projector general OCR):
  1. Text Reasoning (`openai/gsm8k`, config='main', split='test[:100]', MIT)
  2. General VLM OCR & Document QA (`lmms-lab/DocVQA`, config='DocVQA', split='validation[:100]', Apache-2.0)

Uses pure Python stdlib + preinstalled Halo packages (`datasets`, `transformers`, `peft`, `torch`, `PIL`).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from sightread.eval_omr import _get_stop_token_ids, _load_hf_model_and_processor
from sightread.preprocess import estimate_visual_tokens, preprocess_score_image
from sightread.verifier import clean_model_output

PINNED_REGRESSION_REVISIONS: dict[str, str] = {
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "lmms-lab/DocVQA": "539088ef8a8ada01ac8e2e6d4e372586748a265e",
}

NEUTRAL_SYSTEM_PROMPT = (
    "You are a helpful, accurate assistant. Answer the user's question concisely and directly.\n\n"
    "Reasoning strength: none."
)


def extract_gsm8k_gold(answer_text: str) -> str:
    """Extract canonical numeric answer after `####` in GSM8K."""
    tail = answer_text.rsplit("####", 1)[-1].strip() if "####" in answer_text else answer_text.strip()
    tail = tail.replace(",", "").replace("$", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", tail)
    return _normalize_number(m.group(0)) if m else tail.lower()


def extract_gsm8k_pred(pred_text: str) -> str:
    """Extract final numeric answer from model response (supports `####`, `\\boxed{}`, or last number)."""
    s = clean_model_output(pred_text)
    if "####" in s:
        cand = s.rsplit("####", 1)[-1]
    else:
        boxed = re.findall(r"\\boxed\{([^}]+)\}", s)
        cand = boxed[-1] if boxed else s
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cand)
    if not nums:
        return ""
    return _normalize_number(nums[-1].replace(",", ""))


def _normalize_number(num_str: str) -> str:
    try:
        val = float(num_str)
        if val.is_integer():
            return str(int(val))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return num_str.strip()


def _normalize_text_answer(s: str) -> str:
    s = clean_model_output(s).lower().strip()
    s = re.sub(r"^(?:the answer is|answer:)\s*", "", s)
    s = re.sub(r"[^a-z0-9.%/\- ]+", " ", s)
    return " ".join(s.split())


def _levenshtein_chars(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def score_docvqa_anls(pred_text: str, gold_answers: list[str], *, threshold: float = 0.5) -> dict[str, Any]:
    """Compute official DocVQA ANLS (Average Normalized Levenshtein Similarity) + exact/substring match."""
    pred_norm = _normalize_text_answer(pred_text)
    if not pred_norm or not gold_answers:
        return {"anls": 0.0, "exact": 0.0, "contains": 0.0}
    best_anls = 0.0
    exact = 0.0
    contains = 0.0
    for g in gold_answers:
        gn = _normalize_text_answer(str(g))
        if not gn:
            continue
        if pred_norm == gn:
            exact = 1.0
            contains = 1.0
            best_anls = 1.0
            break
        if gn in pred_norm or pred_norm in gn:
            contains = 1.0
        dist = _levenshtein_chars(pred_norm, gn)
        nl = dist / max(len(pred_norm), len(gn))
        sim = (1.0 - nl) if nl < threshold else 0.0
        if sim > best_anls:
            best_anls = sim
    return {"anls": round(best_anls, 4), "exact": exact, "contains": contains}


def run_gsm8k_100(
    model,
    processor,
    *,
    n_samples: int = 100,
    batch_size: int = 25,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Run deterministic greedy GSM8K text reasoning evaluation under neutral system prompt."""
    import torch
    from datasets import load_dataset

    ds = load_dataset(
        "openai/gsm8k",
        "main",
        split=f"test[:{n_samples}]",
        revision=PINNED_REGRESSION_REVISIONS["openai/gsm8k"],
    )
    stop_ids = _get_stop_token_ids(processor)
    pad_id = processor.tokenizer.pad_token_id

    prompts: list[str] = []
    golds: list[str] = []
    for i in range(len(ds)):
        row = ds[i]
        msgs = [
            {"role": "system", "content": NEUTRAL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"{row['question']}\n\nSolve step by step briefly and end with `#### <final numeric answer>`."
                ),
            },
        ]
        rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered += " to=user<|message|>"
        prompts.append(rendered)
        golds.append(extract_gsm8k_gold(str(row["answer"])))

    t0 = time.monotonic()
    correct = 0
    details: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            chunk_p = prompts[start : start + batch_size]
            chunk_g = golds[start : start + batch_size]
            enc = processor.tokenizer(
                chunk_p, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(model.device)
            in_len = int(enc["input_ids"].shape[1])
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            decs = processor.tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=False)
            for offset, (gold, raw_dec) in enumerate(zip(chunk_g, decs, strict=True)):
                pred_num = extract_gsm8k_pred(raw_dec)
                hit = pred_num == gold and bool(gold)
                if hit:
                    correct += 1
                details.append(
                    {
                        "idx": start + offset,
                        "gold": gold,
                        "pred": pred_num,
                        "correct": hit,
                    }
                )
    return {
        "dataset": "openai/gsm8k:main@test[:100]",
        "n": len(details),
        "correct": correct,
        "accuracy": round(correct / max(1, len(details)), 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "details": details[:20],
    }


def run_docvqa_100(
    model,
    processor,
    *,
    n_samples: int = 100,
    batch_size: int = 16,
    max_new_tokens: int = 64,
) -> dict[str, Any]:
    """Run deterministic greedy DocVQA general VLM OCR evaluation under neutral system prompt."""
    import torch
    from datasets import load_dataset

    ds = load_dataset(
        "lmms-lab/DocVQA",
        "DocVQA",
        split=f"validation[:{n_samples}]",
        revision=PINNED_REGRESSION_REVISIONS["lmms-lab/DocVQA"],
    )
    stop_ids = _get_stop_token_ids(processor)
    pad_id = processor.tokenizer.pad_token_id

    prepared: list[tuple[int, Any, str, list[str], int]] = []
    for i in range(len(ds)):
        row = ds[i]
        # Bound DocVQA page image to <= 1,800 visual tokens so batches fit smoothly
        img = preprocess_score_image(row["image"].convert("RGB"), min_height=224, max_visual_tokens=1800)
        q = str(row["question"]).strip()
        ans = row.get("answers") or []
        if isinstance(ans, str):
            ans = [ans]
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": NEUTRAL_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{q}\nAnswer concisely with just the exact text or value from the document."},
                ],
            },
        ]
        rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered += " to=user<|message|>"
        prepared.append((i, img, rendered, [str(a) for a in ans], estimate_visual_tokens(*img.size)))

    prepared.sort(key=lambda x: x[4])
    t0 = time.monotonic()
    anls_sum = 0.0
    exact_sum = 0.0
    contains_sum = 0.0
    details: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start : start + batch_size]
            texts = [c[2] for c in chunk]
            images = [[c[1]] for c in chunk]
            inputs = processor(text=texts, images=images, return_tensors="pt", padding=True, add_special_tokens=False)
            inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            in_len = int(inputs["input_ids"].shape[1])
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            decs = processor.tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=False)
            for (idx, _im, _txt, golds, _vt), raw_dec in zip(chunk, decs, strict=True):
                sc = score_docvqa_anls(raw_dec, golds)
                anls_sum += sc["anls"]
                exact_sum += sc["exact"]
                contains_sum += sc["contains"]
                details.append(
                    {
                        "idx": idx,
                        "golds": golds[:3],
                        "pred": clean_model_output(raw_dec)[:80],
                        **sc,
                    }
                )

    n = max(1, len(details))
    return {
        "dataset": "lmms-lab/DocVQA:DocVQA@validation[:100]",
        "n": len(details),
        "anls": round(anls_sum / n, 4),
        "exact_match": round(exact_sum / n, 4),
        "contains_match": round(contains_sum / n, 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "details": details[:20],
    }


def evaluate_regressions(
    *,
    model_path: str,
    adapter_path: str | None,
    template_path: Path,
    out_json: Path,
    merge_adapter: bool = True,
    n_gsm8k: int = 100,
    n_docvqa: int = 100,
) -> dict[str, Any]:
    t0 = time.monotonic()
    model, processor = _load_hf_model_and_processor(
        model_path, template_path, adapter_path=adapter_path, merge_adapter=merge_adapter
    )
    gsm = run_gsm8k_100(model, processor, n_samples=n_gsm8k)
    doc = run_docvqa_100(model, processor, n_samples=n_docvqa)
    report = {
        "schema": "sightread_regressions_v2",
        "model_path": model_path,
        "adapter_path": adapter_path,
        "merge_adapter": bool(merge_adapter and adapter_path),
        "neutral_system_prompt": True,
        "gsm8k_100": gsm,
        "docvqa_100": doc,
        "total_wall_seconds": round(time.monotonic() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="200-item general text + VLM OCR regression suite.")
    parser.add_argument("--model", dest="model_path", type=str, required=True)
    parser.add_argument("--adapter", dest="adapter_path", type=str, default=None)
    parser.add_argument("--merge-adapter", action="store_true", default=False)
    parser.add_argument(
        "--template-path",
        type=Path,
        default=Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
    )
    parser.add_argument("--n-gsm8k", type=int, default=100)
    parser.add_argument("--n-docvqa", type=int, default=100)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    res = evaluate_regressions(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        template_path=args.template_path,
        out_json=args.out_json,
        merge_adapter=args.merge_adapter,
        n_gsm8k=args.n_gsm8k,
        n_docvqa=args.n_docvqa,
    )
    print(json.dumps({"gsm8k": res["gsm8k_100"]["accuracy"], "docvqa_anls": res["docvqa_100"]["anls"]}, indent=2))


if __name__ == "__main__":
    main()
