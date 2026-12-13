"""High-throughput offline vLLM evaluator for SightRead-Glimmer (ft-meta).

Runs inside Halo's official Blackwell vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0`),
which natively registers `MuseGlimmerForConditionalGeneration` with Model Runner V2.

Key properties:
  - Uses the EXACT same `muse-glimmer-reasoning-effort.jinja` template + `_render_omr_prompt`
    and `sightread.verifier` v2 scoring as HF `transformers`, enabling direct numerical parity
    verification before full 1,493-scan decoding.
  - Loads each 30B BF16 model ONCE per warm container (eliminating repeated ~90s cold loads)
    and enables prefix caching so 3-shot image-paired exemplars share KV across all queries.
  - Persists fingerprinted JSONL predictions every chunk (256 rows) so runs are 100% resumable.
  - Automatically splits `eval_olimpic_test_all_1493` into untouched `blind_1293` headline,
    Gate-1 `dev200` diagnostic, and canonical `all_1493` with 2,000-resample score-clustered CIs.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from sightread.eval_omr import (
    DEFAULT_MAX_NEW_TOKENS,
    _get_preprocessed_image,
    _get_stop_token_ids,
    _load_eval_dataset,
    _load_fewshot_exemplars,
    _load_fingerprinted_cache,
    _render_omr_prompt,
    _score_single_row,
    compute_eval_fingerprint,
)
from sightread.eval_regressions import (
    NEUTRAL_SYSTEM_PROMPT,
    extract_gsm8k_gold,
    extract_gsm8k_pred,
    score_docvqa_anls,
)
from sightread.preprocess import preprocess_score_image
from sightread.prompts import PROMPT_MODE_TO_FORMAT, PromptMode
from sightread.verifier import (
    aggregate_scores,
    bootstrap_score_clustered_ci,
    clean_model_output,
)


def load_vllm_engine_and_processor(
    model_path: str,
    template_path: Path,
    *,
    max_model_len: int = 12288,
    gpu_memory_utilization: float = 0.90,
    max_images_per_prompt: int = 4,
):
    """Initialize vLLM offline LLM + matching Muse-Glimmer AutoProcessor once."""
    from transformers import AutoProcessor
    from vllm import LLM

    local_only = os.path.isdir(model_path)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=local_only)
    if template_path.is_file():
        processor.chat_template = template_path.read_text(encoding="utf-8")

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        limit_mm_per_prompt={"image": max_images_per_prompt},
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    return llm, processor


def summarize_scored_rows(rows: list[dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Compute aggregate v2 metrics + 2,000-resample score-clustered 95% CIs on a row list."""
    agg = aggregate_scores([r["metrics"] for r in rows])
    return {
        "n_evaluated": len(rows),
        "metrics": agg,
        "bootstrap_ci95_score_clustered": {
            "note_event_f1": bootstrap_score_clustered_ci(rows, "note_event_f1", seed=seed),
            "bar_note_event_f1": bootstrap_score_clustered_ci(rows, "bar_note_event_f1", seed=seed),
            "bar1_note_event_f1": bootstrap_score_clustered_ci(rows, "bar1_note_event_f1", seed=seed),
            "pitch_only_f1": bootstrap_score_clustered_ci(rows, "pitch_only_f1", seed=seed),
            "ser": bootstrap_score_clustered_ci(rows, "ser", seed=seed),
        },
    }


def summarize_olimpic_all_1493(rows: list[dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    """Split canonical 1,493-scan predictions into untouched blind_1293, dev200, and all_1493."""
    blind_rows = [r for r in rows if str(r.get("sample_id", "")).startswith("olimpic_test_blind_")]
    dev200_rows = [r for r in rows if str(r.get("sample_id", "")).startswith("olimpic_test_scanned_")]
    out = {
        "all_1493": summarize_scored_rows(rows, seed=seed),
    }
    if blind_rows:
        out["blind_1293"] = summarize_scored_rows(blind_rows, seed=seed)
    if dev200_rows:
        out["dev200"] = summarize_scored_rows(dev200_rows, seed=seed)
    return out


def generate_omr_predictions_vllm_offline(
    llm,
    processor,
    eval_ds,
    *,
    prompt_mode: PromptMode,
    force_user_channel: bool,
    fingerprint: str,
    fewshot_exemplars: list[dict[str, Any]] | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    chunk_size: int = 256,
    max_samples: int | None = None,
    seed: int = 42,
    checkpoint_jsonl: Path | None = None,
    on_chunk_done=None,
) -> tuple[list[dict[str, Any]], float]:
    """Deterministic greedy offline vLLM decoding with fingerprinted chunked resume."""
    from vllm import SamplingParams

    n = min(len(eval_ds), max_samples) if max_samples is not None else len(eval_ds)
    results_by_idx = _load_fingerprinted_cache(checkpoint_jsonl, fingerprint, n)
    indices = [i for i in range(n) if i not in results_by_idx]

    output_format = PROMPT_MODE_TO_FORMAT[prompt_mode]
    ex_list = fewshot_exemplars if prompt_mode == "fewshot_3_image_lmx" else None
    ex_images = [ex["image"] for ex in ex_list] if ex_list else []
    prompt_str = _render_omr_prompt(
        processor,
        prompt_mode=prompt_mode,
        force_user_channel=force_user_channel,
        fewshot_exemplars=ex_list,
    )
    stop_ids = _get_stop_token_ids(processor)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        seed=seed,
        stop_token_ids=stop_ids,
        skip_special_tokens=False,
    )

    t0 = time.monotonic()
    for start in range(0, len(indices), chunk_size):
        chunk_idxs = indices[start : start + chunk_size]
        rows = [eval_ds[i] for i in chunk_idxs]
        requests = []
        for r in rows:
            imgs = ex_images + [_get_preprocessed_image(r)]
            requests.append(
                {
                    "prompt": prompt_str,
                    "multi_modal_data": {"image": imgs if len(imgs) > 1 else imgs[0]},
                }
            )
        outputs = llm.generate(requests, sampling_params, use_tqdm=True)
        batch_records: list[dict[str, Any]] = []
        for idx, row, out in zip(chunk_idxs, rows, outputs, strict=True):
            cand = out.outputs[0]
            raw_dec = cand.text
            gen_toks = len(cand.token_ids)
            stop_reason = "max_new_tokens" if cand.finish_reason == "length" else "eos"
            rec = _score_single_row(
                idx,
                row,
                raw_dec,
                output_format=output_format,
                gen_tokens=gen_toks,
                stop_reason=stop_reason,
                fingerprint=fingerprint,
            )
            results_by_idx[idx] = rec
            batch_records.append(rec)

        if checkpoint_jsonl is not None:
            checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_jsonl.open("a", encoding="utf-8") as cf:
                for rec in batch_records:
                    cf.write(json.dumps(rec) + "\n")
        if on_chunk_done is not None:
            on_chunk_done()
        elapsed = time.monotonic() - t0
        print(
            f"[eval_vllm] {prompt_mode}: completed {len(results_by_idx)}/{n} ({elapsed:.1f}s)",
            flush=True,
        )

    wall_s = round(time.monotonic() - t0, 2)
    return [results_by_idx[i] for i in range(n)], wall_s


def run_gsm8k_100_vllm(llm, processor, *, n_samples: int = 100, max_new_tokens: int = 512, seed: int = 42) -> dict[str, Any]:
    """Run deterministic greedy GSM8K text-reasoning regression check via offline vLLM."""
    from datasets import load_dataset
    from vllm import SamplingParams

    from sightread.eval_regressions import PINNED_REGRESSION_REVISIONS

    ds = load_dataset(
        "openai/gsm8k",
        "main",
        split=f"test[:{n_samples}]",
        revision=PINNED_REGRESSION_REVISIONS["openai/gsm8k"],
    )
    stop_ids = _get_stop_token_ids(processor)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        seed=seed,
        stop_token_ids=stop_ids,
        skip_special_tokens=False,
    )

    prompts: list[str] = []
    golds: list[str] = []
    for i in range(len(ds)):
        row = ds[i]
        q = str(row["question"]).strip()
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": NEUTRAL_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{q}\nSolve concisely and put your final numeric answer after ####.",
                    }
                ],
            },
        ]
        rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered += " to=user<|message|>"
        prompts.append(rendered)
        golds.append(extract_gsm8k_gold(str(row["answer"])))

    t0 = time.monotonic()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    correct = 0
    details: list[dict[str, Any]] = []
    for idx, (gold, out) in enumerate(zip(golds, outputs, strict=True)):
        pred_num = extract_gsm8k_pred(out.outputs[0].text)
        hit = pred_num == gold and bool(gold)
        if hit:
            correct += 1
        details.append({"idx": idx, "gold": gold, "pred": pred_num, "correct": hit})

    return {
        "dataset": f"openai/gsm8k:main@test[:{n_samples}]",
        "n": len(details),
        "correct": correct,
        "accuracy": round(correct / max(1, len(details)), 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "details": details[:20],
    }


def run_docvqa_100_vllm(llm, processor, *, n_samples: int = 100, max_new_tokens: int = 64, seed: int = 42) -> dict[str, Any]:
    """Run deterministic greedy DocVQA general VLM OCR regression check via offline vLLM."""
    from datasets import load_dataset
    from vllm import SamplingParams

    from sightread.eval_regressions import PINNED_REGRESSION_REVISIONS

    ds = load_dataset(
        "lmms-lab/DocVQA",
        "DocVQA",
        split=f"validation[:{n_samples}]",
        revision=PINNED_REGRESSION_REVISIONS["lmms-lab/DocVQA"],
    )
    stop_ids = _get_stop_token_ids(processor)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=max_new_tokens,
        seed=seed,
        stop_token_ids=stop_ids,
        skip_special_tokens=False,
    )

    requests: list[dict[str, Any]] = []
    golds_list: list[list[str]] = []
    for i in range(len(ds)):
        row = ds[i]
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
                    {
                        "type": "text",
                        "text": f"{q}\nAnswer concisely with just the exact text or value from the document.",
                    },
                ],
            },
        ]
        rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered += " to=user<|message|>"
        requests.append({"prompt": rendered, "multi_modal_data": {"image": img}})
        golds_list.append([str(a) for a in ans])

    t0 = time.monotonic()
    outputs = llm.generate(requests, sampling_params, use_tqdm=True)
    anls_sum = 0.0
    exact_sum = 0.0
    contains_sum = 0.0
    details: list[dict[str, Any]] = []
    for idx, (golds, out) in enumerate(zip(golds_list, outputs, strict=True)):
        raw_dec = out.outputs[0].text
        sc = score_docvqa_anls(raw_dec, golds)
        anls_sum += sc["anls"]
        exact_sum += sc["exact"]
        contains_sum += sc["contains"]
        details.append({"idx": idx, "golds": golds[:3], "pred": clean_model_output(raw_dec)[:80], **sc})

    n = max(1, len(details))
    return {
        "dataset": f"lmms-lab/DocVQA:DocVQA@validation[:{n_samples}]",
        "n": len(details),
        "anls": round(anls_sum / n, 4),
        "exact_match": round(exact_sum / n, 4),
        "contains_match": round(contains_sum / n, 4),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "details": details[:20],
    }


def run_base_full_suite_vllm(
    *,
    model_path: str,
    template_path: Path,
    datasets_root: Path,
    results_dir: Path,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    dev_select_n: int = 50,
    seed: int = 42,
    on_step_done=None,
) -> dict[str, Any]:
    """Single-container full Base evaluation: dev50 3-way fair selection -> all 1,493 + GS 100 + 200 regressions."""
    t_total = time.monotonic()
    results_dir.mkdir(parents=True, exist_ok=True)
    llm, processor = load_vllm_engine_and_processor(model_path, template_path)
    exemplars_dir = datasets_root / "fewshot_3_exemplars"
    exemplars = _load_fewshot_exemplars(exemplars_dir)

    dev_ds = _load_eval_dataset(str(datasets_root / "eval_dev_20scores"))
    all1493_ds = _load_eval_dataset(str(datasets_root / "eval_olimpic_test_all_1493"))
    gs100_ds = _load_eval_dataset(str(datasets_root / "eval_grandstaff_test_100"))

    # 1. Fair 3-way Base prompt selection on eval_dev_20scores[:50]
    dev50_modes: list[PromptMode] = ["fewshot_3_image_lmx", "native_abc", "native_musicxml"]
    dev50_results: dict[str, Any] = {}
    for mode in dev50_modes:
        fp = compute_eval_fingerprint(
            model_path=model_path,
            adapter_path=None,
            merge_adapter=False,
            backend="vllm_offline",
            prompt_mode=mode,
            force_user_channel=True,
            max_new_tokens=max_new_tokens,
            max_model_len=12288,
            seed=seed,
            eval_dataset=f"eval_dev_20scores[:{dev_select_n}]",
            exemplars_dir=str(exemplars_dir) if mode == "fewshot_3_image_lmx" else None,
            template_path=template_path,
        )
        ckpt = results_dir / f"base_dev50_{mode}_fp_{fp}.jsonl"
        rows, wall_s = generate_omr_predictions_vllm_offline(
            llm,
            processor,
            dev_ds,
            prompt_mode=mode,
            force_user_channel=True,
            fingerprint=fp,
            fewshot_exemplars=exemplars if mode == "fewshot_3_image_lmx" else None,
            max_new_tokens=max_new_tokens,
            max_samples=dev_select_n,
            seed=seed,
            checkpoint_jsonl=ckpt,
            on_chunk_done=on_step_done,
        )
        dev50_results[mode] = {
            **summarize_scored_rows(rows, seed=seed),
            "wall_seconds": wall_s,
            "predictions_jsonl": ckpt.name,
        }

    # Select strongest Base mode strictly on dev50 (never on test!)
    winning_mode: PromptMode = max(
        dev50_modes,
        key=lambda m: (
            float(dev50_results[m]["metrics"].get("note_event_f1") or 0.0),
            float(dev50_results[m]["metrics"].get("bar_note_event_f1") or 0.0),
            float(dev50_results[m]["metrics"].get("pitch_only_f1") or 0.0),
        ),
    )
    print(f"[eval_vllm/base] Strongest Base mode on dev50: {winning_mode}", flush=True)

    # 2. Full 1,493 OLiMPiC scanned test set under winning Base mode
    fp_1493 = compute_eval_fingerprint(
        model_path=model_path,
        adapter_path=None,
        merge_adapter=False,
        backend="vllm_offline",
        prompt_mode=winning_mode,
        force_user_channel=True,
        max_new_tokens=max_new_tokens,
        max_model_len=12288,
        seed=seed,
        eval_dataset="eval_olimpic_test_all_1493",
        exemplars_dir=str(exemplars_dir) if winning_mode == "fewshot_3_image_lmx" else None,
        template_path=template_path,
    )
    ckpt_1493 = results_dir / f"base_all1493_{winning_mode}_fp_{fp_1493}.jsonl"
    rows_1493, wall_1493 = generate_omr_predictions_vllm_offline(
        llm,
        processor,
        all1493_ds,
        prompt_mode=winning_mode,
        force_user_channel=True,
        fingerprint=fp_1493,
        fewshot_exemplars=exemplars if winning_mode == "fewshot_3_image_lmx" else None,
        max_new_tokens=max_new_tokens,
        seed=seed,
        checkpoint_jsonl=ckpt_1493,
        on_chunk_done=on_step_done,
    )

    # 3. Frozen GrandStaff 100 camera-distorted test set under winning Base mode
    fp_gs = compute_eval_fingerprint(
        model_path=model_path,
        adapter_path=None,
        merge_adapter=False,
        backend="vllm_offline",
        prompt_mode=winning_mode,
        force_user_channel=True,
        max_new_tokens=max_new_tokens,
        max_model_len=12288,
        seed=seed,
        eval_dataset="eval_grandstaff_test_100",
        exemplars_dir=str(exemplars_dir) if winning_mode == "fewshot_3_image_lmx" else None,
        template_path=template_path,
    )
    ckpt_gs = results_dir / f"base_gs100_{winning_mode}_fp_{fp_gs}.jsonl"
    rows_gs, wall_gs = generate_omr_predictions_vllm_offline(
        llm,
        processor,
        gs100_ds,
        prompt_mode=winning_mode,
        force_user_channel=True,
        fingerprint=fp_gs,
        fewshot_exemplars=exemplars if winning_mode == "fewshot_3_image_lmx" else None,
        max_new_tokens=max_new_tokens,
        seed=seed,
        checkpoint_jsonl=ckpt_gs,
        on_chunk_done=on_step_done,
    )

    # 4. 200-item General-Capability Regressions (100 GSM8K + 100 DocVQA)
    gsm8k = run_gsm8k_100_vllm(llm, processor, seed=seed)
    docvqa = run_docvqa_100_vllm(llm, processor, seed=seed)
    if on_step_done is not None:
        on_step_done()

    summary = {
        "schema": "sightread_gate2_base_suite_v1",
        "model_path": model_path,
        "backend": "vllm_offline",
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "dev50_selection": dev50_results,
        "winning_base_mode": winning_mode,
        "olimpic_test": {
            **summarize_olimpic_all_1493(rows_1493, seed=seed),
            "wall_seconds": wall_1493,
            "predictions_jsonl": ckpt_1493.name,
        },
        "grandstaff_test_100": {
            **summarize_scored_rows(rows_gs, seed=seed),
            "wall_seconds": wall_gs,
            "predictions_jsonl": ckpt_gs.name,
        },
        "regressions_200": {
            "gsm8k_100": gsm8k,
            "docvqa_100": docvqa,
        },
        "total_wall_seconds": round(time.monotonic() - t_total, 2),
    }
    (results_dir / "gate2_base_full_suite.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if on_step_done is not None:
        on_step_done()
    return summary


def run_candidate_full_suite_vllm(
    *,
    model_path: str,
    run_tag: str,
    template_path: Path,
    datasets_root: Path,
    results_dir: Path,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    seed: int = 42,
    on_step_done=None,
) -> dict[str, Any]:
    """Single-container full Gate-2 candidate evaluation: dev20 (253) + all 1,493 + GS 100 + 200 regressions."""
    t_total = time.monotonic()
    results_dir.mkdir(parents=True, exist_ok=True)
    llm, processor = load_vllm_engine_and_processor(
        model_path, template_path, max_model_len=8192, max_images_per_prompt=1
    )

    dev_ds = _load_eval_dataset(str(datasets_root / "eval_dev_20scores"))
    all1493_ds = _load_eval_dataset(str(datasets_root / "eval_olimpic_test_all_1493"))
    gs100_ds = _load_eval_dataset(str(datasets_root / "eval_grandstaff_test_100"))

    # 1. Full eval_dev_20scores (253 scans across 20 unseen clean dev scores)
    fp_dev = compute_eval_fingerprint(
        model_path=model_path,
        adapter_path=None,
        merge_adapter=False,
        backend="vllm_offline",
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        max_new_tokens=max_new_tokens,
        max_model_len=8192,
        seed=seed,
        eval_dataset="eval_dev_20scores",
        template_path=template_path,
    )
    ckpt_dev = results_dir / f"{run_tag}_dev253_fp_{fp_dev}.jsonl"
    rows_dev, wall_dev = generate_omr_predictions_vllm_offline(
        llm,
        processor,
        dev_ds,
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        fingerprint=fp_dev,
        max_new_tokens=max_new_tokens,
        seed=seed,
        checkpoint_jsonl=ckpt_dev,
        on_chunk_done=on_step_done,
    )

    # 2. Full 1,493 OLiMPiC scanned test set (blind_1293 + dev200 + all_1493)
    fp_1493 = compute_eval_fingerprint(
        model_path=model_path,
        adapter_path=None,
        merge_adapter=False,
        backend="vllm_offline",
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        max_new_tokens=max_new_tokens,
        max_model_len=8192,
        seed=seed,
        eval_dataset="eval_olimpic_test_all_1493",
        template_path=template_path,
    )
    ckpt_1493 = results_dir / f"{run_tag}_all1493_fp_{fp_1493}.jsonl"
    rows_1493, wall_1493 = generate_omr_predictions_vllm_offline(
        llm,
        processor,
        all1493_ds,
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        fingerprint=fp_1493,
        max_new_tokens=max_new_tokens,
        seed=seed,
        checkpoint_jsonl=ckpt_1493,
        on_chunk_done=on_step_done,
    )

    # 3. Frozen GrandStaff 100 camera-distorted test set
    fp_gs = compute_eval_fingerprint(
        model_path=model_path,
        adapter_path=None,
        merge_adapter=False,
        backend="vllm_offline",
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        max_new_tokens=max_new_tokens,
        max_model_len=8192,
        seed=seed,
        eval_dataset="eval_grandstaff_test_100",
        template_path=template_path,
    )
    ckpt_gs = results_dir / f"{run_tag}_gs100_fp_{fp_gs}.jsonl"
    rows_gs, wall_gs = generate_omr_predictions_vllm_offline(
        llm,
        processor,
        gs100_ds,
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        fingerprint=fp_gs,
        max_new_tokens=max_new_tokens,
        seed=seed,
        checkpoint_jsonl=ckpt_gs,
        on_chunk_done=on_step_done,
    )

    # 4. 200-item General-Capability Regressions (100 GSM8K + 100 DocVQA)
    gsm8k = run_gsm8k_100_vllm(llm, processor, seed=seed)
    docvqa = run_docvqa_100_vllm(llm, processor, seed=seed)
    if on_step_done is not None:
        on_step_done()

    summary = {
        "schema": "sightread_gate2_candidate_suite_v1",
        "run_tag": run_tag,
        "model_path": model_path,
        "backend": "vllm_offline",
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "dev_20scores_253": {
            **summarize_scored_rows(rows_dev, seed=seed),
            "wall_seconds": wall_dev,
            "predictions_jsonl": ckpt_dev.name,
        },
        "olimpic_test": {
            **summarize_olimpic_all_1493(rows_1493, seed=seed),
            "wall_seconds": wall_1493,
            "predictions_jsonl": ckpt_1493.name,
        },
        "grandstaff_test_100": {
            **summarize_scored_rows(rows_gs, seed=seed),
            "wall_seconds": wall_gs,
            "predictions_jsonl": ckpt_gs.name,
        },
        "regressions_200": {
            "gsm8k_100": gsm8k,
            "docvqa_100": docvqa,
        },
        "total_wall_seconds": round(time.monotonic() - t_total, 2),
    }
    (results_dir / f"{run_tag}_full_suite.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if on_step_done is not None:
        on_step_done()
    return summary
