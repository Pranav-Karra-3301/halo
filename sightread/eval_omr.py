"""Audit-hardened single-model & paired OMR evaluator for SightRead-Glimmer (ft-meta).

Features:
  - Single-model judge-compatible CLI (`python -m sightread.eval_omr --model ... [--adapter ...]`).
  - Supports `--merge-adapter` (merges LoRA into bf16 base for ~1.5x+ faster decoding at batch_size=64+).
  - Supports `--backend hf` (batched HuggingFace bf16 + FA2) AND `--backend vllm` (OpenAI-compatible
    continuous-batching Halo vLLM server `vllm-0.32.0-1.3.1`).
  - Supports fair Base evaluation modes: `fewshot_3_image_lmx` (3 real image-paired train exemplars +
    LMX cheat sheet), `native_abc`, `native_musicxml`, and `zero_shot_lmx` (identical prompt cross-checks).
  - Fingerprinted per-batch prediction caching (cache key includes model, adapter SHA/mtime, merged flag,
    prompt mode, channel mode, max_new_tokens, seed, dataset) so stale predictions can NEVER be reused.
  - Default `max_new_tokens=1536` (covers >99.5% of OLiMPiC systems) with explicit `truncated` and
    `stop_reason` logging per sample.
  - Score-clustered 95% bootstrap CIs + paired comparison + best-of-Base aggregation.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from sightread.preprocess import preprocess_score_image
from sightread.prompts import PROMPT_MODE_TO_FORMAT, PromptMode, build_eval_messages
from sightread.verifier import (
    aggregate_scores,
    bootstrap_score_clustered_ci,
    clean_model_output,
    lmx_to_midi_file,
    paired_bootstrap_score_clustered_ci,
    parse_by_format,
    parse_lmx,
    score_omr,
)

DEFAULT_MAX_NEW_TOKENS = 1536
PINNED_BASE_MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"

PINNED_DATASET_REVISIONS: dict[str, str] = {
    "zzsi/olimpic": "f267af6c946503e1562fe7ef4110a407038504dc",
    "jhlusko/grandstaff_lmx": "e7127b4e8e30e78fbb91f9e2d17a87c8b227a1b8",
}


def _load_eval_dataset(
    dataset_spec: str,
    split: str = "test",
    filter_source: str | None = None,
    sample_ids_file: Path | None = None,
):
    """Load an evaluation dataset from a local `save_to_disk` dir or pinned HuggingFace Hub ID."""
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk

    if os.path.isdir(dataset_spec):
        ds = load_from_disk(dataset_spec)
        if isinstance(ds, DatasetDict):
            ds = ds[split] if split in ds else ds[next(iter(ds.keys()))]
    else:
        rev = PINNED_DATASET_REVISIONS.get(dataset_spec)
        ds = load_dataset(dataset_spec, split=split, revision=rev)
        assert isinstance(ds, Dataset)
    if filter_source and "source" in ds.column_names:
        needle = filter_source.lower()
        ds = ds.filter(lambda row: needle in str(row.get("source", "")).lower())
    if sample_ids_file is not None:
        spec = json.loads(sample_ids_file.read_text(encoding="utf-8"))
        wanted = spec["samples"] if isinstance(spec, dict) else spec
        index_by_pair: dict[tuple[str, str], int] = {}
        index_by_sid: dict[str, int] = {}
        sids = ds["score_id"]
        psys = ds["page_system"] if "page_system" in ds.column_names else [""] * len(ds)
        sample_ids = ds["sample_id"] if "sample_id" in ds.column_names else [None] * len(ds)
        for i, (sc, ps, sm) in enumerate(zip(sids, psys, sample_ids, strict=True)):
            index_by_pair[(str(sc), str(ps))] = i
            if sm is not None:
                index_by_sid[str(sm)] = i
        picked_idxs: list[int] = []
        for item in wanted:
            key = (str(item["score_id"]), str(item.get("page_system", "")))
            if key in index_by_pair:
                picked_idxs.append(index_by_pair[key])
            elif str(item.get("sample_id", "")) in index_by_sid:
                picked_idxs.append(index_by_sid[str(item["sample_id"])])
            else:
                raise ValueError(f"Requested sample {item} not found in dataset {dataset_spec!r}")
        ds = ds.select(picked_idxs)
    return ds


def _get_preprocessed_image(row: dict[str, Any]) -> Image.Image:
    """Return RGB image, applying H>=512 resolution normalization if dataset was loaded raw from HF Hub."""
    img = row["image"].convert("RGB")
    if "proc_width" not in row:
        return preprocess_score_image(img)
    return img


def compute_eval_fingerprint(
    *,
    model_path: str,
    adapter_path: str | None,
    merge_adapter: bool,
    backend: str,
    prompt_mode: str,
    force_user_channel: bool,
    max_new_tokens: int,
    seed: int,
    eval_dataset: str,
    base_revision: str | None = PINNED_BASE_MODEL_REVISION,
    temperature: float = 0.0,
    exemplars_dir: str | None = None,
    split: str = "test",
    filter_source: str | None = None,
    sample_ids_file: Path | None = None,
    template_path: Path | None = None,
    max_model_len: int | None = None,
) -> str:
    """Deterministic SHA-256 fingerprint preventing stale opt-in cache reuse across runs."""
    adapter_sig = "none"
    if adapter_path:
        ap = Path(adapter_path)
        if ap.is_dir():
            parts = [str(ap.resolve())]
            for fn in sorted(ap.iterdir()):
                if fn.name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
                    st = fn.stat()
                    parts.append(f"{fn.name}:{st.st_size}:{int(st.st_mtime)}")
            adapter_sig = "|".join(parts)
        else:
            adapter_sig = str(adapter_path)

    template_sha = (
        hashlib.sha256(template_path.read_bytes()).hexdigest()[:12]
        if (template_path is not None and template_path.is_file())
        else "none"
    )
    sample_ids_sha = (
        hashlib.sha256(sample_ids_file.read_bytes()).hexdigest()[:12]
        if (sample_ids_file is not None and sample_ids_file.is_file())
        else "none"
    )

    payload = json.dumps(
        {
            "model_path": str(model_path),
            "base_revision": str(base_revision or ""),
            "adapter_sig": adapter_sig,
            "merge_adapter": bool(merge_adapter),
            "backend": backend,
            "prompt_mode": prompt_mode,
            "force_user_channel": bool(force_user_channel),
            "max_new_tokens": int(max_new_tokens),
            "max_model_len": int(max_model_len) if max_model_len is not None else None,
            "temperature": round(float(temperature), 4),
            "seed": int(seed),
            "eval_dataset": str(eval_dataset),
            "split": str(split),
            "filter_source": str(filter_source or ""),
            "sample_ids_sha": sample_ids_sha,
            "template_sha": template_sha,
            "exemplars_dir": str(exemplars_dir or "hub:zzsi/olimpic@f267af6c"),
            "verifier": "v2.1",
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _load_fewshot_exemplars(exemplars_dir: Path | None, *, expected_count: int = 3) -> list[dict[str, Any]]:
    """Load 3 real image-paired train exemplars from local dir or pinned zzsi/olimpic Hub; fail loud if <3."""
    exemplars: list[dict[str, Any]] = []
    if exemplars_dir is not None and exemplars_dir.exists():
        ds = _load_eval_dataset(str(exemplars_dir))
        for i in range(len(ds)):
            row = ds[i]
            exemplars.append(
                {
                    "sample_id": str(row.get("sample_id", f"ex_{i}")),
                    "score_id": str(row.get("score_id", "")),
                    "lmx": str(row["lmx"]).strip(),
                    "image": row["image"].convert("RGB"),
                }
            )
    else:
        # Self-contained Hub fallback: deterministically select the exact 3 train exemplars from pinned zzsi/olimpic
        from datasets import load_dataset

        from sightread.build_dataset import _pil_from_any, select_fewshot_train_exemplars

        print("[eval_omr] Loading 3 real image-paired train exemplars from pinned zzsi/olimpic@f267af6c...")
        ol_train = load_dataset("zzsi/olimpic", split="train", revision=PINNED_DATASET_REVISIONS["zzsi/olimpic"])
        picked = select_fewshot_train_exemplars(ol_train, count=expected_count)
        for r in picked:
            exemplars.append(
                {
                    "sample_id": str(r["sample_id"]),
                    "score_id": str(r["score_id"]),
                    "lmx": str(r["lmx"]).strip(),
                    "image": _pil_from_any(r["image"]).convert("RGB"),
                }
            )
    if len(exemplars) < expected_count:
        raise ValueError(
            f"fewshot_3_image_lmx requires {expected_count} real image-paired train exemplars, "
            f"but only loaded {len(exemplars)} (exemplars_dir={exemplars_dir!r})."
        )
    return exemplars[:expected_count]


def _resolve_force_user_channel(mode: str, *, has_adapter: bool, prompt_mode: str) -> bool:
    if mode == "always":
        return True
    if mode == "never":
        return False
    # auto: Base Muse-Glimmer (no adapter) drifts into to=self thinking even at reasoning_effort=none;
    # fine-tuned adapter learned direct ` to=user<|message|>` on zero_shot_lmx.
    if not has_adapter:
        return True
    return prompt_mode != "zero_shot_lmx"


def _resolve_hub_load_kwargs(model_path: str, base_revision: str | None) -> dict[str, Any]:
    """Build from_pretrained kwargs: untouched local loading for dirs, pinned revision for Hub."""
    local_only = os.path.isdir(model_path)
    kwargs: dict[str, Any] = {"local_files_only": local_only}
    if (
        not local_only
        and base_revision
        and (model_path == "meta-models/Muse-Glimmer-30B" or base_revision != PINNED_BASE_MODEL_REVISION)
    ):
        kwargs["revision"] = base_revision
    return kwargs


def _load_hf_model_and_processor(
    model_path: str,
    template_path: Path,
    *,
    adapter_path: str | None = None,
    merge_adapter: bool = True,
    base_revision: str | None = PINNED_BASE_MODEL_REVISION,
):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    load_kwargs = _resolve_hub_load_kwargs(model_path, base_revision)
    processor = AutoProcessor.from_pretrained(model_path, **load_kwargs)
    if template_path.is_file():
        processor.chat_template = template_path.read_text(encoding="utf-8")
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda",
        **load_kwargs,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        if merge_adapter:
            print(f"[eval_omr] Merging LoRA adapter {adapter_path} into bf16 base for fast decoding...")
            model = model.merge_and_unload()
    model.eval()
    return model, processor


def _render_omr_prompt(
    processor,
    *,
    prompt_mode: PromptMode,
    force_user_channel: bool,
    fewshot_exemplars: list[dict[str, Any]] | None = None,
) -> str:
    msgs = build_eval_messages(prompt_mode=prompt_mode, fewshot_exemplars=fewshot_exemplars)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if force_user_channel:
        text += " to=user<|message|>"
    return text


def _get_stop_token_ids(processor) -> list[int]:
    tok = processor.tokenizer
    stops: list[int] = []
    for sym in ("<|eot|>", "<|end_of_text|>"):
        tid = tok.convert_tokens_to_ids(sym)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in stops:
            stops.append(tid)
    if tok.eos_token_id is not None and tok.eos_token_id not in stops:
        stops.append(int(tok.eos_token_id))
    return stops


def _score_single_row(
    idx: int,
    row: dict[str, Any],
    raw_dec: str,
    *,
    output_format: str,
    gen_tokens: int,
    stop_reason: str,
    fingerprint: str,
) -> dict[str, Any]:
    cleaned = clean_model_output(raw_dec)
    gt_lmx = str(row["lmx"]).strip()
    pred_parsed = parse_by_format(cleaned, output_format)
    gt_parsed = parse_lmx(gt_lmx)
    # Token-level SER is only directly comparable when output_format == "lmx"
    ser_pred = cleaned if output_format == "lmx" else ""
    metrics = score_omr(pred_parsed, gt_parsed, pred_str=ser_pred, gt_str=gt_lmx)
    metrics["truncated"] = float(stop_reason == "max_new_tokens")
    metrics["gen_tokens"] = float(gen_tokens)
    return {
        "fingerprint": fingerprint,
        "idx": idx,
        "sample_id": str(row.get("sample_id", f"row_{idx:04d}")),
        "score_id": str(row.get("score_id", f"score_{idx:04d}")),
        "page_system": str(row.get("page_system", "")),
        "orig_size": [int(row.get("orig_width", 0)), int(row.get("orig_height", 0))],
        "proc_size": [int(row.get("proc_width", 0)), int(row.get("proc_height", 0))],
        "output_format": output_format,
        "gen_tokens": int(gen_tokens),
        "truncated": bool(stop_reason == "max_new_tokens"),
        "stop_reason": stop_reason,
        "metrics": metrics,
        "pred_text": cleaned,
        "gt_lmx": gt_lmx,
    }


def _load_fingerprinted_cache(checkpoint_jsonl: Path | None, expected_fp: str, n: int) -> dict[int, dict[str, Any]]:
    results_by_idx: dict[int, dict[str, Any]] = {}
    if checkpoint_jsonl is None or not checkpoint_jsonl.is_file():
        return results_by_idx
    stale_skipped = 0
    for line in checkpoint_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("fingerprint") != expected_fp:
            stale_skipped += 1
            continue
        if isinstance(rec.get("idx"), int) and 0 <= rec["idx"] < n:
            results_by_idx[rec["idx"]] = rec
    if stale_skipped:
        print(f"[eval_omr] Ignored {stale_skipped} stale cached records with mismatched fingerprint.")
    if results_by_idx:
        print(f"[eval_omr] Resumed {len(results_by_idx)}/{n} verified records (fp={expected_fp}).")
    return results_by_idx


def generate_omr_predictions_hf(
    model,
    processor,
    eval_ds,
    *,
    prompt_mode: PromptMode,
    force_user_channel: bool,
    fingerprint: str,
    fewshot_exemplars: list[dict[str, Any]] | None = None,
    batch_size: int = 32,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    seed: int = 42,
    max_samples: int | None = None,
    checkpoint_jsonl: Path | None = None,
    resume_cache: bool = False,
    on_batch_done=None,
) -> tuple[list[dict[str, Any]], float]:
    """Deterministic greedy (or seeded sampling when temperature>0) batched HF inference with OOM backoff."""
    import torch

    do_sample = float(temperature) > 0.0
    if do_sample:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    n = min(len(eval_ds), max_samples) if max_samples is not None else len(eval_ds)
    results_by_idx = _load_fingerprinted_cache(checkpoint_jsonl, fingerprint, n) if resume_cache else {}
    if not resume_cache and checkpoint_jsonl is not None and checkpoint_jsonl.exists():
        checkpoint_jsonl.unlink()
    indices = [i for i in range(n) if i not in results_by_idx]
    if "est_visual_tokens" in eval_ds.column_names:
        vt = eval_ds["est_visual_tokens"]
        indices.sort(key=lambda i: int(vt[i]))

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
    stop_id_set = set(stop_ids)
    pad_id = processor.tokenizer.pad_token_id

    t0 = time.monotonic()
    pos = 0
    cur_bs = max(1, int(batch_size))

    with torch.inference_mode():
        while pos < len(indices):
            batch_idxs = indices[pos : pos + cur_bs]
            rows = [eval_ds[i] for i in batch_idxs]
            images = [ex_images + [_get_preprocessed_image(r)] for r in rows]
            texts = [prompt_str] * len(rows)

            try:
                inputs = processor(
                    text=texts, images=images, return_tensors="pt", padding=True, add_special_tokens=False
                )
                inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                in_len = int(inputs["input_ids"].shape[1])

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "eos_token_id": stop_ids,
                    "pad_token_id": pad_id,
                    "use_cache": True,
                }
                if do_sample:
                    gen_kwargs["temperature"] = float(temperature)
                gen_ids = model.generate(**inputs, **gen_kwargs)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"[eval_omr] OOM at batch_size={len(batch_idxs)}; backing off to batch_size={cur_bs}", flush=True)
                continue

            new_tokens = gen_ids[:, in_len:]
            decoded_batch = processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=False)

            batch_records: list[dict[str, Any]] = []
            for row_i, (idx, row, raw_dec) in enumerate(zip(batch_idxs, rows, decoded_batch, strict=True)):
                tok_seq = new_tokens[row_i].tolist()
                # Count real generated tokens up to first stop/pad token
                real_len = 0
                hit_eos = False
                for tid in tok_seq:
                    if tid in stop_id_set:
                        hit_eos = True
                        break
                    if tid == pad_id:
                        hit_eos = True
                        break
                    real_len += 1
                stop_reason = "eos" if hit_eos else ("max_new_tokens" if real_len >= max_new_tokens else "eos")
                rec = _score_single_row(
                    idx,
                    row,
                    raw_dec,
                    output_format=output_format,
                    gen_tokens=real_len,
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
            if on_batch_done is not None:
                on_batch_done()

            pos += len(batch_idxs)
            elapsed = time.monotonic() - t0
            print(
                f"[eval_omr]   completed {len(results_by_idx)}/{n} (bs={len(batch_idxs)}, {elapsed:.1f}s)",
                flush=True,
            )

    wall_s = round(time.monotonic() - t0, 2)
    return [results_by_idx[i] for i in range(n)], wall_s


def _pil_to_png_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _to_vllm_chat_messages(
    prompt_mode: PromptMode,
    query_img: Image.Image,
    fewshot_exemplars: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert SightRead messages into vLLM OpenAI-compatible `/v1/chat/completions` format."""
    raw_msgs = build_eval_messages(prompt_mode=prompt_mode, fewshot_exemplars=fewshot_exemplars)
    all_imgs = [ex["image"] for ex in (fewshot_exemplars or [])] + [query_img]
    img_cursor = 0
    wire: list[dict[str, Any]] = []
    for m in raw_msgs:
        content = m["content"]
        if isinstance(content, str):
            wire.append({"role": m["role"], "content": content})
            continue
        parts: list[dict[str, Any]] = []
        for p in content:
            if p.get("type") == "image":
                parts.append({"type": "image_url", "image_url": {"url": _pil_to_png_data_uri(all_imgs[img_cursor])}})
                img_cursor += 1
            elif p.get("type") == "text" and p.get("text") is not None:
                parts.append({"type": "text", "text": p["text"]})
        wire.append({"role": m["role"], "content": parts})
    return wire


def generate_omr_predictions_vllm(
    eval_ds,
    *,
    vllm_url: str,
    served_model_name: str,
    prompt_mode: PromptMode,
    fingerprint: str,
    fewshot_exemplars: list[dict[str, Any]] | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    concurrency: int = 32,
    seed: int = 42,
    max_samples: int | None = None,
    checkpoint_jsonl: Path | None = None,
    resume_cache: bool = False,
    on_batch_done=None,
) -> tuple[list[dict[str, Any]], float]:
    """High-throughput continuous-batching vLLM client against Halo's `vllm-0.32.0-1.3.1` server."""
    n = min(len(eval_ds), max_samples) if max_samples is not None else len(eval_ds)
    results_by_idx = _load_fingerprinted_cache(checkpoint_jsonl, fingerprint, n) if resume_cache else {}
    if not resume_cache and checkpoint_jsonl is not None and checkpoint_jsonl.exists():
        checkpoint_jsonl.unlink()
    indices = [i for i in range(n) if i not in results_by_idx]
    output_format = PROMPT_MODE_TO_FORMAT[prompt_mode]
    ex_list = fewshot_exemplars if prompt_mode == "fewshot_3_image_lmx" else None
    endpoint = vllm_url.rstrip("/") + "/v1/chat/completions"

    def _call_one(idx: int) -> dict[str, Any]:
        row = eval_ds[idx]
        wire_msgs = _to_vllm_chat_messages(prompt_mode, _get_preprocessed_image(row), ex_list)
        payload = {
            "model": served_model_name,
            "messages": wire_msgs,
            "temperature": float(temperature),
            "max_tokens": max_new_tokens,
            "seed": seed,
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        choice = body["choices"][0]
        raw_dec = str(choice["message"].get("content") or "")
        finish = str(choice.get("finish_reason") or "stop")
        gen_toks = int(body.get("usage", {}).get("completion_tokens") or len(raw_dec.split()))
        stop_reason = "max_new_tokens" if finish == "length" else "eos"
        return _score_single_row(
            idx,
            row,
            raw_dec,
            output_format=output_format,
            gen_tokens=gen_toks,
            stop_reason=stop_reason,
            fingerprint=fingerprint,
        )

    t0 = time.monotonic()
    chunk_size = max(1, concurrency)
    for start in range(0, len(indices), chunk_size):
        chunk = indices[start : start + chunk_size]
        with concurrent.futures.ThreadPoolExecutor(max_workers=chunk_size) as ex:
            batch_records = list(ex.map(_call_one, chunk))
        for rec in batch_records:
            results_by_idx[rec["idx"]] = rec
        if checkpoint_jsonl is not None:
            checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_jsonl.open("a", encoding="utf-8") as cf:
                for rec in batch_records:
                    cf.write(json.dumps(rec) + "\n")
        if on_batch_done is not None:
            on_batch_done()
        elapsed = time.monotonic() - t0
        print(f"[eval_omr/vllm] completed {len(results_by_idx)}/{n} ({elapsed:.1f}s)", flush=True)

    return [results_by_idx[i] for i in range(n)], round(time.monotonic() - t0, 2)


def export_side_by_side_midis(
    base_rows: list[dict[str, Any]],
    pilot_rows: list[dict[str, Any]],
    midi_dir: Path,
    *,
    count: int = 5,
    selection: str = "top_gain",
) -> list[dict[str, Any]]:
    """Export side-by-side (gt.mid, base.mid, pilot.mid) triples across distinct score_ids."""
    midi_dir.mkdir(parents=True, exist_ok=True)
    paired = list(zip(base_rows, pilot_rows, strict=True))
    if selection == "top_gain":
        paired.sort(
            key=lambda bp: (
                bp[1]["metrics"]["note_event_f1"] - bp[0]["metrics"]["note_event_f1"],
                bp[1]["metrics"]["note_event_f1"],
            ),
            reverse=True,
        )
    elif selection == "quantiles":
        # Pick representative examples spanning p25, p50 (median), p75, p90, p99!
        paired.sort(key=lambda bp: bp[1]["metrics"]["note_event_f1"])
        n = len(paired)
        idxs = [min(n - 1, int(q * n)) for q in (0.25, 0.50, 0.75, 0.90, 0.99)]
        paired = [paired[i] for i in idxs[:count]]

    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_scores: set[str] = set()
    for b, p in paired:
        if len(chosen) >= count:
            break
        if p["score_id"] in seen_scores and selection == "top_gain":
            continue
        seen_scores.add(p["score_id"])
        chosen.append((b, p))

    exported: list[dict[str, Any]] = []
    for k, (b, p) in enumerate(chosen, 1):
        prefix = f"demo_{k:02d}_score{p['score_id']}"
        gt_path = midi_dir / f"{prefix}_gt.mid"
        base_path = midi_dir / f"{prefix}_base.mid"
        pilot_path = midi_dir / f"{prefix}_pilot.mid"
        lmx_to_midi_file(p["gt_lmx"], gt_path)
        b_txt = b.get("pred_text", b.get("pred_lmx", ""))
        p_txt = p.get("pred_text", p.get("pred_lmx", ""))
        lmx_to_midi_file(b_txt, base_path)
        lmx_to_midi_file(p_txt, pilot_path)
        exported.append(
            {
                "demo_id": prefix,
                "sample_id": p["sample_id"],
                "score_id": p["score_id"],
                "page_system": p["page_system"],
                "selection_policy": selection,
                "base_note_event_f1": b["metrics"]["note_event_f1"],
                "pilot_note_event_f1": p["metrics"]["note_event_f1"],
                "base_pitch_f1": b["metrics"]["pitch_only_f1"],
                "pilot_pitch_f1": p["metrics"]["pitch_only_f1"],
                "base_ser": b["metrics"]["ser"],
                "pilot_ser": p["metrics"]["ser"],
                "files": {"gt": gt_path.name, "base": base_path.name, "pilot": pilot_path.name},
            }
        )
    return exported


def evaluate_single_model(
    *,
    model_path: str,
    adapter_path: str | None,
    template_path: Path,
    eval_dataset_spec: str,
    out_json: Path,
    base_revision: str | None = PINNED_BASE_MODEL_REVISION,
    prompt_mode: PromptMode = "zero_shot_lmx",
    exemplars_dir: Path | None = None,
    force_user_channel_mode: str = "auto",
    merge_adapter: bool = True,
    backend: str = "hf",
    vllm_url: str = "http://127.0.0.1:8000",
    served_model_name: str | None = None,
    batch_size: int = 32,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    max_samples: int | None = None,
    seed: int = 42,
    split: str = "test",
    filter_source: str | None = None,
    sample_ids_file: Path | None = None,
    resume_cache: bool = False,
    on_batch_done=None,
) -> dict[str, Any]:
    """Canonical single-model evaluator usable identically for Base, Stage-1 SFT, and Stage-2 SMPO."""
    t_total = time.monotonic()
    eval_ds = _load_eval_dataset(
        eval_dataset_spec, split=split, filter_source=filter_source, sample_ids_file=sample_ids_file
    )
    force_ch = _resolve_force_user_channel(
        force_user_channel_mode, has_adapter=bool(adapter_path), prompt_mode=prompt_mode
    )
    fp = compute_eval_fingerprint(
        model_path=model_path,
        base_revision=base_revision,
        adapter_path=adapter_path,
        merge_adapter=merge_adapter,
        backend=backend,
        prompt_mode=prompt_mode,
        force_user_channel=force_ch,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
        eval_dataset=eval_dataset_spec,
        exemplars_dir=str(exemplars_dir) if exemplars_dir else None,
        split=split,
        filter_source=filter_source,
        sample_ids_file=sample_ids_file,
        template_path=template_path,
    )
    exemplars = _load_fewshot_exemplars(exemplars_dir) if prompt_mode == "fewshot_3_image_lmx" else None
    ckpt_jsonl = out_json.parent / f"{out_json.stem}_fp_{fp}.jsonl"

    if backend == "vllm":
        rows, wall_s = generate_omr_predictions_vllm(
            eval_ds,
            vllm_url=vllm_url,
            served_model_name=served_model_name or (adapter_path or model_path),
            prompt_mode=prompt_mode,
            fingerprint=fp,
            fewshot_exemplars=exemplars,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            concurrency=batch_size,
            seed=seed,
            max_samples=max_samples,
            checkpoint_jsonl=ckpt_jsonl,
            resume_cache=resume_cache,
            on_batch_done=on_batch_done,
        )
    elif backend == "hf":
        model, processor = _load_hf_model_and_processor(
            model_path,
            template_path,
            adapter_path=adapter_path,
            merge_adapter=merge_adapter,
            base_revision=base_revision,
        )
        rows, wall_s = generate_omr_predictions_hf(
            model,
            processor,
            eval_ds,
            prompt_mode=prompt_mode,
            force_user_channel=force_ch,
            fingerprint=fp,
            fewshot_exemplars=exemplars,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            max_samples=max_samples,
            checkpoint_jsonl=ckpt_jsonl,
            resume_cache=resume_cache,
            on_batch_done=on_batch_done,
        )
    else:
        raise ValueError(f"Unknown backend: {backend!r}")

    agg = aggregate_scores([r["metrics"] for r in rows])
    summary = {
        "schema": "sightread_eval_v2",
        "fingerprint": fp,
        "model_path": model_path,
        "base_revision": _resolve_hub_load_kwargs(model_path, base_revision).get("revision"),
        "adapter_path": adapter_path,
        "merge_adapter": bool(merge_adapter and adapter_path),
        "backend": backend,
        "prompt_mode": prompt_mode,
        "output_format": PROMPT_MODE_TO_FORMAT[prompt_mode],
        "force_user_channel": force_ch,
        "eval_dataset": eval_dataset_spec,
        "n_evaluated": len(rows),
        "decoding": {
            "do_sample": float(temperature) > 0.0,
            "temperature": float(temperature),
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "seed": seed,
        },
        "metrics": agg,
        "bootstrap_ci95_score_clustered": {
            "note_event_f1": bootstrap_score_clustered_ci(rows, "note_event_f1", seed=seed),
            "bar_note_event_f1": bootstrap_score_clustered_ci(rows, "bar_note_event_f1", seed=seed),
            "bar1_note_event_f1": bootstrap_score_clustered_ci(rows, "bar1_note_event_f1", seed=seed),
            "pitch_only_f1": bootstrap_score_clustered_ci(rows, "pitch_only_f1", seed=seed),
            "ser": bootstrap_score_clustered_ci(rows, "ser", seed=seed),
        },
        "predictions_jsonl": ckpt_jsonl.name,
        "generation_wall_seconds": wall_s,
        "total_wall_seconds": round(time.monotonic() - t_total, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def compare_prediction_runs(
    base_jsonls: list[Path],
    cand_jsonl: Path,
    *,
    out_json: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare one or more Base prediction JSONLs (picking strongest Base!) against a candidate run."""
    cand_rows = [json.loads(ln) for ln in cand_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_runs: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
    for bp in base_jsonls:
        b_rows = [json.loads(ln) for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        base_runs.append((bp.name, b_rows, aggregate_scores([r["metrics"] for r in b_rows])))
    # Strongest Base selected by primary Note-Event F1
    best_name, best_base_rows, best_base_agg = max(
        base_runs, key=lambda x: float(x[2].get("note_event_f1") or 0.0)
    )
    cand_agg = aggregate_scores([r["metrics"] for r in cand_rows])
    comp = {
        "best_base_file": best_name,
        "all_base_summaries": {name: agg for name, _, agg in base_runs},
        "best_base_metrics": best_base_agg,
        "candidate_metrics": cand_agg,
        "paired_delta_ci95_score_clustered": {
            "note_event_f1": paired_bootstrap_score_clustered_ci(best_base_rows, cand_rows, "note_event_f1", seed=seed),
            "bar_note_event_f1": paired_bootstrap_score_clustered_ci(
                best_base_rows, cand_rows, "bar_note_event_f1", seed=seed
            ),
            "pitch_only_f1": paired_bootstrap_score_clustered_ci(best_base_rows, cand_rows, "pitch_only_f1", seed=seed),
            "ser": paired_bootstrap_score_clustered_ci(best_base_rows, cand_rows, "ser", seed=seed),
        },
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    return comp


def main() -> None:
    parser = argparse.ArgumentParser(description="SightRead-Glimmer single-model OMR evaluator (v2).")
    parser.add_argument("--model", "--model-path", dest="model_path", type=str, required=True)
    parser.add_argument(
        "--base-revision",
        dest="base_revision",
        type=str,
        default=PINNED_BASE_MODEL_REVISION,
        help="Pinned HuggingFace commit SHA for Hub base model loading (ignored for local directories).",
    )
    parser.add_argument("--adapter", "--adapter-path", dest="adapter_path", type=str, default=None)
    parser.add_argument("--merge-adapter", action="store_true", default=False)
    parser.add_argument("--backend", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--vllm-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--served-model-name", type=str, default=None)
    parser.add_argument(
        "--prompt-mode",
        choices=("zero_shot_lmx", "fewshot_3_image_lmx", "native_abc", "native_musicxml", "one_shot_text_lmx"),
        default="zero_shot_lmx",
    )
    parser.add_argument("--exemplars-dir", type=Path, default=None)
    parser.add_argument("--force-user-channel", choices=("auto", "always", "never"), default="auto")
    parser.add_argument(
        "--template-path",
        type=Path,
        default=Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
    )
    parser.add_argument("--eval-dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--filter-source", type=str, default=None)
    parser.add_argument("--sample-ids-file", type=Path, default=None)
    parser.add_argument("--resume-cache", action="store_true", default=False)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = evaluate_single_model(
        model_path=args.model_path,
        base_revision=args.base_revision or None,
        adapter_path=args.adapter_path,
        template_path=args.template_path,
        eval_dataset_spec=args.eval_dataset,
        out_json=args.out_json,
        prompt_mode=args.prompt_mode,
        exemplars_dir=args.exemplars_dir,
        force_user_channel_mode=args.force_user_channel,
        merge_adapter=args.merge_adapter,
        backend=args.backend,
        vllm_url=args.vllm_url,
        served_model_name=args.served_model_name,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        max_samples=args.max_samples,
        seed=args.seed,
        split=args.split,
        filter_source=args.filter_source,
        sample_ids_file=args.sample_ids_file,
        resume_cache=args.resume_cache,
    )
    print(json.dumps({"metrics": res["metrics"], "ci95": res["bootstrap_ci95_score_clustered"]}, indent=2))


if __name__ == "__main__":
    main()
