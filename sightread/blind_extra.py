"""Secondary evaluation of the fixed 1,293 scanned OLiMPiC systems.

This driver only handles input transport between the two official Halo images.
The prompts, image preparation, prediction path and scoring use sightread as-is.
Run staging once on blackwell-1.3.1. Run one fresh decode per side and seed on
vllm-0.32.0-1.3.1. Never redistribute the temporary ZIP or decoded text.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

from PIL import Image

from sightread.eval_omr import (
    PINNED_DATASET_REVISIONS,
    _get_preprocessed_image,
    _load_eval_dataset,
    _load_fewshot_exemplars,
    compute_eval_fingerprint,
)

HERE = Path(__file__).resolve().parent
IDS = HERE / 'blind_1293_ids.json'
TEMPLATE = HERE.parent / 'jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja'
SOURCE = 'zzsi/olimpic'
GOLD = '28523c1cb40942c83b3ec488e9759aabcc4526465db7c5784bab65a8d06e1fe5'
EXEMPLAR_SCORES = ['6583477', '6583907', '6211549']


def digest(rows):
    pairs = [(r["score_id"], r["page_system"], r["lmx"]) for r in rows]
    return hashlib.sha256(json.dumps(pairs, separators=(',', ':')).encode()).hexdigest()


def pack(dest):
    ids = json.loads(IDS.read_text())
    assert ids["dataset"] == SOURCE and ids["revision"] == PINNED_DATASET_REVISIONS[SOURCE]
    assert ids["split"] == "test" and ids["source_filter"] == "scanned"
    ds = _load_eval_dataset(SOURCE, split="test", filter_source="scanned", sample_ids_file=IDS)
    exemplars = _load_fewshot_exemplars(None)
    assert [str(ex["score_id"]) for ex in exemplars] == EXEMPLAR_SCORES
    assert len(ds) == 1293 and len(set(map(str, ds["score_id"]))) == 100
    assert not set(map(str, ds["score_id"])).intersection(EXEMPLAR_SCORES)
    rows = []
    examples = []
    with ZipFile(dest, "x") as z:
        def add_image(path, img):
            assert img.mode == "RGB"
            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=1)
            z.writestr(path, buf.getvalue())
            return {"path": path, "size": img.size}
        for i, (row, item) in enumerate(zip(ds, ids["samples"], strict=True)):
            assert str(row["score_id"]) == item["score_id"] and row["page_system"] == item["page_system"]
            assert row["source"] == "scanned"
            img = _get_preprocessed_image(row)
            rows.append(dict(item, lmx=str(row["lmx"]).strip(),
                             proc_width=img.width, proc_height=img.height,
                             orig_width=row["image"].width, orig_height=row["image"].height,
                             image=add_image(f"scans/{i}.png", img)))
        assert digest(rows) == GOLD
        for i, example in enumerate(exemplars):
            examples.append(dict(example, image=add_image(f"examples/{i}.png", example["image"])))
        z.writestr("metadata.json", json.dumps({"examples":examples, "rows":rows}))
    print(f"Prepared {len(rows)} fixed test scans and {len(examples)} train exemplars.")


class FrozenSamples:
    """Read a row on demand, preserving the exact decoded pixels."""
    def __init__(self, z, rows):
        self.z, self.rows = z, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(io.BytesIO(self.z.read(row["image"]["path"]))).convert("RGB")
        assert list(img.size) == row["image"]["size"]
        return dict(row, image=img)


def score(archive, model, side, seed, out):
    from sightread.eval_vllm import generate_omr_predictions_vllm_offline, load_vllm_engine_and_processor
    from sightread.verifier import aggregate_scores
    import importlib.metadata as md

    t = time.monotonic()
    assert not out.exists() and side in ["base", "tuned"] and TEMPLATE.is_file()
    out.mkdir(parents=True, exist_ok=False)
    base = side == "base"
    prompt = "fewshot_3_image_lmx" if base else "zero_shot_lmx"
    context = 12288 if base else 8192
    fp = compute_eval_fingerprint(model_path=model, adapter_path=None, merge_adapter=False,
        backend="vllm", prompt_mode=prompt, force_user_channel=True, max_new_tokens=1536,
        seed=seed, eval_dataset=SOURCE, split="test", filter_source="scanned",
        temperature=0.0, sample_ids_file=IDS, template_path=TEMPLATE, max_model_len=context)
    with ZipFile(archive) as z:
        meta = json.loads(z.read("metadata.json"))
        assert digest(meta["rows"]) == GOLD
        assert [e["score_id"] for e in meta["examples"]] == EXEMPLAR_SCORES
        ds = FrozenSamples(z, meta["rows"])
        examples = list(FrozenSamples(z, meta["examples"])) if base else None
        llm, processor = load_vllm_engine_and_processor(
            model, TEMPLATE, max_model_len=context, max_images_per_prompt=4 if base else 1)
        path = out / "predictions.jsonl"
        assert not path.exists()
        rows, wall = generate_omr_predictions_vllm_offline(
            llm, processor, ds, prompt_mode=prompt, force_user_channel=True,
            fingerprint=fp, fewshot_exemplars=examples, max_new_tokens=1536,
            seed=seed, checkpoint_jsonl=path)
    assert len(rows) == 1293 and all(r["fingerprint"] == fp for r in rows)
    report = dict(backend="vllm", model_path=model, prompt_mode=prompt, force_user_channel=True,
                  fingerprint=fp, n_evaluated=len(rows), metrics=aggregate_scores([r["metrics"] for r in rows]),
                  decoding=dict(seed=seed, temperature=0.0, max_new_tokens=1536, do_sample=False),
                  predictions_jsonl=path.name, generation_wall_seconds=wall,
                  total_wall_seconds=round(time.monotonic()-t,2),
                  packages={p:md.version(p) for p in ("transformers","vllm","torch","Pillow")})
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pack","score"])
    ap.add_argument("archive", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--side", choices=["base","tuned"])
    ap.add_argument("--seed", type=int, choices=[42,43,44])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.action == "pack":
        pack(args.archive)
    else:
        score(args.archive, args.model, args.side, args.seed, args.out)
