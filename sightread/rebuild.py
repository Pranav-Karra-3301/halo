"""Rebuild the ScoreLens synthetic SFT corpus from a pinned OLiMPiC snapshot.

Run from the parent of sightread:
    python -m sightread.rebuild --metadata /path/to/dataset --out /tmp/new-data
    python -m sightread.rebuild --metadata /path/to/dataset --verify-only

The metadata folder contains manifest.json, provenance.jsonl.gz and
portable-renders.tar. The reconstruction takes only synthetic train/dev rows.
Use --source-data to read an already downloaded OLiMPiC data directory.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from sightread.preprocess import augment_score_image, preprocess_score_image
from sightread.prompts import build_training_messages

REV = "f267af6c946503e1562fe7ef4110a407038504dc"
MANIFEST = "1435afa51b346db5d73e79992bb0bd51a9b4e6f1d46f11919aeed01dbb86cccb"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def hashfile(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def messages(lmx):
    return [
        {"role": m["role"], "content": [{"type": p["type"], "text": p.get("text")} for p in m["content"]]}
        for m in build_training_messages(lmx)
    ]


def schema():
    from datasets import Features, Image as HFImage, Sequence, Value

    return Features(
        {
            "messages": [{"role": Value("string"), "content": [{"type": Value("string"), "text": Value("string")}]}],
            "images": Sequence(HFImage()),
        }
    ).arrow_schema


def image_bytes(raw, row):
    with Image.open(io.BytesIO(raw)) as source:
        image = preprocess_score_image(source.convert("RGB"))
    if row["mode"] != "clean":
        image = augment_score_image(image, np.random.default_rng(row["seed"]), mode=row["mode"])
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=row["jpeg_quality"], subsampling="4:2:0")
    return buf.getvalue()


def load_sources(manifest, inp):
    result = {}
    for name, checksum in manifest["source_files_sha256"].items():
        if not name.startswith(("train-", "dev-")):
            continue
        if inp is None:
            from huggingface_hub import hf_hub_download
            f = Path(hf_hub_download("zzsi/olimpic", "data/" + name, repo_type="dataset", revision=REV))
        else:
            f = inp / name
        if hashfile(f) != checksum:
            raise ValueError(f"Unexpected source hash for {name}")
        result[name] = pq.read_table(f, columns=["lmx", "image", "score_id", "page_system", "split", "source"])
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metadata", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--source-data", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    meta = args.metadata
    if hashfile(meta / "manifest.json") != MANIFEST:
        raise ValueError("This manifest is not the one used for training")
    manifest = json.loads((meta / "manifest.json").read_text())
    if args.verify_only:
        for rel, checksum in manifest["sha256"].items():
            if hashfile(meta / rel) != checksum:
                raise ValueError(f"Changed training shard {rel}")
        print("All 12 frozen shards match.")
        return
    if not args.out:
        ap.error("--out is required for rebuilding")
    if not 1 <= args.workers <= 32:
        ap.error("--workers must be in 1..32")
    with gzip.open(meta / "provenance.jsonl.gz", "rt") as fd:
        records = [json.loads(x) for x in fd]
    if len(records) != sum(manifest["rows"].values()):
        raise ValueError("Incorrect provenance count")
    sources = load_sources(manifest, args.source_data)
    # The archived alternate renders preserve the original JPEG when local
    # augmentation libraries produced a different encoding during the audit.
    with tarfile.open(meta / "portable-renders.tar", "r:") as archive:
        alternates = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    for name, raw in alternates.items():
        if sha(raw) + ".jpg" != name:
            raise ValueError("Altered archived training JPEG")
    output = args.out / "data"
    output.mkdir(parents=True, exist_ok=False)

    def rebuild(row):
        table = sources[row["source_file"]]
        idx = row["source_row"]
        sample = {k: table[k][idx].as_py() for k in table.column_names}
        expected = {"train": "train", "test": "dev"}[row["split"]]
        if (sample["source"],sample["split"],sample["score_id"],sample["page_system"]) != (
            "synthetic",expected,row["score_id"],row["page_system"]
        ):
            raise ValueError("Unexpected source, split or identity")
        lmx = sample["lmx"].strip()
        if sha(lmx.encode()) != row["lmx_sha256"]:
            raise ValueError("Label mismatch")
        raw = image_bytes(sample["image"]["bytes"], row)
        if sha(raw) != row["image_sha256"]:
            raw = alternates.get(row["image_sha256"] + ".jpg")
            if raw is None:
                raise ValueError("Local JPEG differs. Use the frozen shards for exact training bytes.")
            used = 1
        else:
            used = 0
        return {"messages": messages(lmx), "images": [{"bytes": raw, "path": None}]}, used

    seen = 0
    rescued = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rel, expected in manifest["sha256"].items():
            split, shard = Path(rel).stem.split("-")[:2]
            batch = [r for r in records if r["split"] == split and r["shard"] == int(shard)]
            if [r["row"] for r in batch] != list(range(len(batch))):
                raise ValueError("Invalid row order")
            result = list(pool.map(rebuild, batch))
            seen += len(result)
            rescued += sum(n for _, n in result)
            table = pa.Table.from_pylist([x for x, _ in result], schema=schema())
            dst = args.out / rel
            pq.write_table(table, dst, compression="zstd", compression_level=1, row_group_size=64,
                           write_statistics=False, use_dictionary=False)
            if hashfile(dst) != expected:
                raise ValueError(f"Rows matched but {rel} differs. Check the pinned Arrow and datasets versions.")
            print(f"Verified {rel} ({len(batch)} rows)", flush=True)
    if seen != len(records):
        raise ValueError("Missing rows")
    print(f"All {seen} rows matched, including {rescued} archived JPEG encodings.")


if __name__ == "__main__":
    main()
