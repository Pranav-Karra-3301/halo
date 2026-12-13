"""One pinned source of bytes and one processor routine for training and both evaluation sides."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from band_study.corpus import RATE

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "settings.json").read_text())
DIGESTS = json.loads((HERE / "digests.json").read_text())
PROMPT = """Transcribe the audio into one bar of sounding-pitch ABC 2.1 notation. The piece has one or two monophonic voices. Use the instrument names Piano, Guitar, Bass, Strings, Winds in this order, omitting absent instruments. Use 4/4, eighth or quarter notes as heard, L:1/16, K:C with explicit accidentals and quarter-note tempo. Give ABC only. Example of syntax for an unrelated phrase:
X:1
M:4/4
L:1/16
Q:1/4=116
K:C
V:1 name="Piano" clef=treble
C4 E4 D4 G4 |"""


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(root, split):
    path = Path(root) / f"{split}.parquet"
    if file_digest(path) != DIGESTS["files"][path.name]:
        raise ValueError(f"Incorrect {split} dataset hash")
    rows = pq.read_table(path)
    if len(rows) != DIGESTS["split_counts"][split]:
        raise ValueError(f"Unexpected {split} count")
    return rows


def waves(rows):
    audio = []
    for row in rows:
        if row["sample_rate"] != RATE or hashlib.sha256(row["pcm16le"]).hexdigest() != row["audio_sha256"]:
            raise ValueError("Invalid audio")
        audio.append(np.frombuffer(row["pcm16le"], dtype="<i2").astype(np.float32) / 32768)
    return audio


def text(processor, reference=None):
    messages = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": PROMPT}]}]
    if reference is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": reference}]})
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=reference is None)


def inputs(processor, rows):
    # No metadata (including tempo, patch, IDs, voice count or reference text) enters generation.
    return processor(text=[text(processor)] * len(rows), audio=waves(rows), return_tensors="pt", padding=True)


class AudioCollator:
    def __init__(self, processor):
        self.processor = processor
        self.prefix = text(processor)

    def __call__(self, rows):
        import torch

        targets = [text(self.processor, row["abc"]) for row in rows]
        if not all(t.startswith(self.prefix) for t in targets):
            raise ValueError("Template prefix mismatch")
        batch = self.processor(text=targets, audio=waves(rows), return_tensors="pt", padding=True)
        ids = batch["input_ids"]
        if ids.shape[1] > CFG["sft"]["max_length"]:
            raise ValueError("Truncation prohibited")
        if (
            not torch.isfinite(batch["input_features"]).all()
            or not batch["input_features_mask"].any(dim=1).all()
        ):
            raise ValueError("Missing audio features")
        labels = torch.full_like(ids, -100)
        for idx, target in enumerate(targets):
            suffix = self.processor.tokenizer.encode(target[len(self.prefix) :], add_special_tokens=False)
            positions = batch["attention_mask"][idx].nonzero().flatten()[-len(suffix) :]
            if not suffix or ids[idx, positions].tolist() != suffix:
                raise ValueError("Answer tokens not an exact suffix")
            labels[idx, positions] = ids[idx, positions]
        batch["labels"] = labels
        return dict(batch)
