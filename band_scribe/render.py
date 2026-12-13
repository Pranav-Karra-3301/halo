"""Listen to a source clip without a model, MIDI synthesizer or third-party assets."""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from band_study.data import load, waves


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--split", required=True, choices=["train", "validation", "test"])
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    table = load(args.data, args.split)
    if not 0 <= args.index < len(table):
        p.error("Index outside this partition")
    row = table.slice(args.index, 1).to_pylist()[0]
    waves([row])
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "reference.abc").write_text(row["abc"].rstrip() + "\n")
    with wave.open(str(args.out / "source.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(row["sample_rate"])
        f.writeframes(row["pcm16le"])
    print(row["id"], row["audio_sha256"])


if __name__ == "__main__":
    main()
