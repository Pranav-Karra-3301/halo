"""Procedural one-bar audio. Licensable independently of any instrument samples or scores."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from gemma_scribe.abc_codec import NoteEvent, eval_abc_to_midi, midi_to_canonical_abc

RATE = 16000
SIZE = {"train": 8192, "validation": 128, "test": 192}
SEEDS = {"train": 13892921, "validation": 37291847, "test": 64996503}
# The training and validation timbre ranges match. Half the test uses a separate patch.
VOICES = ("Piano", "Guitar", "Bass", "Strings", "Winds")
# Relative partial amplitudes, attack seconds, fall rate and vibrato depth in cents.
PATCH = {
    "Piano": ((1, 0.56, 0.24, 0.21, 0.13, 0.08, 0.05), 0.003, 3.8, 0),
    "Guitar": ((1, 0.24, 0.57, 0.18, 0.06, 0.16, 0.09), 0.006, 5.6, 0),
    "Bass": ((1, 0.38, 0.09, 0.03), 0.009, 2.1, 0),
    "Strings": ((1, 0.82, 0.49, 0.36, 0.3, 0.25, 0.18, 0.13, 0.11, 0.1), 0.065, 0.18, 17),
    "Winds": ((1, 0.08, 0.12, 0.03), 0.032, 0.38, 7),
}
# Independent synthesized bank. Slower piano decay, brighter winds, altered vibrato and attack.
HELD = {
    "Piano": ((1, 0.39, 0.17, 0.28, 0.11, 0.06), 0.005, 2.4, 0),
    "Guitar": ((1, 0.16, 0.45, 0.23, 0.12, 0.1, 0.16, 0.03), 0.004, 4, 0),
    "Bass": ((1, 0.52, 0.15, 0.04), 0.005, 3, 0),
    "Strings": ((1, 0.63, 0.59, 0.31, 0.2, 0.36, 0.2, 0.08), 0.042, 0.26, 11),
    "Winds": ((1, 0.17, 0.24, 0.08, 0.04), 0.046, 0.14, 14),
}


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def ordered(events):
    return sorted(
        (voice, note.pitch, round(note.onset * RATE), round(note.offset * RATE))
        for voice, notes in events.items()
        for note in notes
    )


def interval_signature(notes):
    pitches = [n.pitch for n in notes]
    return tuple(b - a for a, b in itertools.pairwise(pitches))


def partition(intervals):
    # Entire pitch interval contours stay together across instruments, rhythms,
    # transpositions, renderings and tempi. Direction reversal is grouped too.
    variants = (intervals, intervals[::-1], tuple(-i for i in intervals), tuple(-i for i in intervals[::-1]))
    key = sha(json.dumps(min(variants)).encode())
    bucket = int(key[:12], 16) % 100
    return key, ("train" if bucket < 60 else "validation" if bucket < 80 else "test")


def windows(notes):
    # Six notes is the shortest possible complete melody in this study.
    # Reserve every length-six interval contour independently, including
    # occurrences inside longer phrases, before choosing any patches.
    sequence = interval_signature(notes)
    return [partition(sequence[i : i + 5]) for i in range(len(sequence) - 4)]


def melody(rng, instrument, bpm, split, used):
    # No excerpts, transpositions, time stretches or cuts from a pre-existing piece.
    # All pitch streams in a duet are generated independently.
    low, high = (35, 58) if instrument == "Bass" else (53, 81)
    count = rng.choice((6, 7, 8))
    for attempt in range(10000):
        divisions = [0, *sorted(rng.sample(range(1, 8), count - 1)), 8]
        pitches = [rng.randint(low + 4, high - 4)]
        for _ in range(count - 1):
            candidates = [
                i for i in range(max(low, pitches[-1] - 8), min(high, pitches[-1] + 8) + 1) if i != pitches[-1]
            ]
            pitches.append(rng.choice(candidates))
        notes = [
            NoteEvent(start * 30 / bpm, end * 30 / bpm, p)
            for p, (start, end) in zip(pitches, itertools.pairwise(divisions), strict=True)
        ]
        constraints = windows(notes)
        keys = {k for k, _ in constraints}
        if len(keys) == len(constraints) and not (used & keys) and all(t == split for _, t in constraints):
            used.update(keys)
            return notes
    raise RuntimeError("Insufficient independent contours")


def arrange(split, n):
    rng = Random(SEEDS[split])
    choices = [(v,) for v in VOICES] + list(itertools.combinations(VOICES, 2))
    used = set()
    for i in range(n):
        if i % len(choices) == 0:
            rng.shuffle(choices)
        instruments = choices[i % len(choices)]
        shifted = split == "test" and i % 2 == 1
        bpm = rng.choice((90, 108, 126, 144) if shifted else (96, 104, 112, 120, 132, 140))
        # Reserve renders independently from note-generation retry counts.
        raw = {v: melody(rng, v, bpm, split, used) for v in instruments}
        abc = midi_to_canonical_abc(raw, bpm=bpm, key="C", clip_duration=240 / bpm)
        parsed = eval_abc_to_midi(abc)
        if not parsed.valid or ordered(parsed.voices) != ordered(raw):
            raise ValueError(f"Reference codec failed to roundtrip {split}/{i}")
        yield (
            {
                "id": f"{split}-{i:05}",
                "patch": "shift" if shifted else "default",
                "seed": SEEDS[split] * 100000 + i,
                "bpm": bpm,
                "abc": abc,
            },
            raw,
        )


def render(row, raw):
    gen = np.random.Generator(np.random.PCG64(row["seed"]))
    wave = np.zeros(round(RATE * 240 / row["bpm"]), np.float64)
    patches = HELD if row["patch"] == "shift" else PATCH
    for voice, notes in raw.items():
        harmonics, attack, decay, vibrato = patches[voice]
        amps = np.asarray(harmonics) * gen.uniform(0.88, 1.12, len(harmonics))
        amp = gen.uniform(0.75, 1.25) / np.linalg.norm(amps)
        for note in notes:
            start = round(note.onset * RATE)
            end = round(note.offset * RATE)
            t = np.arange(end - start, dtype=np.float64) / RATE
            hz = 440 * 2 ** ((note.pitch - 69) / 12)
            carrier = t * hz
            if vibrato:
                v = gen.uniform(4.5, 6.1)
                carrier += hz * (2 ** (vibrato / 1200) - 1) * np.sin(math.tau * v * t) / (math.tau * v)
            signal = np.zeros_like(t)
            for k, a in enumerate(amps, 1):
                if hz * k < RATE * 0.475:
                    signal += a * np.sin(math.tau * k * carrier + gen.uniform(-math.pi, math.pi))
            env = np.minimum(1, t / attack) * np.minimum(1, (t[-1] - t) / 0.014) * np.exp(-decay * t)
            wave[start:end] += amp * gen.uniform(0.80, 1.12) * env * signal
    if row["patch"] == "shift":
        # Mild room echo and broadband background noise independent of the labels.
        lag = int(RATE * gen.uniform(0.012, 0.038))
        wave[lag:] += 0.085 * wave[:-lag]
        wave += gen.normal(scale=np.std(wave) * 0.017, size=wave.shape)
    gain = gen.uniform(0.64, 0.95) / np.max(np.abs(wave))
    pcm = np.rint(wave * gain * 32767).astype("<i2")
    if not 0 < np.max(np.abs(pcm)) < 32767:
        raise ValueError("Invalid PCM amplitude")
    return pcm.tobytes()


def audit_and_write(out, sizes):
    out.mkdir(parents=True, exist_ok=False)
    audit = {"split_counts": sizes, "files": {}, "distributions": {}, "distinct": {}}
    signatures = {k: {} for k in ("contour", "window6", "ordered_pitches", "events", "abc", "pcm16le", "id")}

    def register(kind, value, split):
        if value in signatures[kind]:
            raise ValueError(f"Duplicate {kind} in {split} and {signatures[kind][value]}")
        signatures[kind][value] = split

    for split, n in sizes.items():
        counts, batch = Counter(), []
        path = out / f"{split}.parquet"
        writer = None
        try:
            for row, raw in arrange(split, n):
                for notes in raw.values():
                    for key, target in windows(notes):
                        if split != target:
                            raise ValueError("Wrong partition")
                        register("window6", key, split)
                    register("contour", partition(interval_signature(notes))[0], split)
                    register("ordered_pitches", tuple(m.pitch for m in notes), split)
                register("events", tuple(ordered(raw)), split)
                register("id", row["id"], split)
                register("abc", row["abc"], split)
                row["pcm16le"] = render(row, raw)
                row["audio_sha256"] = sha(row["pcm16le"])
                register("pcm16le", row["audio_sha256"], split)
                row["sample_rate"] = RATE
                counts[row["patch"]] += 1
                counts[f"{len(raw)}_voice"] += 1
                for voice in raw:
                    counts[voice] += 1
                batch.append(row)
                if len(batch) == 128 or counts["default"] + counts["shift"] == n:
                    table = pa.Table.from_pylist(batch)
                    if writer is None:
                        writer = pq.ParquetWriter(path, table.schema, compression="zstd", use_dictionary=False)
                    writer.write_table(table)
                    batch.clear()
        finally:
            if writer:
                writer.close()
        with path.open("rb") as f:
            audit["files"][path.name] = hashlib.file_digest(f, "sha256").hexdigest()
        audit["distributions"][split] = dict(counts)
        print(f"Verified {n} {split} examples", flush=True)
    audit["distinct"] = {k: len(v) for k, v in signatures.items()}
    audit["duplicate_counts"] = dict.fromkeys(signatures, 0)
    audit["preprocessing"] = "PCG64 additive synthesis, mono signed PCM16LE 16 kHz, no sampled soundfonts"
    audit["versions"] = {"numpy": np.__version__, "pyarrow": pa.__version__}
    (out / "manifest.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true", help="Build a tiny CPU-only training/validation fixture")
    args = ap.parse_args()
    audit_and_write(args.out, {"train": 64, "validation": 32} if args.smoke else SIZE)
