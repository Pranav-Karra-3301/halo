"""Independent checks on the prepared corpus. No split tuning."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools

from gemma_scribe.abc_codec import eval_abc_to_midi

HERE = Path(__file__).resolve().parents[1]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def compressed(row):
    s = eval_abc_to_midi(row["abc"])
    if not s.valid:
        raise ValueError("Invalid reference")
    if s.bpm != row["bpm"] or len(s.voices) > 2:
        raise ValueError("Schema")
    Events = []
    Intervals = []
    for name, nn in s.voices.items():
        q = [m.pitch for m in nn]
        intervals = tuple(b - a for a, b in itertools.pairwise(q))
        for i in range(len(intervals) - 4):
            x = intervals[i : i + 5]
            z = tuple(-v for v in x)
            Intervals.append(min(x, x[::-1], z, z[::-1]))
        for n in nn:
            t = round(n.onset * s.bpm / 30)
            dur = round((n.offset - n.onset) * s.bpm / 30)
            Events.append((name, t, dur, n.pitch))
    return frozenset(Events), Intervals


def aggregate(root):
    seen_events = set()
    motifs = set()
    seen_audio = set()
    seen_abc = set()
    train = []
    train_audio = []
    held = {}
    digests = json.loads((HERE / "band_study/digests.json").read_text())["files"]
    for split in ("train", "validation", "test"):
        checks = []
        p = root / (split + ".parquet")
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digests[p.name]:
                raise ValueError("Bad digest")
        for batch in pq.ParquetFile(p).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                events, seq = compressed(row)
                audio = digest(row["pcm16le"])
                if audio != row["audio_sha256"] or audio in seen_audio:
                    raise ValueError("Modified or repeated audio")
                if row["abc"] in seen_abc or events in seen_events:
                    raise ValueError("Repeated score or events")
                if len(seq) != len(set(seq)) or motifs.intersection(seq):
                    raise ValueError("Shared interval contour")
                motifs.update(seq)
                seen_events.add(events)
                seen_audio.add(audio)
                seen_abc.add(row["abc"])
                # A cheap time-normalized harmonic energy fingerprint, for near-duplicate review only.
                x = np.frombuffer(row["pcm16le"], dtype="<i2").astype(np.float32)
                amplitude = np.stack(
                    [
                        np.abs(np.fft.rfft(chunk * np.hanning(len(chunk)), n=8192))[24:840]
                        .reshape(102, 8)
                        .mean(axis=1)
                        for chunk in np.array_split(x, 8)
                    ]
                )
                fingerprint = amplitude.ravel()
                fingerprint = (fingerprint / np.linalg.norm(fingerprint)).astype(np.float32)
                if split == "train":
                    train.append(events)
                    train_audio.append(fingerprint)
                else:
                    checks.append((events, fingerprint))
        if split != "train":
            inv = defaultdict(set)
            for j, events in enumerate(train):
                for event in events:
                    inv[event].add(j)
            nearest = []
            for eventset, fingerprint in checks:
                n_shared = Counter(k for event in eventset for k in inv[event])
                nearest.append(
                    max((v / (len(train[k]) + len(eventset) - v) for k, v in n_shared.items()), default=0)
                )
            cosine = np.stack([f for _, f in checks]) @ np.stack(train_audio).T
            held[split] = {
                "n": len(checks),
                "exact_cross_split_pcm_abc_event_or_interval_window": 0,
                "max_voice_pitch_onset_duration_jaccard_tempo_normalized": max(nearest),
                "n_ge_0.8_jaccard": sum(x >= 0.8 for x in nearest),
                "max_eight_frame_spectrum_cosine": float(cosine.max()),
                "n_ge_0.98_spectrum_cosine": int((cosine.max(axis=1) >= 0.98).sum()),
            }
    print(
        json.dumps(
            {
                "events": len(seen_events),
                "abc": len(seen_abc),
                "audio": len(seen_audio),
                "windows": len(motifs),
                "vs_training": held,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    aggregate(ap.parse_args().data)
