"""Fixed absolute-clock metrics, without tempo correction or oracle alignment."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from gemma_scribe.abc_codec import eval_abc_to_midi


def _count(rows):
    return sum(len(notes) for notes in rows.values())


def match(truth, guess, *, check_duration=False):
    # One-to-one maximum matching within (voice, pitch), with a 50 ms onset tolerance.
    # Each predicted note can receive credit at most once.
    grouped = defaultdict(list)
    for voice, notes in guess.items():
        for p in notes:
            grouped[(voice, p.pitch)].append(p)
    n = 0
    for voice, notes in truth.items():
        for t in notes:
            choices = grouped[(voice, t.pitch)]
            for j, p in enumerate(choices):
                if abs(t.onset - p.onset) > 0.0500000001:
                    continue
                if check_duration and abs(t.offset - p.offset) > max(0.05, 0.2 * (t.offset - t.onset)) + 1e-10:
                    continue
                # Distinct reference onsets in one voice are >=208 ms apart.
                choices.pop(j)
                n += 1
                break
    return n


def score(abc, output):
    parsed = eval_abc_to_midi(abc)
    if not parsed.valid or parsed.is_none_abstention:
        raise ValueError("Bad reference")
    truth = parsed.voices
    try:
        candidate = eval_abc_to_midi(output)
    except (ArithmeticError, ValueError, KeyError, IndexError):
        candidate = None
    valid = candidate is not None and candidate.valid and not candidate.is_none_abstention
    guess = candidate.voices if valid else {}
    denom = _count(truth) + _count(guess)
    return {
        "note_f1": 2 * match(truth, guess) / denom,
        "note_offset_f1": 2 * match(truth, guess, check_duration=True) / denom,
        "instrument_f1": 2 * len(set(truth) & set(guess)) / (len(truth) + len(guess)),
        "valid": int(valid),
        "exact": int(valid and output.strip() == abc.strip()),
    }


def summarize(results):
    if not results:
        raise ValueError("Empty metrics")
    return {key: float(np.mean([r[key] for r in results])) for key in results[0]}
