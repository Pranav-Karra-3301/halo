"""Deterministic MIDI <-> Canonical Multi-Voice ABC 2.1 Codec & Strict Eval Decoder.

Implements Spec v2 §2.2 & §2.3:
- Sounding concert pitch across MIDI 0..127 (C4 / MIDI 60 = 'C', C3 = 'C,', C5 = 'c').
- Internal 12 ticks per quarter-note beat quantization grid:
  - Simple meters (4/4, 3/4, 2/4, ...): L:1/16 with automatic per-beat `(3` triplets.
  - Compound meters (6/8, 9/8, 12/8): L:1/8 with exact fractional sixteenth support.
- Krumhansl-Schmuckler key signature estimation when key is not supplied.
- Bar-scoped ABC 2.1 accidentals (`^`, `_`, `=`) tracked per measure with natural cancellation.
- Polyphonic chords `[...]` with exact chord-level and per-note ties `-` across slices & barlines.
- Strict self-contained ABC 2.1 decoder (`eval_abc_to_midi`) using exact rational timing
  (`fractions.Fraction`) and ONLY the ABC header `Q:` tempo (zero ground-truth beat maps).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from gemma_scribe.taxonomy import (
    CANONICAL_VOICE_DEFAULT_GM,
    CANONICAL_VOICES,
    NONE_TOKEN,
    canonical_voice_sort_key,
    default_clef,
    map_pitched_gm_program,
    normalize_voice_name,
)

# ---------------------------------------------------------------------------
# Constants & Musical Tables
# ---------------------------------------------------------------------------

TICKS_PER_QUARTER: int = 12
TICKS_PER_WHOLE: int = 48  # 4 quarter notes * 12 ticks/quarter

NATURAL_LETTERS: tuple[str, ...] = ("C", "D", "E", "F", "G", "A", "B")
NATURAL_PC: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

# Circle-of-fifths sharp/flat application order
_SHARP_ORDER: tuple[str, ...] = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER: tuple[str, ...] = ("B", "E", "A", "D", "G", "C", "F")

# Number of fifths (+sharps, -flats) for major keys
_MAJOR_KEY_FIFTHS: dict[str, int] = {
    "Cb": -7,
    "Gb": -6,
    "Db": -5,
    "Ab": -4,
    "Eb": -3,
    "Bb": -2,
    "F": -1,
    "C": 0,
    "G": 1,
    "D": 2,
    "A": 3,
    "E": 4,
    "B": 5,
    "F#": 6,
    "C#": 7,
}

# Number of fifths (+sharps, -flats) for minor keys (relative major = +3 semitones)
_MINOR_KEY_FIFTHS: dict[str, int] = {
    "Abm": -7,
    "Ebm": -6,
    "Bbm": -5,
    "Fm": -4,
    "Cm": -3,
    "Gm": -2,
    "Dm": -1,
    "Am": 0,
    "Em": 1,
    "Bm": 2,
    "F#m": 3,
    "C#m": 4,
    "G#m": 5,
    "D#m": 6,
    "A#m": 7,
}

# Mode offsets in circle of fifths relative to Ionian (major) of the same tonic.
_MODE_FIFTHS_OFFSET: dict[str, int] = {
    "": 0,
    "maj": 0,
    "major": 0,
    "ion": 0,
    "ionian": 0,
    "m": -3,
    "min": -3,
    "minor": -3,
    "aeo": -3,
    "aeolian": -3,
    "dor": -2,
    "dorian": -2,
    "phr": -4,
    "phrygian": -4,
    "lyd": 1,
    "lydian": 1,
    "mix": -1,
    "mixolydian": -1,
    "loc": -5,
    "locrian": -5,
}

# Enharmonic canonical major/minor key names by pitch class (all have |fifths| <= 6)
_PC_TO_MAJOR_KEY: tuple[str, ...] = (
    "C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"
)
_PC_TO_MINOR_KEY: tuple[str, ...] = (
    "Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"
)

# Chromatic (black-key) spellings for sharp-preferring vs flat-preferring keys
_SHARP_PC_SPELLING: dict[int, tuple[str, int]] = {
    1: ("C", 1),
    3: ("D", 1),
    6: ("F", 1),
    8: ("G", 1),
    10: ("A", 1),
}
_FLAT_PC_SPELLING: dict[int, tuple[str, int]] = {
    1: ("D", -1),
    3: ("E", -1),
    6: ("G", -1),
    8: ("A", -1),
    10: ("B", -1),
}

# Krumhansl-Kessler (1990) probe-tone profiles
_KK_MAJOR_PROFILE: tuple[float, ...] = (
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88
)
_KK_MINOR_PROFILE: tuple[float, ...] = (
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17
)

# Clean single-notehead durations in ticks for splitting non-standard durations
_SIMPLE_CLEAN_UNIT_DURATIONS: tuple[int, ...] = (16, 12, 8, 6, 4, 3, 2, 1)  # in L:1/16 units
_COMPOUND_CLEAN_TICK_DURATIONS: tuple[int, ...] = (36, 24, 18, 12, 9, 6, 3)  # in ticks

_ACCIDENTAL_TO_STR: dict[int, str] = {
    -2: "__",
    -1: "_",
    0: "=",
    1: "^",
    2: "^^",
}

_DECORATION_CHARS: frozenset[str] = frozenset("~HLMOPSTuv.")

# ---------------------------------------------------------------------------
# Public Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NoteEvent:
    """A single pitched musical note in sounding concert pitch."""

    onset: float   # seconds, >= 0.0
    offset: float  # seconds, > onset
    pitch: int     # MIDI pitch 0..127
    velocity: int = 80


@dataclass(frozen=True, slots=True)
class ABCParseResult:
    """Structured result returned by `eval_abc_to_midi`."""

    valid: bool
    error: str | None
    is_none_abstention: bool
    bpm: float | None
    meter: tuple[int, int] | None
    key: str | None
    voices: dict[str, list[NoteEvent]]
    bar_consistency: float
    unit_length: tuple[int, int] | None = None
    total_bars: int = 0
    consistent_bars: int = 0
    raw_voice_names: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Key Signature Utilities & Krumhansl-Schmuckler Estimation
# ---------------------------------------------------------------------------

_KEY_RE = re.compile(
    r"^\s*([A-Ga-g])([#b]?)\s*:?\s*"
    r"(maj(?:or)?|min(?:or)?|m|ion(?:ian)?|dor(?:ian)?|phr(?:ygian)?|"
    r"lyd(?:ian)?|mix(?:olydian)?|aeo(?:lian)?|loc(?:rian)?)?\b",
    re.IGNORECASE,
)


def parse_key_signature(key_str: str) -> tuple[str, dict[str, int], int, int, str]:
    """Parse an ABC or music key string (e.g. 'Dm', 'Eb:major', 'F#m', 'Gmix').

    Returns:
        `(canonical_abc_key, letter_accidentals, fifths, tonic_pc, mode_tag)`
        where `mode_tag` is `'major'`, `'minor'`, or the explicit modal name.
    """
    cleaned = key_str.strip()
    if cleaned.lower() in ("none", "hp", "hp"):
        return ("none", {l: 0 for l in NATURAL_LETTERS}, 0, 0, "none")

    m = _KEY_RE.match(cleaned)
    if not m:
        raise ValueError(f"Unrecognized key signature: {key_str!r}")

    tonic_letter = m.group(1).upper()
    tonic_acc_str = m.group(2)
    mode_raw = (m.group(3) or "").lower()
    if mode_raw not in _MODE_FIFTHS_OFFSET:
        raise ValueError(f"Unsupported key mode {mode_raw!r} in {key_str!r}")

    tonic_name = tonic_letter + tonic_acc_str
    tonic_acc = 1 if tonic_acc_str == "#" else (-1 if tonic_acc_str == "b" else 0)
    tonic_pc = (NATURAL_PC[tonic_letter] + tonic_acc) % 12

    # Compute major fifths for tonic, then shift by mode offset
    if tonic_name in _MAJOR_KEY_FIFTHS:
        major_fifths = _MAJOR_KEY_FIFTHS[tonic_name]
    else:
        # Enharmonic fallback (e.g., G# major -> Ab major)
        canon_maj = _PC_TO_MAJOR_KEY[tonic_pc]
        major_fifths = _MAJOR_KEY_FIFTHS[canon_maj]

    fifths = major_fifths + _MODE_FIFTHS_OFFSET[mode_raw]
    # Keep fifths within [-7, +7] by enharmonic wrap (+-12)
    while fifths > 7:
        fifths -= 12
    while fifths < -7:
        fifths += 12

    sig: dict[str, int] = {l: 0 for l in NATURAL_LETTERS}
    if fifths > 0:
        for letter in _SHARP_ORDER[:fifths]:
            sig[letter] = 1
    elif fifths < 0:
        for letter in _FLAT_ORDER[:-fifths]:
            sig[letter] = -1

    if mode_raw in ("", "maj", "major", "ion", "ionian"):
        mode_tag = "major"
        canonical = tonic_name if tonic_name in _MAJOR_KEY_FIFTHS else _PC_TO_MAJOR_KEY[tonic_pc]
    elif mode_raw in ("m", "min", "minor", "aeo", "aeolian"):
        mode_tag = "minor"
        minor_name = tonic_name + "m"
        canonical = minor_name if minor_name in _MINOR_KEY_FIFTHS else _PC_TO_MINOR_KEY[tonic_pc]
    else:
        mode_tag = mode_raw[:3]
        canonical = f"{tonic_name}{mode_tag}"

    return canonical, sig, fifths, tonic_pc, mode_tag


def normalize_key_signature(key_str: str | None) -> str | None:
    """Normalize key string (e.g. 'Eb:major' -> 'Eb', 'D:minor' -> 'Dm')."""
    if not key_str or not key_str.strip():
        return None
    canonical, _, _, _, _ = parse_key_signature(key_str)
    return canonical


def key_to_pc_mode(key_str: str | None) -> tuple[int, str] | None:
    """Return enharmonic-invariant `(tonic_pc, mode_tag)` for key comparison."""
    if not key_str or not key_str.strip():
        return None
    try:
        _, _, _, tonic_pc, mode_tag = parse_key_signature(key_str)
        return (tonic_pc, mode_tag)
    except ValueError:
        return None


def estimate_key_krumhansl_schmuckler(
    voices: Mapping[str, Sequence[NoteEvent]] | Sequence[NoteEvent],
) -> str:
    """Estimate canonical major/minor key via Krumhansl-Schmuckler correlation."""
    hist = [0.0] * 12
    if isinstance(voices, Mapping):
        note_lists = voices.values()
    else:
        note_lists = (voices,)

    total_weight = 0.0
    for notes in note_lists:
        for n in notes:
            w = max(float(n.offset - n.onset), 0.05)
            hist[int(n.pitch) % 12] += w
            total_weight += w

    if total_weight <= 0.0:
        return "C"

    mean_h = sum(hist) / 12.0
    centered_h = [x - mean_h for x in hist]
    norm_h = math.sqrt(sum(x * x for x in centered_h))
    if norm_h <= 1e-12:
        return "C"

    def _corr(profile: tuple[float, ...], shift: int) -> float:
        rotated = [profile[(i - shift) % 12] for i in range(12)]
        mean_p = sum(rotated) / 12.0
        centered_p = [x - mean_p for x in rotated]
        norm_p = math.sqrt(sum(x * x for x in centered_p))
        if norm_p <= 1e-12:
            return -1.0
        return sum(a * b for a, b in zip(centered_h, centered_p)) / (norm_h * norm_p)

    best_score = -2.0
    best_key = "C"
    for pc in range(12):
        s_maj = _corr(_KK_MAJOR_PROFILE, pc)
        if s_maj > best_score:
            best_score = s_maj
            best_key = _PC_TO_MAJOR_KEY[pc]
        s_min = _corr(_KK_MINOR_PROFILE, pc)
        if s_min > best_score:
            best_score = s_min
            best_key = _PC_TO_MINOR_KEY[pc]
    return best_key


# ---------------------------------------------------------------------------
# Pitch Spelling & ABC Note Formatting
# ---------------------------------------------------------------------------


def _build_pc_spelling_table(
    key_sig: Mapping[str, int], fifths: int
) -> dict[int, tuple[str, int]]:
    """Build deterministic mapping `pitch_class (0..11) -> (letter, accidental)`.

    Priority:
      1. In-key diatonic pitch (exact letter and accidental from key signature).
      2. Natural white-key pitch (`acc=0`), e.g. `=B` in `K:Dm` or `=F` in `K:G`.
      3. Chromatic sharp (`fifths >= 0`) or flat (`fifths < 0`) spelling.
    """
    table: dict[int, tuple[str, int]] = {}
    # 1. Diatonic pitches in key
    for letter in NATURAL_LETTERS:
        acc = key_sig[letter]
        pc = (NATURAL_PC[letter] + acc) % 12
        table[pc] = (letter, acc)
    # 2. Natural white-key pitches not already covered
    for letter in NATURAL_LETTERS:
        pc = NATURAL_PC[letter]
        if pc not in table:
            table[pc] = (letter, 0)
    # 3. Remaining black-key chromatic pitches
    chromatic = _SHARP_PC_SPELLING if fifths >= 0 else _FLAT_PC_SPELLING
    for pc in range(12):
        if pc not in table:
            table[pc] = chromatic[pc]
    return table


def midi_to_abc_pitch_parts(
    midi_pitch: int,
    pc_table: Mapping[int, tuple[str, int]],
) -> tuple[str, int, int]:
    """Map MIDI pitch (0..127) to `(letter, octave, accidental)` in concert pitch.

    Guarantees `12 * (octave + 1) + NATURAL_PC[letter] + accidental == midi_pitch`.
    """
    if not (0 <= midi_pitch <= 127):
        raise ValueError(f"MIDI pitch out of range 0..127: {midi_pitch}")
    letter, acc = pc_table[midi_pitch % 12]
    natural_midi = midi_pitch - acc
    # natural_midi = 12 * (octave + 1) + NATURAL_PC[letter]
    octave = (natural_midi - NATURAL_PC[letter]) // 12 - 1
    assert 12 * (octave + 1) + NATURAL_PC[letter] + acc == midi_pitch
    return letter, octave, acc


def format_abc_pitch_token(
    midi_pitch: int,
    pc_table: Mapping[int, tuple[str, int]],
    key_sig: Mapping[str, int],
    bar_state: dict[tuple[str, int], int],
    cautionary_accs: Mapping[tuple[str, int], int] | None = None,
) -> str:
    """Format one concert-pitch MIDI note with bar-scoped ABC 2.1 accidentals."""
    letter, octave, target_acc = midi_to_abc_pitch_parts(midi_pitch, pc_table)
    key_acc = key_sig[letter]
    cur_acc = bar_state.get((letter, octave), key_acc)

    need_explicit = target_acc != cur_acc
    if not need_explicit and cautionary_accs is not None:
        prev_tied = cautionary_accs.get((letter, octave))
        if prev_tied is not None and prev_tied != target_acc:
            need_explicit = True

    if need_explicit:
        acc_prefix = _ACCIDENTAL_TO_STR[target_acc]
        bar_state[(letter, octave)] = target_acc
    else:
        acc_prefix = ""

    if octave == 4:
        body = letter.upper()
    elif octave < 4:
        body = letter.upper() + ("," * (4 - octave))
    elif octave == 5:
        body = letter.lower()
    else:
        body = letter.lower() + ("'" * (octave - 5))

    return acc_prefix + body


# ---------------------------------------------------------------------------
# Quantization & Canonical MIDI -> ABC 2.1 Encoder
# ---------------------------------------------------------------------------


def _is_compound_meter(meter: tuple[int, int]) -> bool:
    num, den = meter
    return den == 8 and num in (6, 9, 12)


def _format_duration_simple_l16(units_l16: int) -> str:
    """Format duration in L:1/16 units (1 unit -> '', k -> str(k))."""
    return "" if units_l16 == 1 else str(units_l16)


def _format_duration_compound_l8(ticks: int) -> str:
    """Format tick duration (multiple of 3) in L:1/8 (1 unit = 6 ticks)."""
    frac = Fraction(ticks, 6)
    if frac == 1:
        return ""
    if frac.denominator == 1:
        return str(frac.numerator)
    if frac.numerator == 1:
        return f"/{frac.denominator}"
    return f"{frac.numerator}/{frac.denominator}"


def _split_clean_durations(total: int, allowed: tuple[int, ...]) -> list[int]:
    """Greedily split an integer duration into clean musical notehead durations."""
    out: list[int] = []
    rem = total
    for val in allowed:
        while rem >= val:
            out.append(val)
            rem -= val
    if rem > 0:
        out.append(rem)
    return out


def _detect_triplet_beats(
    raw_onset_ticks: Sequence[float],
    n_beats: int,
) -> list[bool]:
    """Decide per quarter-note beat whether 3-way (triplet) fits better than 4-way (duple).

    Only interior onsets in `[12*b + 1.5, 12*(b+1) - 1.5)` distinguish grids,
    because `0` and `12` lie on both grids. A small tie-break margin favors
    duple so jittered straight 16ths/8ths never falsely trigger triplets.
    """
    is_triplet = [False] * n_beats
    beat_onsets: list[list[float]] = [[] for _ in range(n_beats)]
    for t in raw_onset_ticks:
        b = int(math.floor(t / TICKS_PER_QUARTER))
        if 0 <= b < n_beats:
            rel = t - b * TICKS_PER_QUARTER
            if 1.5 <= rel <= (TICKS_PER_QUARTER - 1.5):
                beat_onsets[b].append(rel)

    duple_pts = (0.0, 3.0, 6.0, 9.0, 12.0)
    triplet_pts = (0.0, 4.0, 8.0, 12.0)
    for b, rels in enumerate(beat_onsets):
        if not rels:
            continue
        duple_err = sum(min(abs(r - g) for g in duple_pts) for r in rels)
        triplet_err = sum(min(abs(r - g) for g in triplet_pts) for r in rels)
        snaps_to_interior_triplet = any(
            min(triplet_pts, key=lambda g: abs(r - g)) in (4.0, 8.0) for r in rels
        )
        if snaps_to_interior_triplet and (triplet_err + 0.35 * len(rels) < duple_err):
            is_triplet[b] = True
    return is_triplet


def _nearest_grid_tick(grid: Sequence[int], raw_tick: float) -> int:
    """Return the grid tick nearest to `raw_tick` (ties break toward earlier tick)."""
    # Binary search on sorted grid
    lo, hi = 0, len(grid) - 1
    if raw_tick <= grid[0]:
        return grid[0]
    if raw_tick >= grid[-1]:
        return grid[-1]
    while lo < hi:
        mid = (lo + hi) // 2
        if grid[mid] < raw_tick:
            lo = mid + 1
        else:
            hi = mid
    cand_hi = grid[lo]
    cand_lo = grid[lo - 1]
    if abs(raw_tick - cand_lo) <= abs(cand_hi - raw_tick):
        return cand_lo
    return cand_hi


def _quantize_voice_notes(
    notes: Sequence[NoteEvent],
    *,
    sec_per_tick: float,
    total_ticks: int,
    grid_ticks: Sequence[int],
    min_clipped_start_remain_sec: float = 0.060,
) -> list[tuple[int, int, int]]:
    """Clip boundary notes and quantize `(onset, offset, pitch)` to `(start_tick, end_tick, pitch)`."""
    clip_end_sec = total_ticks * sec_per_tick
    tick_to_idx = {t: i for i, t in enumerate(grid_ticks)}
    last_start_tick = grid_ticks[-2] if len(grid_ticks) >= 2 else 0

    raw_q: list[tuple[int, int, int]] = []
    for n in notes:
        onset = float(n.onset)
        offset = float(n.offset)
        pitch = int(n.pitch)
        if not (0 <= pitch <= 127):
            continue
        # Spec §2.2 clip-boundary rule:
        # Notes starting before 0.0 are trimmed to 0.0 if >= 60 ms remains, else dropped.
        if onset < 0.0:
            if offset < min_clipped_start_remain_sec:
                continue
            onset = 0.0
        if onset >= clip_end_sec - 1e-6:
            continue
        offset = min(offset, clip_end_sec)
        if offset <= onset + 1e-5:
            continue

        s_tick = _nearest_grid_tick(grid_ticks, onset / sec_per_tick)
        if s_tick >= total_ticks:
            # Onset snapped to final barline -> drop (belongs to next clip)
            continue
        e_tick = _nearest_grid_tick(grid_ticks, offset / sec_per_tick)
        if e_tick <= s_tick:
            idx = tick_to_idx[s_tick]
            e_tick = grid_ticks[min(idx + 1, len(grid_ticks) - 1)]
        if s_tick <= last_start_tick and e_tick > s_tick:
            raw_q.append((s_tick, e_tick, pitch))

    # Deduplicate same-pitch overlaps per MIDI monophonic-per-key convention:
    # Sort by (pitch, start_tick, -end_tick)
    raw_q.sort(key=lambda x: (x[2], x[0], -x[1]))
    cleaned: list[tuple[int, int, int]] = []
    for s, e, p in raw_q:
        if cleaned and cleaned[-1][2] == p:
            prev_s, prev_e, _ = cleaned[-1]
            if s == prev_s:
                # Duplicate onset of same pitch: keep the longer one (already first)
                continue
            if prev_e > s:
                # Truncate previous sounding note at re-articulation onset
                cleaned[-1] = (prev_s, s, p)
        cleaned.append((s, e, p))

    cleaned.sort(key=lambda x: (x[0], x[2], x[1]))
    return cleaned


def _format_slice_token(
    active: list[tuple[int, bool]],
    dur_str: str,
    *,
    pc_table: Mapping[int, tuple[str, int]],
    key_sig: Mapping[str, int],
    bar_state: dict[tuple[str, int], int],
    cautionary_accs: Mapping[tuple[str, int], int] | None = None,
) -> str:
    """Format one simultaneous note/chord/rest slice with optional ties.

    `active` is a sorted list of `(pitch, continues_into_next_slice)`.
    """
    if not active:
        return f"z{dur_str}"
    if len(active) == 1:
        pitch, cont = active[0]
        tok = format_abc_pitch_token(
            pitch, pc_table, key_sig, bar_state, cautionary_accs=cautionary_accs
        )
        return f"{tok}{dur_str}{'-' if cont else ''}"

    all_cont = all(cont for _, cont in active)
    any_cont = any(cont for _, cont in active)
    parts: list[str] = []
    for pitch, cont in active:
        p_str = format_abc_pitch_token(
            pitch, pc_table, key_sig, bar_state, cautionary_accs=cautionary_accs
        )
        if any_cont and not all_cont and cont:
            p_str += "-"
        parts.append(p_str)
    chord = "[" + "".join(parts) + "]" + dur_str
    if all_cont:
        chord += "-"
    return chord


def _encode_voice_bars(
    q_notes: Sequence[tuple[int, int, int]],
    *,
    meter: tuple[int, int],
    bar_ticks: int,
    n_bars: int,
    is_compound: bool,
    triplet_beats: Sequence[bool],
    pc_table: Mapping[int, tuple[str, int]],
    key_sig: Mapping[str, int],
) -> str:
    """Encode a voice's quantized notes into canonical bar-separated ABC 2.1 body."""
    bar_strings: list[str] = []
    beats_per_bar = bar_ticks // TICKS_PER_QUARTER if (bar_ticks % TICKS_PER_QUARTER == 0) else 0
    prev_barline_tied_accs: dict[tuple[str, int], int] = {}

    for bar_idx in range(n_bars):
        bar_start = bar_idx * bar_ticks
        bar_end = bar_start + bar_ticks
        bar_state: dict[tuple[str, int], int] = {}
        first_slice_cautionary: dict[tuple[str, int], int] | None = (
            dict(prev_barline_tied_accs) if prev_barline_tied_accs else None
        )

        # Notes overlapping this bar
        bar_notes = [n for n in q_notes if n[0] < bar_end and n[1] > bar_start]

        def active_at(t0: int, t1: int) -> list[tuple[int, bool]]:
            """Return sorted `(pitch, continues_past_t1)` active over `[t0, t1)`."""
            act: list[tuple[int, bool]] = []
            for s, e, p in bar_notes:
                if s <= t0 and e >= t1:
                    # Continues into next slice iff this note extends past t1
                    act.append((p, e > t1))
            act.sort(key=lambda x: x[0])
            return act

        # Partition bar into segments: either triplet beats (12 ticks) or contiguous
        # non-triplet spans (which may span beats for cleaner long notes like half/whole notes).
        # Build atomic regions within the bar.
        if not is_compound and beats_per_bar > 0:
            # Group consecutive duple beats into merged spans, keep triplet beats separate.
            regions: list[tuple[int, int, bool]] = []  # (start, end, is_triplet_beat)
            for b_local in range(beats_per_bar):
                b_global = bar_idx * beats_per_bar + b_local
                r_s = bar_start + b_local * TICKS_PER_QUARTER
                r_e = r_s + TICKS_PER_QUARTER
                is_trip = bool(b_global < len(triplet_beats) and triplet_beats[b_global])
                if is_trip:
                    regions.append((r_s, r_e, True))
                elif regions and not regions[-1][2]:
                    regions[-1] = (regions[-1][0], r_e, False)
                else:
                    regions.append((r_s, r_e, False))
        else:
            regions = [(bar_start, bar_end, False)]

        # Collect emitted tokens grouped by visual spacing unit (beat / region)
        beat_groups: list[str] = []

        for r_s, r_e, is_trip in regions:
            if is_trip:
                # Emit exact 3-slot triplet: (3 <tok@+0> <tok@+4> <tok@+8>, each written len 2 (L:1/16)
                trip_tokens: list[str] = []
                for k in range(3):
                    s0 = r_s + k * 4
                    s1 = s0 + 4
                    act = active_at(s0, s1)
                    trip_tokens.append(
                        _format_slice_token(
                            act,
                            "2",
                            pc_table=pc_table,
                            key_sig=key_sig,
                            bar_state=bar_state,
                            cautionary_accs=first_slice_cautionary,
                        )
                    )
                    first_slice_cautionary = None
                beat_groups.append("(3" + "".join(trip_tokens))
                continue

            # Non-triplet span [r_s, r_e): split at all note start/end ticks strictly inside.
            pts = {r_s, r_e}
            for s, e, _ in bar_notes:
                if r_s < s < r_e:
                    pts.add(s)
                if r_s < e < r_e:
                    pts.add(e)
            sorted_pts = sorted(pts)

            # Group short sub-beat tokens together per beat, and space between beats
            current_group: list[str] = []
            for i in range(len(sorted_pts) - 1):
                t0, t1 = sorted_pts[i], sorted_pts[i + 1]
                dur_ticks = t1 - t0
                act = active_at(t0, t1)

                if is_compound:
                    chunks = _split_clean_durations(dur_ticks, _COMPOUND_CLEAN_TICK_DURATIONS)
                    cur_t = t0
                    for ci, c_ticks in enumerate(chunks):
                        c_end = cur_t + c_ticks
                        is_last_chunk = ci == len(chunks) - 1
                        if act:
                            chunk_act = [
                                (p, cont if is_last_chunk else True) for p, cont in act
                            ]
                        else:
                            chunk_act = []
                        tok = _format_slice_token(
                            chunk_act,
                            _format_duration_compound_l8(c_ticks),
                            pc_table=pc_table,
                            key_sig=key_sig,
                            bar_state=bar_state,
                            cautionary_accs=first_slice_cautionary,
                        )
                        first_slice_cautionary = None
                        current_group.append(tok)
                        cur_t = c_end
                        # Space on dotted-quarter (18 tick) boundaries for readability
                        if (cur_t - bar_start) % 18 == 0 and current_group:
                            beat_groups.append("".join(current_group))
                            current_group = []
                else:
                    # Simple meter L:1/16 -> dur_ticks is a multiple of 3
                    units = dur_ticks // 3
                    chunks = _split_clean_durations(units, _SIMPLE_CLEAN_UNIT_DURATIONS)
                    cur_t = t0
                    for ci, c_units in enumerate(chunks):
                        c_end = cur_t + c_units * 3
                        is_last_chunk = ci == len(chunks) - 1
                        if act:
                            chunk_act = [
                                (p, cont if is_last_chunk else True) for p, cont in act
                            ]
                        else:
                            chunk_act = []
                        tok = _format_slice_token(
                            chunk_act,
                            _format_duration_simple_l16(c_units),
                            pc_table=pc_table,
                            key_sig=key_sig,
                            bar_state=bar_state,
                            cautionary_accs=first_slice_cautionary,
                        )
                        first_slice_cautionary = None
                        current_group.append(tok)
                        cur_t = c_end
                        # Space at quarter-note beat boundaries
                        if (cur_t - bar_start) % TICKS_PER_QUARTER == 0 and current_group:
                            beat_groups.append("".join(current_group))
                            current_group = []

            if current_group:
                beat_groups.append("".join(current_group))

        # Record notes tied across bar_end so bar_idx + 1 can emit cautionary accidentals
        prev_barline_tied_accs = {}
        for _, e, p in bar_notes:
            if e > bar_end:
                ltr, octv, acc = midi_to_abc_pitch_parts(p, pc_table)
                prev_barline_tied_accs[(ltr, octv)] = acc

        bar_strings.append(" ".join(beat_groups))

    return " | ".join(bar_strings) + " |"


def midi_to_canonical_abc(
    voices: Mapping[str, Sequence[NoteEvent]],
    *,
    bpm: float,
    meter: tuple[int, int] = (4, 4),
    key: str | None = None,
    clip_duration: float | None = None,
    allow_empty_none: bool = False,
) -> str:
    """Encode per-voice MIDI NoteEvents into canonical multi-voice ABC 2.1.

    Args:
        voices: Mapping from instrument/voice name to list of `NoteEvent` in
            sounding concert pitch (seconds). Voice names are normalized and
            emitted in canonical order (`Piano`, `Guitar`, `Bass`, `Strings`, `Winds`).
            Empty voices are omitted.
        bpm: Quarter-note tempo in beats per minute (> 0).
        meter: Time signature `(numerator, denominator)`, e.g. `(4, 4)`, `(3, 4)`, `(6, 8)`.
        key: Optional key signature (e.g. `'Dm'`, `'Eb:major'`, `'C'`). If `None`,
            estimated via Krumhansl-Schmuckler over all active notes.
        clip_duration: Optional clip duration in seconds (rounded to nearest whole
            number of bars, at least 1). If `None`, inferred from the last note offset.
        allow_empty_none: If True and no pitched notes survive boundary clipping,
            return `'NONE'` instead of raising `ValueError`.

    Returns:
        Canonical ABC 2.1 string (or `'NONE'` when `allow_empty_none=True` and empty).
    """
    if bpm <= 0:
        raise ValueError(f"bpm must be positive, got {bpm}")
    num, den = int(meter[0]), int(meter[1])
    if num <= 0 or den not in (1, 2, 4, 8, 16):
        raise ValueError(f"Unsupported meter {meter!r}")
    if (TICKS_PER_WHOLE * num) % den != 0:
        raise ValueError(f"Meter {num}/{den} is not representable on the 12-tick beat grid.")

    bar_ticks = (TICKS_PER_WHOLE * num) // den
    is_compound = _is_compound_meter((num, den))
    if not is_compound and bar_ticks % 3 != 0:
        raise ValueError(f"Meter {num}/{den} bar ticks ({bar_ticks}) not divisible by 3.")

    # Round BPM to integer for clean Q: header if very close, else 1 decimal?
    # Spec §2.2 uses integer Q:1/4=112; keeping integer when within 0.05 or rounding
    # to nearest integer/0.1 avoids tempo drift! Let's check: rounding 112.4 BPM to 112
    # is only 0.36% tempo error (36 ms over 10s!), whereas rounding to int when within 0.05
    # and otherwise rounding to nearest integer? Wait: over 10s, 0.5 BPM at 100 BPM = 50 ms
    # (right at the strict clock-time ±50 ms edge!). Keeping up to 1 decimal place when
    # non-integer (e.g., `112` for 112.0, `112.5` for 112.5) keeps header clean AND preserves
    # exact strict clock-time alignment!
    bpm_clean = round(float(bpm), 2)
    if abs(bpm_clean - round(bpm_clean)) < 0.05:
        bpm_header_val = str(int(round(bpm_clean)))
        bpm_used = float(int(round(bpm_clean)))
    else:
        bpm_used = round(bpm_clean, 1)
        bpm_header_val = f"{bpm_used:.1f}".rstrip("0").rstrip(".")

    sec_per_tick = 60.0 / (bpm_used * TICKS_PER_QUARTER)
    bar_sec = bar_ticks * sec_per_tick

    # Merge & normalize voices into canonical order
    merged: dict[str, list[NoteEvent]] = {}
    for raw_name, note_seq in voices.items():
        canon = normalize_voice_name(raw_name) or raw_name.strip()
        if not note_seq:
            continue
        merged.setdefault(canon, []).extend(note_seq)

    # Determine clip length in whole bars
    if clip_duration is not None and clip_duration > 0:
        n_bars = max(1, int(round(clip_duration / bar_sec)))
    else:
        max_end = 0.0
        for nl in merged.values():
            for n in nl:
                if n.offset > max_end:
                    max_end = n.offset
        n_bars = max(1, int(math.ceil((max_end - 1e-6) / bar_sec))) if max_end > 0 else 1

    total_ticks = n_bars * bar_ticks
    clip_end_sec = total_ticks * sec_per_tick

    # Pre-filter boundary notes per voice to see which voices survive clipping
    filtered_raw: dict[str, list[NoteEvent]] = {}
    for v_name in sorted(merged.keys(), key=canonical_voice_sort_key):
        kept = []
        for n in merged[v_name]:
            if n.onset < 0.0 and n.offset < 0.060:
                continue
            if n.onset >= clip_end_sec - 1e-6:
                continue
            if min(n.offset, clip_end_sec) <= max(n.onset, 0.0) + 1e-5:
                continue
            kept.append(n)
        if kept:
            filtered_raw[v_name] = kept

    if not filtered_raw:
        if allow_empty_none:
            return NONE_TOKEN
        raise ValueError("Cannot encode empty voices to ABC (pass allow_empty_none=True for NONE).")

    # Key signature
    if key is None:
        key_canonical = estimate_key_krumhansl_schmuckler(filtered_raw)
    else:
        key_canonical = normalize_key_signature(key) or "C"
    key_canonical, key_sig, fifths, _, _ = parse_key_signature(key_canonical)
    pc_table = _build_pc_spelling_table(key_sig, fifths)

    # Quantize each voice independently (so one voice's triplet doesn't force another's)
    beats_per_bar = bar_ticks // TICKS_PER_QUARTER if (bar_ticks % TICKS_PER_QUARTER == 0) else 0
    total_beats = n_bars * beats_per_bar

    unit_len_str = "1/8" if is_compound else "1/16"
    lines: list[str] = [
        "X:1",
        f"M:{num}/{den}",
        f"L:{unit_len_str}",
        f"Q:1/4={bpm_header_val}",
        f"K:{key_canonical}",
    ]

    voice_idx = 0
    for v_name in sorted(filtered_raw.keys(), key=canonical_voice_sort_key):
        v_notes = filtered_raw[v_name]
        if not is_compound and beats_per_bar > 0:
            raw_onset_ticks = [max(0.0, n.onset) / sec_per_tick for n in v_notes]
            triplet_beats = _detect_triplet_beats(raw_onset_ticks, total_beats)
            grid_ticks: list[int] = []
            for b in range(total_beats):
                base = b * TICKS_PER_QUARTER
                if triplet_beats[b]:
                    grid_ticks.extend((base, base + 4, base + 8))
                else:
                    grid_ticks.extend((base, base + 3, base + 6, base + 9))
            grid_ticks.append(total_ticks)
        else:
            triplet_beats = []
            grid_ticks = list(range(0, total_ticks + 1, 3))

        q_notes = _quantize_voice_notes(
            v_notes,
            sec_per_tick=sec_per_tick,
            total_ticks=total_ticks,
            grid_ticks=grid_ticks,
        )
        if not q_notes:
            continue

        voice_idx += 1
        pitches = [p for _, _, p in q_notes]
        clef = default_clef(v_name, pitches)
        body = _encode_voice_bars(
            q_notes,
            meter=(num, den),
            bar_ticks=bar_ticks,
            n_bars=n_bars,
            is_compound=is_compound,
            triplet_beats=triplet_beats,
            pc_table=pc_table,
            key_sig=key_sig,
        )
        lines.append(f'V:{voice_idx} name="{v_name}" clef={clef}')
        lines.append(body)

    if voice_idx == 0:
        if allow_empty_none:
            return NONE_TOKEN
        raise ValueError("All notes were dropped after quantization.")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Strict Self-Contained Eval-Path ABC 2.1 Decoder (`eval_abc_to_midi`)
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:abc|ABC)?\s*\n(.*?)\n```\s*$", re.DOTALL)
_VOICE_NAME_RE = re.compile(r'\b(?:name|nm)\s*=\s*(?:"([^"]+)"|\'([^\']+)\'|([^\s]+))')
_BARLINE_TOKENS: tuple[str, ...] = (
    "::", ":|2", ":|1", "|1", "|2", "|]", "[|", "||", "|:", ":|", "|"
)


def _strip_optional_fence(text: str, allow_fences: bool) -> str:
    stripped = text.strip()
    if allow_fences:
        m = _FENCE_RE.match(stripped)
        if m:
            return m.group(1).strip()
    return stripped


def _parse_meter(val: str) -> tuple[int, int]:
    s = val.strip()
    if s == "C":
        return (4, 4)
    if s == "C|":
        return (2, 2)
    m = re.match(r"^(\d+)\s*/\s*(\d+)$", s)
    if not m:
        raise ValueError(f"Invalid M: meter {val!r}")
    num, den = int(m.group(1)), int(m.group(2))
    if num <= 0 or den <= 0:
        raise ValueError(f"Non-positive M: meter {val!r}")
    return (num, den)


def _parse_unit_length(val: str) -> tuple[int, int]:
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", val)
    if not m:
        raise ValueError(f"Invalid L: unit length {val!r}")
    num, den = int(m.group(1)), int(m.group(2))
    if num <= 0 or den <= 0:
        raise ValueError(f"Non-positive L: unit length {val!r}")
    return (num, den)


def _parse_tempo_quarter_bpm(val: str) -> float:
    """Parse ABC Q: field into quarter-note BPM.

    Supports:
      - `Q:1/4=112`, `Q:3/8=80`, `Q:1/8=240`
      - `Q:1/4 1/8=90` (summed beat durations)
      - `Q:120` (bare BPM interpreted as quarter-note BPM)
      - Optional text labels like `Q:"Allegro" 1/4=120`
    """
    cleaned = re.sub(r'"[^"]*"', "", val).strip()
    if not cleaned:
        raise ValueError(f"Empty Q: tempo {val!r}")

    if "=" in cleaned:
        lhs, rhs = cleaned.split("=", 1)
        bpm_val = float(rhs.strip())
        if bpm_val <= 0 or not math.isfinite(bpm_val):
            raise ValueError(f"Non-positive Q: BPM {val!r}")
        beat_frac = Fraction(0, 1)
        for tok in lhs.strip().split():
            m = re.match(r"^(\d+)\s*/\s*(\d+)$", tok)
            if not m:
                raise ValueError(f"Invalid beat fraction {tok!r} in Q:{val!r}")
            num, den = int(m.group(1)), int(m.group(2))
            if num <= 0 or den <= 0:
                raise ValueError(f"Invalid beat fraction {tok!r} in Q:{val!r}")
            beat_frac += Fraction(num, den)
        if beat_frac <= 0:
            raise ValueError(f"Missing beat fraction in Q:{val!r}")
        # Convert `bpm_val` beats of length `beat_frac` to quarter-note BPM
        quarter_bpm = bpm_val * float(beat_frac / Fraction(1, 4))
        return quarter_bpm

    bpm_val = float(cleaned)
    if bpm_val <= 0 or not math.isfinite(bpm_val):
        raise ValueError(f"Non-positive Q: BPM {val!r}")
    return bpm_val


def _parse_duration_multiplier(s: str, pos: int) -> tuple[Fraction, int]:
    """Parse ABC 2.1 duration modifier starting at `s[pos]`.

    Grammar: `[num] ('/'+ [den]?)?`
    Examples:
      '' -> 1, '4' -> 4, '/' -> 1/2, '//' -> 1/4, '/2' -> 1/2, '3/2' -> 3/2, '3/' -> 3/2
    """
    n = len(s)
    start = pos

    # Optional numerator digits
    num_start = pos
    while pos < n and s[pos].isdigit():
        pos += 1
    num = int(s[num_start:pos]) if pos > num_start else None

    if pos < n and s[pos] == "/":
        slash_count = 0
        while pos < n and s[pos] == "/":
            slash_count += 1
            pos += 1
        den_start = pos
        while pos < n and s[pos].isdigit():
            pos += 1
        if pos > den_start:
            den = int(s[den_start:pos])
            if den == 0:
                raise ValueError("Zero denominator in ABC duration.")
            # If multiple slashes precede digits (rare), divide by 2^(slash_count-1)
            if slash_count > 1:
                den *= 2 ** (slash_count - 1)
        else:
            den = 2 ** slash_count
        return Fraction(1 if num is None else num, den), pos

    if num is not None:
        return Fraction(num, 1), pos
    return Fraction(1, 1), start


def _parse_single_note_pitch(
    s: str,
    pos: int,
    key_sig: Mapping[str, int],
    bar_state: dict[tuple[str, int], int],
    pending_barline_ties: Mapping[tuple[str, int], int],
) -> tuple[int, tuple[str, int], bool, int]:
    """Parse optional accidental + pitch letter + octave markers at `s[pos]`.

    Returns: `(midi_pitch, (letter, octave), had_explicit_accidental, new_pos)`.
    """
    n = len(s)
    explicit_acc: int | None = None
    if pos < n and s[pos] in "^_=":
        if s.startswith("^^", pos):
            explicit_acc = 2
            pos += 2
        elif s.startswith("__", pos):
            explicit_acc = -2
            pos += 2
        elif s[pos] == "^":
            explicit_acc = 1
            pos += 1
        elif s[pos] == "_":
            explicit_acc = -1
            pos += 1
        elif s[pos] == "=":
            explicit_acc = 0
            pos += 1

    if pos >= n or s[pos] not in "ABCDEFGabcdefg":
        raise ValueError(f"Expected pitch letter at position {pos} in {s!r}")

    ch = s[pos]
    pos += 1
    letter = ch.upper()
    octave = 4 if ch.isupper() else 5

    while pos < n and s[pos] in ",'":
        if s[pos] == ",":
            octave -= 1
        else:
            octave += 1
        pos += 1

    if explicit_acc is not None:
        acc = explicit_acc
        bar_state[(letter, octave)] = acc
    elif (letter, octave) in bar_state:
        acc = bar_state[(letter, octave)]
    elif (letter, octave) in pending_barline_ties:
        # Standard notation tie-carryover across barline when accidental omitted
        acc = pending_barline_ties[(letter, octave)]
        bar_state[(letter, octave)] = acc
    else:
        acc = key_sig[letter]

    midi_pitch = 12 * (octave + 1) + NATURAL_PC[letter] + acc
    if not (0 <= midi_pitch <= 127):
        raise ValueError(f"Decoded MIDI pitch out of range 0..127: {midi_pitch}")
    return midi_pitch, (letter, octave), (explicit_acc is not None), pos


@dataclass
class _OpenNote:
    pitch: int
    letter_oct: tuple[str, int]
    acc: int
    start_sec: float
    end_sec: float


@dataclass
class _VoiceState:
    voice_id: str
    raw_name: str
    canonical_name: str
    cur_sec: float = 0.0
    bar_dur: Fraction = Fraction(0, 1)
    bar_has_events: bool = False
    bar_state: dict[tuple[str, int], int] = None  # type: ignore[assignment]
    # Pending ties: midi_pitch -> _OpenNote
    active_ties: dict[int, _OpenNote] = None  # type: ignore[assignment]
    # Across barline tie accidental carryover: (letter, octave) -> acc
    pending_barline_ties: dict[tuple[str, int], int] = None  # type: ignore[assignment]
    # Current voice's meter / unit_len / key / bpm (inherits tune defaults)
    meter: tuple[int, int] = (4, 4)
    unit_len: tuple[int, int] = (1, 16)
    key_sig: dict[str, int] = None  # type: ignore[assignment]
    quarter_bpm: float = 120.0
    notes: list[NoteEvent] = None  # type: ignore[assignment]
    completed_bars: list[tuple[Fraction, Fraction]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.bar_state is None:
            self.bar_state = {}
        if self.active_ties is None:
            self.active_ties = {}
        if self.pending_barline_ties is None:
            self.pending_barline_ties = {}
        if self.key_sig is None:
            self.key_sig = {l: 0 for l in NATURAL_LETTERS}
        if self.notes is None:
            self.notes = []
        if self.completed_bars is None:
            self.completed_bars = []


def _flush_ties(vstate: _VoiceState, keep_pitches: set[int] | None = None) -> None:
    """Finalize any open tied notes whose pitch is not in `keep_pitches`."""
    keep = keep_pitches or set()
    to_close = [p for p in vstate.active_ties if p not in keep]
    for p in to_close:
        op = vstate.active_ties.pop(p)
        if op.end_sec > op.start_sec + 1e-6:
            vstate.notes.append(NoteEvent(onset=op.start_sec, offset=op.end_sec, pitch=op.pitch))


def _parse_voice_header_line(val: str) -> tuple[str, str]:
    """Parse `V:<id> [name="..."] ...` -> `(voice_id, raw_name)`."""
    s = val.strip()
    if not s:
        raise ValueError("Empty V: voice header.")
    parts = s.split(None, 1)
    vid = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    m = _VOICE_NAME_RE.search(rest)
    if m:
        raw_name = (m.group(1) or m.group(2) or m.group(3) or "").strip()
    else:
        raw_name = vid
    return vid, raw_name


def eval_abc_to_midi(
    abc_str: str,
    *,
    allow_markdown_fences: bool = True,
) -> ABCParseResult:
    """Strictly decode ABC 2.1 into per-voice `NoteEvent` arrays using ONLY `Q:` tempo.

    Uses zero external subprocesses and zero ground-truth beat maps.
    """
    if not isinstance(abc_str, str):
        return ABCParseResult(
            valid=False,
            error="Input is not a string.",
            is_none_abstention=False,
            bpm=None,
            meter=None,
            key=None,
            voices={},
            bar_consistency=0.0,
        )

    cleaned = _strip_optional_fence(abc_str, allow_markdown_fences)
    if not cleaned:
        return ABCParseResult(
            valid=False,
            error="Empty ABC input.",
            is_none_abstention=False,
            bpm=None,
            meter=None,
            key=None,
            voices={},
            bar_consistency=0.0,
        )

    if cleaned == NONE_TOKEN:
        return ABCParseResult(
            valid=True,
            error=None,
            is_none_abstention=True,
            bpm=None,
            meter=None,
            key=None,
            voices={},
            bar_consistency=1.0,
        )

    # Split lines and strip `%` comments (preserving `%%` lines as ignored directives)
    raw_lines = cleaned.splitlines()
    lines: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped or stripped.startswith("%"):
            continue
        # Strip inline `%` comment outside quotes
        in_quote = False
        cut = len(stripped)
        for idx, ch in enumerate(stripped):
            if ch == '"':
                in_quote = not in_quote
            elif ch == "%" and not in_quote:
                cut = idx
                break
        body = stripped[:cut].strip()
        if body:
            lines.append(body)

    if not lines:
        return ABCParseResult(
            valid=False,
            error="No content lines in ABC.",
            is_none_abstention=False,
            bpm=None,
            meter=None,
            key=None,
            voices={},
            bar_consistency=0.0,
        )

    # Global tune defaults
    has_x = False
    has_k = False
    tune_meter: tuple[int, int] = (4, 4)
    tune_unit_len: tuple[int, int] | None = None
    tune_bpm: float | None = None
    tune_key: str | None = None
    tune_key_sig: dict[str, int] = {l: 0 for l in NATURAL_LETTERS}

    voice_states: dict[str, _VoiceState] = {}
    voice_order: list[str] = []
    cur_vid: str | None = None
    in_body = False
    total_music_events = 0

    def _effective_unit_len() -> tuple[int, int]:
        if tune_unit_len is not None:
            return tune_unit_len
        # ABC 2.1 default L: rule
        return (1, 8) if Fraction(tune_meter[0], tune_meter[1]) >= Fraction(3, 4) else (1, 16)

    def _get_or_create_voice(vid: str, raw_name: str | None = None) -> _VoiceState:
        if vid not in voice_states:
            rname = raw_name if raw_name is not None else vid
            cname = normalize_voice_name(rname) or rname
            vs = _VoiceState(
                voice_id=vid,
                raw_name=rname,
                canonical_name=cname,
                meter=tune_meter,
                unit_len=_effective_unit_len(),
                key_sig=dict(tune_key_sig),
                quarter_bpm=tune_bpm if tune_bpm is not None else 120.0,
            )
            voice_states[vid] = vs
            voice_order.append(vid)
        elif raw_name is not None and raw_name != vid:
            vs = voice_states[vid]
            vs.raw_name = raw_name
            vs.canonical_name = normalize_voice_name(raw_name) or raw_name
        return voice_states[vid]

    def _apply_inline_field(vs: _VoiceState, field_code: str, field_val: str) -> None:
        nonlocal cur_vid
        if field_code == "M":
            vs.meter = _parse_meter(field_val)
        elif field_code == "L":
            vs.unit_len = _parse_unit_length(field_val)
        elif field_code == "Q":
            vs.quarter_bpm = _parse_tempo_quarter_bpm(field_val)
        elif field_code == "K":
            _, sig, _, _, _ = parse_key_signature(field_val)
            vs.key_sig = dict(sig)
            vs.bar_state.clear()
        elif field_code == "V":
            vid, rname = _parse_voice_header_line(field_val)
            _get_or_create_voice(vid, rname)
            cur_vid = vid

    _HEADER_LINE_RE = re.compile(r"^([A-Za-z]):(.*)$")

    try:
        for ln in lines:
            hm = _HEADER_LINE_RE.match(ln)
            if hm:
                code, val = hm.group(1), hm.group(2).strip()
                if code == "X":
                    if not re.match(r"^\d+$", val):
                        raise ValueError(f"Invalid X: index {val!r}")
                    has_x = True
                elif code == "M":
                    m_parsed = _parse_meter(val)
                    if not in_body:
                        tune_meter = m_parsed
                    elif cur_vid is not None:
                        voice_states[cur_vid].meter = m_parsed
                elif code == "L":
                    l_parsed = _parse_unit_length(val)
                    if not in_body:
                        tune_unit_len = l_parsed
                    elif cur_vid is not None:
                        voice_states[cur_vid].unit_len = l_parsed
                elif code == "Q":
                    q_parsed = _parse_tempo_quarter_bpm(val)
                    if not in_body:
                        tune_bpm = q_parsed
                    elif cur_vid is not None:
                        voice_states[cur_vid].quarter_bpm = q_parsed
                elif code == "K":
                    k_canon, k_sig, _, _, _ = parse_key_signature(val)
                    if not in_body:
                        has_k = True
                        tune_key = k_canon
                        tune_key_sig = dict(k_sig)
                        in_body = True
                        # Propagate finalized header defaults to any voices pre-declared in header
                        eff_l = _effective_unit_len()
                        eff_bpm = tune_bpm if tune_bpm is not None else 120.0
                        for vs in voice_states.values():
                            vs.meter = tune_meter
                            vs.unit_len = eff_l
                            vs.key_sig = dict(tune_key_sig)
                            vs.quarter_bpm = eff_bpm
                    elif cur_vid is not None:
                        voice_states[cur_vid].key_sig = dict(k_sig)
                        voice_states[cur_vid].bar_state.clear()
                elif code == "V":
                    vid, rname = _parse_voice_header_line(val)
                    _get_or_create_voice(vid, rname)
                    cur_vid = vid
                elif code in ("T", "C", "R", "S", "N", "Z", "B", "D", "F", "G", "H", "O", "P", "W", "w", "A", "I", "m", "r", "s"):
                    # Standard benign metadata/lyrics lines
                    continue
                else:
                    raise ValueError(f"Unsupported header field {code!r}: {ln!r}")
                continue

            # Music body line!
            if not has_k:
                raise ValueError(f"Music line encountered before K: header: {ln!r}")

            if cur_vid is None:
                _get_or_create_voice("1", "Unknown")
                cur_vid = "1"

            vs = voice_states[cur_vid]

            # Tokenize & parse music line left-to-right
            pos = 0
            n = len(ln)
            tuplet_scale = Fraction(1, 1)
            tuplet_rem = 0
            # Broken rhythm pending adjustment for the NEXT event (e.g. `>` makes next 1/2)
            broken_next_factor: Fraction | None = None
            # Keep track of last emitted events for broken rhythm `>` / `<`
            last_event_dur_whole: Fraction | None = None

            while pos < n:
                ch = ln[pos]

                # Whitespace / line continuation
                if ch.isspace() or ch == "\\":
                    pos += 1
                    continue

                # Chord symbols / annotations in double quotes `"Cm7"`
                if ch == '"':
                    end_q = ln.find('"', pos + 1)
                    if end_q == -1:
                        raise ValueError(f"Unclosed quote in music line: {ln!r}")
                    pos = end_q + 1
                    continue

                # Decorations `!trill!` or `+p+`
                if ch in ("!", "+"):
                    end_d = ln.find(ch, pos + 1)
                    if end_d == -1:
                        raise ValueError(f"Unclosed decoration {ch} in {ln!r}")
                    pos = end_d + 1
                    continue

                # Grace notes `{abc}` (skipped in quantized score timing)
                if ch == "{":
                    end_g = ln.find("}", pos + 1)
                    if end_g == -1:
                        raise ValueError(f"Unclosed grace notes in {ln!r}")
                    pos = end_g + 1
                    continue

                # Single-char decorations or slur close
                if ch in _DECORATION_CHARS or ch == ")":
                    pos += 1
                    continue

                # Tuplet `(p`, `(p:q`, `(p:q:r` OR slur open `(`
                if ch == "(":
                    if pos + 1 < n and ln[pos + 1].isdigit():
                        m_tup = re.match(r"^\((\d+)(?::(\d*))?(?::(\d*))?", ln[pos:])
                        if not m_tup:
                            raise ValueError(f"Malformed tuplet at pos {pos} in {ln!r}")
                        p_val = int(m_tup.group(1))
                        if p_val < 2:
                            raise ValueError(f"Invalid tuplet p={p_val}")
                        q_str = m_tup.group(2)
                        r_str = m_tup.group(3)
                        if q_str:
                            q_val = int(q_str)
                        else:
                            # Standard ABC 2.1 tuplet defaults
                            if p_val == 2:
                                q_val = 3
                            elif p_val == 3:
                                q_val = 2
                            elif p_val == 4:
                                q_val = 3
                            elif p_val == 6:
                                q_val = 2
                            elif p_val == 8:
                                q_val = 3
                            else:
                                is_comp = vs.meter[0] % 3 == 0 and vs.meter[0] > 3
                                q_val = 3 if is_comp else 2
                        r_val = int(r_str) if r_str else p_val
                        tuplet_scale = Fraction(q_val, p_val)
                        tuplet_rem = r_val
                        pos += len(m_tup.group(0))
                    else:
                        # Slur open
                        pos += 1
                    continue

                # Barlines (`|`, `||`, `|]`, `[|`, `|:`, `:|`, `::`, `|1`, etc.)
                bar_matched = None
                for btok in _BARLINE_TOKENS:
                    if ln.startswith(btok, pos):
                        bar_matched = btok
                        break
                if bar_matched is not None:
                    if vs.bar_has_events:
                        vs.completed_bars.append(
                            (vs.bar_dur, Fraction(vs.meter[0], vs.meter[1]))
                        )
                    vs.bar_dur = Fraction(0, 1)
                    vs.bar_has_events = False
                    vs.bar_state.clear()
                    # Record accidental carryover for notes actively tied across the barline
                    vs.pending_barline_ties = {
                        op.letter_oct: op.acc for op in vs.active_ties.values()
                    }
                    pos += len(bar_matched)
                    continue

                # Inline field `[M:3/4]`, `[K:G]`, `[L:1/8]`, `[Q:1/4=120]`, `[V:2]`
                if ch == "[" and pos + 2 < n and ln[pos + 1].isalpha() and ln[pos + 2] == ":":
                    end_br = ln.find("]", pos + 1)
                    if end_br == -1:
                        raise ValueError(f"Unclosed inline field in {ln!r}")
                    fcode = ln[pos + 1]
                    fval = ln[pos + 3 : end_br].strip()
                    _apply_inline_field(vs, fcode, fval)
                    vs = voice_states[cur_vid]
                    pos = end_br + 1
                    continue

                # Rests: `z` / `x` (beat-unit rest) or `Z` / `X` (multi-measure rest)
                if ch in ("z", "x", "Z", "X"):
                    pos += 1
                    mult, pos = _parse_duration_multiplier(ln, pos)
                    if ch in ("Z", "X"):
                        n_meas = int(mult)
                        meter_frac = Fraction(vs.meter[0], vs.meter[1])
                        dur_whole = meter_frac * n_meas
                        for _ in range(n_meas):
                            vs.completed_bars.append((meter_frac, meter_frac))
                        vs.bar_dur = Fraction(0, 1)
                        vs.bar_has_events = False
                        vs.bar_state.clear()
                    else:
                        unit_frac = Fraction(vs.unit_len[0], vs.unit_len[1])
                        dur_whole = unit_frac * mult
                        if tuplet_rem > 0:
                            dur_whole *= tuplet_scale
                            tuplet_rem -= 1
                            if tuplet_rem == 0:
                                tuplet_scale = Fraction(1, 1)
                        if broken_next_factor is not None:
                            dur_whole *= broken_next_factor
                            broken_next_factor = None
                        vs.bar_dur += dur_whole
                        vs.bar_has_events = True

                    _flush_ties(vs)
                    vs.pending_barline_ties.clear()
                    sec_per_whole = 240.0 / vs.quarter_bpm
                    vs.cur_sec += float(dur_whole) * sec_per_whole
                    last_event_dur_whole = dur_whole
                    total_music_events += 1
                    continue

                # Broken rhythm operator `>` or `<`
                if ch in (">", "<"):
                    # Count consecutive > or <
                    cnt = 0
                    while pos < n and ln[pos] == ch:
                        cnt += 1
                        pos += 1
                    # Apply broken rhythm adjustment:
                    # `>` lengthens previous event by (2 - 1/2^cnt) and shortens next by 1/2^cnt
                    # `<` shortens previous by 1/2^cnt and lengthens next by (2 - 1/2^cnt)
                    # Note: for standard ABC, adjust the last note/rest in vs.
                    if last_event_dur_whole is not None:
                        short_f = Fraction(1, 2 ** cnt)
                        long_f = Fraction(2, 1) - short_f
                        prev_f = long_f if ch == ">" else short_f
                        next_f = short_f if ch == ">" else long_f
                        delta_whole = last_event_dur_whole * (prev_f - 1)
                        sec_per_whole = 240.0 / vs.quarter_bpm
                        delta_sec = float(delta_whole) * sec_per_whole
                        vs.bar_dur += delta_whole
                        vs.cur_sec += delta_sec
                        # Adjust the most recently appended/extended notes ending at old cur_sec
                        old_end = vs.cur_sec - delta_sec
                        for idx_n in range(len(vs.notes) - 1, -1, -1):
                            if abs(vs.notes[idx_n].offset - old_end) < 1e-6:
                                old_n = vs.notes[idx_n]
                                vs.notes[idx_n] = NoteEvent(
                                    onset=old_n.onset,
                                    offset=max(old_n.onset + 1e-4, old_n.offset + delta_sec),
                                    pitch=old_n.pitch,
                                )
                            else:
                                break
                        for op in vs.active_ties.values():
                            if abs(op.end_sec - old_end) < 1e-6:
                                op.end_sec = max(op.start_sec + 1e-4, op.end_sec + delta_sec)
                        broken_next_factor = next_f
                    continue

                # Chord `[...]` or Single note (`^`/`_`/`=` or `A-Ga-g`)
                if ch == "[" or ch in "^_=ABCDEFGabcdefg":
                    unit_frac = Fraction(vs.unit_len[0], vs.unit_len[1])
                    chord_entries: list[tuple[int, tuple[str, int], int, Fraction, bool]] = []
                    # Each entry: (midi_pitch, letter_oct, acc, inner_mult, inner_tie)

                    if ch == "[":
                        pos += 1
                        while pos < n and ln[pos] != "]":
                            if ln[pos].isspace():
                                pos += 1
                                continue
                            if ln[pos] in _DECORATION_CHARS:
                                pos += 1
                                continue
                            midi_p, loct, _, pos = _parse_single_note_pitch(
                                ln, pos, vs.key_sig, vs.bar_state, vs.pending_barline_ties
                            )
                            acc_val = vs.bar_state.get(loct, vs.key_sig[loct[0]])
                            inner_mult, pos = _parse_duration_multiplier(ln, pos)
                            inner_tie = False
                            if pos < n and ln[pos] == "-":
                                inner_tie = True
                                pos += 1
                            chord_entries.append((midi_p, loct, acc_val, inner_mult, inner_tie))
                        if pos >= n or ln[pos] != "]":
                            raise ValueError(f"Unclosed chord '[' in {ln!r}")
                        if not chord_entries:
                            raise ValueError(f"Empty chord '[]' in {ln!r}")
                        pos += 1  # consume ']'
                        outer_mult, pos = _parse_duration_multiplier(ln, pos)
                        outer_tie = False
                        if pos < n and ln[pos] == "-":
                            outer_tie = True
                            pos += 1
                        # Chord duration determined by first note's inner_mult * outer_mult
                        base_mult = chord_entries[0][3] * outer_mult
                    else:
                        midi_p, loct, _, pos = _parse_single_note_pitch(
                            ln, pos, vs.key_sig, vs.bar_state, vs.pending_barline_ties
                        )
                        acc_val = vs.bar_state.get(loct, vs.key_sig[loct[0]])
                        base_mult, pos = _parse_duration_multiplier(ln, pos)
                        outer_tie = False
                        if pos < n and ln[pos] == "-":
                            outer_tie = True
                            pos += 1
                        chord_entries.append((midi_p, loct, acc_val, Fraction(1, 1), outer_tie))

                    dur_whole = unit_frac * base_mult
                    if tuplet_rem > 0:
                        dur_whole *= tuplet_scale
                        tuplet_rem -= 1
                        if tuplet_rem == 0:
                            tuplet_scale = Fraction(1, 1)
                    if broken_next_factor is not None:
                        dur_whole *= broken_next_factor
                        broken_next_factor = None

                    sec_per_whole = 240.0 / vs.quarter_bpm
                    start_sec = vs.cur_sec
                    end_sec = start_sec + float(dur_whole) * sec_per_whole

                    present_pitches = {entry[0] for entry in chord_entries}
                    # Close any previously tied notes NOT continued in this chord
                    _flush_ties(vs, keep_pitches=present_pitches)
                    vs.pending_barline_ties.clear()

                    for midi_p, loct, acc_val, _, inner_tie in chord_entries:
                        is_tied = inner_tie or outer_tie
                        if midi_p in vs.active_ties:
                            # Continuation of a tied note!
                            op = vs.active_ties[midi_p]
                            op.end_sec = end_sec
                            op.letter_oct = loct
                            op.acc = acc_val
                            if not is_tied:
                                vs.active_ties.pop(midi_p)
                                if op.end_sec > op.start_sec + 1e-6:
                                    vs.notes.append(
                                        NoteEvent(onset=op.start_sec, offset=op.end_sec, pitch=midi_p)
                                    )
                        else:
                            if is_tied:
                                vs.active_ties[midi_p] = _OpenNote(
                                    pitch=midi_p,
                                    letter_oct=loct,
                                    acc=acc_val,
                                    start_sec=start_sec,
                                    end_sec=end_sec,
                                )
                            else:
                                if end_sec > start_sec + 1e-6:
                                    vs.notes.append(
                                        NoteEvent(onset=start_sec, offset=end_sec, pitch=midi_p)
                                    )

                    vs.cur_sec = end_sec
                    vs.bar_dur += dur_whole
                    vs.bar_has_events = True
                    last_event_dur_whole = dur_whole
                    total_music_events += 1
                    continue

                # Trailing tie `-` separated by whitespace (e.g. `C4 - C4`)
                if ch == "-":
                    # Tie the most recent note(s) ending at vs.cur_sec
                    for idx_n in range(len(vs.notes) - 1, -1, -1):
                        if abs(vs.notes[idx_n].offset - vs.cur_sec) < 1e-6:
                            last_n = vs.notes.pop(idx_n)
                            vs.active_ties[last_n.pitch] = _OpenNote(
                                pitch=last_n.pitch,
                                letter_oct=("C", 4),
                                acc=0,
                                start_sec=last_n.onset,
                                end_sec=last_n.offset,
                            )
                        else:
                            break
                    pos += 1
                    continue

                raise ValueError(
                    f"Unexpected character {ch!r} at position {pos} in music line: {ln!r}"
                )

        if not has_x:
            raise ValueError("Missing required X: reference number header.")
        if not has_k:
            raise ValueError("Missing required K: key header.")
        if total_music_events == 0:
            raise ValueError("ABC contains no notes or rests.")

        # Finalize trailing open ties and trailing bar (if no closing barline was written)
        total_bars = 0
        consistent_bars = 0
        merged_voices: dict[str, list[NoteEvent]] = {}
        raw_names: list[str] = []

        for vid in voice_order:
            vs = voice_states[vid]
            _flush_ties(vs)
            if vs.bar_has_events:
                vs.completed_bars.append((vs.bar_dur, Fraction(vs.meter[0], vs.meter[1])))
                vs.bar_dur = Fraction(0, 1)
                vs.bar_has_events = False

            for b_dur, m_dur in vs.completed_bars:
                total_bars += 1
                if abs(b_dur - m_dur) <= Fraction(1, 10000):
                    consistent_bars += 1

            raw_names.append(vs.raw_name)
            if vs.notes:
                merged_voices.setdefault(vs.canonical_name, []).extend(vs.notes)

        for v_name in merged_voices:
            merged_voices[v_name].sort(key=lambda n: (n.onset, n.pitch, n.offset))

        bar_consistency = (consistent_bars / total_bars) if total_bars > 0 else 0.0

        return ABCParseResult(
            valid=True,
            error=None,
            is_none_abstention=False,
            bpm=tune_bpm,
            meter=tune_meter,
            key=tune_key,
            voices=merged_voices,
            bar_consistency=bar_consistency,
            unit_length=_effective_unit_len(),
            total_bars=total_bars,
            consistent_bars=consistent_bars,
            raw_voice_names=tuple(raw_names),
        )
    except Exception as exc:
        return ABCParseResult(
            valid=False,
            error=str(exc),
            is_none_abstention=False,
            bpm=tune_bpm,
            meter=tune_meter if in_body else None,
            key=tune_key,
            voices={},
            bar_consistency=0.0,
        )


# ---------------------------------------------------------------------------
# PrettyMIDI Interop Helpers (Lazy Import)
# ---------------------------------------------------------------------------


def pretty_midi_to_voices(
    pm: Any,
    *,
    include_out_of_taxonomy: bool = False,
) -> tuple[dict[str, list[NoteEvent]], bool]:
    """Extract canonical pitched voices from a `pretty_midi.PrettyMIDI` object.

    Returns:
        `(voices_dict, has_out_of_taxonomy_pitched)` where `has_out_of_taxonomy_pitched`
        is True if any non-drum instrument had a GM program outside the 5 canonical
        pitched families (`8..23`, `52..55`, `80..127`).
    """
    voices: dict[str, list[NoteEvent]] = {}
    has_oot = False
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        if not inst.notes:
            continue
        canon = map_pitched_gm_program(int(inst.program), is_drum=False)
        if canon is None:
            has_oot = True
            if not include_out_of_taxonomy:
                continue
            canon = f"GM_{inst.program}"
        bucket = voices.setdefault(canon, [])
        for note in inst.notes:
            if note.end > note.start + 1e-5:
                bucket.append(
                    NoteEvent(
                        onset=float(note.start),
                        offset=float(note.end),
                        pitch=int(note.pitch),
                        velocity=int(getattr(note, "velocity", 80)),
                    )
                )

    for v in voices:
        voices[v].sort(key=lambda n: (n.onset, n.pitch, n.offset))
    return voices, has_oot


def voices_to_pretty_midi(
    voices: Mapping[str, Sequence[NoteEvent]],
    *,
    bpm: float = 120.0,
) -> Any:
    """Convert canonical per-voice `NoteEvent` dict into a `pretty_midi.PrettyMIDI`."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    for v_name in sorted(voices.keys(), key=canonical_voice_sort_key):
        notes = voices[v_name]
        if not notes:
            continue
        program = CANONICAL_VOICE_DEFAULT_GM.get(v_name, 0)
        inst = pretty_midi.Instrument(program=program, is_drum=False, name=v_name)
        for n in notes:
            inst.notes.append(
                pretty_midi.Note(
                    velocity=max(1, min(127, int(n.velocity))),
                    pitch=int(n.pitch),
                    start=float(n.onset),
                    end=float(max(n.offset, n.onset + 1e-4)),
                )
            )
        pm.instruments.append(inst)
    return pm
