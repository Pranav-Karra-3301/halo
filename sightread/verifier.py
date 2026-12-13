"""Zero-install pure-Python OMR verifier, parser (LMX, MusicXML, **kern/**ekern, ABC),
Note-Event F1 & Bar-Relative F1 scorer, score-clustered bootstrap CIs, and deterministic
Standard MIDI File (Format 1) writer with full tie-lengthening support.

Uses Python standard library ONLY so it runs inside any Halo container or judge
environment with zero pip installs.
"""

from __future__ import annotations

import random
import re
import statistics
import struct
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

TICKS_PER_QUARTER = 480  # divisible by 2,3,4,5,6,8,10,12,15,16,24,30,32,48,60

STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
FIFTHS_SHARP_ORDER = ["F", "C", "G", "D", "A", "E", "B"]
FIFTHS_FLAT_ORDER = ["B", "E", "A", "D", "G", "C", "F"]

_NON_PERCUSSION_CHANNELS = tuple(ch for ch in range(16) if ch != 9)


def key_fifths_to_alter_map(fifths: int) -> dict[str, int]:
    """Return {step: semitone_alter} for a circle-of-fifths key signature (-7..+7)."""
    m = dict.fromkeys("CDEFGAB", 0)
    if fifths > 0:
        for s in FIFTHS_SHARP_ORDER[: min(fifths, 7)]:
            m[s] = 1
    elif fifths < 0:
        for s in FIFTHS_FLAT_ORDER[: min(-fifths, 7)]:
            m[s] = -1
    return m


def kern_key_to_fifths(k_body: str) -> int:
    """Parse Humdrum *k[b-e-a-] body to circle-of-fifths integer."""
    if not k_body:
        return 0
    sharps = len(re.findall(r"[a-gA-G]#", k_body))
    flats = len(re.findall(r"[a-gA-G]-", k_body))
    if sharps and not flats:
        return sharps
    if flats and not sharps:
        return -flats
    return sharps - flats


def pitch_to_midi(step: str, alter: int, octave: int) -> int:
    """Convert (step 'C'..'B', alter -2..+2, octave) to MIDI pitch 0..127 (C4 = 60)."""
    return (octave + 1) * 12 + STEP_TO_SEMITONE[step.upper()] + alter


def clean_model_output(raw_text: str) -> str:
    """Strip Muse-Glimmer channel framing, special tokens, and markdown fences from raw model text."""
    s = raw_text or ""
    if "to=user<|message|>" in s:
        s = s.rsplit("to=user<|message|>", 1)[-1]
    elif "<|message|>" in s:
        s = s.rsplit("<|message|>", 1)[-1]
    for stop_tok in ("<|eot|>", "<|eom|>", "<|end_of_text|>"):
        if stop_tok in s:
            s = s.split(stop_tok, 1)[0]
    s = s.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        s = "\n".join(lines[1:-1]) if len(lines) >= 2 and lines[-1].strip().startswith("```") else "\n".join(lines[1:])
    return s.strip()


@dataclass(frozen=True)
class NoteEvent:
    onset_q: Fraction  # onset in quarter notes from system start
    duration_q: Fraction  # sounding duration in quarter notes
    pitch_midi: int  # 0..127
    staff: int = 1  # 1 = treble / upper, 2 = bass / lower (or spine index)
    voice: int = 1
    is_tied_cont: bool = False  # True if tied:stop (continuation of a tie)
    is_tied_start: bool = False  # True if tied:start (initiates or continues a tie chain)
    measure_idx: int = 0  # 0-based measure index within the system
    bar_onset_q: Fraction = Fraction(0)  # onset relative to start of measure_idx

    @property
    def onset_ticks(self) -> int:
        return int(round(float(self.onset_q * TICKS_PER_QUARTER)))

    @property
    def bar_onset_ticks(self) -> int:
        return int(round(float(self.bar_onset_q * TICKS_PER_QUARTER)))

    @property
    def duration_ticks(self) -> int:
        return max(1, int(round(float(self.duration_q * TICKS_PER_QUARTER))))


@dataclass(frozen=True)
class MeasureInfo:
    index: int
    start_q: Fraction
    duration_q: Fraction
    declared_time_sig: tuple[int, int] | None = None
    is_implicit: bool = False


@dataclass
class ParsedScore:
    fmt: str
    valid: bool
    strict_valid: bool = False
    events: list[NoteEvent] = field(default_factory=list)
    clefs: list[str] = field(default_factory=list)  # normalized e.g. ['G2', 'F4']
    key_fifths: int | None = None
    time_sig: tuple[int, int] | None = None  # first declared time signature, if any
    measures: list[MeasureInfo] = field(default_factory=list)
    measure_count: int = 0
    meter_checked_measures: int = 0
    meter_coverage: float = 0.0
    measure_valid_rate: float | None = None  # None when no measure has a declared meter
    errors: list[str] = field(default_factory=list)


def merge_tied_events(events: Iterable[NoteEvent]) -> list[NoteEvent]:
    """Merge tied continuations by extending the initiating note's duration.

    Handles 2-note and multi-note tie chains (`tied:start` -> `tied:stop`+`tied:start` -> `tied:stop`).
    A `tied:stop` at system start with no matching prior note (cross-system tie) is preserved as a
    sounding note rather than dropped.
    """
    ordered = sorted(events, key=lambda e: (e.onset_q, e.staff, e.voice, e.pitch_midi))
    out: list[NoteEvent] = []
    # Open tie chains indexed by (staff, pitch_midi) -> list of indices into `out`
    open_ties: dict[tuple[int, int], list[int]] = defaultdict(list)
    tol = Fraction(1, 32)  # ~15 ticks tolerance for tuplet quantization

    for ev in ordered:
        key = (ev.staff, ev.pitch_midi)
        merged_idx: int | None = None
        if ev.is_tied_cont and open_ties.get(key):
            # Prefer exact voice match whose end aligns with ev.onset_q, then any matching staff+pitch
            candidates = open_ties[key]
            best_pos: int | None = None
            for pos, out_idx in enumerate(candidates):
                prev = out[out_idx]
                end_q = prev.onset_q + prev.duration_q
                if abs(end_q - ev.onset_q) <= tol:
                    if prev.voice == ev.voice:
                        best_pos = pos
                        break
                    if best_pos is None:
                        best_pos = pos
            if best_pos is not None:
                merged_idx = candidates.pop(best_pos)
                prev = out[merged_idx]
                out[merged_idx] = NoteEvent(
                    onset_q=prev.onset_q,
                    duration_q=prev.duration_q + ev.duration_q,
                    pitch_midi=prev.pitch_midi,
                    staff=prev.staff,
                    voice=prev.voice,
                    is_tied_cont=prev.is_tied_cont,
                    is_tied_start=ev.is_tied_start,
                    measure_idx=prev.measure_idx,
                    bar_onset_q=prev.bar_onset_q,
                )
                if ev.is_tied_start:
                    open_ties[key].append(merged_idx)

        if merged_idx is None:
            new_idx = len(out)
            out.append(
                NoteEvent(
                    onset_q=ev.onset_q,
                    duration_q=ev.duration_q,
                    pitch_midi=ev.pitch_midi,
                    staff=ev.staff,
                    voice=ev.voice,
                    is_tied_cont=False,
                    is_tied_start=ev.is_tied_start,
                    measure_idx=ev.measure_idx,
                    bar_onset_q=ev.bar_onset_q,
                )
            )
            if ev.is_tied_start:
                open_ties[key].append(new_idx)

    return sorted(out, key=lambda e: (e.onset_q, e.pitch_midi, e.staff))


def _compute_measure_validity(measures: list[MeasureInfo]) -> tuple[int, float, float | None]:
    """Compute (meter_checked_count, meter_coverage, measure_valid_rate_or_None) per bar."""
    non_implicit = [m for m in measures if not m.is_implicit and m.duration_q > 0]
    checked = [m for m in non_implicit if m.declared_time_sig is not None and m.declared_time_sig[1] > 0]
    coverage = (len(checked) / len(non_implicit)) if non_implicit else 0.0
    if not checked:
        return 0, round(coverage, 4), None
    good = 0
    for m in checked:
        assert m.declared_time_sig is not None
        expected_q = Fraction(m.declared_time_sig[0] * 4, m.declared_time_sig[1])
        if m.duration_q == expected_q:
            good += 1
    return len(checked), round(coverage, 4), round(good / len(checked), 4)


# =============================================================================
# 1. **kern / **ekern_1.0 PARSER
# =============================================================================


def normalize_ekern(text: str) -> str:
    """Convert **ekern_1.0 / **ekern (with middle dots '·' or '@') into standard **kern."""
    s = clean_model_output(text)
    s = s.replace("·", "").replace("@", "")
    s = re.sub(r"\*\*ekern(?:_[0-9.]+)?", "**kern", s)
    return s.strip()


def _parse_kern_duration(dur_str: str) -> Fraction | None:
    """Parse Humdrum reciprocal duration (e.g. '4', '8.', '16', '24', '0', '00') into quarter notes."""
    if not dur_str:
        return None
    dots = dur_str.count(".")
    base_str = dur_str.replace(".", "")
    if not base_str.isdigit():
        return None
    if base_str == "00":
        q = Fraction(16, 1)
    elif base_str == "0":
        q = Fraction(8, 1)
    else:
        val = int(base_str)
        if val <= 0:
            return None
        q = Fraction(4, val)
    add = q
    for _ in range(dots):
        add /= 2
        q += add
    return q


def _parse_kern_pitch(pitch_letters: str, acc: str) -> int | None:
    """Convert Humdrum pitch letters (e.g. 'C'=C3, 'c'=C4, 'cc'=C5, 'GG'=G1) + accidental to MIDI."""
    if not pitch_letters:
        return None
    ch = pitch_letters[0]
    if not all(c == ch for c in pitch_letters):
        return None
    n = len(pitch_letters)
    octave = (3 + n) if ch.islower() else (4 - n)
    alter = 0
    if acc:
        if "#" in acc:
            alter = acc.count("#")
        elif "-" in acc:
            alter = -acc.count("-")
        elif acc == "n":
            alter = 0
    return pitch_to_midi(ch.upper(), alter, octave)


def parse_kern(raw_text: str) -> ParsedScore:
    """Parse **kern or **ekern_1.0 into canonical NoteEvents + metadata."""
    text = normalize_ekern(raw_text)
    if not text:
        return ParsedScore(fmt="kern", valid=False, strict_valid=False, errors=["empty input"])

    lines = [ln.rstrip("\r") for ln in text.splitlines() if ln.strip()]
    events: list[NoteEvent] = []
    clefs: list[str] = []
    key_fifths: int | None = None
    first_time_sig: tuple[int, int] | None = None
    active_time_sig: tuple[int, int] | None = None
    errors: list[str] = []

    spine_times: list[Fraction] = []
    spine_staffs: list[int] = []
    measure_start_time = Fraction(0)
    measures: list[MeasureInfo] = []
    cur_measure_idx = 0
    seen_header = False

    for line_no, line in enumerate(lines, 1):
        if line.startswith("!"):
            continue
        fields = line.split("\t")
        if not spine_times:
            if any(f.startswith("**") for f in fields):
                seen_header = True
                spine_times = [Fraction(0)] * len(fields)
                spine_staffs = [len(fields) - i for i in range(len(fields))]
                continue
            spine_times = [Fraction(0)] * len(fields)
            spine_staffs = [len(fields) - i for i in range(len(fields))]

        if all(f.startswith("=") for f in fields):
            cur_max = max(spine_times) if spine_times else Fraction(0)
            dur = cur_max - measure_start_time
            if dur > 0:
                measures.append(
                    MeasureInfo(
                        index=cur_measure_idx,
                        start_q=measure_start_time,
                        duration_q=dur,
                        declared_time_sig=active_time_sig,
                    )
                )
                cur_measure_idx += 1
            spine_times = [cur_max] * len(spine_times)
            measure_start_time = cur_max
            continue

        if all(f.startswith("*") for f in fields):
            for f in fields:
                m_clef = re.match(r"^\*clef([A-G][1-5])", f)
                if m_clef:
                    c = m_clef.group(1)
                    if c not in clefs:
                        clefs.append(c)
                m_key = re.match(r"^\*k\[([^\]]*)\]", f)
                if m_key and key_fifths is None:
                    key_fifths = kern_key_to_fifths(m_key.group(1))
                m_meter = re.match(r"^\*M(\d+)/(\d+)", f)
                if m_meter:
                    ts = (int(m_meter.group(1)), int(m_meter.group(2)))
                    if ts[1] > 0:
                        active_time_sig = ts
                        if first_time_sig is None:
                            first_time_sig = ts

            if any(f in ("*^", "*v", "*-", "*x") for f in fields):
                new_times: list[Fraction] = []
                new_staffs: list[int] = []
                i = 0
                while i < len(fields) and i < len(spine_times):
                    tok = fields[i]
                    t = spine_times[i]
                    st = spine_staffs[i]
                    if tok == "*^":
                        new_times.extend([t, t])
                        new_staffs.extend([st, st])
                        i += 1
                    elif tok == "*-":
                        i += 1
                    elif tok == "*v":
                        merged_t = t
                        j = i + 1
                        while j < len(fields) and j < len(spine_times) and fields[j] == "*v":
                            merged_t = max(merged_t, spine_times[j])
                            j += 1
                        new_times.append(merged_t)
                        new_staffs.append(st)
                        i = j
                    elif tok == "*x" and i + 1 < len(fields) and i + 1 < len(spine_times) and fields[i + 1] == "*x":
                        new_times.extend([spine_times[i + 1], spine_times[i]])
                        new_staffs.extend([spine_staffs[i + 1], spine_staffs[i]])
                        i += 2
                    else:
                        new_times.append(t)
                        new_staffs.append(st)
                        i += 1
                spine_times = new_times
                spine_staffs = new_staffs
            continue

        if len(fields) != len(spine_times):
            errors.append(f"line {line_no}: expected {len(spine_times)} spines, got {len(fields)}")
            while len(spine_times) < len(fields):
                spine_times.append(max(spine_times) if spine_times else Fraction(0))
                spine_staffs.append(1)

        active_indices = [idx for idx, f in enumerate(fields) if f != "." and f != ""]
        if not active_indices:
            continue
        for idx in active_indices:
            token = fields[idx].strip()
            subtokens = token.split(" ")
            onset = spine_times[idx]
            spine_dur: Fraction | None = None
            for sub in subtokens:
                if not sub or sub == ".":
                    continue
                if "q" in sub or "Q" in sub:
                    continue
                is_tie_start = ("[" in sub) or ("_" in sub)
                is_tie_cont = ("]" in sub) or ("_" in sub)
                cleaned = re.sub(r"[\[\]\(\)\{\}LJKSks/\\~';^`<>xyXY&%$z]", "", sub)
                m_dur = re.match(r"^(\d+\.*)(.*)$", cleaned)
                if not m_dur:
                    errors.append(f"line {line_no}: unparsed subtoken {sub!r}")
                    continue
                dur_q = _parse_kern_duration(m_dur.group(1))
                rest_body = m_dur.group(2)
                if dur_q is None:
                    errors.append(f"line {line_no}: bad duration {m_dur.group(1)!r}")
                    continue
                if spine_dur is None:
                    spine_dur = dur_q
                if "r" in rest_body:
                    continue
                m_pitch = re.match(r"^([a-gA-G]+)(#+|-+|n)?", rest_body)
                if not m_pitch:
                    errors.append(f"line {line_no}: bad pitch {rest_body!r} in {sub!r}")
                    continue
                midi = _parse_kern_pitch(m_pitch.group(1), m_pitch.group(2) or "")
                if midi is not None and 0 <= midi <= 127:
                    events.append(
                        NoteEvent(
                            onset_q=onset,
                            duration_q=dur_q,
                            pitch_midi=midi,
                            staff=spine_staffs[idx],
                            voice=idx + 1,
                            is_tied_cont=is_tie_cont,
                            is_tied_start=is_tie_start,
                            measure_idx=cur_measure_idx,
                            bar_onset_q=max(Fraction(0), onset - measure_start_time),
                        )
                    )
            if spine_dur is not None:
                spine_times[idx] = onset + spine_dur

    if spine_times:
        cur_max = max(spine_times)
        if cur_max > measure_start_time:
            measures.append(
                MeasureInfo(
                    index=cur_measure_idx,
                    start_q=measure_start_time,
                    duration_q=cur_max - measure_start_time,
                    declared_time_sig=active_time_sig,
                )
            )

    checked, coverage, valid_rate = _compute_measure_validity(measures)
    is_valid = len(events) > 0 and (seen_header or len(errors) <= max(2, len(events) // 10))
    strict_valid = len(events) > 0 and seen_header and len(errors) == 0
    return ParsedScore(
        fmt="kern",
        valid=is_valid,
        strict_valid=strict_valid,
        events=sorted(events, key=lambda e: (e.onset_q, e.pitch_midi, e.staff)),
        clefs=clefs,
        key_fifths=key_fifths,
        time_sig=first_time_sig,
        measures=measures,
        measure_count=len(measures),
        meter_checked_measures=checked,
        meter_coverage=coverage,
        measure_valid_rate=valid_rate,
        errors=errors,
    )


# =============================================================================
# 2. LMX (Linearized MusicXML) PARSER — Hardened Strict + Tolerant
# =============================================================================

_LMX_DUR_MAP: dict[str, Fraction] = {
    "maxima": Fraction(32, 1),
    "long": Fraction(16, 1),
    "breve": Fraction(8, 1),
    "whole": Fraction(4, 1),
    "half": Fraction(2, 1),
    "quarter": Fraction(1, 1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
    "256th": Fraction(1, 64),
    "512th": Fraction(1, 128),
    "1024th": Fraction(1, 256),
}

_LMX_PITCH_RE = re.compile(r"^([A-G])(\d)$")
_LMX_INLINE_ACC_PITCH_RE = re.compile(r"^([A-G])(##|#|bb|b)(\d)$")
_LMX_TUPLET_RE = re.compile(r"^(\d+)in(\d+)$")
_LMX_ACC_MAP = {
    "sharp": 1,
    "flat": -1,
    "natural": 0,
    "double-sharp": 2,
    "sharp-sharp": 2,
    "flat-flat": -2,
    "double-flat": -2,
    "natural-sharp": 1,
    "natural-flat": -1,
    "quarter-sharp": 1,
    "quarter-flat": -1,
}

# Exact allowlist of valid OLiMPiC / GrandStaff LMX note & structural modifiers.
# Tokens outside this allowlist are recorded in `errors` (no silent junk swallowing!).
_LMX_VALID_EXACT_MODIFIERS = frozenset(
    {
        "dot",
        "rest:measure",
        "fermata",
        "arpeggiate",
        "staccato",
        "accent",
        "strong-accent",
        "tenuto",
        "marcato",
        "trill",
        "trill-mark",
        "turn",
        "mordent",
        "inverted-mordent",
        "breath-mark",
        "caesura",
        "cue",
        "implicit",
        "measure:implicit",
        "print-object:no",
        "grace:slash",
    }
)

_LMX_VALID_PREFIX_MODIFIERS = (
    "voice:",
    "staff:",
    "stem:",
    "beam:",
    "slur:",
    "tied:",
    "tuplet:",
    "tremolo:",
    "fermata:",
    "arpeggiate:",
    "barline:",
    "bar-style:",
    "repeat:",
    "ending:",
    "direction:",
    "wedge:",
    "pedal:",
    "octave-shift:",
    "dynamics:",
    "print-object:",
    "notehead:",
    "grace:",
    "articulation:",
    "ornament:",
    "ottava:",
)


def _is_valid_lmx_modifier(tok: str) -> bool:
    return tok in _LMX_VALID_EXACT_MODIFIERS or tok.startswith(_LMX_VALID_PREFIX_MODIFIERS)


def _normalize_inline_accidental_tokens(tokens: list[str]) -> list[str]:
    """Optional diagnostic helper: expand inline pitch spellings like 'A#4' -> ['A4', 'sharp']."""
    acc_name = {"#": "sharp", "##": "double-sharp", "b": "flat", "bb": "flat-flat"}
    out: list[str] = []
    for tok in tokens:
        m = _LMX_INLINE_ACC_PITCH_RE.match(tok)
        if m:
            out.append(f"{m.group(1)}{m.group(3)}")
            out.append(acc_name[m.group(2)])
        else:
            out.append(tok)
    return out


def parse_lmx(raw_text: str, *, normalize_inline_accidentals: bool = False) -> ParsedScore:
    """Parse OLiMPiC / GrandStaff Linearized MusicXML (LMX) into canonical NoteEvents + metadata."""
    s = clean_model_output(raw_text)
    tokens = s.split()
    if normalize_inline_accidentals:
        tokens = _normalize_inline_accidental_tokens(tokens)
    if not tokens:
        return ParsedScore(fmt="lmx", valid=False, strict_valid=False, errors=["empty input"])

    events: list[NoteEvent] = []
    clefs: list[str] = []
    key_fifths: int | None = None
    first_time_sig: tuple[int, int] | None = None
    active_time_sig: tuple[int, int] | None = None
    errors: list[str] = []

    cur_fifths = 0
    cur_time = Fraction(0)
    measure_start = Fraction(0)
    measure_max_time = Fraction(0)
    measures: list[MeasureInfo] = []
    measure_count = 0
    cur_measure_implicit = False
    # Measure duration history (used as fallback for undeclared-meter rest:measure)
    prev_measure_durs: list[Fraction] = []

    meas_acc: dict[tuple[int, str, int], int] = {}
    cur_voice = 1
    cur_staff = 1
    last_onset = Fraction(0)
    active_tie_acc: dict[tuple[int, int, str, int], int] = {}

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok in ("measure", "measure:implicit"):
            if measure_count > 0:
                m_end = max(measure_max_time, cur_time)
                m_dur = m_end - measure_start
                measures.append(
                    MeasureInfo(
                        index=measure_count - 1,
                        start_q=measure_start,
                        duration_q=m_dur,
                        declared_time_sig=active_time_sig,
                        is_implicit=cur_measure_implicit,
                    )
                )
                if m_dur > 0:
                    prev_measure_durs.append(m_dur)
                measure_start = m_end
                cur_time = m_end
                measure_max_time = m_end
            measure_count += 1
            cur_measure_implicit = tok == "measure:implicit"
            meas_acc = {}
            i += 1
            if i < n and tokens[i] == "implicit":
                cur_measure_implicit = True
                i += 1
            continue

        if tok.startswith("key:fifths:"):
            try:
                cur_fifths = int(tok.split(":")[2])
                if key_fifths is None:
                    key_fifths = cur_fifths
            except Exception:
                errors.append(f"bad key token {tok!r} at pos {i}")
            i += 1
            continue

        if tok == "time":
            i += 1
            b: int | None = None
            bt: int | None = None
            while i < n and (
                tokens[i].startswith("beats:")
                or tokens[i].startswith("beat-type:")
                or tokens[i].startswith("symbol:")
            ):
                if tokens[i].startswith("beats:"):
                    try:
                        b = int(tokens[i].split(":")[1])
                    except Exception:
                        errors.append(f"bad beats token {tokens[i]!r} at pos {i}")
                elif tokens[i].startswith("beat-type:"):
                    try:
                        bt = int(tokens[i].split(":")[1])
                    except Exception:
                        errors.append(f"bad beat-type token {tokens[i]!r} at pos {i}")
                elif tokens[i] == "symbol:common":
                    b, bt = 4, 4
                elif tokens[i] == "symbol:cut":
                    b, bt = 2, 2
                i += 1
            if b is not None and bt is not None and b > 0 and bt > 0:
                active_time_sig = (b, bt)
                if first_time_sig is None:
                    first_time_sig = active_time_sig
            else:
                errors.append(f"incomplete time signature at pos {i}")
            continue

        if tok.startswith("clef:"):
            c = tok.split(":", 1)[1]
            if c and c not in clefs:
                clefs.append(c)
            i += 1
            if i < n and tokens[i].startswith("staff:"):
                try:
                    cur_staff = int(tokens[i].split(":")[1])
                except Exception:
                    errors.append(f"bad staff token {tokens[i]!r} at pos {i}")
                i += 1
            continue

        if tok in ("backup", "forward"):
            direction = -1 if tok == "backup" else 1
            i += 1
            if i < n and tokens[i] in _LMX_DUR_MAP:
                dur = _LMX_DUR_MAP[tokens[i]]
                i += 1
                dots = 0
                while i < n and tokens[i] == "dot":
                    dots += 1
                    i += 1
                add = dur
                for _ in range(dots):
                    add /= 2
                    dur += add
                if i < n and _LMX_TUPLET_RE.match(tokens[i]):
                    m_t = _LMX_TUPLET_RE.match(tokens[i])
                    if m_t and int(m_t.group(1)) > 0:
                        dur = dur * Fraction(int(m_t.group(2)), int(m_t.group(1)))
                    i += 1
                cur_time = max(measure_start, cur_time + direction * dur)
                measure_max_time = max(measure_max_time, cur_time)
            else:
                errors.append(f"{tok} missing duration at pos {i}")
            continue

        # Note / Chord / Rest / Grace prefix modifiers (can appear in any order, e.g.
        # `grace grace:slash chord D5 eighth` or `print-object:no rest ...`)
        is_chord = False
        is_grace = False
        consumed_prefix = False
        while i < n and (
            tokens[i] in ("chord", "grace", "grace:slash", "print-object:no")
            or tokens[i].startswith("grace:")
        ):
            ptok = tokens[i]
            if ptok == "chord":
                is_chord = True
            elif ptok == "grace" or ptok.startswith("grace:"):
                is_grace = True
            consumed_prefix = True
            i += 1

        if i >= n:
            break
        tok = tokens[i]

        is_rest = tok in ("rest", "rest:measure")
        m_pitch = _LMX_PITCH_RE.match(tok) if not is_rest else None

        if is_rest or m_pitch:
            step = m_pitch.group(1) if m_pitch else None
            octave = int(m_pitch.group(2)) if m_pitch else None
            is_measure_rest = tok == "rest:measure"
            i += 1

            dur_q: Fraction | None = None
            dots = 0
            tuplet_ratio = Fraction(1, 1)
            explicit_acc: int | None = None
            is_tied_stop = False
            is_tied_start = False

            while i < n:
                at = tokens[i]
                if (
                    at in ("measure", "measure:implicit", "time", "backup", "forward", "chord", "grace", "rest", "print-object:no")
                    or at.startswith("key:fifths:")
                    or at.startswith("clef:")
                    or at.startswith("grace:")
                    or _LMX_PITCH_RE.match(at)
                ):
                    break
                if at == "rest:measure":
                    is_measure_rest = True
                elif at in _LMX_DUR_MAP:
                    dur_q = _LMX_DUR_MAP[at]
                elif at == "dot":
                    dots += 1
                elif _LMX_TUPLET_RE.match(at):
                    m_t = _LMX_TUPLET_RE.match(at)
                    if m_t and int(m_t.group(1)) > 0:
                        tuplet_ratio = Fraction(int(m_t.group(2)), int(m_t.group(1)))
                elif at in _LMX_ACC_MAP:
                    explicit_acc = _LMX_ACC_MAP[at]
                elif at.startswith("voice:"):
                    try:
                        cur_voice = int(at.split(":")[1])
                    except Exception:
                        errors.append(f"bad voice token {at!r} at pos {i}")
                elif at.startswith("staff:"):
                    try:
                        cur_staff = int(at.split(":")[1])
                    except Exception:
                        errors.append(f"bad staff token {at!r} at pos {i}")
                elif at == "tied:stop":
                    is_tied_stop = True
                elif at == "tied:start":
                    is_tied_start = True
                elif not _is_valid_lmx_modifier(at):
                    # Strict syntax tracking: do NOT silently swallow invalid tokens inside note attrs!
                    errors.append(f"unrecognized attr token {at!r} at pos {i}")
                i += 1

            if is_measure_rest and dur_q is None:
                # 1. Prefer immediately following consecutive `backup` tokens (exact in OLiMPiC LMX)
                inferred = Fraction(0)
                k = i
                while k + 1 < n and tokens[k] == "backup" and tokens[k + 1] in _LMX_DUR_MAP:
                    bd = _LMX_DUR_MAP[tokens[k + 1]]
                    k += 2
                    b_dots = 0
                    while k < n and tokens[k] == "dot":
                        b_dots += 1
                        k += 1
                    add_b = bd
                    for _ in range(b_dots):
                        add_b /= 2
                        bd += add_b
                    if k < n and _LMX_TUPLET_RE.match(tokens[k]):
                        m_bt = _LMX_TUPLET_RE.match(tokens[k])
                        if m_bt and int(m_bt.group(1)) > 0:
                            bd = bd * Fraction(int(m_bt.group(2)), int(m_bt.group(1)))
                        k += 1
                    inferred += bd
                if inferred > 0:
                    dur_q = inferred
                elif active_time_sig is not None:
                    dur_q = Fraction(active_time_sig[0] * 4, active_time_sig[1])
                elif measure_max_time > measure_start:
                    # Another voice already defined this measure's duration
                    dur_q = measure_max_time - measure_start
                elif prev_measure_durs:
                    # Infer from modal duration of previous measures in the same system
                    dur_q = Counter(prev_measure_durs).most_common(1)[0][0]
                else:
                    # Final fallback only if zero meter/backup/bar cues exist
                    dur_q = Fraction(4, 1)
            elif dur_q is None:
                if not is_grace:
                    errors.append(f"missing duration on {'rest' if is_rest else f'{step}{octave}'} at pos {i}")
                dur_q = Fraction(0) if is_grace else Fraction(1, 4)
            else:
                add = dur_q
                for _ in range(dots):
                    add /= 2
                    dur_q += add
                dur_q = dur_q * tuplet_ratio

            if is_grace:
                continue

            if is_chord:
                onset = last_onset
            else:
                onset = cur_time
                last_onset = onset
                cur_time += dur_q
                measure_max_time = max(measure_max_time, cur_time)

            if not is_rest and step is not None and octave is not None:
                key_map = key_fifths_to_alter_map(cur_fifths)
                if explicit_acc is not None:
                    alter = explicit_acc
                    meas_acc[(cur_staff, step, octave)] = alter
                elif is_tied_stop and (cur_staff, cur_voice, step, octave) in active_tie_acc:
                    # Standard notation: tied accidental persists across barline on the tied continuation
                    alter = active_tie_acc[(cur_staff, cur_voice, step, octave)]
                elif is_tied_stop and (cur_staff, -1, step, octave) in active_tie_acc:
                    alter = active_tie_acc[(cur_staff, -1, step, octave)]
                elif (cur_staff, step, octave) in meas_acc:
                    alter = meas_acc[(cur_staff, step, octave)]
                else:
                    alter = key_map[step]

                if is_tied_start:
                    active_tie_acc[(cur_staff, cur_voice, step, octave)] = alter
                    active_tie_acc[(cur_staff, -1, step, octave)] = alter
                elif is_tied_stop:
                    active_tie_acc.pop((cur_staff, cur_voice, step, octave), None)
                    active_tie_acc.pop((cur_staff, -1, step, octave), None)

                midi = pitch_to_midi(step, alter, octave)
                if 0 <= midi <= 127:
                    events.append(
                        NoteEvent(
                            onset_q=onset,
                            duration_q=dur_q,
                            pitch_midi=midi,
                            staff=cur_staff,
                            voice=cur_voice,
                            is_tied_cont=is_tied_stop,
                            is_tied_start=is_tied_start,
                            measure_idx=max(0, measure_count - 1),
                            bar_onset_q=max(Fraction(0), onset - measure_start),
                        )
                    )
            continue

        if not consumed_prefix and _is_valid_lmx_modifier(tok):
            if tok.startswith("staff:"):
                try:
                    cur_staff = int(tok.split(":")[1])
                except Exception:
                    errors.append(f"bad staff token {tok!r} at pos {i}")
            elif tok.startswith("voice:"):
                try:
                    cur_voice = int(tok.split(":")[1])
                except Exception:
                    errors.append(f"bad voice token {tok!r} at pos {i}")
            i += 1
            continue

        errors.append(f"unrecognized token {tok!r} at pos {i}")
        i += 1

    if measure_count > 0:
        m_end = max(measure_max_time, cur_time)
        if m_end > measure_start or not measures:
            measures.append(
                MeasureInfo(
                    index=measure_count - 1,
                    start_q=measure_start,
                    duration_q=max(Fraction(0), m_end - measure_start),
                    declared_time_sig=active_time_sig,
                    is_implicit=cur_measure_implicit,
                )
            )

    checked, coverage, valid_rate = _compute_measure_validity(measures)
    is_valid = len(events) > 0 and measure_count > 0 and len(errors) <= max(2, len(tokens) // 20)
    strict_valid = len(events) > 0 and measure_count > 0 and len(errors) == 0
    return ParsedScore(
        fmt="lmx",
        valid=is_valid,
        strict_valid=strict_valid,
        events=sorted(events, key=lambda e: (e.onset_q, e.pitch_midi, e.staff)),
        clefs=clefs,
        key_fifths=key_fifths,
        time_sig=first_time_sig,
        measures=measures,
        measure_count=measure_count,
        meter_checked_measures=checked,
        meter_coverage=coverage,
        measure_valid_rate=valid_rate,
        errors=errors,
    )


# =============================================================================
# 3. MusicXML PARSER (pure stdlib xml.etree.ElementTree — GT parity & Base eval!)
# =============================================================================


def parse_musicxml(xml_str: str) -> ParsedScore:
    """Parse MusicXML score-partwise into canonical NoteEvents using pure stdlib XML."""
    s = clean_model_output(xml_str)
    # Extract XML payload if surrounded by brief prose
    if "<score-partwise" in s and not s.lstrip().startswith("<"):
        start = s.find("<?xml")
        if start == -1:
            start = s.find("<score-partwise")
        end = s.rfind("</score-partwise>")
        if start != -1 and end != -1:
            s = s[start : end + len("</score-partwise>")]
    try:
        root = ET.fromstring(s)
    except Exception as e:
        return ParsedScore(fmt="musicxml", valid=False, strict_valid=False, errors=[f"xml parse error: {e}"])

    events: list[NoteEvent] = []
    clefs: list[str] = []
    key_fifths: int | None = None
    first_time_sig: tuple[int, int] | None = None
    active_time_sig: tuple[int, int] | None = None
    measures: list[MeasureInfo] = []
    measure_count = 0

    for part in root.findall(".//part"):
        divisions = 1
        measure_start = Fraction(0)
        for m_idx, meas in enumerate(part.findall("measure")):
            measure_count += 1
            is_implicit = meas.attrib.get("implicit", "").lower() == "yes"
            cur_time = measure_start
            max_time = measure_start
            last_onset = measure_start
            for child in meas:
                tag = child.tag
                if tag == "attributes":
                    div_el = child.find("divisions")
                    if div_el is not None and div_el.text:
                        divisions = max(1, int(div_el.text))
                    key_el = child.find("key/fifths")
                    if key_el is not None and key_el.text and key_fifths is None:
                        key_fifths = int(key_el.text)
                    beats_el = child.find("time/beats")
                    bt_el = child.find("time/beat-type")
                    if beats_el is not None and bt_el is not None:
                        try:
                            b_val, bt_val = int(beats_el.text or "0"), int(bt_el.text or "0")
                            if b_val > 0 and bt_val > 0:
                                active_time_sig = (b_val, bt_val)
                                if first_time_sig is None:
                                    first_time_sig = active_time_sig
                        except Exception:
                            pass
                    for clef_el in child.findall("clef"):
                        sign = clef_el.findtext("sign", "")
                        line = clef_el.findtext("line", "")
                        c = f"{sign}{line}"
                        if c and c not in clefs:
                            clefs.append(c)
                elif tag == "backup":
                    dur_txt = child.findtext("duration", "0")
                    cur_time = max(measure_start, cur_time - Fraction(int(dur_txt), divisions))
                elif tag == "forward":
                    dur_txt = child.findtext("duration", "0")
                    cur_time += Fraction(int(dur_txt), divisions)
                    max_time = max(max_time, cur_time)
                elif tag == "note":
                    if child.find("grace") is not None:
                        continue
                    is_chord = child.find("chord") is not None
                    is_rest = child.find("rest") is not None
                    dur_txt = child.findtext("duration", "0")
                    dur_q = Fraction(int(dur_txt), divisions)
                    if is_chord:
                        onset = last_onset
                    else:
                        onset = cur_time
                        last_onset = onset
                        cur_time += dur_q
                        max_time = max(max_time, cur_time)
                    if not is_rest:
                        pitch_el = child.find("pitch")
                        if pitch_el is not None:
                            step = pitch_el.findtext("step", "C")
                            alter = int(round(float(pitch_el.findtext("alter", "0"))))
                            octave = int(pitch_el.findtext("octave", "4"))
                            staff = int(child.findtext("staff", "1"))
                            voice = int(child.findtext("voice", "1"))
                            ties = [t.attrib.get("type") for t in child.findall("tie")]
                            midi = pitch_to_midi(step, alter, octave)
                            if 0 <= midi <= 127:
                                events.append(
                                    NoteEvent(
                                        onset_q=onset,
                                        duration_q=dur_q,
                                        pitch_midi=midi,
                                        staff=staff,
                                        voice=voice,
                                        is_tied_cont=("stop" in ties),
                                        is_tied_start=("start" in ties),
                                        measure_idx=m_idx,
                                        bar_onset_q=max(Fraction(0), onset - measure_start),
                                    )
                                )
            measures.append(
                MeasureInfo(
                    index=m_idx,
                    start_q=measure_start,
                    duration_q=max_time - measure_start,
                    declared_time_sig=active_time_sig,
                    is_implicit=is_implicit,
                )
            )
            measure_start = max_time
        break  # single piano part

    checked, coverage, valid_rate = _compute_measure_validity(measures)
    ok = len(events) > 0
    return ParsedScore(
        fmt="musicxml",
        valid=ok,
        strict_valid=ok,
        events=sorted(events, key=lambda e: (e.onset_q, e.pitch_midi, e.staff)),
        clefs=clefs,
        key_fifths=key_fifths,
        time_sig=first_time_sig,
        measures=measures,
        measure_count=measure_count,
        meter_checked_measures=checked,
        meter_coverage=coverage,
        measure_valid_rate=valid_rate,
    )


# =============================================================================
# 4. ABC NOTATION PARSER (pure Python, supports multi-voice piano V:1/V:2)
# =============================================================================

_ABC_KEY_FIFTHS = {
    "C": 0, "Am": 0, "G": 1, "Em": 1, "D": 2, "Bm": 2, "A": 3, "F#m": 3,
    "E": 4, "C#m": 4, "B": 5, "G#m": 5, "F#": 6, "D#m": 6, "C#": 7, "A#m": 7,
    "F": -1, "Dm": -1, "Bb": -2, "Gm": -2, "Eb": -3, "Cm": -3, "Ab": -4, "Fm": -4,
    "Db": -5, "Bbm": -5, "Gb": -6, "Ebm": -6, "Cb": -7, "Abm": -7,
}


def parse_abc(raw_text: str) -> ParsedScore:
    """Parse standard ABC notation (including multi-voice V:1/V:2) into NoteEvents."""
    s = clean_model_output(raw_text)
    if not s:
        return ParsedScore(fmt="abc", valid=False, strict_valid=False, errors=["empty"])

    unit_len = Fraction(1, 2)
    time_sig: tuple[int, int] | None = None
    key_fifths: int | None = None
    clefs: list[str] = []
    cur_fifths = 0
    cur_voice = 1
    voice_time: dict[int, Fraction] = {1: Fraction(0)}
    voice_bar_idx: dict[int, int] = {1: 0}
    voice_bar_start: dict[int, Fraction] = {1: Fraction(0)}
    events: list[NoteEvent] = []
    voice_bar_durs: dict[int, list[Fraction]] = defaultdict(list)

    for line in s.splitlines():
        line = line.split("%", 1)[0].strip()
        if not line:
            continue
        if len(line) >= 2 and line[1] == ":" and line[0].isalpha():
            hdr, val = line[0], line[2:].strip()
            if hdr == "M":
                if val == "C":
                    time_sig = (4, 4)
                elif val == "C|":
                    time_sig = (2, 2)
                elif "/" in val:
                    p = val.split("/")
                    try:
                        b, bt = int(p[0]), int(p[1])
                        if b > 0 and bt > 0:
                            time_sig = (b, bt)
                    except Exception:
                        pass
            elif hdr == "L" and "/" in val:
                p = val.split("/")
                try:
                    num, den = int(p[0]), int(p[1])
                    if num > 0 and den > 0:
                        unit_len = Fraction(4 * num, den)
                except Exception:
                    pass
            elif hdr == "K":
                tok = val.split()[0] if val.split() else "C"
                cur_fifths = _ABC_KEY_FIFTHS.get(tok, 0)
                if key_fifths is None:
                    key_fifths = cur_fifths
                if "bass" in val.lower() and "F4" not in clefs:
                    clefs.append("F4")
                elif "treble" in val.lower() and "G2" not in clefs:
                    clefs.append("G2")
            elif hdr == "V":
                m_v = re.match(r"(\d+)", val)
                if m_v:
                    cur_voice = int(m_v.group(1))
                    voice_time.setdefault(cur_voice, Fraction(0))
                    voice_bar_idx.setdefault(cur_voice, 0)
                    voice_bar_start.setdefault(cur_voice, Fraction(0))
                if "bass" in val.lower() and "F4" not in clefs:
                    clefs.append("F4")
                elif "treble" in val.lower() and "G2" not in clefs:
                    clefs.append("G2")
            continue

        meas_acc: dict[tuple[str, int], int] = {}
        key_map = key_fifths_to_alter_map(cur_fifths)
        i = 0
        line_len = len(line)
        while i < line_len:
            ch = line[i]
            if ch in " \t":
                i += 1
                continue
            if ch == "|":
                bar_dur = voice_time[cur_voice] - voice_bar_start[cur_voice]
                if bar_dur > 0:
                    voice_bar_durs[cur_voice].append(bar_dur)
                    voice_bar_idx[cur_voice] += 1
                    voice_bar_start[cur_voice] = voice_time[cur_voice]
                meas_acc = {}
                while i < line_len and line[i] in "|:[]12":
                    i += 1
                continue
            if ch == "[":
                if i + 2 < line_len and line[i + 2] == ":":
                    end = line.find("]", i)
                    i = end + 1 if end != -1 else line_len
                    continue
                end = line.find("]", i)
                if end == -1:
                    i += 1
                    continue
                chord_body = line[i + 1 : end]
                i = end + 1
                m_d = re.match(r"^(\d+)?(?:/(\d*))?", line[i:])
                dur_mult = Fraction(1, 1)
                if m_d and m_d.group(0):
                    num = int(m_d.group(1)) if m_d.group(1) else 1
                    den = (int(m_d.group(2)) if m_d.group(2) else 2) if "/" in m_d.group(0) else 1
                    dur_mult = Fraction(num, max(1, den))
                    i += len(m_d.group(0))
                onset = voice_time[cur_voice]
                bar_on = max(Fraction(0), onset - voice_bar_start[cur_voice])
                dur_q = unit_len * dur_mult
                for nm in re.finditer(r"(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)", chord_body):
                    acc_s, letter, oct_s = nm.group(1), nm.group(2), nm.group(3)
                    step = letter.upper()
                    octv = 4 if letter.isupper() else 5
                    octv += oct_s.count("'") - oct_s.count(",")
                    if acc_s:
                        alt = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}[acc_s]
                        meas_acc[(step, octv)] = alt
                    else:
                        alt = meas_acc.get((step, octv), key_map[step])
                    midi = pitch_to_midi(step, alt, octv)
                    if 0 <= midi <= 127:
                        events.append(
                            NoteEvent(
                                onset,
                                dur_q,
                                midi,
                                cur_voice,
                                cur_voice,
                                measure_idx=voice_bar_idx[cur_voice],
                                bar_onset_q=bar_on,
                            )
                        )
                voice_time[cur_voice] = onset + dur_q
                continue

            m_tok = re.match(r"^(\^\^|\^|__|_|=)?([A-Ga-gzxZ])([',]*)(\d+)?(?:/(\d*))?", line[i:])
            if m_tok and m_tok.group(0):
                acc_s, letter, oct_s, n_s, d_s = m_tok.groups()
                raw_m = m_tok.group(0)
                num = int(n_s) if n_s else 1
                den = (int(d_s) if d_s else 2) if "/" in raw_m else 1
                dur_q = unit_len * Fraction(num, max(1, den))
                onset = voice_time[cur_voice]
                bar_on = max(Fraction(0), onset - voice_bar_start[cur_voice])
                if letter not in ("z", "x", "Z"):
                    step = letter.upper()
                    octv = 4 if letter.isupper() else 5
                    octv += oct_s.count("'") - oct_s.count(",")
                    if acc_s:
                        alt = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}[acc_s]
                        meas_acc[(step, octv)] = alt
                    else:
                        alt = meas_acc.get((step, octv), key_map[step])
                    midi = pitch_to_midi(step, alt, octv)
                    if 0 <= midi <= 127:
                        events.append(
                            NoteEvent(
                                onset,
                                dur_q,
                                midi,
                                cur_voice,
                                cur_voice,
                                measure_idx=voice_bar_idx[cur_voice],
                                bar_onset_q=bar_on,
                            )
                        )
                voice_time[cur_voice] = onset + dur_q
                i += len(raw_m)
                continue
            i += 1

    # Build measure list from primary voice (voice 1 or first available)
    ref_v = 1 if voice_bar_durs.get(1) else (next(iter(voice_bar_durs), None))
    measures: list[MeasureInfo] = []
    if ref_v is not None:
        t_cur = Fraction(0)
        for m_i, d in enumerate(voice_bar_durs[ref_v]):
            measures.append(MeasureInfo(index=m_i, start_q=t_cur, duration_q=d, declared_time_sig=time_sig))
            t_cur += d
    checked, coverage, valid_rate = _compute_measure_validity(measures)
    ok = len(events) > 0
    return ParsedScore(
        fmt="abc",
        valid=ok,
        strict_valid=ok,
        events=sorted(events, key=lambda e: (e.onset_q, e.pitch_midi, e.staff)),
        clefs=clefs,
        key_fifths=key_fifths,
        time_sig=time_sig,
        measures=measures,
        measure_count=len(measures),
        meter_checked_measures=checked,
        meter_coverage=coverage,
        measure_valid_rate=valid_rate,
    )


def parse_by_format(raw_text: str, fmt: str = "lmx", **kwargs) -> ParsedScore:
    """Dispatch parser by format name ('lmx', 'musicxml', 'kern', 'abc')."""
    f = fmt.lower().strip()
    if f == "lmx":
        return parse_lmx(raw_text, **kwargs)
    if f in ("musicxml", "xml"):
        return parse_musicxml(raw_text)
    if f in ("kern", "ekern"):
        return parse_kern(raw_text)
    if f == "abc":
        return parse_abc(raw_text)
    raise ValueError(f"Unsupported OMR format: {fmt!r}")


# =============================================================================
# 5. DETERMINISTIC STANDARD MIDI FILE (FORMAT 1) WRITER + ROUND-TRIP READER
# =============================================================================


def _encode_vlq(value: int) -> bytes:
    """Encode non-negative integer as MIDI Variable-Length Quantity."""
    value = max(0, int(value))
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.reverse()
    return bytes(out)


def _decode_vlq(data: bytes, pos: int) -> tuple[int, int]:
    """Decode MIDI Variable-Length Quantity starting at pos; return (value, new_pos)."""
    val = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def write_midi_bytes(
    events: Iterable[NoteEvent], tempo_bpm: int = 100, time_sig: tuple[int, int] | None = None
) -> bytes:
    """Write a deterministic Standard MIDI File (Format 1, 1 track per (staff, voice)) in pure Python.

    Automatically merges tied continuations via `merge_tied_events` so sustained notes sound for
    their full tied duration instead of being clipped at the tie boundary.
    """
    tpq = TICKS_PER_QUARTER
    sounding = merge_tied_events(events)
    by_voice: dict[tuple[int, int], list[NoteEvent]] = {}
    for ev in sounding:
        by_voice.setdefault((ev.staff, ev.voice), []).append(ev)

    tracks: list[bytes] = []

    meta = bytearray()
    usec_per_q = int(round(60_000_000 / max(1, tempo_bpm)))
    meta += _encode_vlq(0) + b"\xFF\x51\x03" + usec_per_q.to_bytes(3, "big")
    if time_sig and time_sig[1] > 0:
        num, den = time_sig
        den_pow = max(0, den.bit_length() - 1)
        meta += _encode_vlq(0) + b"\xFF\x58\x04" + bytes([num & 0xFF, den_pow & 0xFF, 24, 8])
    meta += _encode_vlq(0) + b"\xFF\x2F\x00"
    tracks.append(b"MTrk" + struct.pack(">I", len(meta)) + bytes(meta))

    for ch_idx, vkey in enumerate(sorted(by_voice.keys())):
        channel = _NON_PERCUSSION_CHANNELS[ch_idx % len(_NON_PERCUSSION_CHANNELS)]
        msgs: list[tuple[int, int, int, int]] = []  # (tick, priority 0=off/1=on, status, pitch)
        for ev in by_voice[vkey]:
            t_on = ev.onset_ticks
            t_off = t_on + ev.duration_ticks
            msgs.append((t_on, 1, 0x90 | channel, ev.pitch_midi))
            msgs.append((t_off, 0, 0x80 | channel, ev.pitch_midi))
        msgs.sort(key=lambda x: (x[0], x[1], x[3]))
        tb = bytearray()
        tb += _encode_vlq(0) + bytes([0xC0 | channel, 0])  # Acoustic Grand Piano
        prev_t = 0
        for tick, kind, status, pitch in msgs:
            delta = max(0, tick - prev_t)
            vel = 80 if kind == 1 else 0
            tb += _encode_vlq(delta) + bytes([status, pitch & 0x7F, vel])
            prev_t = tick
        tb += _encode_vlq(0) + b"\xFF\x2F\x00"
        tracks.append(b"MTrk" + struct.pack(">I", len(tb)) + bytes(tb))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), tpq)
    return header + b"".join(tracks)


def lmx_to_midi_file(lmx_text: str, out_path: str | Path, tempo_bpm: int = 100) -> ParsedScore:
    """Parse LMX text and export a deterministic playable Standard MIDI file."""
    parsed = parse_lmx(lmx_text)
    midi_bytes = write_midi_bytes(parsed.events, tempo_bpm=tempo_bpm, time_sig=parsed.time_sig)
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(midi_bytes)
    return parsed


def read_midi_note_events(data: bytes) -> list[tuple[int, int, int]]:
    """Read back (onset_tick, duration_tick, pitch_midi) from MIDI bytes to verify lossless round-trip."""
    if data[:4] != b"MThd":
        raise ValueError("Invalid MIDI header: missing MThd")
    _, _fmt, n_tracks, _tpq = struct.unpack(">IHHH", data[4:14])
    pos = 14
    out: list[tuple[int, int, int]] = []
    for _ in range(n_tracks):
        if data[pos : pos + 4] != b"MTrk":
            raise ValueError(f"Invalid MIDI track header at offset {pos}")
        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        pos += 8
        end = pos + trk_len
        t = 0
        active: dict[tuple[int, int], list[int]] = {}
        while pos < end:
            delta, pos = _decode_vlq(data, pos)
            t += delta
            st = data[pos]
            pos += 1
            if st == 0xFF:
                _mtype = data[pos]
                pos += 1
                mlen, pos = _decode_vlq(data, pos)
                pos += mlen
            elif (st & 0xF0) in (0xC0, 0xD0):
                pos += 1
            elif (st & 0xF0) == 0x90:
                p, v = data[pos], data[pos + 1]
                pos += 2
                ch = st & 0x0F
                if v > 0:
                    active.setdefault((ch, p), []).append(t)
                elif active.get((ch, p)):
                    on_t = active[(ch, p)].pop(0)
                    out.append((on_t, t - on_t, p))
            elif (st & 0xF0) == 0x80:
                p, _v = data[pos], data[pos + 1]
                pos += 2
                ch = st & 0x0F
                if active.get((ch, p)):
                    on_t = active[(ch, p)].pop(0)
                    out.append((on_t, t - on_t, p))
            else:
                pos += 2
        pos = end
    return sorted(out)


# =============================================================================
# 6. DETERMINISTIC OMR SCORING METRICS + SCORE-CLUSTERED BOOTSTRAP CIs
# =============================================================================


def _multiset_f1(pred_items: Iterable, gt_items: Iterable) -> tuple[float, float, float]:
    cp = Counter(pred_items)
    cg = Counter(gt_items)
    if not cp and not cg:
        return 1.0, 1.0, 1.0
    if not cp or not cg:
        return 0.0, 0.0, 0.0
    tp = sum((cp & cg).values())
    prec = tp / sum(cp.values())
    rec = tp / sum(cg.values())
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def token_edit_distance(a: list[str], b: list[str]) -> int:
    """Memory-efficient Levenshtein distance on token lists."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, tok_a in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, tok_b in enumerate(b, 1):
            cost = 0 if tok_a == tok_b else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def score_omr(
    pred: ParsedScore,
    gt: ParsedScore,
    pred_str: str = "",
    gt_str: str = "",
    *,
    merge_ties: bool = True,
) -> dict[str, Any]:
    """Compute complete suite of deterministic OMR metrics (full-system + bar-relative)."""
    p_ev = merge_tied_events(pred.events) if merge_ties else [e for e in pred.events if not e.is_tied_cont]
    g_ev = merge_tied_events(gt.events) if merge_ties else [e for e in gt.events if not e.is_tied_cont]

    _, _, pitch_f1 = _multiset_f1([e.pitch_midi for e in p_ev], [e.pitch_midi for e in g_ev])
    _, _, onset_pitch_f1 = _multiset_f1(
        [(e.onset_ticks, e.pitch_midi) for e in p_ev],
        [(e.onset_ticks, e.pitch_midi) for e in g_ev],
    )
    _, _, note_event_f1 = _multiset_f1(
        [(e.onset_ticks, e.pitch_midi, e.duration_ticks) for e in p_ev],
        [(e.onset_ticks, e.pitch_midi, e.duration_ticks) for e in g_ev],
    )
    _, _, rhythm_f1 = _multiset_f1(
        [(e.onset_ticks, e.duration_ticks) for e in p_ev],
        [(e.onset_ticks, e.duration_ticks) for e in g_ev],
    )

    # Bar-relative onset metrics (restart clock at each barline to isolate local errors from cascade drift)
    _, _, bar_onset_pitch_f1 = _multiset_f1(
        [(e.measure_idx, e.bar_onset_ticks, e.pitch_midi) for e in p_ev],
        [(e.measure_idx, e.bar_onset_ticks, e.pitch_midi) for e in g_ev],
    )
    _, _, bar_note_event_f1 = _multiset_f1(
        [(e.measure_idx, e.bar_onset_ticks, e.pitch_midi, e.duration_ticks) for e in p_ev],
        [(e.measure_idx, e.bar_onset_ticks, e.pitch_midi, e.duration_ticks) for e in g_ev],
    )
    # Bar 0 (Measure 1) exact Note-Event F1 where zero prior-bar cascading can occur
    p_bar0 = [(e.bar_onset_ticks, e.pitch_midi, e.duration_ticks) for e in p_ev if e.measure_idx == 0]
    g_bar0 = [(e.bar_onset_ticks, e.pitch_midi, e.duration_ticks) for e in g_ev if e.measure_idx == 0]
    _, _, bar1_note_event_f1 = _multiset_f1(p_bar0, g_bar0)

    clef_acc: float | None = float(set(pred.clefs) == set(gt.clefs)) if gt.clefs else None
    key_acc: float | None = float(pred.key_fifths == gt.key_fifths) if gt.key_fifths is not None else None

    # Only score time signature & measure validity when ground truth itself declares meter!
    # Prevents artificial 1.0 time_sig_acc on undeclared mid-page systems AND prevents reward hacking
    # by inventing a fake time signature.
    if gt.time_sig is not None:
        time_acc: float | None = float(pred.time_sig == gt.time_sig)
        time_sig_hallucinated: float | None = None
    else:
        time_acc = None
        time_sig_hallucinated = float(pred.time_sig is not None)

    if gt.meter_checked_measures > 0:
        # Score pred's bars against pred's declared meter ONLY when pred declared a meter matching GT
        if pred.time_sig == gt.time_sig and pred.measure_valid_rate is not None:
            meas_valid_rate: float | None = pred.measure_valid_rate
        else:
            meas_valid_rate = 0.0
    else:
        meas_valid_rate = None

    p_toks = clean_model_output(pred_str).split()
    g_toks = clean_model_output(gt_str).split()
    ser_ed = token_edit_distance(p_toks, g_toks) if g_toks else 0
    ser_gt_toks = len(g_toks)
    ser = ser_ed / max(1, ser_gt_toks) if ser_gt_toks else 0.0

    out: dict[str, Any] = {
        "valid_syntax": float(pred.valid),
        "strict_valid_syntax": float(pred.strict_valid),
        "n_parse_errors": float(len(pred.errors)),
        "clef_acc": clef_acc,
        "key_acc": key_acc,
        "time_sig_acc": time_acc,
        "time_sig_hallucinated": time_sig_hallucinated,
        "measure_valid_rate": round(meas_valid_rate, 4) if meas_valid_rate is not None else None,
        "gt_meter_coverage": gt.meter_coverage,
        "pred_meter_coverage": pred.meter_coverage,
        "measure_count_acc": float(pred.measure_count == gt.measure_count) if gt.measure_count > 0 else 1.0,
        "pitch_only_f1": round(pitch_f1, 4),
        "onset_pitch_f1": round(onset_pitch_f1, 4),
        "note_event_f1": round(note_event_f1, 4),
        "bar_onset_pitch_f1": round(bar_onset_pitch_f1, 4),
        "bar_note_event_f1": round(bar_note_event_f1, 4),
        "bar1_note_event_f1": round(bar1_note_event_f1, 4),
        "rhythm_f1": round(rhythm_f1, 4),
        "ser": round(ser, 4),
        "ser_edit_distance": int(ser_ed),
        "ser_gt_tokens": int(ser_gt_toks),
        "n_pred_notes": float(len(p_ev)),
        "n_gt_notes": float(len(g_ev)),
    }
    out["composite_reward"] = compute_composite_reward(out)
    return out


def score_lmx_pair(
    pred_lmx: str,
    gt_lmx: str,
    *,
    normalize_inline_accidentals: bool = False,
    merge_ties: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper: parse pred and gt LMX strings and compute deterministic metrics."""
    pred = parse_lmx(pred_lmx, normalize_inline_accidentals=normalize_inline_accidentals)
    gt = parse_lmx(gt_lmx)
    return score_omr(pred, gt, pred_str=pred_lmx, gt_str=gt_lmx, merge_ties=merge_ties)


def compute_composite_reward(metrics: dict[str, Any]) -> float:
    """Composite scalar verifier reward in [0, 1] immune to time-signature invention hacking.

    When `measure_valid_rate` is `None` (ground truth has no declared meter), renormalizes
    weights across the meter-free musical terms so inventing a fake time signature can NEVER
    increase the reward.
    """
    if float(metrics.get("valid_syntax") or 0.0) <= 0.0:
        return 0.0
    ne = float(metrics.get("note_event_f1") or 0.0)
    op = float(metrics.get("onset_pitch_f1") or 0.0)
    po = float(metrics.get("pitch_only_f1") or 0.0)
    mv = metrics.get("measure_valid_rate")
    if mv is not None:
        return round(0.50 * ne + 0.25 * op + 0.15 * po + 0.10 * float(mv), 4)
    return round((0.50 * ne + 0.25 * op + 0.15 * po) / 0.90, 4)


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean-aggregate per-sample metric dicts across an eval split, skipping None on conditional metrics."""
    if not rows:
        return {}
    keys = [
        "valid_syntax",
        "strict_valid_syntax",
        "n_parse_errors",
        "clef_acc",
        "key_acc",
        "time_sig_acc",
        "time_sig_hallucinated",
        "measure_valid_rate",
        "gt_meter_coverage",
        "pred_meter_coverage",
        "measure_count_acc",
        "pitch_only_f1",
        "onset_pitch_f1",
        "note_event_f1",
        "bar_onset_pitch_f1",
        "bar_note_event_f1",
        "bar1_note_event_f1",
        "rhythm_f1",
        "ser",
        "n_pred_notes",
        "n_gt_notes",
        "truncated",
    ]
    out: dict[str, Any] = {"n": len(rows)}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and r[k] is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 4)
            if k in ("time_sig_acc", "time_sig_hallucinated", "measure_valid_rate"):
                out[f"{k}_applicable_n"] = len(vals)
        elif k in ("time_sig_acc", "time_sig_hallucinated", "measure_valid_rate"):
            out[k] = None
            out[f"{k}_applicable_n"] = 0

    ne_vals = [float(r["note_event_f1"]) for r in rows if r.get("note_event_f1") is not None]
    if ne_vals:
        out["note_event_f1_median"] = round(statistics.median(ne_vals), 4)
    # Official OLiMPiC token-weighted micro-SER: sum(token_edit_distance) / sum(gt_tokens) (zeus/ser_metric.py)
    tot_ed = sum(int(r["ser_edit_distance"]) for r in rows if r.get("ser_edit_distance") is not None)
    tot_gt = sum(int(r["ser_gt_tokens"]) for r in rows if r.get("ser_gt_tokens") is not None)
    if tot_gt > 0:
        out["micro_ser"] = round(tot_ed / tot_gt, 4)
        out["micro_ser_edits"] = int(tot_ed)
        out["micro_ser_gt_tokens"] = int(tot_gt)
    out["composite_reward"] = round(sum(compute_composite_reward(r) for r in rows) / len(rows), 4)
    return out


def bootstrap_score_clustered_ci(
    records: list[dict[str, Any]],
    metric_key: str,
    *,
    cluster_key: str = "score_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute score-clustered 95% bootstrap confidence interval for `metric_key`."""
    clusters: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        metrics = rec.get("metrics", rec)
        val = metrics.get(metric_key)
        if val is None:
            continue
        cid = str(rec.get(cluster_key, rec.get("sample_id", "unknown")))
        clusters[cid].append(float(val))
    cluster_ids = sorted(clusters.keys())
    if not cluster_ids:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_clusters": 0}
    all_vals = [v for cid in cluster_ids for v in clusters[cid]]
    point_mean = sum(all_vals) / len(all_vals)

    rng = random.Random(seed)
    k = len(cluster_ids)
    boot_means: list[float] = []
    for _ in range(n_boot):
        s_sum = 0.0
        s_cnt = 0
        for _ in range(k):
            vals = clusters[cluster_ids[rng.randrange(k)]]
            s_sum += sum(vals)
            s_cnt += len(vals)
        boot_means.append(s_sum / max(1, s_cnt))
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "mean": round(point_mean, 4),
        "median": round(statistics.median(all_vals), 4),
        "ci95_low": round(boot_means[lo_idx], 4),
        "ci95_high": round(boot_means[hi_idx], 4),
        "n_clusters": k,
        "n_samples": len(all_vals),
    }


def paired_bootstrap_score_clustered_ci(
    base_records: list[dict[str, Any]],
    cand_records: list[dict[str, Any]],
    metric_key: str,
    *,
    cluster_key: str = "score_id",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute score-clustered 95% bootstrap CI for paired delta (cand - base)."""
    base_by_id = {str(r["sample_id"]): r for r in base_records}
    clusters: dict[str, list[float]] = defaultdict(list)
    for r_c in cand_records:
        sid = str(r_c["sample_id"])
        r_b = base_by_id.get(sid)
        if r_b is None:
            continue
        vc = r_c.get("metrics", r_c).get(metric_key)
        vb = r_b.get("metrics", r_b).get(metric_key)
        if vc is None or vb is None:
            continue
        cid = str(r_c.get(cluster_key, sid))
        clusters[cid].append(float(vc) - float(vb))
    cluster_ids = sorted(clusters.keys())
    if not cluster_ids:
        return {"delta_mean": None, "ci95_low": None, "ci95_high": None, "n_clusters": 0}
    all_deltas = [v for cid in cluster_ids for v in clusters[cid]]
    point_delta = sum(all_deltas) / len(all_deltas)

    rng = random.Random(seed)
    k = len(cluster_ids)
    boot_deltas: list[float] = []
    for _ in range(n_boot):
        s_sum = 0.0
        s_cnt = 0
        for _ in range(k):
            vals = clusters[cluster_ids[rng.randrange(k)]]
            s_sum += sum(vals)
            s_cnt += len(vals)
        boot_deltas.append(s_sum / max(1, s_cnt))
    boot_deltas.sort()
    return {
        "delta_mean": round(point_delta, 4),
        "ci95_low": round(boot_deltas[max(0, int(0.025 * n_boot))], 4),
        "ci95_high": round(boot_deltas[min(n_boot - 1, int(0.975 * n_boot))], 4),
        "n_clusters": k,
        "n_samples": len(all_deltas),
    }


# =============================================================================
# 7. LABEL-SEQUENCE & TRANSPOSITION-INVARIANT LEAKAGE SIMILARITY HELPERS
# =============================================================================


def extract_lmx_ngrams(lmx_text: str, n: int = 8, *, ignore_key: bool = False) -> set[tuple[str, ...]]:
    """Extract n-token shingles from an LMX sequence for direct label-similarity auditing."""
    toks = clean_model_output(lmx_text).split()
    if ignore_key:
        toks = [t for t in toks if not t.startswith("key:fifths:")]
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def extract_transposition_invariant_ngrams(lmx_text: str, n: int = 8) -> set[tuple[tuple[int, int, int], ...]]:
    """Extract n-grams of (delta_pitch_semitones, delta_onset_ticks, duration_ticks) per staff.

    Catches transposed editions and alternate engravings of the same composition across score_ids
    (e.g., dev 6654137 vs train 6652350) that exact LMX or pixel dHash completely miss.
    """
    parsed = parse_lmx(lmx_text)
    events = merge_tied_events(parsed.events)
    if len(events) < 2:
        return set()
    by_staff: dict[int, list[NoteEvent]] = defaultdict(list)
    for ev in events:
        by_staff[ev.staff].append(ev)
    shingles: set[tuple[tuple[int, int, int], ...]] = set()
    for st_evs in by_staff.values():
        st_evs.sort(key=lambda e: (e.onset_ticks, e.pitch_midi))
        steps: list[tuple[int, int, int]] = []
        for a, b in zip(st_evs, st_evs[1:], strict=False):
            dp = b.pitch_midi - a.pitch_midi
            dt = b.onset_ticks - a.onset_ticks
            dur = b.duration_ticks
            steps.append((dp, dt, dur))
        if len(steps) >= n:
            for i in range(len(steps) - n + 1):
                shingles.add(tuple(steps[i : i + n]))
    return shingles


def ngram_containment(a: set, b: set) -> float:
    """Symmetric max containment |A ∩ B| / min(|A|, |B|) in [0, 1]."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / max(1, min(len(a), len(b)))
