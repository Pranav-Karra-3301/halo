"""Canonical band instrument taxonomy, clef assignment, and prompt templates.

Implements Spec v2 §2.1 & §2.2 exhaustively across all General MIDI programs
0..127 and MIDI channel 10 (drums/percussion).
"""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

# Fixed canonical instrument ordering for multi-voice ABC 2.1 output.
CANONICAL_VOICES: tuple[str, ...] = ("Piano", "Guitar", "Bass", "Strings", "Winds")
VOICE_ORDER_INDEX: dict[str, int] = {
    voice: idx for idx, voice in enumerate(CANONICAL_VOICES)
}

DRUMS_VOICE: str = "Drums"
NONE_TOKEN: str = "NONE"

# Task modes
MODE_SOLO: str = "solo"
MODE_BAND: str = "band"
MODE_STEM_FOCUS: str = "stem_focus"
VALID_MODES: tuple[str, ...] = (MODE_SOLO, MODE_BAND, MODE_STEM_FOCUS)

# Exhaustive GM program (0..127) -> canonical pitched voice (or None if out-of-taxonomy).
# Spec §2.1:
#   0..7   -> Piano
#   24..31 -> Guitar
#   32..39 -> Bass
#   40..51 -> Strings
#   56..79 -> Winds
#   8..23, 52..55, 80..127 -> None (excluded when remixing isolated stems)
GM_PROGRAM_TO_VOICE: dict[int, str | None] = {}
for _prog in range(128):
    if 0 <= _prog <= 7:
        GM_PROGRAM_TO_VOICE[_prog] = "Piano"
    elif 24 <= _prog <= 31:
        GM_PROGRAM_TO_VOICE[_prog] = "Guitar"
    elif 32 <= _prog <= 39:
        GM_PROGRAM_TO_VOICE[_prog] = "Bass"
    elif 40 <= _prog <= 51:
        GM_PROGRAM_TO_VOICE[_prog] = "Strings"
    elif 56 <= _prog <= 79:
        GM_PROGRAM_TO_VOICE[_prog] = "Winds"
    else:
        GM_PROGRAM_TO_VOICE[_prog] = None

# Default representative GM program when exporting canonical voices back to MIDI.
CANONICAL_VOICE_DEFAULT_GM: dict[str, int] = {
    "Piano": 0,    # Acoustic Grand Piano
    "Guitar": 25,  # Acoustic Guitar (steel)
    "Bass": 33,    # Electric Bass (finger)
    "Strings": 48, # String Ensemble 1
    "Winds": 73,   # Flute
}

# Aliases for normalizing voice names from ABC headers, Slakh metadata, or URMP codes.
_VOICE_NAME_ALIASES: dict[str, str] = {
    "piano": "Piano",
    "piano rh": "Piano",
    "piano lh": "Piano",
    "acoustic piano": "Piano",
    "electric piano": "Piano",
    "keys": "Piano",
    "keyboard": "Piano",
    "guitar": "Guitar",
    "acoustic guitar": "Guitar",
    "electric guitar": "Guitar",
    "bass": "Bass",
    "acoustic bass": "Bass",
    "electric bass": "Bass",
    "synth bass": "Bass",
    "strings": "Strings",
    "strings (continued)": "Strings",
    "string": "Strings",
    "violin": "Strings",
    "viola": "Strings",
    "cello": "Strings",
    "contrabass": "Strings",
    "double bass": "Strings",
    "harp": "Strings",
    "winds": "Winds",
    "woodwinds": "Winds",
    "brass": "Winds",
    "reed": "Winds",
    "pipe": "Winds",
    "flute": "Winds",
    "oboe": "Winds",
    "clarinet": "Winds",
    "bassoon": "Winds",
    "saxophone": "Winds",
    "sax": "Winds",
    "trumpet": "Winds",
    "horn": "Winds",
    "french horn": "Winds",
    "trombone": "Winds",
    "tuba": "Winds",
}

# URMP standard instrument abbreviations -> canonical voice.
# URMP has 14 orchestral instruments (all Strings or Winds).
URMP_INSTRUMENT_TO_VOICE: dict[str, str] = {
    "vn": "Strings",  # Violin
    "va": "Strings",  # Viola
    "vc": "Strings",  # Cello
    "db": "Strings",  # Double Bass
    "fl": "Winds",    # Flute
    "ob": "Winds",    # Oboe
    "cl": "Winds",    # Clarinet
    "bn": "Winds",    # Bassoon
    "sax": "Winds",   # Saxophone
    "tpt": "Winds",   # Trumpet
    "hn": "Winds",    # Horn
    "tbn": "Winds",   # Trombone
    "tba": "Winds",   # Tuba
}

# Prompt templates for the three unified modes.
SOLO_PROMPT: str = (
    "Transcribe this solo musical recording into canonical ABC 2.1 sheet music "
    "in sounding concert pitch. Output only the ABC notation."
)

SOLO_PROMPT_WITH_INSTRUMENT: str = (
    "Transcribe this solo {instrument} recording into canonical ABC 2.1 sheet music "
    'in sounding concert pitch with voice V:1 name="{instrument}". '
    "Output only the ABC notation."
)

BAND_PROMPT: str = (
    "Transcribe this multi-instrument musical recording into canonical multi-voice "
    "ABC 2.1 sheet music in sounding concert pitch. Detect all active pitched "
    "instruments from (Piano, Guitar, Bass, Strings, Winds), ignore percussion/drums, "
    "and emit separate synchronized voices in canonical order. "
    "Output only the ABC notation."
)

STEM_FOCUS_PROMPT_TEMPLATE: str = (
    "Listen to this musical recording and transcribe ONLY the {instrument} part "
    "into canonical ABC 2.1 sheet music in sounding concert pitch with voice "
    'V:1 name="{instrument}". Ignore all other instruments and drums. '
    "If {instrument} is not present in the audio, output exactly NONE."
)


def is_canonical_voice(voice: str | None) -> bool:
    """Return True if `voice` is one of the 5 canonical pitched voices."""
    return voice in VOICE_ORDER_INDEX


def canonical_voice_sort_key(voice: str) -> tuple[int, str]:
    """Sort key enforcing canonical voice order, with unknown voices sorted last."""
    return (VOICE_ORDER_INDEX.get(voice, len(CANONICAL_VOICES)), voice)


def map_gm_program(
    program: int,
    *,
    is_drum: bool = False,
    channel_1based: int | None = None,
    channel_0based: int | None = None,
) -> str | None:
    """Map a General MIDI program (0..127) + drum/channel flag to canonical voice.

    Returns:
        - `"Drums"` if `is_drum=True` or MIDI channel 10 (`channel_1based == 10`
          or `channel_0based == 9`). Drums are kept in mixed band audio but
          excluded from pitched score targets.
        - One of `CANONICAL_VOICES` (`Piano`, `Guitar`, `Bass`, `Strings`, `Winds`)
          for in-taxonomy pitched programs.
        - `None` for out-of-taxonomy programs (`8..23`, `52..55`, `80..127`).

    Raises:
        ValueError: If `program` is outside `0..127` (when not drums), or if
            conflicting channel arguments are supplied.
    """
    if channel_1based is not None and channel_0based is not None:
        raise ValueError("Specify at most one of channel_1based or channel_0based.")
    if is_drum or channel_1based == 10 or channel_0based == 9:
        return DRUMS_VOICE
    if not isinstance(program, int) or isinstance(program, bool) or not (0 <= program <= 127):
        raise ValueError(f"GM program must be an integer in 0..127, got {program!r}")
    return GM_PROGRAM_TO_VOICE[program]


def map_pitched_gm_program(
    program: int,
    *,
    is_drum: bool = False,
    channel_1based: int | None = None,
    channel_0based: int | None = None,
) -> str | None:
    """Map a GM program to one of the 5 pitched canonical voices, else None.

    Returns `None` for both drums/channel 10 and out-of-taxonomy programs.
    """
    voice = map_gm_program(
        program,
        is_drum=is_drum,
        channel_1based=channel_1based,
        channel_0based=channel_0based,
    )
    if voice == DRUMS_VOICE:
        return None
    return voice


def map_urmp_instrument(code: str) -> str | None:
    """Map a URMP instrument abbreviation (e.g. 'vn', 'vc', 'fl', 'tpt') to canonical voice."""
    key = code.strip().lower()
    return URMP_INSTRUMENT_TO_VOICE.get(key)


def normalize_voice_name(name: str | None) -> str | None:
    """Normalize an instrument/voice name string to a canonical pitched voice or None."""
    if not name:
        return None
    cleaned = name.strip().strip('"').strip("'")
    if cleaned in VOICE_ORDER_INDEX:
        return cleaned
    lowered = cleaned.lower()
    if lowered in _VOICE_NAME_ALIASES:
        return _VOICE_NAME_ALIASES[lowered]
    if lowered in URMP_INSTRUMENT_TO_VOICE:
        return URMP_INSTRUMENT_TO_VOICE[lowered]
    return None


def default_clef(voice: str, pitches: Sequence[int] | None = None) -> str:
    """Return the canonical ABC clef ('treble' or 'bass') for a voice.

    Spec §2.1:
        - Bass -> 'bass'
        - Strings -> 'bass' if median MIDI pitch < 55 else 'treble'
        - Piano, Guitar, Winds -> 'treble'
    """
    canonical = normalize_voice_name(voice) or voice
    if canonical == "Bass":
        return "bass"
    if canonical == "Strings":
        if pitches and median(pitches) < 55:
            return "bass"
        return "treble"
    return "treble"


def format_prompt(mode: str, target_instrument: str | None = None) -> str:
    """Build the exact deterministic user prompt for one of the three task modes.

    Args:
        mode: One of `'solo'`, `'band'`, or `'stem_focus'`.
        target_instrument: Canonical instrument name. Required for `'stem_focus'`,
            optional for `'solo'`, must be None for `'band'`.
    """
    if mode == MODE_SOLO:
        if target_instrument is None:
            return SOLO_PROMPT
        inst = normalize_voice_name(target_instrument)
        if inst is None:
            raise ValueError(f"Unknown canonical instrument for solo mode: {target_instrument!r}")
        return SOLO_PROMPT_WITH_INSTRUMENT.format(instrument=inst)
    if mode == MODE_BAND:
        if target_instrument is not None:
            raise ValueError("Band mode does not take a target_instrument.")
        return BAND_PROMPT
    if mode == MODE_STEM_FOCUS:
        if target_instrument is None:
            raise ValueError("Stem-focus mode requires target_instrument.")
        inst = normalize_voice_name(target_instrument)
        if inst is None:
            raise ValueError(
                f"Unknown canonical instrument for stem-focus mode: {target_instrument!r}"
            )
        return STEM_FOCUS_PROMPT_TEMPLATE.format(instrument=inst)
    raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
