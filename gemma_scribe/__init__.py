"""Gemma Scribe: MIR core for native Gemma 4 E4B audio-to-band-score transcription.

Provides:
- Canonical General MIDI band taxonomy, clef rules, and prompt templates (`taxonomy`).
- Deterministic MIDI <-> canonical multi-voice ABC 2.1 codec and strict eval decoder (`abc_codec`).
- Deterministic MIR evaluation metrics, bounded global alignment, paired bootstrap CIs,
  and Stage 3 verifiable reward (`metrics`).
- Verified dataset parsers, cross-corpus dedup, bar-aligned windowing, and schema verifier
  (`dataset_parsers`, `verify_hf_schemas`).
"""

from gemma_scribe.abc_codec import (
    ABCParseResult,
    NoteEvent,
    estimate_key_krumhansl_schmuckler,
    eval_abc_to_midi,
    midi_to_canonical_abc,
    normalize_key_signature,
)
from gemma_scribe.taxonomy import (
    BAND_PROMPT,
    CANONICAL_VOICES,
    DRUMS_VOICE,
    GM_PROGRAM_TO_VOICE,
    MODE_BAND,
    MODE_SOLO,
    MODE_STEM_FOCUS,
    NONE_TOKEN,
    SOLO_PROMPT,
    SOLO_PROMPT_WITH_INSTRUMENT,
    STEM_FOCUS_PROMPT_TEMPLATE,
    VOICE_ORDER_INDEX,
    canonical_voice_sort_key,
    default_clef,
    format_prompt,
    is_canonical_voice,
    map_gm_program,
    map_pitched_gm_program,
    map_urmp_instrument,
    normalize_voice_name,
)

__all__ = [
    "ABCParseResult",
    "BAND_PROMPT",
    "CANONICAL_VOICES",
    "DRUMS_VOICE",
    "GM_PROGRAM_TO_VOICE",
    "MODE_BAND",
    "MODE_SOLO",
    "MODE_STEM_FOCUS",
    "NONE_TOKEN",
    "NoteEvent",
    "SOLO_PROMPT",
    "SOLO_PROMPT_WITH_INSTRUMENT",
    "STEM_FOCUS_PROMPT_TEMPLATE",
    "VOICE_ORDER_INDEX",
    "canonical_voice_sort_key",
    "default_clef",
    "estimate_key_krumhansl_schmuckler",
    "eval_abc_to_midi",
    "format_prompt",
    "is_canonical_voice",
    "map_gm_program",
    "map_pitched_gm_program",
    "map_urmp_instrument",
    "midi_to_canonical_abc",
    "normalize_key_signature",
    "normalize_voice_name",
]
