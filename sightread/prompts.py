"""Canonical prompts and Halo VLM conversation builders for SightRead-Glimmer.

Supports:
  - `zero_shot_lmx`        : Training & fine-tuned evaluation prompt (and zero-shot Base cross-check)
  - `fewshot_3_image_lmx`  : Fair Base prompt with LMX cheat-sheet + 3 real image-paired train exemplars
  - `native_abc`           : Fair Base prompt requesting standard multi-voice piano ABC notation
  - `native_musicxml`      : Fair Base prompt requesting standard MusicXML (<score-partwise>)
  - `one_shot_text_lmx`    : Legacy Gate-1 text-only primer (kept only for Gate-1 reproduction)
"""

from __future__ import annotations

from typing import Any, Literal

PromptMode = Literal[
    "zero_shot_lmx",
    "fewshot_3_image_lmx",
    "native_abc",
    "native_musicxml",
    "one_shot_text_lmx",
]

PROMPT_MODE_TO_FORMAT: dict[str, str] = {
    "zero_shot_lmx": "lmx",
    "fewshot_3_image_lmx": "lmx",
    "one_shot_text_lmx": "lmx",
    "native_abc": "abc",
    "native_musicxml": "musicxml",
}

# Concise system prompt including "Reasoning strength: none." so Muse-Glimmer's jinja template
# disables hidden chain-of-thought (to=self) and emits direct to=user output.
SYSTEM_PROMPT = (
    "You are SightRead-Glimmer, an expert optical music recognition (OMR) system for piano grand-staff "
    "sheet music. Transcribe the given piano grand-staff image accurately into Linearized MusicXML (LMX) "
    "tokens. Output only valid LMX tokens with no extra commentary.\n\n"
    "Reasoning strength: none."
)

NEUTRAL_OMR_SYSTEM_PROMPT = (
    "You are an expert optical music recognition (OMR) assistant for piano grand-staff sheet music. "
    "Transcribe every visible measure, voice, pitch, accidental, rhythm, chord, tie, and rest accurately "
    "in the exact notation format requested, with no extra commentary.\n\n"
    "Reasoning strength: none."
)

USER_PROMPT = "Transcribe this piano grand-staff sheet music system into LMX tokens."

LMX_CHEAT_SHEET = (
    "Transcribe this piano grand-staff sheet music system into space-separated Linearized MusicXML (LMX) tokens.\n"
    "LMX grammar rules:\n"
    "- Start every measure with `measure` (transcribe ALL measures left-to-right across the system).\n"
    "- Header tokens when printed: `key:fifths:<int>` (-7..+7), `time beats:<B> beat-type:<T>` (omit `time` if no time signature is printed!), `clef:G2 staff:1 clef:F4 staff:2`.\n"
    "- Notes: `<Step><Octave>` (e.g. `C4`, `B3`, NEVER inline `C#4` or `Bb3`!) followed by optional `voice:<id>`, duration (`whole`, `half`, `quarter`, `eighth`, `16th`, `32nd`, `64th`), optional `dot`, optional tuplet (`3in2`, `6in4`, `5in4`), optional printed accidental (`sharp`, `flat`, `natural`, `double-sharp`, `flat-flat`), `stem:up|down`, `staff:1|2`, `beam:begin|end`, `slur:start|stop`, `tied:start|stop`.\n"
    "- Chords: prefix each simultaneous upper/lower chord note with `chord` (e.g. `C4 voice:1 quarter staff:1 chord E4 quarter chord G4 quarter`).\n"
    "- Rests: `rest` or `rest:measure` with duration/voice/staff; `grace` / `grace:slash` for grace notes.\n"
    "- Multi-voice & lower staff: rewind to bar start using `backup <dur>` (e.g. `backup whole` or `backup half dot`) or skip forward with `forward <dur>` before transcribing voice 2 / staff 2 (`voice:5 staff:2`).\n"
    "Output ONLY valid LMX tokens with no markdown fences or commentary."
)

ABC_USER_PROMPT = (
    "Transcribe this piano grand-staff sheet music system into standard multi-voice ABC notation.\n"
    "Include headers `X:1`, `M:<beats>/<beat-type>` (if printed), `L:1/8` (or appropriate unit), "
    "`K:<Key>` (e.g. `C`, `G`, `F`, `Bb`, `D`), then `V:1 treble` for the upper staff and `V:2 bass` "
    "for the lower staff, with `|` barlines, `[CEG]` chords, explicit accidentals (`^`, `_`, `=`), "
    "and rests (`z`). Output ONLY the ABC notation with no explanation."
)

MUSICXML_USER_PROMPT = (
    "Transcribe this piano grand-staff sheet music system into valid MusicXML (`<score-partwise version=\"3.1\">`).\n"
    "Include one `<part id=\"P1\">` with every `<measure>` left-to-right, `<attributes>` (`<divisions>`, "
    "`<key><fifths>`, `<time>` if printed, `<clef number=\"1\">` and `<clef number=\"2\">`), `<note>` "
    "elements (`<pitch>`, `<duration>`, `<voice>`, `<staff>`, `<chord/>`, `<tie type=\"start|stop\"/>`), "
    "and `<backup>` between voices/staves. Output ONLY the MusicXML with no explanation."
)

# Legacy Gate-1 text-only 1-shot primer (kept ONLY for backwards comparison; use `fewshot_3_image_lmx` for fair Base eval!)
BASE_ONE_SHOT_PRIMER = (
    "Transcribe this piano grand-staff sheet music system into LMX tokens.\n"
    "Output ONLY space-separated LMX tokens (no markdown fences, no commentary). Example format for a "
    "1-measure C-major 4/4 grand-staff system:\n"
    "measure key:fifths:0 time beats:4 beat-type:4 clef:G2 staff:1 clef:F4 staff:2 "
    "C4 voice:1 quarter stem:up staff:1 E4 quarter G4 quarter C5 quarter "
    "backup whole C3 voice:5 half stem:down staff:2 G3 half\n"
    "Now transcribe the sheet music image:"
)


def build_training_messages(lmx_target: str) -> list[dict[str, Any]]:
    """Build Halo VLM SFT conversation using uniform List[Dict] content parts for Arrow compatibility.

    Matches tests/cpu/models/test_muse_glimmer_image_rows.py:
    paired with an `images: Sequence(Image())` column via `images_field: images`.
    """
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": lmx_target.strip()}]},
    ]


def build_eval_messages(
    *,
    prompt_mode: PromptMode = "zero_shot_lmx",
    one_shot_syntax: bool = False,
    fewshot_exemplars: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build inference prompt messages (without final assistant turn) for any evaluation mode.

    When `prompt_mode == "fewshot_3_image_lmx"`, `fewshot_exemplars` supplies 3 real train
    image-LMX pairs (`[{"lmx": "..."}, ...]`), and the caller passes the corresponding exemplar
    PIL images BEFORE the query image in `images=[ex0, ex1, ex2, query_img]`.
    """
    if one_shot_syntax and prompt_mode == "zero_shot_lmx":
        prompt_mode = "one_shot_text_lmx"

    if prompt_mode == "zero_shot_lmx":
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]},
        ]

    if prompt_mode == "one_shot_text_lmx":
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": BASE_ONE_SHOT_PRIMER}]},
        ]

    if prompt_mode == "fewshot_3_image_lmx":
        exemplars = fewshot_exemplars or []
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": NEUTRAL_OMR_SYSTEM_PROMPT}]},
        ]
        for idx, ex in enumerate(exemplars):
            intro = (LMX_CHEAT_SHEET + "\n\nExample 1:") if idx == 0 else f"Example {idx + 1}:"
            msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": intro}],
                }
            )
            msgs.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": str(ex["lmx"]).strip()}],
                }
            )
        final_prompt = (
            "Now transcribe this target piano grand-staff system into LMX tokens (output ONLY LMX tokens):"
            if exemplars
            else LMX_CHEAT_SHEET
        )
        msgs.append(
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": final_prompt}],
            }
        )
        return msgs

    if prompt_mode == "native_abc":
        return [
            {"role": "system", "content": [{"type": "text", "text": NEUTRAL_OMR_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ABC_USER_PROMPT}]},
        ]

    if prompt_mode == "native_musicxml":
        return [
            {"role": "system", "content": [{"type": "text", "text": NEUTRAL_OMR_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": MUSICXML_USER_PROMPT}]},
        ]

    raise ValueError(f"Unknown prompt_mode: {prompt_mode!r}")
