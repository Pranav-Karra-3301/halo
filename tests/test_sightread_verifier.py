"""Expanded unit tests for SightRead-Glimmer v2 verifier, MIDI tie-lengthening, reward-hack immunity,
prompt fairness, fingerprinted caching, transposition-invariant leakage detection, regressions, and demo build."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from sightread.build_dataset import (
    EXCLUDED_DEV_DUPLICATE_SCORE_IDS,
    canonical_grandstaff_piece_key,
    compute_hard_feature_weight,
    run_label_sequence_leakage_audit,
)
from sightread.build_gate2_report import compute_paired_split_report, select_honest_blind_demos
from sightread.demo_app.build_demo_data import build_demo_payload, render_html
from sightread.eval_omr import (
    PINNED_BASE_MODEL_REVISION,
    _load_fewshot_exemplars,
    _load_fingerprinted_cache,
    _resolve_hub_load_kwargs,
    compute_eval_fingerprint,
)
from sightread.eval_regressions import extract_gsm8k_gold, extract_gsm8k_pred, score_docvqa_anls
from sightread.eval_vllm import summarize_olimpic_all_1493
from sightread.preprocess import (
    MAX_VISUAL_TOKENS,
    MIN_SYSTEM_HEIGHT,
    augment_score_image,
    dhash_image,
    estimate_visual_tokens,
    preprocess_score_image,
)
from sightread.prompts import build_eval_messages, build_training_messages
from sightread.verifier import (
    TICKS_PER_QUARTER,
    aggregate_scores,
    bootstrap_score_clustered_ci,
    clean_model_output,
    extract_transposition_invariant_ngrams,
    lmx_to_midi_file,
    merge_tied_events,
    paired_bootstrap_score_clustered_ci,
    parse_abc,
    parse_kern,
    parse_lmx,
    parse_musicxml,
    read_midi_note_events,
    score_lmx_pair,
    score_omr,
    write_midi_bytes,
)

SAMPLE_LMX = (
    "measure key:fifths:-1 time beats:4 beat-type:4 clef:G2 staff:1 clef:F4 staff:2 "
    "B4 voice:1 quarter stem:down staff:1 "
    "A4 quarter "
    "B4 natural quarter "
    "B4 quarter "
    "backup whole "
    "F3 voice:5 half stem:down staff:2 chord C4 half "
    "G3 half "
    "measure "
    "C5 voice:1 half stem:down staff:1 dot "
    "D5 quarter "
    "backup whole "
    "F3 voice:5 whole staff:2"
)

SAMPLE_MUSICXML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>B</step><alter>0</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>B</step><alter>0</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>
      <note><chord/><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>8</duration><voice>5</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><staff>1</staff></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""

SAMPLE_KERN = """**ekern_1.0\t**ekern_1.0
*clefF4\t*clefG2
*k[b-]\t*k[b-]
*M4/4\t*M4/4
=-1\t=-1
2F 2c\t4b-
.\t4a
2G\t4bn
.\t4bn
=2\t=2
1F\t2.cc
.\t4dd
*-\t*-
"""

SAMPLE_ABC = """X:1
M:4/4
L:1/4
K:F
V:1 treble
B A =B B | c3 d |
V:2 bass
[F,C]2 G,2 | F,4 |
"""


def test_lmx_musicxml_kern_abc_exact_parity() -> None:
    p_lmx = parse_lmx(SAMPLE_LMX)
    p_xml = parse_musicxml(SAMPLE_MUSICXML)
    p_krn = parse_kern(SAMPLE_KERN)
    p_abc = parse_abc(SAMPLE_ABC)

    assert p_lmx.valid and p_lmx.strict_valid and p_xml.valid and p_krn.valid and p_abc.valid
    assert p_lmx.key_fifths == -1
    assert p_lmx.time_sig == (4, 4)
    assert set(p_lmx.clefs) == {"G2", "F4"}
    assert p_lmx.measure_count == 2
    assert p_lmx.measure_valid_rate == 1.0

    for other in (p_xml, p_krn, p_abc):
        m = score_omr(p_lmx, other)
        assert m["note_event_f1"] == 1.0, (other.fmt, m)
        assert m["bar_note_event_f1"] == 1.0
        assert m["bar1_note_event_f1"] == 1.0
        assert m["onset_pitch_f1"] == 1.0
        assert m["pitch_only_f1"] == 1.0
        assert m["clef_acc"] == 1.0
        assert m["key_acc"] == 1.0
        assert m["time_sig_acc"] == 1.0


def test_midi_tie_lengthening_and_chain_roundtrip(tmp_path: Path) -> None:
    # 3-note tie chain across barline: half (2q) + quarter (1q) + quarter (1q) = whole (4q = 1920 ticks)!
    lmx_tied = (
        "measure key:fifths:0 time beats:3 beat-type:4 clef:G2 staff:1 "
        "C4 voice:1 half staff:1 tied:start "
        "C4 quarter tied:stop tied:start "
        "measure "
        "C4 quarter tied:stop "
        "D4 half"
    )
    parsed = parse_lmx(lmx_tied)
    assert parsed.strict_valid
    merged = merge_tied_events(parsed.events)
    assert len(merged) == 2
    assert merged[0].pitch_midi == 60
    assert merged[0].onset_q == Fraction(0)
    assert merged[0].duration_q == Fraction(4, 1)  # lengthened 2 + 1 + 1 = 4 quarters!
    assert merged[1].pitch_midi == 62
    assert merged[1].onset_q == Fraction(4, 1)

    midi_bytes = write_midi_bytes(parsed.events, tempo_bpm=100, time_sig=parsed.time_sig)
    recovered = read_midi_note_events(midi_bytes)
    assert recovered == [(0, 4 * TICKS_PER_QUARTER, 60), (4 * TICKS_PER_QUARTER, 2 * TICKS_PER_QUARTER, 62)]

    out_mid = tmp_path / "tied.mid"
    lmx_to_midi_file(lmx_tied, out_mid)
    assert out_mid.read_bytes() == midi_bytes


def test_undeclared_meter_reward_hack_immunity_and_meter_change() -> None:
    # Mid-page system with NO printed time signature (159/200 OLiMPiC systems!)
    gt_no_meter = (
        "measure key:fifths:0 clef:G2 staff:1 "
        "C4 voice:1 quarter staff:1 D4 quarter E4 quarter "
        "measure F4 quarter G4 quarter A4 quarter"
    )
    # Hallucinating a fake 3/4 time signature MUST NOT outscore the exact ground truth!
    pred_invented = (
        "measure key:fifths:0 time beats:3 beat-type:4 clef:G2 staff:1 "
        "C4 voice:1 quarter staff:1 D4 quarter E4 quarter "
        "measure F4 quarter G4 quarter A4 quarter"
    )
    m_exact = score_lmx_pair(gt_no_meter, gt_no_meter)
    m_hack = score_lmx_pair(pred_invented, gt_no_meter)
    assert m_exact["time_sig_acc"] is None
    assert m_exact["measure_valid_rate"] is None
    assert m_exact["time_sig_hallucinated"] == 0.0
    assert m_hack["time_sig_hallucinated"] == 1.0
    assert m_hack["measure_valid_rate"] is None
    assert m_exact["composite_reward"] == 1.0
    assert m_hack["composite_reward"] <= m_exact["composite_reward"]

    # Meter change mid-system (3/4 -> 4/4) + implicit pickup bar should score 1.0 measure_valid_rate!
    lmx_change = (
        "measure:implicit key:fifths:0 time beats:3 beat-type:4 clef:G2 staff:1 "
        "C4 voice:1 quarter staff:1 "
        "measure D4 half E4 quarter "
        "measure time beats:4 beat-type:4 F4 whole"
    )
    p = parse_lmx(lmx_change)
    assert p.strict_valid
    assert p.meter_checked_measures == 2
    assert p.measure_valid_rate == 1.0


def test_grace_slash_chord_and_non_44_measure_rest() -> None:
    # grace:slash + grace chord MUST be 0-duration grace notes (never full notes!)
    # and rest:measure in undeclared 3/4 system infers 3/4 from bar 1 (not hardcoded 4/4!)
    lmx = (
        "measure key:fifths:0 clef:G2 staff:1 "
        "grace grace:slash A4 eighth grace grace:slash chord D5 eighth "
        "C4 voice:1 half staff:1 D4 quarter "
        "measure rest:measure voice:1 staff:1 "
        "measure E4 half F4 quarter"
    )
    p = parse_lmx(lmx)
    assert p.strict_valid
    assert len(p.events) == 4  # only C4, D4, E4, F4 (grace notes skipped!)
    assert p.measures[0].duration_q == Fraction(3, 1)
    assert p.measures[1].duration_q == Fraction(3, 1)  # inferred 3q from bar 1, NOT hardcoded 4q!
    assert p.events[2].onset_q == Fraction(6, 1)


def test_strict_vs_tolerant_syntax_and_bar_relative_onset() -> None:
    # Stray invalid token inside note attributes must fail strict_valid!
    junky = (
        "measure key:fifths:0 clef:G2 staff:1 "
        "C4 voice:1 quarter staff:1 INVALID_JUNK_TOK D4 quarter"
    )
    pj = parse_lmx(junky)
    assert not pj.strict_valid
    assert len(pj.errors) == 1

    # Shift bar 0 by 1 extra quarter note: full-system onset breaks on bar 1, but bar-relative onset recovers bar 1!
    gt = "measure key:fifths:0 clef:G2 staff:1 C4 voice:1 half staff:1 measure E4 half G4 half"
    pred_shift = "measure key:fifths:0 clef:G2 staff:1 C4 voice:1 half dot staff:1 measure E4 half G4 half"
    m = score_lmx_pair(pred_shift, gt)
    assert m["note_event_f1"] == 0.0  # bar 0 wrong dur, bar 1 shifted in global clock
    assert m["bar_note_event_f1"] > 0.6  # bar 1 exact in bar-relative clock!


def test_tied_accidental_across_barline_and_durationless_strict_reject() -> None:
    # Astra bug #1: C#4 tied across a barline must stay C#4 (MIDI 61) and merge to 2 quarters,
    # while a subsequent untied C4 in bar 2 cleanly reverts to key-signature C natural (MIDI 60)!
    cross_bar = (
        "measure key:fifths:0 clef:G2 staff:1 "
        "C4 voice:1 quarter sharp tied:start staff:1 "
        "measure C4 voice:1 quarter tied:stop staff:1 C4 quarter"
    )
    parsed = parse_lmx(cross_bar)
    assert parsed.strict_valid
    merged = merge_tied_events(parsed.events)
    assert len(merged) == 2
    assert merged[0].pitch_midi == 61 and merged[0].duration_q == Fraction(2, 1)  # tied C#4 across barline
    assert merged[1].pitch_midi == 60 and merged[1].duration_q == Fraction(1, 1)  # untied C4 reverts to natural

    # Astra bug #2: durationless non-grace note MUST fail strict_valid_syntax!
    no_dur = "measure key:fifths:0 clef:G2 staff:1 C4 voice:1 staff:1 D4 quarter"
    p_nodur = parse_lmx(no_dur)
    assert not p_nodur.strict_valid
    assert any("missing duration" in e for e in p_nodur.errors)

    # Official OLiMPiC token-weighted micro-SER: sum(edit_distance) / sum(gt_tokens)
    m_short = score_lmx_pair("measure C4", "measure C4 quarter")  # 1 edit / 3 gt tokens = 0.3333
    m_long = score_lmx_pair(
        "measure C4 quarter D4 quarter E4 quarter F4 quarter G4 quarter",
        "measure C4 quarter D4 quarter E4 quarter F4 quarter G4 quarter",
    )  # 0 edits / 11 gt tokens
    agg = aggregate_scores([m_short, m_long])
    assert agg["micro_ser_edits"] == 1 and agg["micro_ser_gt_tokens"] == 14
    assert agg["micro_ser"] == round(1 / 14, 4)  # 0.0714 != macro mean 0.1666!
    assert agg["ser"] == round(0.3333 / 2, 4)


def test_cache_fingerprint_rejects_stale_entries(tmp_path: Path) -> None:
    fp1 = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        adapter_path="/tmp/a1",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=False,
        max_new_tokens=1536,
        seed=42,
        eval_dataset="eval_1493",
        split="test",
        filter_source="scanned",
        sample_ids_file=None,
        template_path=None,
        max_model_len=8192,
    )
    fp2 = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        adapter_path="/tmp/a2",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=False,
        max_new_tokens=1536,
        seed=42,
        eval_dataset="eval_1493",
        split="test",
        filter_source="scanned",
        sample_ids_file=None,
        template_path=None,
        max_model_len=8192,
    )
    fp_split = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        adapter_path="/tmp/a1",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=False,
        max_new_tokens=1536,
        seed=42,
        eval_dataset="eval_1493",
        split="dev",
        filter_source="scanned",
        sample_ids_file=None,
        template_path=None,
        max_model_len=8192,
    )
    fp_maxlen = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        adapter_path="/tmp/a1",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=False,
        max_new_tokens=1536,
        seed=42,
        eval_dataset="eval_1493",
        split="test",
        filter_source="scanned",
        sample_ids_file=None,
        template_path=None,
        max_model_len=4096,
    )
    assert fp1 != fp2
    assert fp1 != fp_split
    assert fp1 != fp_maxlen
    cache = tmp_path / "cache.jsonl"
    cache.write_text(json.dumps({"fingerprint": fp1, "idx": 0, "metrics": {}}) + "\n", encoding="utf-8")
    assert len(_load_fingerprinted_cache(cache, fp1, 10)) == 1
    assert len(_load_fingerprinted_cache(cache, fp2, 10)) == 0

    # Loud fail when fewshot_3_image_lmx directory has < 3 exemplars (never silently drop to 0-shot!)
    import sightread.eval_omr as eval_omr_mod

    one_row_dir = tmp_path / "one_exemplar"
    one_row_dir.mkdir()
    orig_loader = eval_omr_mod._load_eval_dataset
    try:
        dummy_img = Image.fromarray(np.full((64, 128, 3), 240, dtype=np.uint8), mode="RGB")
        eval_omr_mod._load_eval_dataset = lambda _spec: [{"sample_id": "ex_0", "score_id": "1", "lmx": SAMPLE_LMX, "image": dummy_img}]
        try:
            _load_fewshot_exemplars(one_row_dir, expected_count=3)
            raise AssertionError("Expected ValueError for incomplete few-shot exemplar directory")
        except ValueError as exc:
            assert "requires 3" in str(exc)
    finally:
        eval_omr_mod._load_eval_dataset = orig_loader


def test_transposition_invariant_leakage_audit_and_hard_weights() -> None:
    # Identical melody transposed up a major 2nd (+2 semitones): exact LMX differs, TI audit MUST catch it!
    c_maj = (
        "measure key:fifths:0 clef:G2 staff:1 "
        "C4 voice:1 eighth staff:1 D4 eighth E4 eighth F4 eighth G4 eighth A4 eighth B4 eighth C5 eighth "
        "D5 eighth E5 eighth"
    )
    d_maj = (
        "measure key:fifths:2 clef:G2 staff:1 "
        "D4 voice:1 eighth staff:1 E4 eighth F4 eighth G4 eighth A4 eighth B4 eighth C5 eighth D5 eighth "
        "E5 eighth F5 eighth"
    )
    assert len(extract_transposition_invariant_ngrams(c_maj, n=6)) > 0
    audit = run_label_sequence_leakage_audit([("train_1", c_maj)], [("dev_dup", d_maj)], ngram_n=6)
    assert audit["exact_lmx_duplicates"] == 0
    assert audit["max_transposition_invariant_8gram_containment"] == 1.0
    assert "dev_dup" in audit["flagged_target_work_ids"]
    assert "5058194" in EXCLUDED_DEV_DUPLICATE_SCORE_IDS
    assert "6654137" in EXCLUDED_DEV_DUPLICATE_SCORE_IDS
    assert canonical_grandstaff_piece_key("beethoven/piano-sonatas/sonata01-2/m-0-5.jpg") == "beethoven/piano-sonatas/sonata01-2"
    assert compute_hard_feature_weight("measure C4 eighth 3in2 forward quarter tied:start") > compute_hard_feature_weight("measure C4 quarter")


def test_bootstrap_ci_and_regression_scorers() -> None:
    base = [{"sample_id": f"s{i}", "score_id": f"w{i // 2}", "metrics": {"note_event_f1": 0.01}} for i in range(20)]
    cand = [{"sample_id": f"s{i}", "score_id": f"w{i // 2}", "metrics": {"note_event_f1": 0.45}} for i in range(20)]
    ci = bootstrap_score_clustered_ci(cand, "note_event_f1", n_boot=200)
    dci = paired_bootstrap_score_clustered_ci(base, cand, "note_event_f1", n_boot=200)
    assert ci["n_clusters"] == 10 and ci["mean"] == 0.45
    assert dci["delta_mean"] == 0.44 and dci["ci95_low"] > 0.40

    assert extract_gsm8k_gold("Step 1... #### 1,250") == "1250"
    assert extract_gsm8k_pred("Therefore the total is \\boxed{1,250}.") == "1250"
    assert score_docvqa_anls("The answer is October 14, 1998", ["October 14, 1998"])["anls"] == 1.0
    assert score_docvqa_anls("completely wrong", ["October 14, 1998"])["anls"] == 0.0


def test_clean_model_output_prompts_preprocess_and_demo_html() -> None:
    wrapped = f"to=self<|message|>thinking...<|eom|><|start|>assistant to=user<|message|>```lmx\n{SAMPLE_LMX}\n```<|eot|>"
    assert clean_model_output(wrapped) == SAMPLE_LMX

    msgs = build_training_messages(SAMPLE_LMX)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    ev_3shot = build_eval_messages(prompt_mode="fewshot_3_image_lmx", fewshot_exemplars=[{"lmx": SAMPLE_LMX}] * 3)
    assert len(ev_3shot) == 8  # system + 3*(user+assistant) + query user
    assert build_eval_messages(prompt_mode="native_abc")[1]["content"][1]["text"].startswith("Transcribe")
    assert build_eval_messages(prompt_mode="native_musicxml")[1]["content"][1]["text"].startswith("Transcribe")

    narrow = Image.fromarray(np.full((256, 980, 3), 245, dtype=np.uint8), mode="RGB")
    up = preprocess_score_image(narrow)
    assert up.size[1] == MIN_SYSTEM_HEIGHT
    assert estimate_visual_tokens(*up.size) <= MAX_VISUAL_TOKENS
    a1 = augment_score_image(up, np.random.default_rng(123), mode="vintage_scan")
    a2 = augment_score_image(up, np.random.default_rng(123), mode="vintage_scan")
    assert np.array_equal(np.asarray(a1), np.asarray(a2))
    assert len(dhash_image(up)) == 16

    # Demo builder sanity against committed Gate-1/Gate-2 artifacts
    results_dir = Path("sightread/results")
    if (results_dir / "gate1_pilot_eval.json").is_file():
        payload = build_demo_payload(results_dir=results_dir)
        assert len(payload["examples"]) >= 5
        tpl = Path("sightread/demo_app/template.html").read_text(encoding="utf-8")
        html = render_html(payload, tpl)
        assert "__SIGHTREAD_DEMO_DATA__" not in html
        assert "PianoSynth" in html
        assert "cc by-sa 4.0" in html.lower()
        # Self-contained with zero external script/stylesheet/image URLs or third-party brand logos (Terms §10.2)
        lower_html = html.lower()
        assert "whitecircle" not in lower_html
        assert 'src="http' not in lower_html and "src='http" not in lower_html
        assert "<script src=" not in lower_html and "<link " not in lower_html
        assert "<svg" not in lower_html

    built_demo = Path("sightread/demo_app/index.html")
    if built_demo.is_file():
        demo_html = built_demo.read_text(encoding="utf-8")
        assert "data:image/webp;base64," in demo_html
        assert "cc by-sa 4.0" in demo_html.lower()
        assert "whitecircle" not in demo_html.lower()
        assert 'src="http' not in demo_html.lower()
        assert "<script src=" not in demo_html.lower() and "<link " not in demo_html.lower()


def test_gate2_vllm_split_slicing_and_honest_demo_selector() -> None:
    def _mk_row(sample_id: str, score_id: str, f1: float) -> dict:
        return {
            "sample_id": sample_id,
            "score_id": score_id,
            "page_system": "p1_s1",
            "pred_text": SAMPLE_LMX,
            "gt_lmx": SAMPLE_LMX,
            "output_format": "lmx",
            "metrics": {
                "valid_syntax": 1.0,
                "strict_valid_syntax": 1.0,
                "n_parse_errors": 0.0,
                "clef_acc": 1.0,
                "key_acc": 1.0,
                "time_sig_acc": 1.0,
                "time_sig_hallucinated": None,
                "measure_valid_rate": 1.0,
                "gt_meter_coverage": 1.0,
                "pred_meter_coverage": 1.0,
                "measure_count_acc": 1.0,
                "pitch_only_f1": min(1.0, f1 + 0.1),
                "onset_pitch_f1": f1,
                "note_event_f1": f1,
                "bar_onset_pitch_f1": f1,
                "bar_note_event_f1": min(1.0, f1 + 0.05),
                "bar1_note_event_f1": f1,
                "rhythm_f1": f1,
                "ser": round(1.0 - f1, 4),
                "n_pred_notes": 40.0,
                "n_gt_notes": 40.0,
                "composite_reward": f1,
            },
        }

    cand = [_mk_row(f"olimpic_test_blind_{i:04d}", f"w{i}", i / 30.0) for i in range(30)] + [
        _mk_row(f"olimpic_test_scanned_{i:04d}", f"d{i}", 0.5) for i in range(5)
    ]
    base = [_mk_row(r["sample_id"], r["score_id"], 0.05) for r in cand]

    split = summarize_olimpic_all_1493(cand, seed=42)
    assert split["all_1493"]["n_evaluated"] == 35
    assert split["blind_1293"]["n_evaluated"] == 30
    assert split["dev200"]["n_evaluated"] == 5

    paired = compute_paired_split_report(base[:30], cand[:30], seed=42)
    assert paired["n_paired"] == 30
    assert paired["paired_delta_ci95_score_clustered"]["note_event_f1"]["delta_mean"] > 0.3

    demos = select_honest_blind_demos(base[:30], cand[:30])
    assert len(demos) == 7
    badges = [d["badge"] for d in demos]
    assert any("Showcase" in b for b in badges)
    assert any("Median" in b for b in badges)
    assert any("Hard Case" in b for b in badges)
    assert len({d["cand"]["score_id"] for d in demos}) == 7

    # Excluding top-scoring score_id MUST prevent it from being selected in any showcase or quantile slot
    top_sid = demos[0]["cand"]["score_id"]
    demos_excl = select_honest_blind_demos(base[:30], cand[:30], excluded_score_ids={top_sid})
    assert len(demos_excl) == 7
    assert top_sid not in {d["cand"]["score_id"] for d in demos_excl}


def test_base_revision_hub_vs_local_and_fingerprint(tmp_path: Path) -> None:
    # Hub Muse-Glimmer gets default pinned revision
    kw_hub = _resolve_hub_load_kwargs("meta-models/Muse-Glimmer-30B", PINNED_BASE_MODEL_REVISION)
    assert kw_hub == {"local_files_only": False, "revision": PINNED_BASE_MODEL_REVISION}

    # Local directory stays untouched (local_files_only=True, no revision kwarg)
    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    kw_local = _resolve_hub_load_kwargs(str(local_dir), PINNED_BASE_MODEL_REVISION)
    assert kw_local == {"local_files_only": True}

    # Another Hub repo does not inherit Muse-Glimmer's default revision unless explicitly overridden
    kw_other = _resolve_hub_load_kwargs("pranavkarra/some-merged-model", PINNED_BASE_MODEL_REVISION)
    assert kw_other == {"local_files_only": False}
    kw_other_rev = _resolve_hub_load_kwargs("pranavkarra/some-merged-model", "deadbeef")
    assert kw_other_rev == {"local_files_only": False, "revision": "deadbeef"}

    fp_greedy = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        base_revision=PINNED_BASE_MODEL_REVISION,
        adapter_path="pranavkarra/sightread-glimmer-30b-lora",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        max_new_tokens=1536,
        temperature=0.0,
        seed=42,
        eval_dataset="zzsi/olimpic",
    )
    fp_temp = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        base_revision=PINNED_BASE_MODEL_REVISION,
        adapter_path="pranavkarra/sightread-glimmer-30b-lora",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        max_new_tokens=1536,
        temperature=0.1,
        seed=42,
        eval_dataset="zzsi/olimpic",
    )
    fp_rev = compute_eval_fingerprint(
        model_path="meta-models/Muse-Glimmer-30B",
        base_revision="0000000000000000000000000000000000000000",
        adapter_path="pranavkarra/sightread-glimmer-30b-lora",
        merge_adapter=True,
        backend="hf",
        prompt_mode="zero_shot_lmx",
        force_user_channel=True,
        max_new_tokens=1536,
        temperature=0.0,
        seed=42,
        eval_dataset="zzsi/olimpic",
    )
    assert fp_greedy != fp_temp
    assert fp_greedy != fp_rev


def test_committed_gate2_showcases_are_strictly_unflagged() -> None:
    audit_path = Path("sightread/results/gate2_overlap_audit.json")
    report_path = Path("sightread/results/gate2_final_report.json")
    demo_path = Path("sightread/demo_app/index.html")
    midi_dir = Path("sightread/results/midi_demos_gate2")
    if not (audit_path.is_file() and report_path.is_file() and demo_path.is_file()):
        return

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    flagged = (
        set(audit["label_sequence_leakage_audit"]["olimpic_train_vs_test_1493"]["flagged_target_work_ids"])
        | set(audit["label_sequence_leakage_audit"]["olimpic_dev_scanned_vs_test_1493"]["flagged_target_work_ids"])
        | set(audit["label_sequence_leakage_audit"]["grandstaff_all_vs_olimpic_test_1493"]["flagged_target_work_ids"])
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    demos = report["blind_1293_midi_demos"]
    assert len(demos) == 7
    assert demos[0]["score_id"] == "6209602" and demos[0]["page_system"] == "p3-s4"
    assert any(d["score_id"] == "6351349" and d["page_system"] == "p1-s3" for d in demos)

    for dm in demos:
        assert str(dm["score_id"]) not in flagged, f"Flagged score in gate2_final_report.json: {dm}"
        for fname in dm["files"].values():
            assert (midi_dir / fname).is_file(), f"Missing MIDI artifact: {fname}"

    html = demo_path.read_text(encoding="utf-8")
    m = re.search(r"const DEMO_DATA = (\{.*?\});\n", html, re.S)
    assert m is not None
    payload = json.loads(m.group(1))
    assert len(payload["examples"]) == 7
    for ex in payload["examples"]:
        assert str(ex["score_id"]) not in flagged, f"Flagged score in demo_app/index.html: {ex['score_id']}"
        assert ex.get("scan_image", {}).get("data_uri", "").startswith("data:image/webp;base64,")
    assert "6379527" not in html
    assert "whitecircle" not in html.lower()
