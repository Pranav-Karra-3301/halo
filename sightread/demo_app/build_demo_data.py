"""Generate the self-contained interactive WebAudio 'Hear the Fine-Tune' demo HTML.

Reads verified `.mid` triples (and optional stored prediction JSONL for median-band examples +
exact v2 verifier note-by-note diff), embeds compact JSON directly into `sightread/demo_app/index.html`
with ZERO external CDN dependencies and ZERO third-party brand logos.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sightread.verifier import (
    TICKS_PER_QUARTER,
    merge_tied_events,
    parse_lmx,
    read_midi_note_events,
    score_lmx_pair,
)

DEFAULT_BPM = 104.0


def _classify_notes_against_gt(
    pred_notes: list[tuple[int, int, int]], gt_notes: list[tuple[int, int, int]], bpm: float = DEFAULT_BPM
) -> list[dict[str, Any]]:
    """Annotate each predicted note as 'exact', 'onset_pitch', 'pitch_only', or 'wrong' vs ground truth."""
    sec_per_tick = 60.0 / (bpm * TICKS_PER_QUARTER)
    gt_exact = Counter(gt_notes)
    gt_op = Counter((on, p) for on, _d, p in gt_notes)
    gt_pitch = Counter(p for _on, _d, p in gt_notes)

    out: list[dict[str, Any]] = []
    for on, dur, pitch in pred_notes:
        if gt_exact[(on, dur, pitch)] > 0:
            status = "exact"
            gt_exact[(on, dur, pitch)] -= 1
            gt_op[(on, pitch)] = max(0, gt_op[(on, pitch)] - 1)
            gt_pitch[pitch] = max(0, gt_pitch[pitch] - 1)
        elif gt_op[(on, pitch)] > 0:
            status = "timing_dur"
            gt_op[(on, pitch)] -= 1
            gt_pitch[pitch] = max(0, gt_pitch[pitch] - 1)
        elif gt_pitch[pitch] > 0:
            status = "pitch_shift"
            gt_pitch[pitch] -= 1
        else:
            status = "wrong"
        out.append(
            {
                "t": round(on * sec_per_tick, 3),
                "d": round(max(60, dur) * sec_per_tick, 3),
                "p": int(pitch),
                "s": status,
            }
        )
    return out


def _gt_notes_payload(gt_notes: list[tuple[int, int, int]], bpm: float = DEFAULT_BPM) -> list[dict[str, Any]]:
    sec_per_tick = 60.0 / (bpm * TICKS_PER_QUARTER)
    return [
        {
            "t": round(on * sec_per_tick, 3),
            "d": round(max(60, dur) * sec_per_tick, 3),
            "p": int(pitch),
            "s": "gt",
        }
        for on, dur, pitch in gt_notes
    ]


def _events_to_tuples(lmx_text: str) -> list[tuple[int, int, int]]:
    evs = merge_tied_events(parse_lmx(lmx_text).events)
    return sorted((e.onset_ticks, e.duration_ticks, e.pitch_midi) for e in evs)


def build_demo_payload(
    *,
    results_dir: Path,
    predictions_jsonl: Path | None = None,
    bpm: float = DEFAULT_BPM,
) -> dict[str, Any]:
    eval_json = json.loads((results_dir / "gate1_pilot_eval.json").read_text(encoding="utf-8"))
    rescore_path = results_dir / "gate1_rescore_v2.json"
    rescore_v2 = json.loads(rescore_path.read_text(encoding="utf-8")) if rescore_path.is_file() else None
    midi_dir = results_dir / "midi_demos"

    pred_by_sample: dict[str, dict[str, Any]] = {}
    if predictions_jsonl is not None and predictions_jsonl.is_file():
        for ln in predictions_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                pred_by_sample[str(rec["sample_id"])] = rec

    examples: list[dict[str, Any]] = []

    # 1. Include all 5 verified MIDI demo triples (top-gain examples, explicitly labeled!)
    for idx, dm in enumerate(eval_json.get("midi_demos", []), 1):
        gt_notes = read_midi_note_events((midi_dir / dm["files"]["gt"]).read_bytes())
        base_notes = read_midi_note_events((midi_dir / dm["files"]["base"]).read_bytes())
        pilot_notes = read_midi_note_events((midi_dir / dm["files"]["pilot"]).read_bytes())
        sample_rec = pred_by_sample.get(dm["sample_id"])
        if sample_rec is not None:
            m_base = score_lmx_pair(sample_rec["base"]["pred_lmx"], sample_rec["pilot"]["gt_lmx"])
            m_pilot = score_lmx_pair(sample_rec["pilot"]["pred_lmx"], sample_rec["pilot"]["gt_lmx"])
        else:
            m_base = {"note_event_f1": dm["base_note_event_f1"], "pitch_only_f1": dm["base_pitch_f1"], "ser": dm["base_ser"]}
            m_pilot = {"note_event_f1": dm["pilot_note_event_f1"], "pitch_only_f1": dm["pilot_pitch_f1"], "ser": dm["pilot_ser"]}

        sec_per_tick = 60.0 / (bpm * TICKS_PER_QUARTER)
        max_tick = max(
            [on + d for on, d, _ in (gt_notes + pilot_notes)] or [TICKS_PER_QUARTER * 4]
        )
        # Trim runaway Base loops to <= 1.25x GT duration in the piano roll display so comparison stays tight
        cap_tick = int(max_tick * 1.25)
        base_trimmed = [(on, d, p) for on, d, p in base_notes if on <= cap_tick]
        examples.append(
            {
                "id": dm["demo_id"],
                "title": f"Unseen Vintage Scan #{idx} · Score {dm['score_id']} ({dm['page_system']})",
                "tier": "top_gain",
                "tier_label": "Top-Gain Showcase",
                "sample_id": dm["sample_id"],
                "score_id": dm["score_id"],
                "page_system": dm["page_system"],
                "duration_sec": round(max_tick * sec_per_tick, 2),
                "bpm": bpm,
                "metrics": {"base": m_base, "pilot": m_pilot},
                "tracks": {
                    "gt": _gt_notes_payload(gt_notes, bpm=bpm),
                    "base": _classify_notes_against_gt(base_trimmed, gt_notes, bpm=bpm),
                    "pilot": _classify_notes_against_gt(pilot_notes, gt_notes, bpm=bpm),
                },
            }
        )

    # 2. Add 2 honest representative median/p65 unseen scans (from stored predictions) for full transparency!
    if pred_by_sample:
        existing = {ex["sample_id"] for ex in examples}
        scored_all: list[tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for sid, rec in pred_by_sample.items():
            if sid in existing:
                continue
            mp = score_lmx_pair(rec["pilot"]["pred_lmx"], rec["pilot"]["gt_lmx"])
            mb = score_lmx_pair(rec["base"]["pred_lmx"], rec["pilot"]["gt_lmx"])
            if 30 <= mp["n_gt_notes"] <= 95:
                scored_all.append((float(mp["note_event_f1"]), rec, mb, mp))
        scored_all.sort(key=lambda x: x[0])
        if len(scored_all) >= 20:
            for tag, label, frac in (
                ("median", "Median Representative (~p50)", 0.50),
                ("upper_mid", "Upper-Mid Representative (~p72)", 0.72),
            ):
                _f1, rec, mb, mp = scored_all[int(frac * len(scored_all))]
                gt_n = _events_to_tuples(rec["pilot"]["gt_lmx"])
                base_n = _events_to_tuples(rec["base"]["pred_lmx"])
                pilot_n = _events_to_tuples(rec["pilot"]["pred_lmx"])
                sec_per_tick = 60.0 / (bpm * TICKS_PER_QUARTER)
                max_tick = max([on + d for on, d, _ in (gt_n + pilot_n)] or [TICKS_PER_QUARTER * 4])
                base_trim = [(on, d, p) for on, d, p in base_n if on <= int(max_tick * 1.25)]
                examples.append(
                    {
                        "id": f"rep_{tag}_score{rec['score_id']}",
                        "title": f"{label} · Score {rec['score_id']} ({rec['pilot']['page_system']})",
                        "tier": tag,
                        "tier_label": label,
                        "sample_id": rec["sample_id"],
                        "score_id": rec["score_id"],
                        "page_system": rec["pilot"]["page_system"],
                        "duration_sec": round(max_tick * sec_per_tick, 2),
                        "bpm": bpm,
                        "metrics": {"base": mb, "pilot": mp},
                        "tracks": {
                            "gt": _gt_notes_payload(gt_n, bpm=bpm),
                            "base": _classify_notes_against_gt(base_trim, gt_n, bpm=bpm),
                            "pilot": _classify_notes_against_gt(pilot_n, gt_n, bpm=bpm),
                        },
                    }
                )

    headline = {
        "n_scans": 200,
        "n_unseen_scores": 100,
        "base_note_event_f1": (rescore_v2["base_1shot_v2"]["note_event_f1"] if rescore_v2 else 0.0099),
        "pilot_note_event_f1": (rescore_v2["pilot_0shot_v2"]["note_event_f1"] if rescore_v2 else 0.3128),
        "pilot_note_event_f1_median": (rescore_v2["pilot_0shot_v2"]["note_event_f1_median"] if rescore_v2 else 0.2818),
        "pilot_bar_note_event_f1": (rescore_v2["pilot_0shot_v2"]["bar_note_event_f1"] if rescore_v2 else 0.3827),
        "pilot_pitch_f1": (rescore_v2["pilot_0shot_v2"]["pitch_only_f1"] if rescore_v2 else 0.6373),
        "pilot_ser": (rescore_v2["pilot_0shot_v2"]["ser"] if rescore_v2 else 0.357),
        "base_ser": (rescore_v2["base_1shot_v2"]["ser"] if rescore_v2 else 1.0599),
        "ci95_delta": (
            rescore_v2["bootstrap_ci95_score_clustered"]["delta_note_event_f1"] if rescore_v2 else None
        ),
        "disclosure": (
            "Gate 1 pilot (2,400 augmented synthetic/camera systems, 32 min on 1x B200; Gate 2 full SFT + "
            "real scans pending). Showcases include both top-gain unseen scans and honest p50/p72 median "
            "representatives from the 200-scan cohort."
        ),
    }
    return {"headline": headline, "examples": examples}


def build_gate2_demo_payload(
    *,
    gate2_report_json: Path,
    midi_dir: Path,
    scan_images_json: Path | None = None,
    bpm: float = DEFAULT_BPM,
) -> dict[str, Any]:
    """Build interactive WebAudio demo payload strictly from Gate-2 blind_1293 triples."""
    rep = json.loads(gate2_report_json.read_text(encoding="utf-8"))
    scan_imgs: dict[str, dict[str, Any]] = {}
    if scan_images_json is not None and scan_images_json.is_file():
        scan_imgs = json.loads(scan_images_json.read_text(encoding="utf-8"))
    blind = rep["olimpic_test_blind_1293"]
    all1493 = rep.get("olimpic_test_all_1493")
    unflagged = rep.get("olimpic_test_blind_90scores_unflagged")
    b_m = blind["base_metrics"]
    c_m = blind["candidate_metrics"]
    delta_ci = blind["paired_delta_ci95_score_clustered"]["note_event_f1"]
    win_base = rep["winning_base_mode"]
    reg_b = rep.get("regressions_200", {}).get("base", {})
    reg_c = rep.get("regressions_200", {}).get("candidate", {})

    examples: list[dict[str, Any]] = []
    for dm in rep.get("blind_1293_midi_demos", []):
        gt_notes = read_midi_note_events((midi_dir / dm["files"]["gt"]).read_bytes())
        base_notes = read_midi_note_events((midi_dir / dm["files"]["base"]).read_bytes())
        gate2_notes = read_midi_note_events((midi_dir / dm["files"]["gate2"]).read_bytes())
        sec_per_tick = 60.0 / (bpm * TICKS_PER_QUARTER)
        max_tick = max([on + d for on, d, _ in (gt_notes + gate2_notes)] or [TICKS_PER_QUARTER * 4])
        cap_tick = int(max_tick * 1.25)
        base_trimmed = [(on, d, p) for on, d, p in base_notes if on <= cap_tick]
        badge = dm["badge"]
        tier = "top_gain" if "Showcase" in badge else ("median" if "Median" in badge else "quantile")
        scan_info = scan_imgs.get(dm["demo_id"])
        examples.append(
            {
                "id": dm["demo_id"],
                "title": f"{badge} · Blind Scan · Score {dm['score_id']} ({dm['page_system']})",
                "tier": tier,
                "tier_label": badge,
                "sample_id": dm["sample_id"],
                "score_id": dm["score_id"],
                "page_system": dm["page_system"],
                "duration_sec": round(max_tick * sec_per_tick, 2),
                "bpm": bpm,
                "scan_image": scan_info,
                "metrics": {
                    "base": {
                        "note_event_f1": dm["base_note_event_f1"],
                        "pitch_only_f1": dm["base_pitch_f1"],
                        "ser": dm["base_ser"],
                    },
                    "pilot": {
                        "note_event_f1": dm["gate2_note_event_f1"],
                        "bar_note_event_f1": dm.get("gate2_bar_note_event_f1", dm["gate2_note_event_f1"]),
                        "pitch_only_f1": dm["gate2_pitch_f1"],
                        "ser": dm["gate2_ser"],
                    },
                },
                "tracks": {
                    "gt": _gt_notes_payload(gt_notes, bpm=bpm),
                    "base": _classify_notes_against_gt(base_trimmed, gt_notes, bpm=bpm),
                    "pilot": _classify_notes_against_gt(gate2_notes, gt_notes, bpm=bpm),
                },
            }
        )

    gsm_b = reg_b.get("gsm8k_100", {}).get("accuracy")
    gsm_c = reg_c.get("gsm8k_100", {}).get("accuracy")
    doc_b = reg_b.get("docvqa_100", {}).get("anls")
    doc_c = reg_c.get("docvqa_100", {}).get("anls")
    reg_note = (
        f" General regressions: GSM8K {gsm_b:.2f}->{gsm_c:.2f}, DocVQA ANLS {doc_b:.2f}->{doc_c:.2f}."
        if all(x is not None for x in (gsm_b, gsm_c, doc_b, doc_c))
        else ""
    )

    headline = {
        "n_scans": blind["n_paired"],
        "n_unseen_scores": blind["candidate_ci95_score_clustered"]["note_event_f1"]["n_clusters"],
        "base_note_event_f1": b_m["note_event_f1"],
        "pilot_note_event_f1": c_m["note_event_f1"],
        "pilot_note_event_f1_median": c_m["note_event_f1_median"],
        "pilot_bar_note_event_f1": c_m["bar_note_event_f1"],
        "pilot_pitch_f1": c_m["pitch_only_f1"],
        "pilot_ser": c_m["ser"],
        "base_ser": b_m["ser"],
        "all1493_micro_ser": (all1493["candidate_metrics"].get("micro_ser") if all1493 else None),
        "unflagged_ser": (unflagged["candidate_metrics"]["ser"] if unflagged else None),
        "unflagged_note_event_f1": (unflagged["candidate_metrics"]["note_event_f1"] if unflagged else None),
        "ci95_delta": delta_ci,
        "disclosure": (
            f"Gate 2 SightRead-Glimmer (10,926 training rows: 7,500 OLiMPiC train synthetic + 963 unique dev scans × 2 passes + 1,500 GrandStaff-LMX; Halo 1.3.1 VLM LoRA SFT) "
            f"vs strongest Base ({win_base}) on n={blind['n_paired']} blind vintage IMSLP scans held out from training and checkpoint selection, evaluated once at final eval "
            f"(greedy, max_new_tokens=1536). Includes 3 showcases + honest p75, p50/p52 medians, and p25 hard case.{reg_note}"
        ),
    }
    return {"headline": headline, "examples": examples}


def render_html(payload: dict[str, Any], template_html: str) -> str:
    marker = "__SIGHTREAD_DEMO_DATA__"
    if marker not in template_html:
        raise ValueError(f"Template missing placeholder {marker}")
    return template_html.replace(marker, json.dumps(payload, separators=(",", ":")))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SightRead-Glimmer self-contained WebAudio demo.")
    parser.add_argument("--results-dir", type=Path, default=Path("sightread/results"))
    parser.add_argument("--predictions-jsonl", type=Path, default=None)
    parser.add_argument("--gate2-report", type=Path, default=None)
    parser.add_argument("--midi-dir", type=Path, default=Path("sightread/results/midi_demos"))
    parser.add_argument("--scan-images-json", type=Path, default=None)
    parser.add_argument("--template", type=Path, default=Path("sightread/demo_app/template.html"))
    parser.add_argument("--output", type=Path, default=Path("sightread/demo_app/index.html"))
    args = parser.parse_args()
    if args.gate2_report is not None:
        payload = build_gate2_demo_payload(
            gate2_report_json=args.gate2_report,
            midi_dir=args.midi_dir,
            scan_images_json=args.scan_images_json,
        )
    else:
        payload = build_demo_payload(results_dir=args.results_dir, predictions_jsonl=args.predictions_jsonl)
    html = render_html(payload, args.template.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024:.1f} KB, {len(payload['examples'])} demos)")


if __name__ == "__main__":
    main()
