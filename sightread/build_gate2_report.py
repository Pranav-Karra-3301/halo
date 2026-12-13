"""Assemble compact Gate-2 paired report, honest blind_1293 MIDI triples, and WebAudio demo data.

Runs 100% locally on CPU from downloaded JSON summaries & scratch JSONL prediction files
(raw JSONLs stay in scratch — NEVER committed to git!).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

from sightread.verifier import (
    aggregate_scores,
    bootstrap_score_clustered_ci,
    lmx_to_midi_file,
    paired_bootstrap_score_clustered_ci,
    parse_by_format,
    parse_lmx,
    score_omr,
    write_midi_bytes,
)


def _rescore_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-score persisted predictions under current v2.1 verifier (cross-barline tie acc + strict duration)."""
    out: list[dict[str, Any]] = []
    for r in rows:
        fmt = str(r.get("output_format") or "lmx")
        pred_text = str(r.get("pred_text") or "")
        gt_lmx = str(r.get("gt_lmx") or "")
        pred_p = parse_by_format(pred_text, fmt)
        gt_p = parse_lmx(gt_lmx)
        m = score_omr(pred_p, gt_p, pred_str=(pred_text if fmt == "lmx" else ""), gt_str=gt_lmx)
        # Preserve original decoding telemetry
        orig_m = r.get("metrics") or {}
        if "truncated" in orig_m:
            m["truncated"] = float(orig_m["truncated"])
        if "gen_tokens" in orig_m:
            m["gen_tokens"] = float(orig_m["gen_tokens"])
        nr = dict(r)
        nr["metrics"] = m
        out.append(nr)
    return out


def export_paired_predictions_gz(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    out_gz: Path,
    *,
    flagged_score_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Write compact gzipped per-sample paired predictions (zero images) so judges can recompute every CI."""
    flagged = flagged_score_ids or set()
    b_aligned, c_aligned = _pair_by_sample_id(base_rows, cand_rows)
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_gz, "wt", encoding="utf-8", compresslevel=9) as gz:
        for b, c in zip(b_aligned, c_aligned, strict=True):
            sid = str(c["sample_id"])
            split_tag = (
                "blind_1293"
                if sid.startswith("olimpic_test_blind_")
                else ("dev200" if sid.startswith("olimpic_test_scanned_") else "test")
            )
            rec = {
                "sample_id": sid,
                "split_tag": split_tag,
                "score_id": str(c["score_id"]),
                "page_system": str(c.get("page_system", "")),
                "motif_flagged_vs_train": str(c["score_id"]) in flagged,
                "gt_lmx": str(c["gt_lmx"]),
                "base_format": str(b.get("output_format") or "lmx"),
                "base_pred": str(b.get("pred_text") or ""),
                "gate2_pred": str(c.get("pred_text") or ""),
                "base_metrics": b["metrics"],
                "gate2_metrics": c["metrics"],
            }
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return {"file": str(out_gz), "n_rows": len(c_aligned), "bytes": out_gz.stat().st_size}


def select_clean_reproduce_32_ids(
    cand_blind_unflagged: list[dict[str, Any]], *, count: int = 32
) -> list[dict[str, str]]:
    """Deterministically pick 32 distinct strictly-unflagged blind_1293 scores (1 scan per score)."""
    by_score: dict[str, list[dict[str, Any]]] = {}
    for r in cand_blind_unflagged:
        by_score.setdefault(str(r["score_id"]), []).append(r)
    sorted_sids = sorted(by_score.keys())
    # Evenly spaced across all 90 clean unseen test scores for representative coverage
    step = len(sorted_sids) / float(count)
    picked_sids = [sorted_sids[int(round(i * step)) % len(sorted_sids)] for i in range(count)]
    # Guarantee uniqueness
    seen: set[str] = set()
    uniq_sids: list[str] = []
    for sid in picked_sids + sorted_sids:
        if sid not in seen:
            seen.add(sid)
            uniq_sids.append(sid)
        if len(uniq_sids) >= count:
            break
    out: list[dict[str, str]] = []
    for sid in uniq_sids:
        rows = sorted(by_score[sid], key=lambda x: str(x.get("page_system", "")))
        mid = rows[len(rows) // 2]
        out.append(
            {
                "sample_id": str(mid["sample_id"]),
                "score_id": str(mid["score_id"]),
                "page_system": str(mid.get("page_system", "")),
            }
        )
    return out


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _pair_by_sample_id(
    base_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    b_map = {str(r["sample_id"]): r for r in base_rows}
    c_map = {str(r["sample_id"]): r for r in cand_rows}
    common = sorted(set(b_map.keys()) & set(c_map.keys()))
    return [b_map[k] for k in common], [c_map[k] for k in common]


def compute_paired_split_report(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired Base vs Candidate metrics + 2,000-resample score-clustered 95% CIs."""
    b_aligned, c_aligned = _pair_by_sample_id(base_rows, cand_rows)
    b_agg = aggregate_scores([r["metrics"] for r in b_aligned])
    c_agg = aggregate_scores([r["metrics"] for r in c_aligned])
    return {
        "n_paired": len(c_aligned),
        "base_metrics": b_agg,
        "candidate_metrics": c_agg,
        "candidate_ci95_score_clustered": {
            "note_event_f1": bootstrap_score_clustered_ci(c_aligned, "note_event_f1", seed=seed),
            "bar_note_event_f1": bootstrap_score_clustered_ci(c_aligned, "bar_note_event_f1", seed=seed),
            "bar1_note_event_f1": bootstrap_score_clustered_ci(c_aligned, "bar1_note_event_f1", seed=seed),
            "pitch_only_f1": bootstrap_score_clustered_ci(c_aligned, "pitch_only_f1", seed=seed),
            "ser": bootstrap_score_clustered_ci(c_aligned, "ser", seed=seed),
        },
        "paired_delta_ci95_score_clustered": {
            "note_event_f1": paired_bootstrap_score_clustered_ci(b_aligned, c_aligned, "note_event_f1", seed=seed),
            "bar_note_event_f1": paired_bootstrap_score_clustered_ci(
                b_aligned, c_aligned, "bar_note_event_f1", seed=seed
            ),
            "bar1_note_event_f1": paired_bootstrap_score_clustered_ci(
                b_aligned, c_aligned, "bar1_note_event_f1", seed=seed
            ),
            "pitch_only_f1": paired_bootstrap_score_clustered_ci(b_aligned, c_aligned, "pitch_only_f1", seed=seed),
            "ser": paired_bootstrap_score_clustered_ci(b_aligned, c_aligned, "ser", seed=seed),
        },
    }


def select_honest_blind_demos(
    base_blind: list[dict[str, Any]],
    cand_blind: list[dict[str, Any]],
    *,
    excluded_score_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select 7 honest side-by-side triples strictly from unflagged blind_1293:
      - 3 showcase (top Note-Event F1 gains, lowest SER, largest GT note count across distinct unflagged score_ids)
      - 2 honest median (around p50, distinct unflagged score_ids)
      - 1 honest hard case (around p25, unflagged)
      - 1 honest upper-quartile (around p75, unflagged)
    Every example carries its exact rank & percentile in blind_1293!
    """
    b_aligned, c_aligned = _pair_by_sample_id(base_blind, cand_blind)
    paired = list(zip(b_aligned, c_aligned, strict=True))
    n = len(paired)
    if n == 0:
        return []
    excluded = {str(s) for s in (excluded_score_ids or ())}

    # Sort ascending by candidate Note-Event F1 to assign exact percentiles across full blind_1293
    by_f1 = sorted(paired, key=lambda bp: (bp[1]["metrics"]["note_event_f1"], bp[1]["metrics"]["bar_note_event_f1"]))
    pct_by_sid = {bp[1]["sample_id"]: round(100.0 * idx / max(1, n - 1), 1) for idx, bp in enumerate(by_f1)}

    chosen: list[dict[str, Any]] = []
    used_sample_ids: set[str] = set()
    used_score_ids: set[str] = set()

    def _add(b_row: dict[str, Any], c_row: dict[str, Any], badge: str) -> None:
        used_sample_ids.add(str(c_row["sample_id"]))
        used_score_ids.add(str(c_row["score_id"]))
        chosen.append(
            {
                "badge": badge,
                "percentile": pct_by_sid[c_row["sample_id"]],
                "base": b_row,
                "cand": c_row,
            }
        )

    # 1. 3 top-gain showcase triples (distinct strictly-unflagged unseen score_ids, lowest SER, GT >= 20 notes)
    by_gain = sorted(
        paired,
        key=lambda bp: (
            bp[1]["metrics"]["note_event_f1"] - bp[0]["metrics"]["note_event_f1"],
            bp[1]["metrics"]["note_event_f1"],
            -float(bp[1]["metrics"].get("ser", 1.0)),
            bp[1]["metrics"].get("n_gt_notes", 0),
        ),
        reverse=True,
    )
    top_n = 0
    for b_row, c_row in by_gain:
        if top_n >= 3:
            break
        sid = str(c_row["score_id"])
        if sid in used_score_ids or sid in excluded:
            continue
        if float(c_row["metrics"].get("n_gt_notes", 0)) < 20:
            continue
        top_n += 1
        _add(b_row, c_row, f"Showcase #{top_n} (p{pct_by_sid[c_row['sample_id']]:.0f})")

    # 2. Honest quantile slices: p75, two around p50 (median), and p25 (hard case)
    quantile_targets = [
        (0.75, "Upper Quartile (p75)"),
        (0.50, "Honest Median #1 (p50)"),
        (0.52, "Honest Median #2 (p52)"),
        (0.25, "Hard Case (p25)"),
    ]
    for q, label in quantile_targets:
        center = min(n - 1, max(0, int(round(q * (n - 1)))))
        picked = None
        for offset in range(0, min(80, n)):
            for idx in (center + offset, center - offset):
                if 0 <= idx < n:
                    b_row, c_row = by_f1[idx]
                    sid = str(c_row["score_id"])
                    if str(c_row["sample_id"]) in used_sample_ids or sid in used_score_ids or sid in excluded:
                        continue
                    if float(c_row["metrics"].get("n_gt_notes", 0)) < 15:
                        continue
                    picked = (b_row, c_row)
                    break
            if picked is not None:
                break
        if picked is not None:
            _add(picked[0], picked[1], label)

    return chosen


def export_gate2_blind_midis(
    selected_demos: list[dict[str, Any]],
    midi_dir: Path,
) -> list[dict[str, Any]]:
    """Write compact Format-1 .mid triples for all selected blind_1293 demos (with tie lengthening)."""
    midi_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old pilot MIDI files in target dir
    for old in midi_dir.glob("*.mid"):
        old.unlink()

    manifest: list[dict[str, Any]] = []
    for idx, item in enumerate(selected_demos, 1):
        b_row = item["base"]
        c_row = item["cand"]
        slug = f"blind_{idx:02d}_score{c_row['score_id']}"
        gt_path = midi_dir / f"{slug}_gt.mid"
        base_path = midi_dir / f"{slug}_base.mid"
        cand_path = midi_dir / f"{slug}_gate2.mid"

        lmx_to_midi_file(str(c_row["gt_lmx"]), gt_path)
        b_fmt = str(b_row.get("output_format") or "lmx")
        b_parsed = parse_by_format(str(b_row.get("pred_text") or ""), b_fmt)
        base_path.write_bytes(write_midi_bytes(b_parsed.events))
        c_parsed = parse_lmx(str(c_row.get("pred_text") or ""))
        cand_path.write_bytes(write_midi_bytes(c_parsed.events))

        manifest.append(
            {
                "demo_id": slug,
                "badge": item["badge"],
                "percentile": item["percentile"],
                "sample_id": c_row["sample_id"],
                "score_id": c_row["score_id"],
                "page_system": c_row.get("page_system", ""),
                "base_output_format": b_fmt,
                "base_note_event_f1": round(float(b_row["metrics"]["note_event_f1"]), 4),
                "gate2_note_event_f1": round(float(c_row["metrics"]["note_event_f1"]), 4),
                "gate2_bar_note_event_f1": round(float(c_row["metrics"]["bar_note_event_f1"]), 4),
                "base_pitch_f1": round(float(b_row["metrics"]["pitch_only_f1"]), 4),
                "gate2_pitch_f1": round(float(c_row["metrics"]["pitch_only_f1"]), 4),
                "base_ser": round(float(b_row["metrics"]["ser"]), 4),
                "gate2_ser": round(float(c_row["metrics"]["ser"]), 4),
                "files": {"gt": gt_path.name, "base": base_path.name, "gate2": cand_path.name},
            }
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gate-2 paired summary + blind_1293 MIDI demos.")
    parser.add_argument("--base-suite-json", type=Path, required=True)
    parser.add_argument("--cand-suite-json", type=Path, required=True)
    parser.add_argument("--base-1493-jsonl", type=Path, required=True)
    parser.add_argument("--cand-1493-jsonl", type=Path, required=True)
    parser.add_argument("--base-gs100-jsonl", type=Path, required=True)
    parser.add_argument("--cand-gs100-jsonl", type=Path, required=True)
    parser.add_argument("--out-summary-json", type=Path, required=True)
    parser.add_argument("--midi-dir", type=Path, required=True)
    parser.add_argument("--overlap-audit-json", type=Path, default=Path("sightread/results/gate2_overlap_audit.json"))
    parser.add_argument("--predictions-dir", type=Path, default=Path("sightread/results/predictions"))
    parser.add_argument("--reproduce-32-out", type=Path, default=Path("sightread/reproduce_32_ids.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    base_suite = json.loads(args.base_suite_json.read_text(encoding="utf-8"))
    cand_suite = json.loads(args.cand_suite_json.read_text(encoding="utf-8"))
    overlap_audit = (
        json.loads(args.overlap_audit_json.read_text(encoding="utf-8"))
        if args.overlap_audit_json.is_file()
        else {}
    )
    flagged_test_sids = set(
        overlap_audit.get("label_sequence_leakage_audit", {})
        .get("olimpic_train_vs_test_1493", {})
        .get("flagged_target_work_ids", [])
    )

    print("[build_gate2_report] Re-scoring all 1,493 OLiMPiC + 100 GrandStaff pairs under v2.1 verifier...")
    base_1493 = _rescore_rows(_load_jsonl(args.base_1493_jsonl))
    cand_1493 = _rescore_rows(_load_jsonl(args.cand_1493_jsonl))
    base_gs = _rescore_rows(_load_jsonl(args.base_gs100_jsonl))
    cand_gs = _rescore_rows(_load_jsonl(args.cand_gs100_jsonl))

    # GT self-check on all 1,493 references under v2.1 verifier
    gt_strict_ok = sum(1 for r in cand_1493 if parse_lmx(str(r["gt_lmx"])).strict_valid)
    print(f"[build_gate2_report] GT self-check strict_valid: {gt_strict_ok}/{len(cand_1493)}")

    base_blind = [r for r in base_1493 if str(r.get("sample_id", "")).startswith("olimpic_test_blind_")]
    cand_blind = [r for r in cand_1493 if str(r.get("sample_id", "")).startswith("olimpic_test_blind_")]
    base_blind_90 = [r for r in base_blind if str(r["score_id"]) not in flagged_test_sids]
    cand_blind_90 = [r for r in cand_blind if str(r["score_id"]) not in flagged_test_sids]
    base_dev200 = [r for r in base_1493 if str(r.get("sample_id", "")).startswith("olimpic_test_scanned_")]
    cand_dev200 = [r for r in cand_1493 if str(r.get("sample_id", "")).startswith("olimpic_test_scanned_")]

    # Export gzipped per-sample paired predictions so judges can recompute every metric & CI from git
    gz_1493 = export_paired_predictions_gz(
        base_1493, cand_1493, args.predictions_dir / "olimpic_all1493_paired.jsonl.gz", flagged_score_ids=flagged_test_sids
    )
    gz_gs100 = export_paired_predictions_gz(
        base_gs, cand_gs, args.predictions_dir / "grandstaff_test100_paired.jsonl.gz"
    )

    # Export clean 32-scan stratified strictly-unflagged blind_1293 IDs for reproduce.sh
    repro_32 = select_clean_reproduce_32_ids(cand_blind_90, count=32)
    args.reproduce_32_out.write_text(
        json.dumps(
            {
                "dataset": "zzsi/olimpic",
                "revision": "f267af6c946503e1562fe7ef4110a407038504dc",
                "split": "test",
                "source_filter": "scanned",
                "n_samples": len(repro_32),
                "n_distinct_unflagged_scores": len({x["score_id"] for x in repro_32}),
                "excluded_motif_flagged_scores": sorted(flagged_test_sids),
                "samples": repro_32,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    repro_sids = {x["sample_id"] for x in repro_32}
    base_repro32 = [r for r in base_blind_90 if str(r["sample_id"]) in repro_sids]
    cand_repro32 = [r for r in cand_blind_90 if str(r["sample_id"]) in repro_sids]

    dev_vs_test_flagged_sids = set(
        overlap_audit.get("label_sequence_leakage_audit", {})
        .get("olimpic_dev_scanned_vs_test_1493", {})
        .get("flagged_target_work_ids", [])
    )
    all_demo_excluded_sids = flagged_test_sids | dev_vs_test_flagged_sids
    selected = select_honest_blind_demos(base_blind, cand_blind, excluded_score_ids=all_demo_excluded_sids)
    midi_manifest = export_gate2_blind_midis(selected, args.midi_dir)

    report = {
        "schema": "sightread_gate2_final_report_v2_1",
        "verifier_version": "v2.1_crossbar_tie_and_strict_dur",
        "gt_1493_strict_valid_count": gt_strict_ok,
        "winning_base_mode": base_suite["winning_base_mode"],
        "base_dev50_selection": {
            m: {
                "note_event_f1": v["metrics"]["note_event_f1"],
                "bar_note_event_f1": v["metrics"]["bar_note_event_f1"],
                "pitch_only_f1": v["metrics"]["pitch_only_f1"],
                "valid_syntax": v["metrics"]["valid_syntax"],
            }
            for m, v in base_suite["dev50_selection"].items()
        },
        "flagged_test_scores_excluded_in_90score_slice": sorted(flagged_test_sids),
        "olimpic_test_blind_1293": compute_paired_split_report(base_blind, cand_blind, seed=args.seed),
        "olimpic_test_blind_90scores_unflagged": compute_paired_split_report(base_blind_90, cand_blind_90, seed=args.seed),
        "olimpic_test_reproduce_32_vllm_ref": compute_paired_split_report(base_repro32, cand_repro32, seed=args.seed),
        "olimpic_test_all_1493": compute_paired_split_report(base_1493, cand_1493, seed=args.seed),
        "olimpic_test_dev200": compute_paired_split_report(base_dev200, cand_dev200, seed=args.seed),
        "grandstaff_test_100": compute_paired_split_report(base_gs, cand_gs, seed=args.seed),
        "dev_20scores_253_candidate": cand_suite.get("dev_20scores_253", {}),
        "regressions_200": {
            "base": {
                "gsm8k_100": {k: v for k, v in base_suite["regressions_200"]["gsm8k_100"].items() if k != "details"},
                "docvqa_100": {k: v for k, v in base_suite["regressions_200"]["docvqa_100"].items() if k != "details"},
            },
            "candidate": {
                "gsm8k_100": {k: v for k, v in cand_suite["regressions_200"]["gsm8k_100"].items() if k != "details"},
                "docvqa_100": {k: v for k, v in cand_suite["regressions_200"]["docvqa_100"].items() if k != "details"},
            },
        },
        "paired_predictions_archives": {"olimpic_all_1493": gz_1493, "grandstaff_test_100": gz_gs100},
        "blind_1293_midi_demos": midi_manifest,
    }
    args.out_summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    b1293 = report["olimpic_test_blind_1293"]["candidate_metrics"]
    b90 = report["olimpic_test_blind_90scores_unflagged"]["candidate_metrics"]
    print(
        f"Wrote {args.out_summary_json}: blind_1293 NoteF1={b1293['note_event_f1']} SER={b1293['ser']} | "
        f"blind_90scores_unflagged (n={b90['n']}) NoteF1={b90['note_event_f1']} SER={b90['ser']} | "
        f"gz={gz_1493['bytes']//1024}KB + {gz_gs100['bytes']//1024}KB"
    )


if __name__ == "__main__":
    main()
