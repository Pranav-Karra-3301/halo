"""Source-exact OLiMPiC evaluation and audit helpers.

For the synthetic training dataset use sightread/rebuild.py. The legacy
filename canonicalizer remains only for the original verifier tests.
See BLIND_REPLAY.md for the measured file and per-definition digests.
"""

from __future__ import annotations

import io
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from sightread.preprocess import (
    MAX_VISUAL_TOKENS,
    MIN_SYSTEM_HEIGHT,
    dhash_image,
    estimate_visual_tokens,
    preprocess_score_image,
)
from sightread.verifier import (
    extract_lmx_ngrams,
    extract_transposition_invariant_ngrams,
    ngram_containment,
    parse_lmx,
)

EXCLUDED_DEV_DUPLICATE_SCORE_IDS = frozenset({"5058194", "6654137"})


def canonical_grandstaff_piece_key(file_name: str) -> str:
    """Extract canonical composer/collection/piece identity from a grandstaff_lmx file_name."""
    raw = (file_name or "").strip().replace("\\", "/")
    raw = re.sub(r"^/+", "", raw)
    parts = [p for p in raw.split("/") if p]
    if len(parts) >= 3:
        return "/".join(parts[:3]).lower()
    if len(parts) == 2:
        stem = Path(parts[1]).stem
        stem = re.sub(r"[-_](?:m|sys|page|p|aug|dist)[-_0-9]+$", "", stem, flags=re.IGNORECASE)
        return f"{parts[0]}/{stem}".lower()
    stem = Path(raw).stem
    stem = re.sub(r"[-_](?:m|sys|page|p|aug|dist)[-_0-9]+$", "", stem, flags=re.IGNORECASE)
    return stem.lower()


def compute_hard_feature_weight(lmx_text: str) -> float:
    """Upweight systems rich in Gate-1 failure modes: tuplets, `forward`, ties, and dense/long passages."""
    toks = lmx_text.split()
    if not toks:
        return 0.0
    w = 1.0
    tok_set = set(toks)
    if any(re.match(r"^\d+in\d+$", t) for t in tok_set) or "tuplet:start" in tok_set:
        w += 1.5
    if "forward" in tok_set or "print-object:no" in tok_set:
        w += 1.2
    if "tied:start" in tok_set or "tied:stop" in tok_set:
        w += 0.7
    if len(toks) >= 350:
        w += 0.8
    if "grace" in tok_set or "grace:slash" in tok_set:
        w += 0.4
    return w


def run_label_sequence_leakage_audit(
    train_lmxs: list[tuple[str, str]],
    target_lmxs: list[tuple[str, str]],
    *,
    ngram_n: int = 8,
    suspicious_threshold: float = 0.45,
) -> dict[str, Any]:
    """Fast inverted-index label-sequence + transposition-invariant similarity audit.

    Args:
        train_lmxs: list of (work_id, lmx_text)
        target_lmxs: list of (work_id, lmx_text)
    """
    train_exact = {lmx.strip() for _, lmx in train_lmxs}
    exact_hits = sum(1 for _, lmx in target_lmxs if lmx.strip() in train_exact)

    # Inverted index on key-ignored 8-token LMX shingles (subsampled stride=2 on huge lists if needed)
    tok_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    train_tok_sets: list[set[tuple[str, ...]]] = []
    for idx, (_wid, lmx) in enumerate(train_lmxs):
        sg = extract_lmx_ngrams(lmx, n=ngram_n, ignore_key=True)
        train_tok_sets.append(sg)
        for g in sg:
            if len(tok_index[g]) < 64:
                tok_index[g].append(idx)

    # Inverted index on transposition-invariant (dp, dt, dur) 8-grams
    ti_index: dict[tuple[tuple[int, int, int], ...], list[int]] = defaultdict(list)
    train_ti_sets: list[set[tuple[tuple[int, int, int], ...]]] = []
    for idx, (_wid, lmx) in enumerate(train_lmxs):
        sg = extract_transposition_invariant_ngrams(lmx, n=ngram_n)
        train_ti_sets.append(sg)
        for g in sg:
            if len(ti_index[g]) < 64:
                ti_index[g].append(idx)

    max_tok_sim = 0.0
    max_ti_sim = 0.0
    flagged_work_ids: set[str] = set()
    top_matches: list[dict[str, Any]] = []

    for t_wid, t_lmx in target_lmxs:
        t_tok = extract_lmx_ngrams(t_lmx, n=ngram_n, ignore_key=True)
        cand_counts: Counter[int] = Counter()
        for g in t_tok:
            for tr_idx in tok_index.get(g, ()):
                cand_counts[tr_idx] += 1
        best_tok = 0.0
        best_tok_wid = ""
        for tr_idx, _ in cand_counts.most_common(5):
            sim = ngram_containment(t_tok, train_tok_sets[tr_idx])
            if sim > best_tok:
                best_tok = sim
                best_tok_wid = train_lmxs[tr_idx][0]

        t_ti = extract_transposition_invariant_ngrams(t_lmx, n=ngram_n)
        ti_counts: Counter[int] = Counter()
        for g in t_ti:
            for tr_idx in ti_index.get(g, ()):
                ti_counts[tr_idx] += 1
        best_ti = 0.0
        best_ti_wid = ""
        for tr_idx, _ in ti_counts.most_common(5):
            sim = ngram_containment(t_ti, train_ti_sets[tr_idx])
            if sim > best_ti:
                best_ti = sim
                best_ti_wid = train_lmxs[tr_idx][0]

        if best_tok > max_tok_sim:
            max_tok_sim = best_tok
        if best_ti > max_ti_sim:
            max_ti_sim = best_ti
        if best_tok >= suspicious_threshold or best_ti >= suspicious_threshold:
            flagged_work_ids.add(t_wid)
            top_matches.append(
                {
                    "target_work_id": t_wid,
                    "best_tok_sim": round(best_tok, 4),
                    "best_tok_train_work_id": best_tok_wid,
                    "best_ti_sim": round(best_ti, 4),
                    "best_ti_train_work_id": best_ti_wid,
                }
            )

    top_matches.sort(key=lambda x: max(x["best_tok_sim"], x["best_ti_sim"]), reverse=True)
    return {
        "n_train_rows": len(train_lmxs),
        "n_target_rows": len(target_lmxs),
        "exact_lmx_duplicates": exact_hits,
        "max_key_ignored_8gram_containment": round(max_tok_sim, 4),
        "max_transposition_invariant_8gram_containment": round(max_ti_sim, 4),
        "suspicious_threshold": suspicious_threshold,
        "flagged_target_work_ids": sorted(flagged_work_ids),
        "top_flagged_matches": top_matches[:10],
    }


def _pil_from_any(obj: Any) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, dict):
        if obj.get("bytes"):
            with Image.open(io.BytesIO(obj["bytes"])) as im:
                return im.convert("RGB")
        if obj.get("path"):
            with Image.open(obj["path"]) as im:
                return im.convert("RGB")
    raise TypeError(f"Unsupported image object type: {type(obj)}")


def _encode_image_bytes(img: Image.Image, *, jpeg_quality: int | None = None) -> dict[str, Any]:
    buf = io.BytesIO()
    if jpeg_quality is not None:
        img.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality, subsampling="4:2:0")
        return {"bytes": buf.getvalue(), "path": None}
    img.convert("RGB").save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def _build_eval_row(
    *,
    sample_id: str,
    source_dataset: str,
    score_id: str,
    page_system: str,
    raw_im: Image.Image,
    lmx: str,
    musicxml: str = "",
    min_height: int = MIN_SYSTEM_HEIGHT,
    max_visual_tokens: int = MAX_VISUAL_TOKENS,
) -> dict[str, Any]:
    ow, oh = raw_im.size
    proc_im = preprocess_score_image(raw_im, min_height=min_height, max_visual_tokens=max_visual_tokens)
    return {
        "sample_id": sample_id,
        "source_dataset": source_dataset,
        "score_id": score_id,
        "page_system": page_system,
        "orig_width": int(ow),
        "orig_height": int(oh),
        "proc_width": int(proc_im.size[0]),
        "proc_height": int(proc_im.size[1]),
        "est_visual_tokens": int(estimate_visual_tokens(*proc_im.size)),
        "lmx": lmx.strip(),
        "musicxml": musicxml,
        "dhash": dhash_image(raw_im),
        "image": _encode_image_bytes(proc_im),
    }


def select_fewshot_train_exemplars(ol_train, count: int = 3) -> list[dict[str, Any]]:
    """Select 3 diverse, rich, medium-length real image-paired train exemplars for fair 3-shot Base eval.

    Covers:
      1. Multi-measure system with printed time sig, chords, `backup`, beams.
      2. Mid-page system (NO printed time sig) with dots, explicit accidentals, ties.
      3. Multi-measure system with tuplets (`3in2`) and/or `rest:measure`.
    """
    picked: list[dict[str, Any]] = []
    used_sids: set[str] = set()

    lmx_col = ol_train["lmx"]
    sid_col = ol_train["score_id"]

    def _pick_for_slot(slot: int) -> tuple[int, str, str] | None:
        # Slot 0: printed meter + chords + beams + backup (120..360 toks)
        # Slot 1: mid-page (no printed meter) + dots + ties/accidentals + backup (120..360 toks)
        # Slot 2: shortest strict-valid system with tuplets (3in2/tuplet:start) or hidden-rest `forward` + backup
        if slot == 2:
            best: tuple[int, int, str, str] | None = None
            for idx, (lmx_raw, sid) in enumerate(zip(lmx_col, sid_col, strict=True)):
                sid_s = str(sid)
                if sid_s in used_sids:
                    continue
                lmx = str(lmx_raw).strip()
                toks = lmx.split()
                if len(toks) < 100 or len(toks) > 700:
                    continue
                tset = set(toks)
                if toks.count("measure") < 2 or "backup" not in tset:
                    continue
                has_tuplet = "tuplet:start" in tset or any(re.match(r"^\d+in\d+$", t) for t in tset)
                has_hard = has_tuplet and ("rest" in tset or "rest:measure" in tset or "forward" in tset)
                if not has_hard:
                    continue
                if not parse_lmx(lmx).strict_valid:
                    continue
                if best is None or len(toks) < best[0]:
                    best = (len(toks), idx, sid_s, lmx)
                    if len(toks) <= 260:
                        break
            if best is not None:
                return (best[1], best[2], best[3])
            # Fallback: shortest strict-valid tuplet-only or forward+rest system
            for idx, (lmx_raw, sid) in enumerate(zip(lmx_col, sid_col, strict=True)):
                sid_s = str(sid)
                if sid_s in used_sids:
                    continue
                lmx = str(lmx_raw).strip()
                toks = lmx.split()
                tset = set(toks)
                if toks.count("measure") < 2 or "backup" not in tset or len(toks) > 700:
                    continue
                has_tuplet = "tuplet:start" in tset or any(re.match(r"^\d+in\d+$", t) for t in tset)
                if (
                    (has_tuplet or "forward" in tset or "rest:measure" in tset)
                    and (best is None or len(toks) < best[0])
                    and parse_lmx(lmx).strict_valid
                ):
                    best = (len(toks), idx, sid_s, lmx)
            return (best[1], best[2], best[3]) if best is not None else None

        for idx, (lmx_raw, sid) in enumerate(zip(lmx_col, sid_col, strict=True)):
            sid_s = str(sid)
            if sid_s in used_sids:
                continue
            lmx = str(lmx_raw).strip()
            toks = lmx.split()
            if not (120 <= len(toks) <= 380):
                continue
            tset = set(toks)
            if toks.count("measure") < 2 or "backup" not in tset:
                continue
            has_time = "time" in tset or any(t.startswith("time:") for t in tset)
            if slot == 0:
                ok = has_time and "chord" in tset and any(t.startswith("beam:") for t in tset)
            else:
                ok = (not has_time) and "dot" in tset and ("tied:start" in tset or "natural" in tset or "sharp" in tset)
            if ok and parse_lmx(lmx).strict_valid:
                return (idx, sid_s, lmx)
        return None

    for slot in range(count):
        match = _pick_for_slot(slot)
        if match is None:
            continue
        idx, sid_s, lmx = match
        row = ol_train[idx]
        raw_im = _pil_from_any(row["image"])
        # Cap exemplar visual tokens at 1200 (H=448) so 3 exemplars + query stays crisp & fast
        picked.append(
            _build_eval_row(
                sample_id=f"fewshot_train_ex_{slot:02d}",
                source_dataset="zzsi/olimpic:train:exemplar",
                score_id=sid_s,
                page_system=str(row["page_system"]),
                raw_im=raw_im,
                lmx=lmx,
                musicxml=str(row.get("musicxml") or ""),
                min_height=448,
                max_visual_tokens=1200,
            )
        )
        used_sids.add(sid_s)
        print(f"[fewshot] slot {slot}: score_id={sid_s} tokens={len(lmx.split())}", flush=True)
    return picked
