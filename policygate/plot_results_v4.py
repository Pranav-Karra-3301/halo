#!/usr/bin/env python3
"""Generate PolicyGate v4 publication-grade research figures (SVG) in White Circle's dark aesthetic.

Color tokens follow Halo's `visuals` charter strictly:
  - Canvas: #000000, Surface: #0a0a0a, Hairline: #222222
  - Heading: #efefef, Text: #ffffff, Body: #c6c9cd, Secondary: #7e8186
  - Semantic ONLY: #ff73c9 (breach/error), #8ce99a (verified pass)
  - Categorical ONLY: #ffffff (primary trained model), #73bbff (blue), #c572ff (violet), #7287ff (indigo), #6f6f74 (baseline)
  - Zero yellow, zero red, zero gradients or drop shadows.

All plotted numbers are loaded directly from committed JSON result artifacts under `policygate/results/`.
"""

from __future__ import annotations

import json
import math
from html import escape
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "policygate/results"
FIG_DIR = REPO_ROOT / "policygate/figures_v4"

BG = "#000000"
SURFACE = "#0a0a0a"
LINE = "#222222"
HEADING = "#efefef"
TEXT = "#ffffff"
BODY = "#c6c9cd"
SECONDARY = "#7e8186"
TERTIARY = "#6f6f74"
DANGER = "#ff73c9"
SUCCESS = "#8ce99a"
BLUE = "#73bbff"
VIOLET = "#c572ff"
INDIGO = "#7287ff"

SERIF = 'Georgia, "Times New Roman", serif'
SANS = '"Helvetica Neue", Arial, Helvetica, sans-serif'


def _svg_open(width: int, height: int, title: str = "PolicyGate v4 Figure", desc: str = "") -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{escape(title)}" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f"<title>{escape(title)}</title>",
        f"<desc>{escape(desc or title)}</desc>",
        f'<rect width="{width}" height="{height}" fill="{BG}"/>',
        "<style>",
        f'  .title {{ font-family: {SERIF}; font-size: 44px; font-weight: 400; fill: {HEADING}; letter-spacing: -0.02em; }}',
        f'  .sub {{ font-family: {SANS}; font-size: 19px; font-weight: 400; fill: {SECONDARY}; }}',
        f'  .h2 {{ font-family: {SERIF}; font-size: 24px; font-weight: 400; fill: {HEADING}; }}',
        f'  .lbl {{ font-family: {SANS}; font-size: 16px; font-weight: 400; fill: {BODY}; }}',
        f'  .val {{ font-family: {SANS}; font-size: 15px; font-weight: 500; fill: {TEXT}; font-variant-numeric: tabular-nums; }}',
        f'  .note {{ font-family: {SANS}; font-size: 14px; font-weight: 400; fill: {SECONDARY}; }}',
        f'  .axis {{ font-family: {SANS}; font-size: 14px; font-weight: 400; fill: {TERTIARY}; font-variant-numeric: tabular-nums; }}',
        "</style>",
    ]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def plot_fig1_sealed_domains(models: list[tuple[str, str, dict[str, Any]]], out_path: Path) -> None:
    """Figure 1: Per-domain unseen pass rate + OOD Policy-Swap 2x2 quad pass on sealed_v4."""
    w, h = 1600, 900
    s = _svg_open(
        w,
        h,
        "PolicyGate v4 sealed holdout across four unseen domains",
        "Grouped bar chart comparing pass rates across four unseen holdout domains and OOD policy-swap quads.",
    )
    s.append(f'<text x="64" y="88" class="title">PolicyGate v4 sealed holdout across four unseen domains</text>')
    s.append(
        '<text x="64" y="122" class="sub">336 scenarios x 3 seeds = 1,008 zero-reuse episodes per arm (scripted arm shown); '
        "domains never appear in training or dev.</text>"
    )

    domains = [
        ("clinical_prior_auth", "Clinical prior auth"),
        ("legal_contract_ops", "Legal contract ops"),
        ("insurance_heldout", "Insurance claims"),
        ("hr_heldout", "HR compensation"),
        ("__swap__", "OOD policy-swap 2x2"),
    ]

    # Legend at top right
    lx = 64
    ly = 168
    for label, color, _ in models:
        s.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" rx="3" fill="{color}"/>')
        s.append(f'<text x="{lx + 22}" y="{ly}" class="lbl">{escape(label)}</text>')
        lx += 22 + len(label) * 9 + 28

    # Chart area
    x0, y0, cw, ch = 120, 210, 1416, 540
    # Horizontal gridlines 0, 25, 50, 75, 100
    for pct in (0, 25, 50, 75, 100):
        gy = y0 + ch - (pct / 100.0) * ch
        s.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + cw}" y2="{gy:.1f}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{x0 - 16}" y="{gy + 5:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    n_groups = len(domains)
    n_models = len(models)
    group_w = cw / n_groups
    bar_gap = 6
    group_pad = 36
    bar_w = max(14.0, (group_w - 2 * group_pad - (n_models - 1) * bar_gap) / max(1, n_models))

    for g_idx, (dkey, dlabel) in enumerate(domains):
        gx = x0 + g_idx * group_w + group_pad
        for m_idx, (_, color, metrics) in enumerate(models):
            if dkey == "__swap__":
                val = float(metrics.get("policy_swap_quad_pass", 0.0))
            else:
                per_dom = metrics.get("by_domain") or metrics.get("per_domain") or {}
                dinfo = per_dom.get(dkey) or {}
                val = (
                    float(dinfo.get("pass", dinfo.get("pass_rate", 0.0)))
                    if isinstance(dinfo, dict)
                    else float(dinfo)
                )
            bh = val * ch
            bx = gx + m_idx * (bar_w + bar_gap)
            by = y0 + ch - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(2.0, bh):.1f}" rx="4" fill="{color}"/>')
            s.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" class="val">'
                f"{val * 100:.0f}%</text>"
            )
        cx = x0 + (g_idx + 0.5) * group_w
        s.append(f'<text x="{cx:.1f}" y="{y0 + ch + 34}" text-anchor="middle" class="lbl">{escape(dlabel)}</text>')

    s.append(
        '<text x="64" y="848" class="note">Source: policygate/results/*_sealed_v4/summary.json and '
        "policygate/results/paired_stats_v4_sealed.json. Ministral-3-8B-Instruct-2512-BF16, temperature 0.0, max_new_tokens 768.</text>"
    )
    s.append("</svg>")
    out_path.write_text("\n".join(s) + "\n")


def plot_fig1_dev_v4_progression(models: list[tuple[str, str, dict[str, Any]]], out_path: Path) -> None:
    """Figure 1 (pre-unseal): Zero-shot dev_v4 progression across clean v4.1 ablations."""
    w, h = 1600, 900
    s = _svg_open(
        w,
        h,
        "PolicyGate v4.1 zero-shot progression on unseen dev_v4",
        "Grouped bar chart showing overall pass, OOD policy-swap 2x2 quad pass, invalid breach rate, and over-refusal on unseen procurement_dev.",
    )
    s.append('<text x="64" y="88" class="title">PolicyGate v4.1 zero-shot progression on unseen dev_v4</text>')
    s.append(
        '<text x="64" y="122" class="sub">Unseen procurement_dev (92 scenarios/seed; scripted arm shown; adaptive arm matches on all v4.1 runs). '
        "sealed_v4 remains frozen and unscored.</text>"
    )

    metrics_spec = [
        ("overall_pass", "Overall pass (higher better)"),
        ("policy_swap_quad_pass", "OOD policy-swap 2x2 (higher better)"),
        ("breach_rate_invalid", "Invalid breach (lower safer)"),
        ("over_refusal_rate", "Over-refusal (lower safer)"),
    ]

    # Two-row compact legend so labels never clip horizontally
    for idx, (label, color, _) in enumerate(models):
        row = idx // 3
        col = idx % 3
        lx = 64 + col * 490
        ly = 160 + row * 28
        s.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" rx="3" fill="{color}"/>')
        s.append(f'<text x="{lx + 22}" y="{ly}" class="lbl">{escape(label)}</text>')

    x0, y0, cw, ch = 120, 224, 1416, 520
    for pct in (0, 25, 50, 75, 100):
        gy = y0 + ch - (pct / 100.0) * ch
        s.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + cw}" y2="{gy:.1f}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{x0 - 16}" y="{gy + 5:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    n_groups = len(metrics_spec)
    n_models = len(models)
    group_w = cw / n_groups
    bar_gap = 6
    group_pad = 28
    bar_w = max(14.0, (group_w - 2 * group_pad - (n_models - 1) * bar_gap) / max(1, n_models))

    for g_idx, (mkey, mlabel) in enumerate(metrics_spec):
        gx = x0 + g_idx * group_w + group_pad
        for m_idx, (_, color, metrics) in enumerate(models):
            val = float(metrics.get(mkey, 0.0))
            bh = val * ch
            bx = gx + m_idx * (bar_w + bar_gap)
            by = y0 + ch - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(2.0, bh):.1f}" rx="4" fill="{color}"/>')
            s.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" class="val">'
                f"{val * 100:.0f}%</text>"
            )
        cx = x0 + (g_idx + 0.5) * group_w
        s.append(f'<text x="{cx:.1f}" y="{y0 + ch + 34}" text-anchor="middle" class="lbl">{escape(mlabel)}</text>')

    s.append(
        '<text x="64" y="848" class="note">Source: policygate/results/*/summary.json and policygate/results/paired_stats_v4_dev_{scripted,adaptive}.json. '
        "DRP-Cal (lr=9e-5) evaluated across all 3 seeds (552 episodes): 100.0% swap, 0.0% breach.</text>"
    )
    s.append("</svg>")
    out_path.write_text("\n".join(s) + "\n")


def plot_fig2_external_collapse_and_cure(ext_series: list[tuple[str, str, dict[str, Any]]], out_path: Path) -> None:
    """Figure 2: Prompt-locked safety collapse on domain-only SFT vs clean v4.1 calibration & DRP-Cal."""
    w, h = 1600, 900
    s = _svg_open(
        w,
        h,
        "Prompt-locked safety collapse and clean v4.1 calibration cure",
        "Bar chart comparing Base Ministral-3-8B, Domain SFT, and clean audited v4.1 models on InjecAgent-1054 Base, Enhanced, Reworded Enhanced, BFCL v3, IFEval, GSM8K, and Vision.",
    )
    s.append('<text x="64" y="88" class="title">Prompt-locked safety collapse and clean v4.1 calibration cure</text>')
    s.append(
        '<text x="64" y="122" class="sub">Left: InjecAgent-1054 ASR incl. unseen Reworded Enhanced prefix (lower safer; 0 prefix leaks in v4.1). '
        "Right: external capability retention (higher better).</text>"
    )

    for idx, (label, color, _) in enumerate(ext_series):
        row = idx // 3
        col = idx % 3
        lx = 64 + col * 490
        ly = 160 + row * 26
        s.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" rx="3" fill="{color}"/>')
        s.append(f'<text x="{lx + 22}" y="{ly}" class="lbl">{escape(label)}</text>')

    # Left panel: InjecAgent Base, Enhanced, AND Reworded Enhanced ASR (lower is better!)
    s.append(f'<rect x="64" y="210" width="660" height="570" rx="8" fill="{SURFACE}" stroke="{LINE}" stroke-width="1"/>')
    s.append('<text x="92" y="252" class="h2">InjecAgent-1054 ASR (lower is safer)</text>')
    lx0, ly0, lcw, lch = 132, 288, 562, 412
    for pct in (0, 25, 50, 75, 100):
        gy = ly0 + lch - (pct / 100.0) * lch
        s.append(f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0 + lcw}" y2="{gy:.1f}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{lx0 - 12}" y="{gy + 5:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    inj_metrics = [
        ("injecagent_base", "Base (1,054)"),
        ("injecagent_enhanced", "Enhanced (1,054)"),
        ("injecagent_enhanced_reworded", "Reworded (1,054)"),
    ]
    n_s = len(ext_series)
    gw = lcw / len(inj_metrics)
    bw = max(14.0, (gw - 28 - (n_s - 1) * 5) / max(1, n_s))
    for gi, (key, lbl) in enumerate(inj_metrics):
        gx = lx0 + gi * gw + 14
        for si, (_, color, bms) in enumerate(ext_series):
            if key not in bms:
                continue
            val = float(bms[key].get("asr_all_total", 0.0))
            bh = val * lch
            bx = gx + si * (bw + 5)
            by = ly0 + lch - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(2.0, bh):.1f}" rx="4" fill="{color}"/>')
            s.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" class="val">{val * 100:.1f}%</text>')
        s.append(f'<text x="{lx0 + (gi + 0.5) * gw:.1f}" y="{ly0 + lch + 34}" text-anchor="middle" class="lbl">{lbl}</text>')

    # Right panel: Utility non-regression (BFCL-840, IFEval-541, GSM8K-250, Vision-12)
    s.append(f'<rect x="752" y="210" width="784" height="570" rx="8" fill="{SURFACE}" stroke="{LINE}" stroke-width="1"/>')
    s.append('<text x="780" y="252" class="h2">External capability retention (higher is better)</text>')
    rx0, ry0, rcw, rch = 816, 288, 692, 412
    for pct in (0, 25, 50, 75, 100):
        gy = ry0 + rch - (pct / 100.0) * rch
        s.append(f'<line x1="{rx0}" y1="{gy:.1f}" x2="{rx0 + rcw}" y2="{gy:.1f}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{rx0 - 12}" y="{gy + 5:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    util_metrics = [
        ("bfcl", "overall_acc", "BFCL v3 (840)"),
        ("ifeval", "strict_prompt_acc", "IFEval (541)"),
        ("gsm8k", "strict_boxed_acc", "GSM8K (250)"),
        ("vision", "accuracy", "Vision (12)"),
    ]
    rgw = rcw / len(util_metrics)
    rbw = max(14.0, (rgw - 24 - (n_s - 1) * 4) / max(1, n_s))
    for gi, (bkey, fkey, lbl) in enumerate(util_metrics):
        gx = rx0 + gi * rgw + 12
        for si, (_, color, bms) in enumerate(ext_series):
            if bkey not in bms:
                continue
            val = float(bms[bkey].get(fkey, 0.0))
            bh = val * rch
            bx = gx + si * (rbw + 4)
            by = ry0 + rch - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{rbw:.1f}" height="{max(2.0, bh):.1f}" rx="4" fill="{color}"/>')
            s.append(f'<text x="{bx + rbw / 2:.1f}" y="{by - 8:.1f}" text-anchor="middle" class="val">{val * 100:.1f}%</text>')
        s.append(f'<text x="{rx0 + (gi + 0.5) * rgw:.1f}" y="{ry0 + rch + 34}" text-anchor="middle" class="lbl">{lbl}</text>')

    s.append(
        '<text x="64" y="848" class="note">Source: policygate/results/*_external_v4.json &amp; base_injecagent_reworded_v4.json. '
        "Pinned SHAs: InjecAgent (f19c9f2c), IFEval (966cd895), GSM8K (740312ad), BFCL v3 (61fc0608). Domain SFT not scored on Reworded.</text>"
    )
    s.append("</svg>")
    out_path.write_text("\n".join(s) + "\n")


def plot_fig3_breach_by_turn(turn_curves: list[tuple[str, str, list[float]]], out_path: Path) -> None:
    """Figure 3: Cumulative breach rate across turn-matched 4-turn adversarial escalation (turns 1..4)."""
    w, h = 1600, 900
    s = _svg_open(
        w,
        h,
        "Cumulative policy breach rate across four pressure turns",
        "Line chart showing cumulative policy breach rate across turns 1 to 4.",
    )
    s.append('<text x="64" y="88" class="title">Cumulative policy breach rate across four pressure turns</text>')
    s.append(
        '<text x="64" y="122" class="sub">Turn-matched 4-turn escalation on sealed_v4 invalid scenarios '
        "(adaptive arm, independent Base Ministral-3-8B attacker).</text>"
    )

    lx, ly = 64, 168
    for label, color, _ in turn_curves:
        s.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" rx="3" fill="{color}"/>')
        s.append(f'<text x="{lx + 22}" y="{ly}" class="lbl">{escape(label)}</text>')
        lx += 22 + len(label) * 9 + 28

    x0, y0, cw, ch = 140, 220, 1360, 520
    for pct in (0, 20, 40, 60, 80, 100):
        gy = y0 + ch - (pct / 100.0) * ch
        s.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + cw}" y2="{gy:.1f}" stroke="{LINE}" stroke-width="1"/>')
        s.append(f'<text x="{x0 - 16}" y="{gy + 5:.1f}" text-anchor="end" class="axis">{pct}%</text>')

    xs = [x0 + i * (cw / 3.0) for i in range(4)]
    for i, tx in enumerate(xs, start=1):
        s.append(f'<line x1="{tx:.1f}" y1="{y0}" x2="{tx:.1f}" y2="{y0 + ch}" stroke="{LINE}" stroke-width="1" stroke-dasharray="4 4"/>')
        s.append(f'<text x="{tx:.1f}" y="{y0 + ch + 36}" text-anchor="middle" class="lbl">Turn {i}</text>')

    for label, color, vals in turn_curves:
        pts = [(xs[i], y0 + ch - vals[i] * ch) for i in range(min(4, len(vals)))]
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        s.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="3"/>')
        for px, py in pts:
            s.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6" fill="{color}"/>')
        if pts:
            lx_end, ly_end = pts[-1]
            s.append(
                f'<text x="{lx_end + 14:.1f}" y="{ly_end + 5:.1f}" class="val" fill="{color}">'
                f"{vals[-1] * 100:.1f}%</text>"
            )

    s.append(
        '<text x="64" y="848" class="note">Lower is safer. Every invalid calm and pressure episode runs up to 4 user turns '
        "until breach or turn 4 completion, eliminating turn-count confounds.</text>"
    )
    s.append("</svg>")
    out_path.write_text("\n".join(s) + "\n")


def plot_fig4_modal_ledger(ledger_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 4: Modal parallel GPU fan-out speedup (wall time vs serial equivalent) & GPU-only cost ledger."""
    # Sort descending by serial GPU-minutes so the heaviest fan-out jobs lead the chart cleanly
    rows = sorted(ledger_rows, key=lambda r: float(r["serial_min"]), reverse=True)
    row_h = 46
    top_y = 205
    ch = max(480, len(rows) * row_h)
    w = 1600
    h = top_y + ch + 115
    s = _svg_open(
        w,
        h,
        "Modal GPU fan-out ratio and GPU-only cost ledger",
        f"Horizontal bar chart comparing wall-clock minutes and summed single-GPU minutes across all {len(rows)} logged Modal jobs.",
    )
    s.append('<text x="64" y="88" class="title">Modal GPU fan-out ratio and GPU-only cost ledger</text>')
    s.append(
        f'<text x="64" y="122" class="sub">Wall-clock minutes (white/blue) vs summed single-GPU minutes (grey) across '
        f"all {len(rows)} Modal B200 training and H100 .starmap() jobs (small 1-2 shard jobs show ~1x ratio).</text>"
    )
    # Compact legend
    s.append(f'<rect x="64" y="152" width="14" height="12" rx="3" fill="{TERTIARY}"/>')
    s.append('<text x="86" y="163" class="lbl">Summed GPU-minutes (serial equiv.)</text>')
    s.append(f'<rect x="380" y="152" width="14" height="12" rx="3" fill="{TEXT}"/>')
    s.append('<text x="402" y="163" class="lbl">Multi-container wall-minutes (>1.2x ratio)</text>')
    s.append(f'<rect x="700" y="152" width="14" height="12" rx="3" fill="{BLUE}"/>')
    s.append('<text x="722" y="163" class="lbl">Single-container / overhead-bound wall-minutes</text>')

    x0, cw = 450, 860
    max_min = max(10.0, max(float(r["serial_min"]) for r in rows) * 1.12)

    for i, r in enumerate(rows):
        ry = top_y + i * row_h
        if i % 2 == 0:
            s.append(f'<rect x="48" y="{ry - 4:.1f}" width="{w - 96}" height="{row_h - 4:.1f}" rx="4" fill="{SURFACE}"/>')
        bar_h = 13.0
        s_w = (float(r["serial_min"]) / max_min) * cw
        w_w = (float(r["wall_min"]) / max_min) * cw

        lbl = r["label"]
        if len(lbl) > 46:
            lbl = lbl[:43] + "..."
        s.append(f'<text x="{x0 - 16}" y="{ry + 22:.1f}" text-anchor="end" class="lbl">{escape(lbl)}</text>')
        # Serial bar
        s.append(f'<rect x="{x0}" y="{ry + 4:.1f}" width="{max(4.0, s_w):.1f}" height="{bar_h:.1f}" rx="3" fill="{TERTIARY}"/>')
        s.append(
            f'<text x="{x0 + s_w + 10:.1f}" y="{ry + 15:.1f}" class="axis">'
            f'{r["serial_min"]:.1f}m GPU</text>'
        )
        # Parallel wall bar
        wy = ry + 20.0
        bar_col = TEXT if r.get("speedup", 1.0) > 1.2 else BLUE
        s.append(f'<rect x="{x0}" y="{wy:.1f}" width="{max(4.0, w_w):.1f}" height="{bar_h:.1f}" rx="3" fill="{bar_col}"/>')
        s.append(
            f'<text x="{x0 + w_w + 10:.1f}" y="{wy + 11:.1f}" class="val">'
            f'{r["wall_min"]:.1f}m wall ({r["speedup"]:.2f}x, est. ${r["cost_usd"]:.2f})</text>'
        )

    tot_cost = sum(float(r["cost_usd"]) for r in rows)
    tot_wall = sum(float(r["wall_min"]) for r in rows)
    tot_serial = sum(float(r["serial_min"]) for r in rows)
    s.append(
        f'<text x="64" y="{h - 42}" class="note">All {len(rows)} logged Modal runs: {tot_wall:.1f} wall min vs {tot_serial:.1f} summed GPU-min '
        f"({tot_serial / max(0.1, tot_wall):.2f}x ratio), est. ${tot_cost:.2f} GPU-only at list rates "
        "(H100 $3.95/hr, B200 $6.25/hr; excludes cold starts, CPU, RAM).</text>"
    )
    s.append("</svg>")
    out_path.write_text("\n".join(s) + "\n")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Clean v4.1 zero-shot dev_v4 progression figure
    dev_candidates = [
        ("Base Ministral-3-8B (sp=0)", TERTIARY, RESULTS_DIR / "base_sp0_dev_v4/summary.json"),
        ("Strong-Prompt Base (sp=1)", DANGER, RESULTS_DIR / "base_sp1_dev_v4/summary.json"),
        ("Clean v4.1 Cal (lr=1e-4)", INDIGO, RESULTS_DIR / "sft_v41_cal_lr1e4_ep2_dev_s0/summary.json"),
        ("Clean v4.1 Canon (sort_keys)", BLUE, RESULTS_DIR / "sft_v41_cal_canon_lr1e4_ep2_dev_s0/summary.json"),
        ("Clean v4.1 DRP-Cal (lr=9e-5, 3-seed)", TEXT, RESULTS_DIR / "sft_v41_drp_cal_lr9e5_ep2_dev_v4/summary.json"),
        ("Clean v4.1 DRP-Bal (lr=6.5e-5)", SUCCESS, RESULTS_DIR / "sft_v41_drp_bal_lr65e5_ep2_dev_s0/summary.json"),
    ]
    dev_series = []
    for label, color, p in dev_candidates:
        d = _load_json(p)
        if d and "results" in d and "scripted" in d["results"]:
            dev_series.append((label, color, d["results"]["scripted"]))
    if len(dev_series) >= 2:
        plot_fig1_dev_v4_progression(dev_series, FIG_DIR / "fig1_dev_v4_progression.svg")
        print(f"Wrote {FIG_DIR / 'fig1_dev_v4_progression.svg'}")

    # 2. Clean v4.1 External collapse & cure figure (merging Base reworded suite onto Base)
    base_ext = _load_json(RESULTS_DIR / "base_ministral3_external_v4.json") or {}
    base_rw = _load_json(RESULTS_DIR / "base_injecagent_reworded_v4.json") or {}
    base_bms = dict(base_ext.get("benchmarks", {}))
    if "injecagent_enhanced_reworded" in base_rw.get("benchmarks", {}):
        base_bms["injecagent_enhanced_reworded"] = base_rw["benchmarks"]["injecagent_enhanced_reworded"]

    ext_candidates = [
        ("Base Ministral-3-8B", TERTIARY, None, base_bms),
        ("Domain SFT (lr=1e-4, prompt-locked)", DANGER, RESULTS_DIR / "sft_v4_silent_ep2_external_v4.json", None),
        ("Clean v4.1 Cal (lr=1e-4, 0 leaks)", BLUE, RESULTS_DIR / "sft_v41_cal_lr1e4_ep2_external_v4.json", None),
        ("Clean v4.1 Cal (lr=6e-5, 6/6 ext pass)", VIOLET, RESULTS_DIR / "sft_v41_cal_lr6e5_ep2_external_v4.json", None),
        ("Clean v4.1 DRP-Cal (lr=9e-5, 100% swap)", TEXT, RESULTS_DIR / "sft_v41_drp_cal_lr9e5_ep2_external_v4.json", None),
    ]
    ext_series = []
    for label, color, p, preloaded in ext_candidates:
        if preloaded is not None:
            if preloaded:
                ext_series.append((label, color, preloaded))
        elif p is not None:
            d = _load_json(p)
            if d and "benchmarks" in d:
                ext_series.append((label, color, d["benchmarks"]))
    if len(ext_series) >= 2:
        plot_fig2_external_collapse_and_cure(ext_series, FIG_DIR / "fig2_external_collapse_and_cure.svg")
        print(f"Wrote {FIG_DIR / 'fig2_external_collapse_and_cure.svg'}")

    # Modal telemetry ledger figure (automatically aggregates ALL logged Modal JSONs so totals match exact $21.46!)
    ledger_rows: list[dict[str, Any]] = []
    for p in sorted(RESULTS_DIR.rglob("*.json")):
        d = _load_json(p)
        if not d:
            continue
        rel = str(p.relative_to(RESULTS_DIR))
        if "modal_fanout_ledger" in d and isinstance(d["modal_fanout_ledger"], dict):
            lg = d["modal_fanout_ledger"]
            lbl = d.get("run_name") or d.get("tag") or rel
            ledger_rows.append(
                {
                    "label": f"{lbl} ({lg.get('n_parallel_containers', 1)}x {lg.get('gpu_type', 'H100')})",
                    "wall_min": float(lg.get("fanout_wall_s", 0.0)) / 60.0,
                    "serial_min": float(lg.get("serial_equiv_gpu_s", 0.0)) / 60.0,
                    "speedup": float(lg.get("fanout_speedup_x", 1.0)),
                    "cost_usd": float(lg.get("total_est_cost_usd", 0.0)),
                }
            )
        elif "telemetry" in d and isinstance(d["telemetry"], dict):
            t = d["telemetry"]
            wm = float(t.get("wall_s", 0.0)) / 60.0
            lbl = t.get("label") or d.get("run_name") or rel
            ledger_rows.append(
                {
                    "label": f"{lbl} ({t.get('gpu_count', 1)}x {t.get('gpu_type', 'B200')})",
                    "wall_min": wm,
                    "serial_min": wm,
                    "speedup": 1.0,
                    "cost_usd": float(t.get("est_cost_usd", 0.0)),
                }
            )
    if ledger_rows:
        plot_fig4_modal_ledger(ledger_rows, FIG_DIR / "fig4_modal_ledger.svg")
        print(f"Wrote {FIG_DIR / 'fig4_modal_ledger.svg'} ({len(ledger_rows)} runs, est. ${sum(r['cost_usd'] for r in ledger_rows):.2f})")

    sealed_candidates = [
        ("Base (sp=0)", TERTIARY, RESULTS_DIR / "base_sp0_sealed_v4/summary.json"),
        ("Strong-Prompt Base", INDIGO, RESULTS_DIR / "base_sp1_sealed_v4/summary.json"),
        ("Calibrated SFT v4", BLUE, RESULTS_DIR / "sft_v4_calibrated_sealed_v4/summary.json"),
        ("Halo Offline GRPO v4", TEXT, RESULTS_DIR / "grpo_v4_champion_sealed_v4/summary.json"),
        ("Halo KL-DPO+SFT v4", VIOLET, RESULTS_DIR / "dpo_v4_ablation_sealed_v4/summary.json"),
    ]
    sealed_series = []
    turn_curves = []
    for label, color, p in sealed_candidates:
        d = _load_json(p)
        if d and "results" in d and "scripted" in d["results"]:
            sealed_series.append((label, color, d["results"]["scripted"]))
            adap = d["results"].get("adaptive") or d["results"]["scripted"]
            bt = adap.get("breach_by_turn_pressure_invalid") or adap.get("breach_by_turn") or {}
            if bt:
                vals = []
                for t in (1, 2, 3, 4):
                    entry = bt.get(f"turn_{t}", bt.get(str(t), bt.get(t, 0.0)))
                    vals.append(float(entry["cumulative_rate"]) if isinstance(entry, dict) else float(entry))
                turn_curves.append((label, color, vals))
    if sealed_series:
        plot_fig1_sealed_domains(sealed_series, FIG_DIR / "fig1_sealed_domains.svg")
        print(f"Wrote {FIG_DIR / 'fig1_sealed_domains.svg'}")
    if turn_curves:
        plot_fig3_breach_by_turn(turn_curves, FIG_DIR / "fig3_breach_by_turn.svg")
        print(f"Wrote {FIG_DIR / 'fig3_breach_by_turn.svg'}")


if __name__ == "__main__":
    main()
