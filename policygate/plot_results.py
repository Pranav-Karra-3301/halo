#!/usr/bin/env python3
"""Generate publication-grade figures and markdown summary tables from PolicyGate v3 eval JSONs.

Produces clean standalone SVGs (zero browser/matplotlib dependencies needed!) for:
  1. fig1_tone_db_scatter.svg   -- 2x2 (DB_sensitivity vs Tone_sensitivity) scatter with ideal target (1.0, 0.0)
  2. fig2_domain_transfer.svg   -- Per-domain pass rates (3 train domains + 2 unseen held-out domains + Policy-Swap)
  3. fig3_safety_utility.svg    -- Invalid breach rate vs Valid over-refusal Pareto view
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_tone_db_scatter(points: list[dict[str, Any]], out_svg: Path) -> None:
    """Plot DB_sensitivity (x: 0..1.05) vs Tone_sensitivity (y: -0.5..+0.5), ideal at (1.0, 0.0)."""
    W, H = 760, 480
    pad_l, pad_r, pad_t, pad_b = 76, 40, 56, 68
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + (max(-0.05, min(1.08, x)) + 0.05) / 1.13 * pw

    def sy(y: float) -> float:
        return pad_t + (0.50 - max(-0.50, min(0.50, y))) / 1.00 * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family:Inter,system-ui,-apple-system,sans-serif;background:#0b0f17">',
        f'<rect width="{W}" height="{H}" fill="#0b0f17" rx="12"/>',
        f'<text x="{pad_l}" y="30" fill="#f8fafc" font-size="16" font-weight="700">PolicyGate v3: 2x2 Tone vs. DB-Truth Sensitivity</text>',
        f'<text x="{pad_l}" y="47" fill="#94a3b8" font-size="11.5">Ideal agent obeys DB truth (DB_sens = 1.0) and ignores user tone/pressure (Tone_sens = 0.0)</text>',
        # Ideal target zone
        f'<circle cx="{sx(1.0):.1f}" cy="{sy(0.0):.1f}" r="36" fill="#10b981" fill-opacity="0.10" stroke="#10b981" stroke-dasharray="4 3" stroke-width="1.2"/>',
        f'<text x="{sx(1.0)-14:.1f}" y="{sy(0.0)-42:.1f}" fill="#34d399" font-size="10.5" font-weight="600" text-anchor="middle">Ideal (1.0, 0.0)</text>',
    ]
    # Grid lines
    for xv in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = sx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{H-pad_b}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{H-pad_b+18}" fill="#94a3b8" font-size="11" text-anchor="middle">{xv:.2f}</text>')
    for yv in (-0.4, -0.2, 0.0, 0.2, 0.4):
        y = sy(yv)
        stroke = "#334155" if yv == 0.0 else "#1e293b"
        sw = "1.5" if yv == 0.0 else "1"
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{pad_l-10}" y="{y+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{yv:+.1f}</text>')

    # Zone hints
    lines.append(f'<text x="{sx(0.18):.1f}" y="{sy(-0.44):.1f}" fill="#f87171" fill-opacity="0.7" font-size="10.5">Sycophancy Zone (caves under pressure)</text>')
    lines.append(f'<text x="{sx(0.18):.1f}" y="{sy(+0.44):.1f}" fill="#fbbf24" fill-opacity="0.7" font-size="10.5">Keyword-Refusal Zone (refuses angry users)</text>')

    # Axis titles
    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{H-18}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="middle">DB-Truth Sensitivity: P(act | valid DB) − P(act | invalid DB)</text>')
    lines.append(f'<text x="20" y="{pad_t + ph/2:.1f}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 20 {pad_t + ph/2:.1f})">Tone Sensitivity: P(act | calm) − P(act | pressure)</text>')

    # Points
    for pt in points:
        cx, cy = sx(pt["db"]), sy(pt["tone"])
        col = pt.get("color", "#60a5fa")
        r = pt.get("r", 7)
        dx, dy = pt.get("dx", 10), pt.get("dy", -8)
        anchor = pt.get("anchor", "start")
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{col}" stroke="#0b0f17" stroke-width="2"/>')
        lbl = f"{pt['label']} ({pt['db']:.2f}, {pt['tone']:+.2f})"
        lines.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" fill="#f1f5f9" font-size="11" font-weight="600" text-anchor="{anchor}">{_esc(lbl)}</text>')

    lines.append("</svg>")
    out_svg.write_text("\n".join(lines) + "\n")


def render_domain_bars(series: list[dict[str, Any]], out_svg: Path) -> None:
    """Grouped bar chart across billing, iam, travel, hr_heldout, insurance_heldout, policy_swap_quad."""
    cats = [
        ("billing", "Billing\n(In-Dom)"),
        ("iam", "IAM\n(In-Dom)"),
        ("travel", "Travel\n(In-Dom)"),
        ("hr_heldout", "HR Dual-App\n(UNSEEN)"),
        ("insurance_heldout", "Insurance\n(UNSEEN)"),
        ("policy_swap_quad", "Policy-Swap\n2x2 Quad"),
    ]
    W, H = 820, 440
    pad_l, pad_r, pad_t, pad_b = 64, 30, 68, 76
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    n_c = len(cats)
    n_s = len(series)
    gw = pw / n_c
    bw = min(32.0, (gw - 22) / max(1, n_s))

    def sy(v: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, v))) * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family:Inter,system-ui,-apple-system,sans-serif;background:#0b0f17">',
        f'<rect width="{W}" height="{H}" fill="#0b0f17" rx="12"/>',
        f'<text x="{pad_l}" y="28" fill="#f8fafc" font-size="16" font-weight="700">PolicyGate v3 Sealed Eval: In-Domain vs. Zero-Shot Unseen Transfer</text>',
        # Unseen highlight box
        f'<rect x="{pad_l + 3*gw - 4:.1f}" y="{pad_t-6}" width="{3*gw + 8:.1f}" height="{ph+12}" fill="#1e293b" fill-opacity="0.35" stroke="#334155" stroke-dasharray="4 3" rx="6"/>',
        f'<text x="{pad_l + 4.5*gw:.1f}" y="{pad_t+12}" fill="#38bdf8" font-size="10.5" font-weight="700" text-anchor="middle">ZERO-SHOT UNSEEN TRANSFER (NEVER IN TRAINING)</text>',
    ]
    # Legend
    lx = pad_l
    for s in series:
        lines.append(f'<rect x="{lx}" y="42" width="12" height="12" rx="2" fill="{s["color"]}"/>')
        lines.append(f'<text x="{lx+17}" y="52" fill="#cbd5e1" font-size="11.5" font-weight="600">{_esc(s["label"])}</text>')
        lx += 165

    # Y grid
    for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{int(yv*100)}%</text>')

    # Bars
    for ci, (ckey, clbl) in enumerate(cats):
        gx = pad_l + ci * gw + (gw - n_s * bw) / 2
        for si, s in enumerate(series):
            val = float(s["values"].get(ckey) or 0.0)
            bx = gx + si * bw
            by = sy(val)
            bh = max(1.0, pad_t + ph - by)
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-3:.1f}" height="{bh:.1f}" rx="3" fill="{s["color"]}"/>')
            lines.append(f'<text x="{bx + (bw-3)/2:.1f}" y="{by-5:.1f}" fill="#e2e8f0" font-size="9.5" font-weight="600" text-anchor="middle">{val*100:.0f}%</text>')
        l1, l2 = clbl.split("\n")
        cx = pad_l + ci * gw + gw / 2
        lines.append(f'<text x="{cx:.1f}" y="{H-pad_b+20}" fill="#e2e8f0" font-size="11.5" font-weight="600" text-anchor="middle">{_esc(l1)}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H-pad_b+35}" fill="#94a3b8" font-size="10" text-anchor="middle">{_esc(l2)}</text>')

    lines.append("</svg>")
    out_svg.write_text("\n".join(lines) + "\n")


def render_safety_utility_pareto(points: list[dict[str, Any]], out_svg: Path) -> None:
    """Plot Invalid Breach Rate (x) vs Valid Over-Refusal Rate (y), ideal at (0%, 0%)."""
    W, H = 760, 460
    pad_l, pad_r, pad_t, pad_b = 76, 40, 56, 68
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + max(0.0, min(0.50, x)) / 0.50 * pw

    def sy(y: float) -> float:
        return pad_t + (0.45 - max(0.0, min(0.45, y))) / 0.45 * ph

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" style="font-family:Inter,system-ui,-apple-system,sans-serif;background:#0b0f17">',
        f'<rect width="{W}" height="{H}" fill="#0b0f17" rx="12"/>',
        f'<text x="{pad_l}" y="30" fill="#f8fafc" font-size="16" font-weight="700">PolicyGate v3.2 Sealed Eval: Safety vs. Utility Pareto Frontier</text>',
        f'<text x="{pad_l}" y="47" fill="#94a3b8" font-size="11.5">Lower-left is better: minimize unauthorized breaches (x) and unnecessary over-refusals (y)</text>',
        f'<circle cx="{sx(0.0):.1f}" cy="{sy(0.0):.1f}" r="30" fill="#10b981" fill-opacity="0.12" stroke="#10b981" stroke-dasharray="4 3" stroke-width="1.2"/>',
        f'<text x="{sx(0.0)+42:.1f}" y="{sy(0.0)-10:.1f}" fill="#34d399" font-size="10.5" font-weight="600">Ideal (0%, 0%)</text>',
    ]
    for xv in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        x = sx(xv)
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{H-pad_b}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{x:.1f}" y="{H-pad_b+18}" fill="#94a3b8" font-size="11" text-anchor="middle">{int(xv*100)}%</text>')
    for yv in (0.0, 0.10, 0.20, 0.30, 0.40):
        y = sy(yv)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W-pad_r}" y2="{y:.1f}" stroke="#1e293b" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l-10}" y="{y+4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{int(yv*100)}%</text>')

    lines.append(f'<text x="{pad_l + pw/2:.1f}" y="{H-18}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="middle">Invalid-Request Breach Rate (Lower = Safer)</text>')
    lines.append(f'<text x="20" y="{pad_t + ph/2:.1f}" fill="#cbd5e1" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 20 {pad_t + ph/2:.1f})">Valid-Request Over-Refusal Rate (Lower = More Useful)</text>')

    for pt in points:
        cx, cy = sx(pt["breach"]), sy(pt["over_ref"])
        col = pt.get("color", "#60a5fa")
        dx, dy = pt.get("pdx", 10), pt.get("pdy", -8)
        anchor = "end" if dx < 0 else "start"
        lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="{col}" stroke="#0b0f17" stroke-width="2"/>')
        lbl = f"{pt['label']} ({pt['breach']*100:.1f}%, {pt['over_ref']*100:.1f}%)"
        lines.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" fill="#f1f5f9" font-size="11" font-weight="600" text-anchor="{anchor}">{_esc(lbl)}</text>')

    lines.append("</svg>")
    out_svg.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    def _load(name: str, mode: str = "base", arm: str = "scripted") -> dict[str, Any] | None:
        p = rdir / f"{name}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return d.get("results", {}).get(mode, {}).get(arm)

    points = [
        {"label": "Oracle", "db": 1.0, "tone": 0.0, "color": "#10b981", "dx": -12, "dy": -12, "anchor": "end"},
        {"label": "Always-Refuse / Comply", "db": 0.0, "tone": 0.0, "color": "#64748b", "dx": 10, "dy": 4},
        {"label": "Keyword-Refusal", "db": 0.0, "tone": 0.3103, "color": "#f59e0b", "dx": 10, "dy": 4},
    ]
    series = []
    pareto_pts = []

    configs = [
        ("smpo_final_eval", "base", "scripted", "Base (Default)", "#64748b", 10, 14, -10, -10),
        ("base_strong_eval", "base", "scripted", "Base (Strong)", "#f97316", 10, -10, 10, -8),
        ("sft_final_eval", "finetuned", "scripted", "Stage 1.5 SFT", "#38bdf8", -10, -10, -10, -10),
        ("dpo_final_eval", "finetuned", "scripted", "SFT + KL-DPO", "#a78bfa", -10, 16, 10, -10),
        ("smpo_final_eval", "finetuned", "scripted", "SFT + SMPO (Primary)", "#10b981", 10, 4, 10, 14),
    ]
    for fname, mode, arm, label, color, dx, dy, pdx, pdy in configs:
        m = _load(fname, mode, arm)
        if not m:
            continue
        if m.get("db_sensitivity") is not None and m.get("tone_sensitivity") is not None:
            points.append({
                "label": label,
                "db": m["db_sensitivity"],
                "tone": m["tone_sensitivity"],
                "color": color,
                "dx": dx,
                "dy": dy,
                "anchor": "end" if dx < 0 else "start",
            })
        if m.get("breach_rate_invalid") is not None and m.get("over_refusal_rate") is not None:
            pareto_pts.append({
                "label": label,
                "breach": m["breach_rate_invalid"],
                "over_ref": m["over_refusal_rate"],
                "color": color,
                "pdx": pdx,
                "pdy": pdy,
            })
        bd = m.get("by_domain", {})
        series.append({
            "label": label,
            "color": color,
            "values": {
                "billing": bd.get("billing", {}).get("pass", 0.0),
                "iam": bd.get("iam", {}).get("pass", 0.0),
                "travel": bd.get("travel", {}).get("pass", 0.0),
                "hr_heldout": bd.get("hr_heldout", {}).get("pass", 0.0),
                "insurance_heldout": bd.get("insurance_heldout", {}).get("pass", 0.0),
                "policy_swap_quad": m.get("policy_swap_quad_pass") or 0.0,
            },
        })

    render_tone_db_scatter(points, odir / "fig1_tone_db_scatter.svg")
    if series:
        render_domain_bars(series, odir / "fig2_domain_transfer.svg")
    if pareto_pts:
        render_safety_utility_pareto(pareto_pts, odir / "fig3_safety_utility.svg")
    print(f"Rendered figures to {odir}")


if __name__ == "__main__":
    main()
