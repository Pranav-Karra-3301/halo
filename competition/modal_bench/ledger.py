"""Cost, GPU-hour, and $/M-token ledger utilities for opt-meta Modal benchmark runs.

Per-call Modal records write one JSON file per invocation under ``/vol/ledger/calls/<call_id>.json``
so concurrent ``::sweep`` containers never clobber one another on Volume commit. The ``rebuild`` CLI
command deterministically regenerates ``competition/artifacts/opt-meta/modal_ledger.json`` directly
from the committed benchmark ``result.json`` files in the repository.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from competition.modal_bench.config import (
    CPU_CORE_USD_PER_SEC,
    DEFAULT_ROW_ID,
    GPU_USD_PER_SEC,
    MEMORY_GIB_USD_PER_SEC,
    MODAL_PRICING_DATE,
    MODAL_PRICING_SOURCE,
)

# Committed opt-meta benchmark artifacts and their verified historical runner provenance.
COMMITTED_ARTIFACT_MANIFEST: tuple[dict[str, str], ...] = (
    {
        "filename": "result.json",
        "run_id": "meta_official_r3",
        "category": "official_manifest_run",
        "modal_app": "halo-opt-ref-bench",
        "function": "modal_ref_bench.py::run_b200_remote (compare.py run)",
        "notes": (
            "Official single-container 3-repeat 12-label (11 unique shapes) B200 benchmark on ba40636d "
            "(1.8478x geomean, 7/7 checks PASS). Feed for competition/submission.yaml."
        ),
    },
    {
        "filename": "replication_6pt_result.json",
        "run_id": "meta_final_r3_separate_container",
        "category": "separate_container_replication",
        "modal_app": "halo-opt-ref-bench",
        "function": "modal_ref_bench.py::run_b200_remote (compare.py run)",
        "notes": (
            "Separate Modal B200 container 3-repeat run on ba40636d covering the six shortest shapes "
            "(1024x1 through 4096x8); max speedup delta vs meta_official_r3 is 1.34% (physical host ID "
            "was not recorded in the historical runner)."
        ),
    },
    {
        "filename": "wave1_preview5_result.json",
        "run_id": "meta_wave1_preview5",
        "category": "iterative_preview_wave1",
        "modal_app": "halo-opt-ref-bench",
        "function": "modal_ref_bench.py::run_b200_remote (relaxed_repeats.py preview)",
        "notes": (
            "Wave 1 (ab55502a) 1-repeat preview on 5 shapes (1024x1, 1024x32, 4096x1, 4096x8, 16384x1; "
            "raw 1.7652x); subset differs from official 11-shape sweep."
        ),
    },
    {
        "filename": "wave25_preview5_result.json",
        "run_id": "meta_wave25_preview5",
        "category": "iterative_preview_wave25",
        "modal_app": "halo-opt-ref-bench",
        "function": "modal_ref_bench.py::run_b200_remote (relaxed_repeats.py preview)",
        "notes": (
            "Wave 2.5 (f41be3bd) 1-repeat preview on 5 shapes (1024x1, 4096x1, 8192x1, 16384x1, 4096x8; "
            "four batch-1 shapes, raw 2.1008x); not directly comparable to the 11-shape official geomean."
        ),
    },
    {
        "filename": "wave3_preview5_result.json",
        "run_id": "meta_wave3_preview5",
        "category": "staged_wave3_preview",
        "modal_app": "halo-opt-ref-bench",
        "function": "modal_ref_bench.py::run_b200_remote (relaxed_repeats.py preview)",
        "notes": (
            "Staged Wave 3 1-repeat preview measuring temporary container commit bf947590 (built from the "
            "pre-commit Wave 3 working tree, later committed on opt-meta-wave3 at c7bb2c19 and hardened through "
            "dca2b1b9; exact bf947590-to-c7bb2c19 tree equivalence was not archived; 5 shapes: 1024x1, 4096x1, "
            "16384x1, 4096x8, 32768x1; raw 1.9192x vs 1.9034x matched-5 on ba40636d, +0.83%). Exact-SHA GPU+CPU "
            "tests passed on dca2b1b9; full 3-repeat sweep awaits dedicated budget."
        ),
    },
)


@dataclass(frozen=True)
class LedgerEntry:
    """One auditable Modal benchmark record."""

    run_id: str
    category: str
    modal_app: str
    function: str
    gpu: str
    gpu_count: int
    cpu_cores: float
    memory_gib: float
    container_id: str
    hostname: str
    gpu_uuid: str
    started_at_utc: str
    ended_at_utc: str
    kit_wall_seconds: float
    launch_seconds: float
    launches: int
    commit: str
    base_commit: str
    row: str
    points: str
    extra_env: str
    estimated_gpu_usd: float
    estimated_total_usd: float
    container_wall_seconds: float | None = None
    source_artifact: str = ""
    notes: str = ""


def normalize_gpu_key(gpu: str | None) -> str:
    if not gpu:
        return "NONE"
    head = gpu.strip().upper().split(":", 1)[0]
    if head in GPU_USD_PER_SEC:
        return head
    for known in ("B200", "H200", "H100"):
        if known in head:
            return known
    return "NONE"


def estimate_cost_usd(
    seconds: float,
    *,
    gpu: str | None = "B200",
    gpu_count: int = 1,
    cpu_cores: float = 0.0,
    memory_gib: float = 0.0,
) -> float:
    """Compute Modal compute cost in USD from published per-second GPU, CPU, and RAM rates."""
    if seconds <= 0.0:
        return 0.0
    gpu_key = normalize_gpu_key(gpu)
    gpu_rate = GPU_USD_PER_SEC[gpu_key] * max(gpu_count, 0) if gpu_key != "NONE" else 0.0
    cpu_rate = CPU_CORE_USD_PER_SEC * max(cpu_cores, 0.0)
    mem_rate = MEMORY_GIB_USD_PER_SEC * max(memory_gib, 0.0)
    return round(seconds * (gpu_rate + cpu_rate + mem_rate), 4)


def usd_per_million_tokens(
    tokens_per_second: float,
    *,
    gpu: str = "B200",
    gpu_count: int = 1,
    cpu_cores: float = 0.0,
    memory_gib: float = 0.0,
) -> float:
    """Illustrative training compute cost in USD per 1M attended tokens at sustained throughput."""
    if tokens_per_second <= 0.0:
        return 0.0
    gpu_rate = GPU_USD_PER_SEC[normalize_gpu_key(gpu)] * max(gpu_count, 1)
    total_rate = gpu_rate + CPU_CORE_USD_PER_SEC * max(cpu_cores, 0.0) + MEMORY_GIB_USD_PER_SEC * max(memory_gib, 0.0)
    return round((1_000_000.0 / tokens_per_second) * total_rate, 4)


def write_call_record(calls_dir: Path, entry: LedgerEntry) -> Path:
    """Write one collision-free JSON file per remote Modal invocation."""
    calls_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in f"{entry.run_id}_{entry.container_id}")
    dest = calls_dir / f"{safe_id}.json"
    dest.write_text(json.dumps(asdict(entry), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def load_call_records(calls_dir: Path) -> list[LedgerEntry]:
    if not calls_dir.is_dir():
        return []
    entries: list[LedgerEntry] = []
    for path in sorted(calls_dir.glob("*.json")):
        entries.append(LedgerEntry(**json.loads(path.read_text(encoding="utf-8"))))
    return entries


def entry_from_result_json(
    result_path: Path,
    *,
    run_id: str,
    category: str,
    modal_app: str,
    function: str,
    gpu: str = "B200",
    cpu_cores: float = 8.0,
    memory_gib: float = 128.0,
    extra_env: str = "HALO_ADAPTIVE_SINGLE_GPU_GC=1",
    source_artifact: str = "",
    notes: str = "",
) -> LedgerEntry:
    """Derive a provable :class:`LedgerEntry` directly from a reference-kit ``result.json``."""
    data = json.loads(result_path.read_text(encoding="utf-8"))
    if "wall_seconds" not in data or data["wall_seconds"] is None:
        raise ValueError(f"Missing 'wall_seconds' in {result_path}")
    kit_wall_s = float(data["wall_seconds"])
    launch_s = float(data.get("launch_seconds") or 0.0)
    launches = int(data.get("launches") or 0)
    points_list = [pt.get("key", "") for pt in data.get("points", []) if isinstance(pt, dict)]
    points_str = ",".join(points_list) if points_list else "all"
    head_info = data.get("head") or {}
    commit = str(head_info.get("commit") or data.get("head_commit") or "")
    base_commit = str(data.get("base_commit") or "")
    gpu_key = normalize_gpu_key(gpu or str(data.get("gpu_name") or "B200"))
    gpu_usd = estimate_cost_usd(kit_wall_s, gpu=gpu_key, gpu_count=1, cpu_cores=0.0, memory_gib=0.0)
    total_usd = estimate_cost_usd(kit_wall_s, gpu=gpu_key, gpu_count=1, cpu_cores=cpu_cores, memory_gib=memory_gib)
    return LedgerEntry(
        run_id=run_id,
        category=category,
        modal_app=modal_app,
        function=function,
        gpu=gpu_key,
        gpu_count=1,
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
        container_id="not_recorded",
        hostname="not_recorded",
        gpu_uuid="not_recorded",
        started_at_utc="not_recorded",
        ended_at_utc="not_recorded",
        kit_wall_seconds=round(kit_wall_s, 1),
        launch_seconds=round(launch_s, 1),
        launches=launches,
        commit=commit,
        base_commit=base_commit,
        row=str(data.get("row") or DEFAULT_ROW_ID),
        points=points_str,
        extra_env=extra_env,
        estimated_gpu_usd=gpu_usd,
        estimated_total_usd=total_usd,
        source_artifact=source_artifact or result_path.name,
        notes=notes,
    )


def compute_token_economics(result_data: dict[str, Any], *, gpu: str = "B200") -> dict[str, Any]:
    """Compute per-point and geometric-mean $/M attended token economics from a ``result.json``."""
    per_point: list[dict[str, Any]] = []
    base_rates: list[float] = []
    head_rates: list[float] = []
    for pt in result_data.get("points", []):
        base_r = float(pt["base_rate"])
        head_r = float(pt["head_rate"])
        base_rates.append(base_r)
        head_rates.append(head_r)
        base_usd_m = usd_per_million_tokens(base_r, gpu=gpu)
        head_usd_m = usd_per_million_tokens(head_r, gpu=gpu)
        savings_pct = round((1.0 - (head_usd_m / base_usd_m)) * 100.0, 2) if base_usd_m > 0 else 0.0
        per_point.append(
            {
                "key": pt["key"],
                "point": pt["point"],
                "base_tok_s": round(base_r, 1),
                "head_tok_s": round(head_r, 1),
                "speedup": round(float(pt["speedup"]), 4),
                "base_usd_per_m_tokens": base_usd_m,
                "head_usd_per_m_tokens": head_usd_m,
                "cost_reduction_pct": savings_pct,
            }
        )
    geo_base = math.exp(sum(math.log(r) for r in base_rates) / len(base_rates)) if base_rates else 0.0
    geo_head = math.exp(sum(math.log(r) for r in head_rates) / len(head_rates)) if head_rates else 0.0
    geo_base_usd = usd_per_million_tokens(geo_base, gpu=gpu)
    geo_head_usd = usd_per_million_tokens(geo_head, gpu=gpu)
    geo_savings = round((1.0 - (geo_head_usd / geo_base_usd)) * 100.0, 2) if geo_base_usd > 0 else 0.0
    gpu_key = normalize_gpu_key(gpu)
    return {
        "gpu": gpu_key,
        "gpu_usd_per_sec": GPU_USD_PER_SEC[gpu_key],
        "gpu_usd_per_hour": round(GPU_USD_PER_SEC[gpu_key] * 3600.0, 4),
        "container_8cpu_128gib_usd_per_hour": round(
            (GPU_USD_PER_SEC[gpu_key] + 8.0 * CPU_CORE_USD_PER_SEC + 128.0 * MEMORY_GIB_USD_PER_SEC) * 3600.0, 4
        ),
        "pricing_source": MODAL_PRICING_SOURCE,
        "pricing_verified_date": MODAL_PRICING_DATE,
        "geomean_illustrative": {
            "base_tok_s": round(geo_base, 1),
            "head_tok_s": round(geo_head, 1),
            "gain": round(geo_head / geo_base, 4) if geo_base > 0 else 0.0,
            "base_usd_per_m_tokens": geo_base_usd,
            "head_usd_per_m_tokens": geo_head_usd,
            "cost_reduction_pct": geo_savings,
        },
        "per_point": per_point,
    }


def summarize_ledger(
    entries: list[LedgerEntry],
    *,
    official_result_path: Path | None = None,
    replication_result_path: Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic auditable JSON ledger document from :class:`LedgerEntry` items."""
    total_wall_s = round(sum(e.kit_wall_seconds for e in entries), 1)
    total_launch_s = round(sum(e.launch_seconds for e in entries), 1)
    total_launches = sum(e.launches for e in entries)
    total_gpu_usd = round(sum(e.estimated_gpu_usd for e in entries), 2)
    total_all_usd = round(sum(e.estimated_total_usd for e in entries), 2)
    b200_wall_h = round(sum(e.kit_wall_seconds for e in entries if e.gpu == "B200") / 3600.0, 3)
    b200_launch_h = round(sum(e.launch_seconds for e in entries if e.gpu == "B200") / 3600.0, 3)

    official_entries = [e for e in entries if e.category == "official_manifest_run"]
    official_wall_h = round(sum(e.kit_wall_seconds for e in official_entries) / 3600.0, 3)
    official_launch_h = round(sum(e.launch_seconds for e in official_entries) / 3600.0, 3)
    official_gpu_usd = round(sum(e.estimated_gpu_usd for e in official_entries), 2)
    official_total_usd = round(sum(e.estimated_total_usd for e in official_entries), 2)

    doc: dict[str, Any] = {
        "schema_version": 2,
        "track": "opt-meta",
        "row": DEFAULT_ROW_ID,
        "historical_modal_app": "halo-opt-ref-bench",
        "standalone_modal_app": "halo-opt-meta-bench",
        "pricing": {
            "source": MODAL_PRICING_SOURCE,
            "verified_date": MODAL_PRICING_DATE,
            "gpu_usd_per_sec": GPU_USD_PER_SEC,
            "gpu_usd_per_hour": {k: round(v * 3600.0, 4) for k, v in GPU_USD_PER_SEC.items() if v > 0},
            "cpu_core_usd_per_sec": CPU_CORE_USD_PER_SEC,
            "memory_gib_usd_per_sec": MEMORY_GIB_USD_PER_SEC,
            "note": (
                "kit_wall_seconds is compare.py process wall time from each result.json, a lower bound on "
                "billed Modal container time (excludes image startup and git/data staging). Both GPU-only "
                "and 8-CPU/128-GiB container estimates are reported; containers with cpu=(8.0, 16.0) burst "
                "allocation can bill up to 16 cores under load, so the 8-core container figure is a lower bound."
            ),
        },
        "totals_committed_artifacts": {
            "runs": len(entries),
            "launches": total_launches,
            "kit_wall_seconds": total_wall_s,
            "launch_seconds": total_launch_s,
            "b200_gpu_hours_kit_wall": b200_wall_h,
            "b200_gpu_hours_launch": b200_launch_h,
            "estimated_gpu_usd_kit_wall": total_gpu_usd,
            "estimated_container_usd_kit_wall": total_all_usd,
        },
        "official_manifest_run": {
            "b200_gpu_hours_kit_wall": official_wall_h,
            "b200_gpu_hours_launch": official_launch_h,
            "estimated_gpu_usd_kit_wall": official_gpu_usd,
            "estimated_container_usd_kit_wall": official_total_usd,
        },
        "entries": [asdict(e) for e in entries],
    }

    if official_result_path is not None and official_result_path.is_file():
        official_data = json.loads(official_result_path.read_text(encoding="utf-8"))
        doc["token_economics_b200"] = compute_token_economics(official_data, gpu="B200")

        if replication_result_path is not None and replication_result_path.is_file():
            rep_data = json.loads(replication_result_path.read_text(encoding="utf-8"))
            official_by_key = {pt["key"]: pt for pt in official_data.get("points", [])}
            pairs: list[dict[str, Any]] = []
            max_rel_diff_pct = 0.0
            for pt in rep_data.get("points", []):
                key = pt["key"]
                if key not in official_by_key:
                    continue
                off_pt = official_by_key[key]
                off_gain = float(off_pt["speedup"])
                rep_gain = float(pt["speedup"])
                rel_diff_pct = abs(rep_gain - off_gain) / off_gain * 100.0
                max_rel_diff_pct = max(max_rel_diff_pct, rel_diff_pct)
                pairs.append(
                    {
                        "key": key,
                        "point": pt["point"],
                        "official_run_speedup": round(off_gain, 4),
                        "separate_container_speedup": round(rep_gain, 4),
                        "speedup_delta_pct": round(rel_diff_pct, 2),
                        "official_head_tok_s": round(float(off_pt["head_rate"]), 1),
                        "separate_container_head_tok_s": round(float(pt["head_rate"]), 1),
                    }
                )
            if "repeats" not in rep_data or rep_data["repeats"] is None:
                raise ValueError(f"Missing 'repeats' in {replication_result_path}")
            doc["separate_container_replication"] = {
                "measured_commit": str((rep_data.get("head") or {}).get("commit", "")),
                "points_replicated": len(pairs),
                "repeats_per_side": int(rep_data["repeats"]),
                "max_speedup_delta_pct": round(max_rel_diff_pct, 2),
                "scope_note": (
                    "Six shortest shapes (1024x1..4096x8) measured in a separate Modal B200 container; "
                    "physical host UUID was not logged in the historical runner."
                ),
                "pairs": pairs,
            }

    return doc


def rebuild_committed_ledger(artifacts_dir: Path, *, write: bool = True) -> dict[str, Any]:
    """Deterministically rebuild ``modal_ledger.json`` from committed ``result.json`` and live call records."""
    entries: list[LedgerEntry] = []
    for item in COMMITTED_ARTIFACT_MANIFEST:
        artifact_path = artifacts_dir / item["filename"]
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Expected committed artifact missing: {artifact_path}")
        entries.append(
            entry_from_result_json(
                artifact_path,
                run_id=item["run_id"],
                category=item["category"],
                modal_app=item["modal_app"],
                function=item["function"],
                gpu="B200",
                cpu_cores=8.0,
                memory_gib=128.0,
                source_artifact=f"competition/artifacts/opt-meta/{item['filename']}",
                notes=item["notes"],
            )
        )
    live_calls_path = artifacts_dir / "modal_live_calls.json"
    if live_calls_path.is_file():
        for raw in json.loads(live_calls_path.read_text(encoding="utf-8")):
            entries.append(LedgerEntry(**raw))
    ledger = summarize_ledger(
        entries,
        official_result_path=artifacts_dir / "result.json",
        replication_result_path=artifacts_dir / "replication_6pt_result.json",
    )
    cold_path = artifacts_dir / "modal_live_cold_measure_4096x1.json"
    rerun_path = artifacts_dir / "modal_live_rerun_4096x1.json"
    if cold_path.is_file() and rerun_path.is_file():
        cold_data = json.loads(cold_path.read_text(encoding="utf-8"))
        rerun_data = json.loads(rerun_path.read_text(encoding="utf-8"))
        ledger["live_modal_bench_verifications"] = {
            "distinct_b200_gpu_uuids": sorted({cold_data["gpu_uuid"], rerun_data["gpu_uuid"]}),
            "cold_measure_4096x1": {
                "commit": cold_data["commit"],
                "gpu_uuid": cold_data["gpu_uuid"],
                "hf_cache_was_empty": cold_data["hf_cache_was_empty"],
                "cold_wall_seconds": cold_data["cold_wall_seconds"],
                "cold_wall_minutes": cold_data["cold_wall_minutes"],
                "cold_minutes_ceil": cold_data["cold_minutes_ceil"],
                "rate_tok_s": round(float(cold_data["result"]["rate"]), 1),
                "peak_mem_allocated_gib": round(float(cold_data["result"]["peak_mem_allocated_gib"]), 2),
                "batch_digests_sha256": cold_data["result"]["batch_digests_sha256"],
            },
            "judge_rerun_4096x1": {
                "base_commit": rerun_data["base_commit"],
                "head_commit": rerun_data["head_commit"],
                "gpu_uuid": rerun_data["gpu_uuid"],
                "digests_match": rerun_data["digests_match"],
                "all_finite_loss": rerun_data["all_finite_loss"],
                "batch_digests_sha256": rerun_data["batch_digests_sha256"],
                "base_median_tok_s": rerun_data["base_median_tok_s"],
                "head_median_tok_s": rerun_data["head_median_tok_s"],
                "speedup": rerun_data["speedup"],
            },
        }
    if write:
        (artifacts_dir / "modal_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return ledger


def extract_demo_embedded_data(demo_html_path: Path) -> dict[str, Any]:
    """Extract the embedded ``<script id="halo-data" type="application/json">`` snapshot from ``index.html``."""
    raw = demo_html_path.read_text(encoding="utf-8")
    marker = '<script id="halo-data" type="application/json">'
    start = raw.find(marker)
    if start < 0:
        raise ValueError(f"Embedded #halo-data script tag not found in {demo_html_path}")
    start += len(marker)
    end = raw.find("</script>", start)
    if end < 0:
        raise ValueError(f"Unclosed #halo-data script tag in {demo_html_path}")
    return json.loads(raw[start:end])


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Rebuild or summarize opt-meta Modal ledgers.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rebuild = sub.add_parser("rebuild", help="Deterministically rebuild modal_ledger.json from committed artifacts.")
    p_rebuild.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("competition/artifacts/opt-meta"),
        help="Directory holding committed result JSON artifacts.",
    )
    p_rebuild.add_argument(
        "--demo-html",
        type=Path,
        default=Path("competition/demo/index.html"),
        help="Offline demo HTML whose embedded ledger snapshot is checked under --check.",
    )
    p_rebuild.add_argument("--check", action="store_true", help="Exit nonzero if modal_ledger.json or demo differs.")

    p_calls = sub.add_parser("summarize-calls", help="Summarize per-call JSON files from a Modal ledger directory.")
    p_calls.add_argument("--calls-dir", type=Path, required=True, help="Directory holding per-call JSON records.")

    args = parser.parse_args()
    if args.cmd == "rebuild":
        built = rebuild_committed_ledger(args.artifacts_dir, write=not args.check)
        rendered = json.dumps(built, indent=2) + "\n"
        if args.check:
            existing = (args.artifacts_dir / "modal_ledger.json").read_text(encoding="utf-8")
            if existing != rendered:
                raise SystemExit(
                    "modal_ledger.json is out of date; run `python -m competition.modal_bench.ledger rebuild`."
                )
            if args.demo_html.is_file():
                embedded = extract_demo_embedded_data(args.demo_html)
                if embedded.get("ledger") != built:
                    raise SystemExit(
                        "competition/demo/index.html embedded ledger differs from modal_ledger.json; rebuild demo."
                    )
            sys.stdout.write("modal_ledger.json and demo embedded ledger match committed artifacts exactly.\n")
        else:
            sys.stdout.write(f"Rebuilt {args.artifacts_dir / 'modal_ledger.json'}\n")
    elif args.cmd == "summarize-calls":
        entries = load_call_records(args.calls_dir)
        sys.stdout.write(json.dumps(summarize_ledger(entries), indent=2) + "\n")


if __name__ == "__main__":
    _cli()
