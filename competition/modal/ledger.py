"""Cost, GPU-hour, and $/M-token ledger utilities for opt-meta Modal benchmark runs.

Every remote Modal call appends a single JSONL record to the shared Modal Volume. The same module also
rebuilds a self-contained, auditable ``modal_ledger.json`` summary directly from committed reference
benchmark ``result.json`` artifacts so every GPU-hour and dollar figure in the writeup is verifiable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Published Modal on-demand per-second rates (https://modal.com/pricing, verified 2026-12-07).
MODAL_PRICING_SOURCE = "https://modal.com/pricing"
GPU_USD_PER_SEC: dict[str, float] = {
    "B200": 0.001736,  # $6.25 / hr
    "H200": 0.001261,  # $4.54 / hr
    "H100": 0.001097,  # $3.95 / hr
    "NONE": 0.0,
}
CPU_CORE_USD_PER_SEC = 0.0000131  # $0.04716 / core-hr
MEMORY_GIB_USD_PER_SEC = 0.00000222  # $0.007992 / GiB-hr


@dataclass(frozen=True)
class LedgerEntry:
    """One auditable Modal execution record."""

    run_id: str
    category: str
    function: str
    gpu: str
    gpu_count: int
    cpu_cores: float
    memory_gib: float
    container_id: str
    started_at_utc: str
    ended_at_utc: str
    wall_seconds: float
    launch_seconds: float
    launches: int
    commit: str
    base_commit: str
    row: str
    points: str
    extra_env: str
    estimated_usd: float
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
    wall_seconds: float,
    *,
    gpu: str | None = "B200",
    gpu_count: int = 1,
    cpu_cores: float = 0.0,
    memory_gib: float = 0.0,
) -> float:
    """Compute Modal compute cost in USD from published per-second GPU, CPU, and RAM rates."""
    if wall_seconds <= 0.0:
        return 0.0
    gpu_key = normalize_gpu_key(gpu)
    gpu_rate = GPU_USD_PER_SEC[gpu_key] * max(gpu_count, 0) if gpu_key != "NONE" else 0.0
    cpu_rate = CPU_CORE_USD_PER_SEC * max(cpu_cores, 0.0)
    mem_rate = MEMORY_GIB_USD_PER_SEC * max(memory_gib, 0.0)
    return round(wall_seconds * (gpu_rate + cpu_rate + mem_rate), 4)


def usd_per_million_tokens(tokens_per_second: float, *, gpu: str = "B200", gpu_count: int = 1) -> float:
    """Illustrative training compute cost in USD per 1M processed tokens at sustained throughput."""
    if tokens_per_second <= 0.0:
        return 0.0
    gpu_rate = GPU_USD_PER_SEC[normalize_gpu_key(gpu)] * max(gpu_count, 1)
    seconds_per_million = 1_000_000.0 / tokens_per_second
    return round(seconds_per_million * gpu_rate, 4)


def append_jsonl_record(ledger_path: Path, entry: LedgerEntry) -> None:
    """Append one JSONL record atomically with a trailing newline."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(entry), sort_keys=True) + "\n")


def load_jsonl_records(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for raw_line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line:
            records.append(json.loads(line))
    return records


def entry_from_result_json(
    result_path: Path,
    *,
    run_id: str,
    category: str,
    function: str = "run_bench::row",
    gpu: str = "B200",
    cpu_cores: float = 0.0,
    memory_gib: float = 0.0,
    extra_env: str = "HALO_ADAPTIVE_SINGLE_GPU_GC=1",
    source_artifact: str = "",
    notes: str = "",
) -> LedgerEntry:
    """Derive a provable :class:`LedgerEntry` directly from a reference-kit ``result.json``."""
    data = json.loads(result_path.read_text(encoding="utf-8"))
    wall_s = float(data.get("wall_seconds") or data.get("launch_seconds") or 0.0)
    launch_s = float(data.get("launch_seconds") or 0.0)
    launches = int(data.get("launches") or 0)
    points_list = [pt.get("key", "") for pt in data.get("points", []) if isinstance(pt, dict)]
    points_str = ",".join(points_list) if points_list else "all"
    head_info = data.get("head") or {}
    commit = str(head_info.get("commit") or data.get("head_commit") or "")
    base_commit = str(data.get("base_commit") or "")
    gpu_key = normalize_gpu_key(gpu or str(data.get("gpu_name") or "B200"))
    cost = estimate_cost_usd(wall_s, gpu=gpu_key, gpu_count=1, cpu_cores=cpu_cores, memory_gib=memory_gib)
    return LedgerEntry(
        run_id=run_id,
        category=category,
        function=function,
        gpu=gpu_key,
        gpu_count=1,
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
        container_id="modal-recorded-artifact",
        started_at_utc="",
        ended_at_utc="",
        wall_seconds=round(wall_s, 1),
        launch_seconds=round(launch_s, 1),
        launches=launches,
        commit=commit,
        base_commit=base_commit,
        row=str(data.get("row") or "muse-glimmer-30b-sft-lora-1gpu"),
        points=points_str,
        extra_env=extra_env,
        estimated_usd=cost,
        source_artifact=source_artifact or result_path.name,
        notes=notes,
    )


def compute_token_economics(result_data: dict[str, Any], *, gpu: str = "B200") -> dict[str, Any]:
    """Compute per-point and geometric-mean $/M training token economics from a ``result.json``."""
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
    return {
        "gpu": normalize_gpu_key(gpu),
        "gpu_usd_per_hour": round(GPU_USD_PER_SEC[normalize_gpu_key(gpu)] * 3600.0, 2),
        "pricing_source": MODAL_PRICING_SOURCE,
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
    """Build a complete auditable JSON ledger document from :class:`LedgerEntry` items."""
    total_wall_s = round(sum(e.wall_seconds for e in entries), 1)
    total_launch_s = round(sum(e.launch_seconds for e in entries), 1)
    total_launches = sum(e.launches for e in entries)
    total_usd = round(sum(e.estimated_usd for e in entries), 2)
    b200_wall_h = round(sum(e.wall_seconds for e in entries if e.gpu == "B200") / 3600.0, 3)
    b200_launch_h = round(sum(e.launch_seconds for e in entries if e.gpu == "B200") / 3600.0, 3)

    official_entries = [e for e in entries if e.category == "official_manifest_run"]
    official_wall_h = round(sum(e.wall_seconds for e in official_entries) / 3600.0, 3)
    official_launch_h = round(sum(e.launch_seconds for e in official_entries) / 3600.0, 3)
    official_usd = round(sum(e.estimated_usd for e in official_entries), 2)

    doc: dict[str, Any] = {
        "schema_version": 1,
        "track": "opt-meta",
        "row": "muse-glimmer-30b-sft-lora-1gpu",
        "modal_app": "halo-opt-meta-bench",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "pricing": {
            "source": MODAL_PRICING_SOURCE,
            "gpu_usd_per_sec": GPU_USD_PER_SEC,
            "gpu_usd_per_hour": {k: round(v * 3600.0, 2) for k, v in GPU_USD_PER_SEC.items() if v > 0},
            "cpu_core_usd_per_sec": CPU_CORE_USD_PER_SEC,
            "memory_gib_usd_per_sec": MEMORY_GIB_USD_PER_SEC,
        },
        "totals_provable_recorded_artifacts": {
            "runs": len(entries),
            "launches": total_launches,
            "wall_seconds": total_wall_s,
            "launch_seconds": total_launch_s,
            "b200_gpu_hours_wall": b200_wall_h,
            "b200_gpu_hours_launch": b200_launch_h,
            "estimated_gpu_usd_wall": total_usd,
        },
        "official_manifest_run": {
            "b200_gpu_hours_wall": official_wall_h,
            "b200_gpu_hours_launch": official_launch_h,
            "estimated_gpu_usd_wall": official_usd,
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
                        "official_host_speedup": round(off_gain, 4),
                        "replication_host_speedup": round(rep_gain, 4),
                        "speedup_delta_pct": round(rel_diff_pct, 2),
                        "official_head_tok_s": round(float(off_pt["head_rate"]), 1),
                        "replication_head_tok_s": round(float(pt["head_rate"]), 1),
                    }
                )
            doc["cross_host_replication"] = {
                "measured_commit": str((rep_data.get("head") or {}).get("commit", "")),
                "points_replicated": len(pairs),
                "repeats_per_side": int(rep_data.get("repeats") or 3),
                "max_speedup_delta_pct": round(max_rel_diff_pct, 2),
                "pairs": pairs,
            }

    return doc


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Inspect or summarize opt-meta Modal JSONL ledgers.")
    parser.add_argument("--jsonl", type=Path, required=True, help="Path to a JSONL ledger file.")
    args = parser.parse_args()
    records = load_jsonl_records(args.jsonl)
    entries = [LedgerEntry(**r) for r in records]
    sys.stdout.write(json.dumps(summarize_ledger(entries), indent=2) + "\n")


if __name__ == "__main__":
    _cli()
