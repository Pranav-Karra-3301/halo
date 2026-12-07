# Modal Runner, Ledger, and Dashboard (`opt-meta`)

Standalone Modal tooling for reproducing and auditing the `opt-meta` (`muse-glimmer-30b-sft-lora-1gpu`) submission inside the official White Circle Halo container images (`blackwell-1.3.0` on B200 and `hopper-1.3.0` on H200/H100).

> **Execution status:** `bench.py` and `app.py` were built and verified locally (ruff, AST, FastAPI `TestClient`, Modal SDK signature checks) after Modal workspace `space-1` hit its spend cap. They have not yet executed on Modal GPU; every benchmark artifact under `competition/artifacts/opt-meta/` came from the earlier private development runner (`halo-opt-ref-bench`), as recorded in `competition/artifacts/opt-meta/modal_ledger.json`.

## Layout

- `competition/modal_bench/config.py` — Shared constants, allowlisted shapes, and published Modal per-second pricing (`https://modal.com/pricing`, verified 2026-12-07: `$0.002081/s` = `$7.4916/h` for B200, `$0.001386/s` = `$4.9896/h` for H200, `$0.001192/s` = `$4.2912/h` for H100).
- `competition/modal_bench/bench.py` — Separate Blackwell (`run_bench_blackwell`) and Hopper (`run_bench_hopper`) workers sharing one execution core (`_execute_bench`). Clones directly from GitHub (`--repo`, `--ref`, `--base-commit`), stages reference data under `<root>/data/<row>` via `--root`, records per-call GPU UUID, hostname, and cost to collision-free JSON files under `/vol/ledger/calls/`, and exposes `::prepare`, `::row`, `::sweep`, `::rerun`, and `::ablation`.
- `competition/modal_bench/ledger.py` — Deterministic ledger builder (`python -m competition.modal_bench.ledger rebuild`) and per-point `$/M tokens` calculator.
- `competition/modal_bench/app.py` — Public CPU-only read-only FastAPI ASGI dashboard serving `competition/demo/index.html` and JSON artifact endpoints, plus auth-gated `POST /api/rerun` and `GET /api/rerun/{call_id}` endpoints pinned to `DEFAULT_REPO_URL` and allowlisted shapes with `max_containers=1`.

## Commands

Rebuild and verify `modal_ledger.json` deterministically from committed artifacts (no Modal credentials required):

```bash
python3 -m competition.modal_bench.ledger rebuild --check
```

Preview the read-only FastAPI dashboard locally without Modal credentials:

```bash
uvicorn competition.modal_bench.app:web_app --port 8080
```

Run the official single-container 3-repeat 12-point benchmark on B200:

```bash
modal run competition/modal_bench/bench.py::row \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu B200 \
  --repeats 3 \
  --extra-env HALO_ADAPTIVE_SINGLE_GPU_GC=1
```

Run the judge verifier on `4096x1` (fresh checkouts of `base_commit` and `--ref`, 1 discarded warm-up launch per side, 2 alternating measured pairs reading `measure.json` directly and checking `batch_digests_sha256`; estimated ~15–25 min cold / ~$2–4 depending on cache warmth, not yet timed end-to-end):

```bash
modal run competition/modal_bench/bench.py::rerun \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

Warm shared caches once and fan all 11 unique shapes out across 11 read-only-shared GPU containers via `.starmap` (estimated ~25–35 min wall-clock vs 3.48 h serial, not yet executed):

```bash
modal run competition/modal_bench/bench.py::sweep \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu B200 \
  --repeats 3
```

Run controlled single-point ablations (no-env baseline and per-flag toggles):

```bash
modal run competition/modal_bench/bench.py::ablation \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

Run an SM90 cross-GPU check on H200 (`hopper-1.3.0`):

```bash
modal run competition/modal_bench/bench.py::row \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu H200 \
  --points 4096x1,4096xmax \
  --repeats 2
```

Deploy the dashboard and backing rerun worker (only when explicitly requested):

```bash
modal secret create halo-rerun-auth HALO_RERUN_TOKEN=<secret>
modal deploy competition/modal_bench/bench.py
modal deploy competition/modal_bench/app.py
```

## Disclosed Environment Handling

Modal assigns a random per-container GPU UUID in `NVIDIA_VISIBLE_DEVICES` on every container start, which Halo's reference kit hashes into launch identity (`launching.py`). `bench.py` records the real GPU UUID and hostname into the ledger first, and only pins `NVIDIA_VISIBLE_DEVICES=all` when `--resume` is explicitly enabled. Fresh runs (`resume=False`, default) leave `NVIDIA_VISIBLE_DEVICES` untouched. All manifest results come strictly from single-container `compare.py run` (`competition/artifacts/opt-meta/result.json`).
