# Modal Runner, Ledger, and Dashboard (`opt-meta`)

Standalone Modal tooling for reproducing and auditing the `opt-meta` (`muse-glimmer-30b-sft-lora-1gpu`) submission inside the official White Circle Halo container images (`blackwell-1.3.0` on B200 and `hopper-1.3.0` on H200/H100).

> **Execution status:** `bench.py`, `ledger.py`, and `app.py` are verified by committed local unit tests (`competition/modal_bench/test_modal_bench.py`: Modal image build-graph validation, FastAPI `TestClient`, ledger rebuild/demo sync) after Modal workspace `space-1` hit its spend cap. They have not yet executed on Modal GPU; every benchmark artifact under `competition/artifacts/opt-meta/` came from the earlier private development runner (`halo-opt-ref-bench`), as recorded in `competition/artifacts/opt-meta/modal_ledger.json`.

## Layout

- `competition/modal_bench/config.py` — Shared constants, allowlisted fixed-batch measure shapes (`ALLOWED_MEASURE_POINTS`), 11 unique row points (`UNIQUE_ROW_POINTS`), and published Modal per-second pricing (`https://modal.com/pricing`, verified 2026-12-07: `$0.002081/s` = `$7.4916/h` for B200, `$0.001386/s` = `$4.9896/h` for H200, `$0.001192/s` = `$4.2912/h` for H100).
- `competition/modal_bench/bench.py` — CPU-only `prepare_cache_cpu` warmer (`base_commit` data build + `huggingface_hub.snapshot_download`) plus separate Blackwell (`run_bench_blackwell`) and Hopper (`run_bench_hopper`) workers sharing one execution core (`_execute_bench`). Clones directly from GitHub (`--repo`, `--ref`, `--base-commit`), pins `--ref` to one commit SHA before fan-out, stages reference data under `<root>/data/<row>` via `--root`, records per-call GPU UUID, hostname, and cost to collision-free JSON files under `/vol/ledger/calls/`, and exposes `::prepare`, `::row`, `::sweep`, `::rerun`, and `::ablation`.
- `competition/modal_bench/ledger.py` — Deterministic ledger builder (`python3 -m competition.modal_bench.ledger rebuild --check`, also verifying the embedded ledger in `competition/demo/index.html`) and per-point `$/M tokens` calculator.
- `competition/modal_bench/app.py` — Public CPU-only read-only FastAPI ASGI dashboard serving `competition/demo/index.html` and JSON artifact endpoints, plus auth-gated `POST /api/rerun` and `GET /api/rerun/{call_id}` endpoints pinned to `DEFAULT_REPO_URL` + `DEFAULT_MEASURED_SHA`, fixed-batch `ALLOWED_MEASURE_POINTS`, `max_containers=1`, and single-outstanding-job spend protection.
- `competition/modal_bench/test_modal_bench.py` — Local unit tests (no Modal credentials or GPU required).

## Commands

Run local unit tests and verify `modal_ledger.json` + embedded demo snapshot deterministically (no Modal credentials required):

```bash
PYTHONPATH=. pytest competition/modal_bench/test_modal_bench.py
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

Run the judge verifier on `4096x1` (fresh checkouts of `base_commit` and `--ref`, 1 discarded warm-up launch per side, 2 alternating measured pairs reading `measure.json` directly and checking `batch_digests_sha256` plus finite loss; estimated ~15–25 min and ~$3–4 on a cold Volume including the 56 GB download, or ~$2 on a warm Volume; not yet timed end-to-end):

```bash
modal run competition/modal_bench/bench.py::rerun \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

Warm shared caches once on CPU (`prepare_cache_cpu` running `base_commit` data build + `snapshot_download`) and fan all 11 unique shapes out across 11 read-only-shared offline-HF GPU containers via `.starmap` (estimated ~25–35 min wall-clock vs 3.48 h serial, not yet executed):

```bash
modal run competition/modal_bench/bench.py::sweep \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu B200 \
  --repeats 3
```

Run controlled single-point base-vs-head ablations (unmodified base plus default no-env head, `HALO_ADAPTIVE_SINGLE_GPU_GC=1`, and per-flag toggles):

```bash
modal run competition/modal_bench/bench.py::ablation \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

Run an SM90 cross-GPU check on H200 (`hopper-1.3.0`, distinct `--run-name`, 3 repeats as required by `compare.py run`):

```bash
modal run competition/modal_bench/bench.py::row \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu H200 \
  --points 4096x1,4096xmax \
  --repeats 3 \
  --run-name opt_meta_h200_check
```

Deploy the dashboard and backing rerun worker (only when explicitly requested):

```bash
modal secret create halo-rerun-auth HALO_RERUN_TOKEN=<secret>
modal deploy competition/modal_bench/bench.py
modal deploy competition/modal_bench/app.py
```

## Disclosed Environment Handling

Modal assigns a random per-container GPU UUID in `NVIDIA_VISIBLE_DEVICES` on every container start, which Halo's reference kit hashes into launch identity (`launching.py`). `bench.py` queries and records the real GPU UUID and hostname via `nvidia-smi` FIRST, then pins `NVIDIA_VISIBLE_DEVICES=all` on `row`/`point` GPU containers so preempted runs can always resume deterministically without altering any kit file or hardware check. All manifest results come strictly from single-container `compare.py run` (`competition/artifacts/opt-meta/result.json`).
