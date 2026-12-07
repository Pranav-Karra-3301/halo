# Modal Runner, Ledger, and Dashboard (`opt-meta`)

Standalone Modal tooling for reproducing and auditing the `opt-meta` (`muse-glimmer-30b-sft-lora-1gpu`) submission inside the official White Circle Halo container images (`blackwell-1.3.0` on B200 and `hopper-1.3.0` on H200/H100).

## Layout

- `competition/modal/bench.py` — Single configurable `@app.function` (`run_bench`, specialized with `.with_options(gpu=..., image=...)`) that clones the public GitHub fork and branch, caches Halo mirrors, HuggingFace weights, and prepared reference data on a Modal Volume v2, syncs outputs periodically with `retries=modal.Retries(...)`, and appends a JSONL cost record per run.
- `competition/modal/ledger.py` — JSONL GPU-hour and USD cost ledger (using published Modal per-second rates from `https://modal.com/pricing`) plus per-point `$/M tokens` calculator.
- `competition/modal/app.py` — Public CPU-only read-only FastAPI ASGI dashboard serving `competition/demo/index.html` and JSON artifact APIs, with an auth-gated `POST /api/rerun` trigger capped at `max_containers=1`.

## Commands

Run the official single-container 3-repeat 12-point benchmark:

```bash
modal run competition/modal/bench.py::row \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu B200 \
  --repeats 3 \
  --extra-env HALO_ADAPTIVE_SINGLE_GPU_GC=1
```

Run the one-command under-$2 judge verifier (fresh clone of `base_commit` and `--ref`, alternating `base, head, base, head` on `4096x1`, verifying identical `batch_digests_sha256`):

```bash
modal run competition/modal/bench.py::rerun \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

Fan all 11 unique shapes out across 11 parallel B200 containers for fast iteration and cross-host replication (~25–35 min wall-clock vs 3.48 h serial):

```bash
modal run competition/modal/bench.py::sweep \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu B200 \
  --repeats 3
```

Run a cross-GPU SM90 check on H200 (`hopper-1.3.0`):

```bash
modal run competition/modal/bench.py::row \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --gpu H200 \
  --points 4096x1,4096xmax \
  --repeats 2
```

Preview the read-only FastAPI dashboard locally without Modal credentials:

```bash
uvicorn competition.modal.app:web_app --port 8080
```

## Disclosed Environment Handling

Modal injects a fresh per-container GPU UUID into `NVIDIA_VISIBLE_DEVICES` on every container start. Halo's reference kit hashes `NVIDIA_VISIBLE_DEVICES` into its launch identity, which would otherwise invalidate `--resume` after a preemption or multi-leg run. `bench.py` sets `NVIDIA_VISIBLE_DEVICES=all` on GPU containers so `compare.py --resume` stays deterministic across containers without editing any reference kit file.

All manifest results come strictly from the single-container `compare.py run` (`competition/artifacts/opt-meta/result.json`); parallel `::sweep` runs serve only as fast iteration and cross-host replication evidence.
