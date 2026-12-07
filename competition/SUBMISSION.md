# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c0`
- Category: `data-processing`
- Reference row: `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: `@Pranav-Karra-3301`
- Branch of the public fork that holds the final code: `opt-data-processing`

## What changed and why

Raw-text offline preparation in Halo ran three separate passes: per-row Python `dataset.map` tokenization, row filtering, and TRL's Arrow-to-Python Best-Fit Decreasing packing loop. It also copied local Parquet files into `HF_DATASETS_CACHE` before reading them back.

We split the fast `--mode text` path into three modules under `halo/data/preprocessed/`: `text_tokenization.py`, `bfd_packing.py`, and `gigatoken_bulk.py`. We also added concurrent Parquet loading and multi-file streaming in `prepare_dataset_tool.py`. Files over 1 GiB compressed, files over 2 GiB uncompressed, and multi-file Parquet directories stream in bounded 512 MiB or 100,000-row windows. The streaming loop carries 1,000-valid-document BFD batches across file and row-group boundaries and spills multi-window outputs to an Arrow IPC `MemoryMappedTable`.

Under the default `tokenizer_backend: hf` with no environment flag, a non-mutating Rust `encode_batch_fast` pool enables Rust-side truncation and packs each 1,000-row batch via NumPy buffers. This removes double `enc.ids` materialization, per-row Python `max(ids)` scans, and whole-window `Encoding` retention. Under `tokenizer_backend: gigatoken` or `HALO_BULK_GIGATOKEN=1` via `halo/env.py`, `gigatoken` and `awkward` import lazily during concurrent load. Before encoding, Halo checks canonical BLAKE2b tokenizer identity and fails loud on any mismatch across added tokens and 33 corpus rows. Output Arrow schemas and reloaded collated tensors match base Halo bit for bit across 283 CPU and convention tests, 1,050 subtests, a 40-trial randomized tie-heavy BFD test against TRL, and all 8 reference kit tokenizers.

## Result

Official 3-repeat B200 runs measure clean code commit `9ffec5e5` against base `4a6c0a60` on 16 pinned CPUs, with 1 discarded warm-up and 3 interleaved cold repeats per side, `seed: null`, and all checks passing:

- Primary `qwen3-4b-data-processing-cpu16` with `HALO_BULK_GIGATOKEN=1`: `3,601.3` to `41,753.7` rows/s, `11.594x` or `+1,059.4%`. Median launch-to-exit dropped from `44.7` s to `19.4` s, saving `25.4` s in the clock and `25.3` s launch-to-exit. Artifact: `competition/artifacts/opt-data-processing/result.json`.
- Default `qwen3-4b-data-processing-cpu16` without the flag: `2,661.7` to `5,378.4` rows/s, `2.021x` or `+102.1%`, saving `19.0` s in the clock and `18.9` s launch-to-exit. This matches our `cpu16` bare-Rust `tokenizers==0.23.1` encode-only ceiling of `17.05` s against `17.08` s cold and `15.86` s warm full encode plus pack. Artifact: `competition/artifacts/opt-data-processing/pure_hf_result.json`.
- Supporting `qwen3-4b-tokenization-cpu16` with `HALO_BULK_GIGATOKEN=1`: `3,541,031.0` to `31,545,482.0` text-tokens/s, `8.909x` or `+790.9%`, saving `26.1` s in the clock and `26.7` s launch-to-exit. Artifact: `competition/artifacts/opt-data-processing/tokenization_result.json`.
- Cold 4-way attribution on `cpu16` across 2 interleaved repeats, all matching SHA `89a733a6b8ce`: base HF took `42.92` s, stock Halo `gigatoken` proxy took `22.13` s or `1.94x`, head HF took `19.79` s or `2.17x`, and head bulk gigatoken took `3.55` s, `12.11x` over base HF and `6.24x` over stock gigatoken. On a 4-shard 400,000-row directory at `1.76` GiB uncompressed, streaming bulk gigatoken ran in `11.01` s inside the bake at `36,324` rows/s, `6.67x` over streaming HF at `11.14` GB peak RSS.

## How to reproduce

```bash
HALO_BULK_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16 --root /tmp/halo-ref-root --out /tmp/halo-ref-out
```

Requires 1× NVIDIA B200 node with `gpus: 1`, `hardware: B200`, and 16 pinned CPUs on `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. From an empty scratch root and empty `HF_HOME`, it finished in `56.7` s on head and `77.2` s on base, keeping both repos clean and emitting `batch_digests_sha256: 67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`. The static writeup and interactive charts live at `competition/writeup/index.html`.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), bundled in the public Halo image and enabled only behind `HALO_BULK_GIGATOKEN=1` or `tokenizer_backend="gigatoken"` after fail-loud added-token and corpus parity checks.

## Platforms used

- Modal on `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with shared Volume `halo-runs`:
  - Standalone workflow `competition/modal/opt_hf_modal_app.py` verified checkout digests across cold and warm 4, 8, and 16 CPU containers: `$0.0038/1B` tokens inside the bake on CPU-4 warm, `$0.0077/1B` on CPU-8, `$0.0126/1B` on CPU-16, and `$0.0650/1B` on HF (`0.128` CPU container-hours, `$0.090`). It published checksummed packed artifacts to `/mnt/halo/modal-workflow-opt-hf/prepared-cpu16` and ran a 5-step NVIDIA B200 LoRA SFT handoff in `61.64` s over `81,920` tokens without runtime tokenization (`0.023` B200 GPU-hours, `$0.166`; `$0.256` total in `modal_workflow_ledger.json`).
  - Official 3-repeat B200 `compare.py` runs and cold `run.command` checks used `~0.68` B200 GPU-hours, about `$4.85`, and 16-CPU Ruff, pytest, attribution, streaming scale, and 8-tokenizer checks used `~1.80` CPU container-hours, about `$1.95`. Total Modal usage was `~0.70` B200 GPU-hours and `~1.93` CPU container-hours, about `$7.06` at Modal list rates.

## Limits

- Applies only to `--mode text` offline bakes over unformatted Arrow string columns with standard fast tokenizers. Chat-template, VLM, formatted datasets, and custom tokenizer subclasses stay on `coordinated_map`.
- Default HF caps near `2.021x` at the `tokenizers==0.23.1` Rust encoder floor. Reaching `11.594x` needs `HALO_BULK_GIGATOKEN=1` or `tokenizer_backend="gigatoken"` with bundled `gigatoken` and `awkward`. Both fail loud on missing packages, `split_special_tokens=True`, or any parity mismatch.
- The 4-way cold `cpu16` attribution finished 2 interleaved repeats before the Modal workspace hit its spend limit. All three official B200 rows finished 3 repeats.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
