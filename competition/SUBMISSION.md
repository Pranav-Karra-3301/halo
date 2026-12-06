# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category: `data-processing`
- Reference row: `qwen3-4b-data-processing-cpu16`
- Best-use tracks: `modal`
- Team lead: `@Pranav-Karra-3301`
- Branch of the public fork that holds the final code: `opt-data-processing`

## What changed and why

Raw-text offline preparation in Halo previously ran three separate passes: per-row Python `dataset.map` tokenization, row filtering, and TRL's Arrow-to-Python packing loop. It also rewrote single local Parquet files into a cold `HF_DATASETS_CACHE` copy before reading them back.

We added a bulk Arrow raw-text pipeline in `halo/data/preprocessed/text_tokenization.py` and concurrent single-file `ParquetFile` loading in `halo/data/preprocessed/prepare_dataset_tool.py`. Explicit structural fingerprints skip re-hashing hundreds of megabytes of Arrow buffers on in-memory tables.

Under the default `tokenizer_backend: hf`, raw text encodes strictly through a thread-safe HF Rust `encode_batch_fast` pool paired with single-pass Best-Fit Decreasing packing over the 1,000-row batches of `coordinated_pack`. Under `tokenizer_backend: gigatoken` or `HALO_BULK_GIGATOKEN=1` via `halo/env.py`, zero-copy Arrow-to-Awkward buffers encode with `gigatoken`. Before encoding, Halo checks bit-identical token IDs against the live HF tokenizer on every added token, Unicode and whitespace probes, and a deterministic 32-row plus longest-document corpus sample. On the pinned 100,000-row FineWeb-Edu sample, output token IDs and packed document boundaries match the baseline bit for bit across every measured launch.

## Result

- Primary row `qwen3-4b-data-processing-cpu16`, 1× NVIDIA B200 node, 16 pinned CPUs, 3 interleaved repeats plus 1 discarded warm-up per side, `seed: null`, `HALO_BULK_GIGATOKEN=1`: baseline `4,959.8` rows/s, head `72,780.2` rows/s, `14.674x` gain or `+1,367.4%`. All checks passed: `inputs`, `batch_digests`, `cold_launches`, and `whole_launch`.
  - `whole sample`: baseline `4,959.8` rows/s, head `72,780.2` rows/s. Median launch-to-exit dropped from `31.7` s to `14.3` s, and CPU seconds per pinned CPU per clock second dropped from `0.70` to `0.24`.
- Supporting row `qwen3-4b-tokenization-cpu16`, same commit `6b94b762`, 3 repeats on B200, `HALO_BULK_GIGATOKEN=1`: baseline `5,410,646.7` text-tokens/s, head `67,944,806.2` text-tokens/s, `12.558x` gain or `+1,155.8%`, all checks passed. Artifacts are in `competition/artifacts/opt-data-processing/tokenization_result.json`.
- Pure-HF preview without `HALO_BULK_GIGATOKEN`, candidate `7474a3db`, 1 repeat on 16 CPUs: baseline `3,400.0` rows/s, head `5,796.1` rows/s, `1.705x` gain or `+70.5%`, matching the sample digest bit for bit.

## How to reproduce

```bash
HALO_BULK_GIGATOKEN=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Requires 1× NVIDIA B200 node with `gpus: 1`, `hardware: B200`, and 16 pinned CPUs. From an empty scratch root, the command finishes in about 3 minutes: `145` s on head and `152` s on base, both emitting `batch_digests_sha256: 67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken), bundled in the public Halo image and enabled only behind explicit `HALO_BULK_GIGATOKEN=1` or `tokenizer_backend="gigatoken"` after added-token and corpus parity checks.

## Platforms used

- Modal: ran Ruff, the 198-test CPU suite, and 1-repeat previews on 16-CPU containers, plus the official 3-repeat interleaved `compare.py` runs and cold `compare.py measure` verification on NVIDIA B200 containers.

## Limits

- Applies only to `--mode text` offline bakes over unformatted Arrow string columns with standard fast tokenizers. Chat-template, VLM, formatted or `with_transform` datasets, and custom tokenizer subclasses fall back to `coordinated_map`.
- Direct local Parquet loading caps at 1 GiB compressed and 2 GiB uncompressed and falls back to Halo's generic loader above that limit.
- `HALO_BULK_GIGATOKEN=1` requires `gigatoken` and `awkward` and falls back to the HF fast pool when `split_special_tokens=True` or any probe or corpus sample diverges.
- Unpacked fast tokenization writes `attention_mask` as `int8` instead of `int64`, verified against Halo's padded collators.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
