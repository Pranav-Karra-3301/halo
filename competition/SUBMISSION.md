# Inkling-2-Mini · BF16 LoRA training

@Pranav-Karra-3301 · `opt-inkling-wave6a` · `opt-inkling` · `sft-step-time` · Modal · Rules acknowledged 2026-12-06

I optimized `thinkingmachines/Inkling-2-Mini` on Halo’s `inkling2-mini-sft-lora-1gpu` row. On one B200, throughput went from **3,138.6 to 15,989.6 tokens/s/GPU** across nine paired workloads. The base did not fit at 32K. That point is excluded from the geometric mean. I got 7.8% more throughput from the optimized model across the same nine workloads, from 14,829 to 15,990 tokens/s. The reference changed by +3.5% between sweeps. Both sides of the 5.0944× comparison ran in the same job.

## What changed

I kept the experts in BF16 and split short groups across two thread blocks. For relative attention, I paired a Triton forward pass with a FlashAttention-4 backward pass. The forward pass schedules longer windows first and skips masks inside fully valid tiles. The backward pass stores relative bias gradients within the local window. The router sorts local ranks and restores their original offsets.

The kernels keep BF16 expert weights and FP32 accumulation. On unsupported layouts the code uses the reference path. A separate FP8 experiment is excluded. This round changed eight files in `halo/kernels` and the Inkling family implementation. It left the training and measurement scripts, tests and configuration files alone.

## Measurements

One B200, seed 42 and 25 steps per launch. After one warm-up per side, the kit interleaved three repeats per side. All seven checks passed on each paired workload.

| Length × batch | Base tok/s | BF16 tok/s |
|---|---:|---:|
| seq 1k, batch 1 | 1,166.2 | 10,169.9 |
| seq 1k, largest batch that fits (16) | 3,645.7 | 20,182.1 |
| seq 2k, batch 1 | 2,319.8 | 13,596.4 |
| seq 2k, largest batch that fits (12) | 3,817.7 | 17,409.8 |
| seq 4k, batch 1 | 3,729.3 | 16,473.8 |
| seq 4k, largest batch that fits (7) | 3,918.4 | 16,458.4 |
| seq 8k, batch 1 | 3,832.9 | 17,999.2 |
| seq 8k, largest batch that fits (3) | 3,872.8 | 16,525.8 |
| seq 16k, batch 1 | 3,618.9 | 17,435.3 |

One B200 and a short training horizon. Only the optimized side fit at 32K. Mean loss changes ranged from −0.143% to +0.096%. Reduction order can affect routing when scores are close. These checks do not establish identical gradients or long-run convergence. Some CPU tests failed on both the reference and candidate in the same environment, including distributed port allocation. The full comparison uses the unmodified reference kit.

## Reproduction

On one Modal B200 with Halo blackwell-1.3.0, the command below took **157.56 seconds (2.63 minutes)** from an empty scratch directory and Hugging Face cache. That includes the model download, UltraChat data build, compilation and all 25 steps. The [timing receipt](artifacts/opt-inkling/empty-cache.json) records the full wall time. The [earlier timing](artifacts/opt-inkling/cold.json) recorded an 80.1-second launch with cached weights and data. Both timing checks are separate from the three-repeat speedup measurement.

```sh
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

I ran the complete reference comparison on measured commit [`1788fb66fb`](https://github.com/Pranav-Karra-3301/halo/commit/1788fb66fbc427d6e99dcf3205344054de58f4a3) against `4a6c0a60420262c1da8de11b32277a0d1bc1581b` with `--repeats 3`. The submission commit changes only competition files relative to that measurement.

[Report](artifacts/opt-inkling/report.txt) · [Raw result](artifacts/opt-inkling/result.json) · [Launch records](artifacts/opt-inkling/bf16_launches.tar.xz) · [Writeup](https://huggingface.co/spaces/pranavkarra/halo-opt-inkling-writeup)

Built on Halo, PyTorch, Transformers, PEFT, Liger, Triton, FlashAttention and [QuACK](https://github.com/Dao-AILab/quack). [MrRoy09](https://github.com/MrRoy09/halo/blob/81459869c6b7fca31d5ef3fadbc092f40faa14fe/competition/SUBMISSION.md) previously reported short-group BF16 tiling and FA4 score callbacks for relative bias. I used those ideas as references and independently implemented and measured my kernels. The manifest lists sources and gaps in the [redacted agent dialogue](trajectories/opt-inkling-dialogue.tar.gz).
