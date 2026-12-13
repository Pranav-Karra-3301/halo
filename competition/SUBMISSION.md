# Inkling-2-Mini · BF16 LoRA training

**Team lead: @Pranav-Karra-3301** · Public branch `opt-inkling-wave6a` · `opt-inkling` · `sft-step-time` · Modal

I optimized `thinkingmachines/Inkling-2-Mini` on the `inkling2-mini-sft-lora-1gpu` reference row. On one B200, throughput went from **3,032.7 to 14,828.7 tokens/s/GPU** across nine paired points, a **4.8896×** geometric mean speedup. The base did not fit at 32K. That point is excluded from the speedup.

## What changed

The attention backward pass projects the relative bias once and shares it between the query and key/value kernels. A QuACK matrix tile fits short, irregular groups of frozen BF16 experts. CUDA graph replay checks parameter bindings and module state. Adaptive checkpointing reduces recomputation subject to available memory. Packed projections and reusable optimizer tables cut repeated launches and setup.

## Measurements

One B200, seed 42, 25 steps per launch, one discarded warm-up per side and three interleaved repeats per side. All seven kit checks passed at each paired point. The short run measures throughput and loss agreement. It cannot establish long-run convergence. The separate FP8 experiment is excluded. The stock baseline ran unusually slowly on short sequences, which increased the ratio.

At 16k the maximum batch was one, so it counts once.

| Sequence | Batch 1 · base → optimized | Max batch | Max · base → optimized |
|---|---:|---:|---:|
| 1k | 995.0 → 9,572.9 | 16 | 3,641.6 → 19,006.7 |
| 2k | 2,057.6 → 12,650.5 | 12 | 3,816.1 → 16,220.9 |
| 4k | 3,613.1 → 14,913.8 | 7 | 3,926.1 → 15,289.3 |
| 8k | 3,829.3 → 16,400.3 | 3 | 3,878.6 → 15,316.4 |
| 16k | 3,620.1 → 16,210.9 | 1 | 3,620.1 → 16,210.9 |

## Reproduction

Use the stock Halo blackwell-1.3.0 image, the pinned UltraChat train_sft sample and an external scratch directory. The single-point command took 114.6 seconds with public model and data files cached.

```sh
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

[Report](artifacts/opt-inkling/report.txt) · [Raw result](artifacts/opt-inkling/result.json) · [Writeup](https://huggingface.co/spaces/pranavkarra/halo-opt-inkling-writeup) · Measured code `d1ee6460ac4b83994e01d840d90c36e608ad9fa7`.

Built on [Halo](https://github.com/whitecircle/halo), [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [Liger](https://github.com/linkedin/Liger-Kernel), [Triton](https://github.com/triton-lang/triton), [FlashAttention](https://github.com/Dao-AILab/flash-attention) and [QuACK](https://github.com/Dao-AILab/quack). [MrRoy09](https://github.com/MrRoy09/halo/blob/81459869c6b7fca31d5ef3fadbc092f40faa14fe/competition/SUBMISSION.md) previously reported short-group BF16 tiling. I used the public comparison as a reference and independently tested the tile choices. The manifest lists sources and limitations.

## Platforms used

Modal ran the three-repeat sweep on B200 GPUs. The comparison took 181.8 minutes.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06

[X post](https://x.com/pranavkarra/status/2132206654053613650) · [Redacted agent traces](trajectories/opt-inkling-sessions.tar.gz)
