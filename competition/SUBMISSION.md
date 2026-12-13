# Inkling-2-Mini · BF16 LoRA training

**Team lead: @Pranav-Karra-3301** · Public branch `opt-inkling-wave6a` · `opt-inkling` · `sft-step-time` · Modal

I optimized `thinkingmachines/Inkling-2-Mini` on the `inkling2-mini-sft-lora-1gpu` reference row. On one B200, throughput went from **3,032.7 to 14,828.7 tokens/s/GPU** across nine paired points, a **4.8896×** geometric mean speedup. The base did not fit at 32K. That point is excluded from the speedup.

## What changed

The attention backward pass projects the relative bias once and shares it between the query and key/value kernels. A QuACK matrix tile fits short, irregular groups of frozen BF16 experts. CUDA graph replay checks parameter bindings and module state. Adaptive checkpointing reduces recomputation subject to available memory. Packed projections and reusable optimizer tables cut repeated launches and setup.

## Measurements

One B200, seed 42, 25 steps per launch, one discarded warm-up per side and three interleaved repeats per side. All seven kit checks passed at each paired point. The short run measures throughput and loss agreement. It cannot establish long-run convergence. The separate FP8 experiment is excluded. The stock baseline ran unusually slowly on short sequences, which increased the ratio.

| Length × batch | Base tok/s | BF16 tok/s |
|---|---:|---:|
| seq 1k, batch 1 | 995.0 | 9,572.9 |
| seq 1k, largest batch that fits (16) | 3,641.6 | 19,006.7 |
| seq 2k, batch 1 | 2,057.6 | 12,650.5 |
| seq 2k, largest batch that fits (12) | 3,816.1 | 16,220.9 |
| seq 4k, batch 1 | 3,613.1 | 14,913.8 |
| seq 4k, largest batch that fits (7) | 3,926.1 | 15,289.3 |
| seq 8k, batch 1 | 3,829.3 | 16,400.3 |
| seq 8k, largest batch that fits (3) | 3,878.6 | 15,316.4 |
| seq 16k, batch 1 | 3,620.1 | 16,210.9 |

## Reproduction

Use the stock Halo blackwell-1.3.0 image, the pinned UltraChat train_sft sample and an external scratch directory. The single-point command took 114.6 seconds with public model and data files cached.

```sh
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

[Report](artifacts/opt-inkling/report.txt) · [Raw result](artifacts/opt-inkling/result.json) · [Writeup](https://huggingface.co/spaces/pranavkarra/halo-opt-inkling-writeup) · Measured code `d1ee6460ac4b83994e01d840d90c36e608ad9fa7`.

Built on Halo, PyTorch, Transformers, PEFT, Liger, Triton, FlashAttention and [QuACK](https://github.com/Dao-AILab/quack). [MrRoy09](https://github.com/MrRoy09/halo/blob/81459869c6b7fca31d5ef3fadbc092f40faa14fe/competition/SUBMISSION.md) previously reported short-group BF16 tiling. I used the public comparison as a reference and independently tested the tile choices. The manifest lists sources and limitations.
