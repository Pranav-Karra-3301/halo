# opt-meta · meta-models/Muse-Glimmer-30B

Team lead: @Pranav-Karra-3301

Public branch: `opt-meta` · LoRA SFT step time (`sft-step-time`) · Modal

## What changed

We fused centered RMSNorm, residual updates and gated attention operations. Packed projections reduce separate LoRA matrix operations. Chunked output loss avoids storing the full logits matrix. An optional checkpoint planner uses spare GPU memory to avoid recomputing the final layers.

## Result

**3,902.0 → 7,210.1 tokens/s/GPU (1.8478×)** on one B200. Halo’s `muse-glimmer-30b-sft-lora-1gpu` row compared `4a6c0a604202` with `ba40636d0022` on UltraChat, seed 42, 25 steps, three interleaved repeats per side. All 11 distinct workloads passed all seven checks. At 32k, the largest fitting batch was one, so the two table entries count once.

Mean loss shifted by −0.18% to +0.02%. Some first-step gradient norms diverged. In a separate five-step comparison at 4k, the parameter updates had cosine similarity 0.8154 and relative L2 difference 60.76%. Clipping differed and there was no independent stock-versus-stock control. See `competition/artifacts/opt-meta/` for the full table and parity results.

| Sequence | Batch 1 · base → optimized | Max batch | Max · base → optimized |
|---|---:|---:|---:|
| 1k | 2,915.8 → 7,340.8 | 32 | 4,103.1 → 6,917.4 |
| 2k | 3,608.5 → 8,299.5 | 16 | 4,095.7 → 6,828.3 |
| 4k | 3,924.0 → 8,571.8 | 8 | 4,054.9 → 6,728.5 |
| 8k | 4,071.2 → 8,645.3 | 4 | 4,165.8 → 6,616.7 |
| 16k | 4,095.5 → 7,207.6 | 2 | 4,111.6 → 6,469.8 |
| 32k | 3,974.2 → 6,182.9 | 1 | 3,974.2 → 6,182.9 |

## How to reproduce

Use Halo Blackwell 1.3.0 on one B200. The 4k, batch-one command took seven minutes cold. A warm repeat on a second B200 reached 2.1669×.

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

## Platforms used

Modal supplied separate B200 containers for the sweep, replication and parity checks. Nine recorded runs used 7.410 B200-hours. Estimated cost was $55.68 for GPUs and $66.14 including CPU and memory.

## Scope and reuse

Built on [Halo](https://github.com/whitecircle/halo), [PyTorch](https://github.com/pytorch/pytorch), [Triton](https://github.com/triton-lang/triton), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [TRL](https://github.com/huggingface/trl), [Accelerate](https://github.com/huggingface/accelerate) and [FlashAttention](https://github.com/Dao-AILab/flash-attention) 4. The planner is off by default. At batch one it added 14–55.5 GiB of peak allocated memory. The separate GPU unit-test log covers `dca2b1b9`, a different revision. The measured revision lacks custom unpacking of packed LoRA weights during state loading. Downstream quality was not tested.

Sensitive path `halo/trainers/sft.py` approved by @Pranav-Karra-3301, 2026-12-06.

## Acknowledgment

- Rules read and accepted by: `@Pranav-Karra-3301`, 2026-12-06

[Writeup](https://huggingface.co/spaces/pranavkarra/halo-opt-meta-writeup) · [X post](https://x.com/pranavkarra/status/2132206671867138389) · [Activity](trajectories/opt-meta-sessions.tar.gz) · [Redacted dialogue, partial](trajectories/opt-meta-dialogue.tar.gz)
