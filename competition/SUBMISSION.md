# opt-meta · meta-models/Muse-Glimmer-30B

Team lead: @Pranav-Karra-3301

Public branch: `opt-meta` · LoRA SFT step time · Modal

## What changed

We fused centered RMSNorm, residual updates and gated attention operations. Packed projections reduce separate LoRA matrix operations. Chunked output loss avoids storing the full logits matrix. An optional checkpoint planner uses spare GPU memory to avoid recomputing the final layers.

## Result

**3,902.0 → 7,210.1 tokens/s/GPU (1.8478×)** on one B200. Halo’s `muse-glimmer-30b-sft-lora-1gpu` row compared `4a6c0a604202` with `ba40636d0022` on UltraChat, seed 42, 25 steps, three interleaved repeats per side. All 11 distinct workloads passed all seven checks. At 32k, the largest fitting batch was one, so the two table entries count once.

Mean loss shifted by −0.18% to +0.02%. Some first-step gradient norms diverged. In a separate five-step comparison at 4k, the parameter updates had cosine similarity 0.8154 and relative L2 difference 60.76%. Clipping differed and there was no independent stock-versus-stock control. See `competition/artifacts/opt-meta/` for the full table and parity results.

## How to reproduce

Use Halo Blackwell 1.3.0 on one B200. The 4k, batch-one command took seven minutes cold. A warm repeat on a second B200 reached 2.1669×.

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

## Platforms used

Modal supplied separate B200 containers for the sweep, replication and parity checks. Nine recorded runs used 7.410 B200-hours. Estimated cost was $55.68 for GPUs and $66.14 including CPU and memory.

## Scope and reuse

Built on Halo, PyTorch, Triton, Transformers, PEFT, TRL, Accelerate and FlashAttention 4. The planner is off by default. At batch one it added 14–55.5 GiB of peak allocated memory. The separate GPU unit-test log covers `dca2b1b9`, a different revision. The measured revision lacks custom unpacking of packed LoRA weights during state loading. Downstream quality was not tested.

Sensitive path `halo/trainers/sft.py` approved by @Pranav-Karra-3301, 2026-12-06.

## Acknowledgment

- Rules read and accepted by: `@Pranav-Karra-3301`, 2026-12-06
