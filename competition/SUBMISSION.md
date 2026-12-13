# opt-hf · Qwen/Qwen3-4B-Instruct-2507

Team lead: @Pranav-Karra-3301

Public branch: `opt-hf-sft` · LoRA SFT step time · Modal

## What changed

Each step used to send separate operations to the GPU for normalization, projection and adapter updates. We fused Qwen3 normalization and rotary attention operations, packed frozen projections, and computed the output loss in chunks. CUDA Graphs reuse stable execution plans. Adaptive checkpointing spends available device memory to reduce recomputation.

## Result

**15,134.6 → 28,987.9 tokens/s/GPU (1.9153×)** on one B200. Halo’s `qwen3-4b-sft-lora-1gpu` row compared `4a6c0a604202` with `dfb37473a27c` on UltraChat, seed 42, 100 steps, three interleaved repeats per side. All 12 points cleared the noise threshold and all seven checks passed. The kit completed the sweep in three Modal runs, resuming after a billing interruption before the final run.

The three single-row cases using CUDA Graphs contributed about 61% of the log gain. The other nine averaged 1.41×. At the largest batches, peak allocated memory rose from 75.8 to 151.0 GiB. The full table and timing records are in `competition/artifacts/opt-hf-sft/official_3rep/`.

## How to reproduce

Run the 4k, batch-one check in Halo Blackwell 1.3.0 on one B200. The cold run took about two minutes.

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

## Platforms used

Modal provided B200s for profiling, parity checks and the sweep, plus CPU workers for convention tests. The ledger estimates 8.95 B200-hours and $75.07 across the work.

## Scope and reuse

Built on Halo, PyTorch, Triton, Transformers, PEFT, TRL, Accelerate and FlashAttention 4. The result covers dense Qwen3 BF16 LoRA on one GPU. Recreating a graph after resume can change the dropout sequence. Tree packing requires `HALO_QWEN3_KERNELS=0`.

Sensitive paths (`halo/trainers/sft.py`, `halo/trainers/single_gpu_sft.py`) approved by @Pranav-Karra-3301, 2026-12-09.

## Acknowledgment

- Rules accepted: @Pranav-Karra-3301, 2026-12-06
- Sensitive paths (`halo/trainers/sft.py`, `halo/trainers/single_gpu_sft.py`) approved: @Pranav-Karra-3301, 2026-12-09
