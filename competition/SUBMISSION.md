# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Pranav-Karra-3301
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

Single-GPU bf16 LoRA SFT on Muse Glimmer 30B runs many small elementwise ops, separate LoRA and base GEMMs, full-vocabulary logits, host-blocking attention mask checks, and full-layer activation recomputation. I added fused Triton kernels for centered RMSNorm, residual-add plus pre-norm splices, QK-norm with RoPE or NoPE, and attention sigmoid gating in `halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py`. Frozen shared-input base weights (`q_proj`, `k_proj`, `v_proj`, `gate_proj` and MLP `gate_proj`, `up_proj`) are packed into contiguous row-slice views. LoRA adapters run through cuBLAS `addmm_` with SWAR bit-packed dropout plus fused SwiGLU/down and sigmoid-gate/output paths in `halo/kernels/lora_linear.py` and `halo/models/lora_fast_linear.py`.

For the language-model head, `halo/kernels/head_cross_entropy.py` computes chunked cross-entropy, accuracy, and exact Shannon entropy in Triton without materializing full logits. In `halo/trainers/sft.py`, a single-GPU dataloader wrapper precomputes completion-only active-row indices and all-attended mask flags on CPU before transfer so `halo/models/attention/backend_setup.py` avoids per-step GPU syncs. `halo/optimizers/adamw_bf16.py` adds pinned host-to-device staging paired with single-GPU deferred gradient-norm clipping in `halo/trainers/sft.py` (the static launch cache in `ba40636d` is bypassed under the nonfinite-step guard). Opt-in `HALO_ADAPTIVE_SINGLE_GPU_GC` prefix checkpointing relaxation in `halo/models/gradient_checkpointing_plan.py` and `halo/callbacks/gradient_checkpointing_plan.py` lowers recomputation while keeping peak memory below baseline on large batches.

## Result

The reference benchmark geometric mean rises from 3,902.0 to 7,210.1 tokens/s/GPU, a gain of 1.8478 (+84.78%) across 11 measured shapes with every point outside noise and zero slowdowns. The row reports 12 labels because `seq 32k, largest batch that fits (1)` shares `seq 32k, batch 1`. Measurements ran on 1 NVIDIA B200 GPU on `meta-models/Muse-Glimmer-30B` (`base_commit` `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, measured commit `ba40636d00221263f76f45721177019201f5b433`). Each point ran 25 steps at seed 42, 3 interleaved repeats per side, one discarded warm-up launch per side, and `HALO_ADAPTIVE_SINGLE_GPU_GC=1` on both sides. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, stepping the same 728 parameters on both sides. Peak allocated memory fell from 165.9 GiB to 153.5 GiB at every largest batch and rose at batch 1 where prefix checkpointing relaxed.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Peak GiB (base/head) |
| --- | ---: | ---: | ---: |
| seq 1k, batch 1 | 2,915.8 | 7,340.8 | 61.0 / 75.0 |
| seq 1k, largest batch that fits (32) | 4,103.1 | 6,917.4 | 165.9 / 153.5 |
| seq 2k, batch 1 | 3,608.5 | 8,299.5 | 64.4 / 92.3 |
| seq 2k, largest batch that fits (16) | 4,095.7 | 6,828.3 | 165.9 / 153.5 |
| seq 4k, batch 1 | 3,924.0 | 8,571.8 | 71.2 / 99.5 |
| seq 4k, largest batch that fits (8) | 4,054.9 | 6,728.5 | 165.9 / 153.5 |
| seq 8k, batch 1 | 4,071.2 | 8,645.3 | 84.7 / 140.2 |
| seq 8k, largest batch that fits (4) | 4,165.8 | 6,616.7 | 165.9 / 153.5 |
| seq 16k, batch 1 | 4,095.5 | 7,207.6 | 111.8 / 154.7 |
| seq 16k, largest batch that fits (2) | 4,111.6 | 6,469.8 | 165.9 / 153.5 |
| seq 32k, batch 1 | 3,974.2 | 6,182.9 | 165.9 / 153.5 |
| seq 32k, largest batch that fits (1) | 3,974.2 | 6,182.9 | 165.9 / 153.5 |

## Platforms used

All B200 runs executed on Modal inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Five committed `result.json` artifacts total 6.871 B200 GPU-hours of kit wall time across 202 launches, or 6.720 launch hours. At $7.4916/h in `competition/artifacts/opt-meta/modal_ledger.json`, that estimates to $51.47 GPU-only or $61.09 with 8 CPU and 128 GiB RAM. The total breaks down into 3.478 h ($26.05 GPU) for the single-container official run, 1.809 h ($13.55 GPU) for a separate-container 6-shape replication within 1.34% max delta, and 1.584 h across three previews. Standalone Modal tooling (`competition/modal_bench/`), an offline demo (`competition/demo/index.html`), and the full writeup (`competition/WRITEUP.md`) are included; the standalone runner is locally verified and untested on GPU pending workspace `space-1` re-enablement.

## How to reproduce

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1 B200 GPU. With a warm HuggingFace cache, both `base_commit` and `ba40636d00221263f76f45721177019201f5b433` finish under 3 minutes per side with separate scratch roots and identical `batch_digests_sha256`. The 10-minute budget in the manifest is an unmeasured cold-cache estimate covering the 56 GB model download.

## What it builds on

- `whitecircle/halo` competition branch at `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`AdamWBF16`, `halo.kernels.fused_glu`, `halo.models.gradient_checkpointing_plan`)
- Triton, PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal

## Limits

Targets single-GPU dense bf16/fp16 LoRA SFT, with family-specific fusion for Muse Glimmer text layers. `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults to off, applies only to single-GPU text-only runs without an explicit `gradient_checkpointing_plan`, and restores full checkpointing on multimodal inputs. Relaxing prefix checkpointing raises batch-1 peak memory: 84.7 to 140.2 GiB at 8k, and 111.8 to 154.7 GiB at 16k.

Multi-GPU FSDP, DDP, TP, CP, PP, and eval fall back to stock Halo for fused head CE and adaptive GC. Packed base weights require frozen bias-free weights and zero attention dropout when attention `gate_proj` is adapted. Official results cover 1 B200 over 25 steps with no downstream eval. Wave 3 step-1 gradient diagnostics in `competition/artifacts/opt-meta/parity_30b_wave3_diagnostic.log` leave `16384x1` bisection and `ba40636d` parity open; post-Wave-2 hardening is staged on private branch `opt-meta-wave3` (`c7bb2c19`) awaiting `space-1` re-enablement.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
