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

Single-GPU bf16 LoRA SFT on Muse Glimmer 30B runs many small elementwise ops, separate LoRA and base GEMMs, full-vocabulary logits, host-blocking attention mask checks, and full-layer activation recomputation. I added fused Triton kernels for Muse Glimmer centered RMSNorm, residual-add and pre-norm splices, QK-norm with RoPE or NoPE, and attention sigmoid gating in `halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py`. Frozen shared-input base weights (`q_proj`/`k_proj`/`v_proj`/`gate_proj` and MLP `gate_proj`/`up_proj`) are packed into contiguous row-slice views. LoRA adapters run through cuBLAS `addmm_` with SWAR bit-packed dropout plus fused SwiGLU/down and sigmoid-gate/output paths in `halo/kernels/lora_linear.py` and `halo/models/lora_fast_linear.py`.

For the language-model head, `halo/kernels/head_cross_entropy.py` computes chunked cross-entropy, accuracy, and exact Shannon entropy in Triton without materializing full logits. In `halo/trainers/sft.py`, a single-GPU dataloader wrapper precomputes completion-only active-row indices and all-attended mask flags on CPU before device transfer, so `halo/models/attention/backend_setup.py` avoids per-step GPU syncs. `halo/optimizers/adamw_bf16.py` adds pinned host-to-device staging buffers and static launch caching alongside single-GPU deferred gradient-norm clipping in `halo/trainers/sft.py`. Opt-in `HALO_ADAPTIVE_SINGLE_GPU_GC` prefix checkpointing relaxation in `halo/models/gradient_checkpointing_plan.py` and `halo/callbacks/gradient_checkpointing_plan.py` reduces recomputation while keeping peak memory below baseline on large batches.

## Result

The reference benchmark geometric mean rises from 3,902.0 to 7,210.1 tokens/s/GPU, a gain of 1.8478 (+84.78%) across 11 measured shapes with every point outside noise and zero slowdowns. The row reports 12 labels because `seq 32k, largest batch that fits (1)` shares the `seq 32k, batch 1` run. Measurements ran on 1 NVIDIA B200 GPU on `meta-models/Muse-Glimmer-30B` using reference row `muse-glimmer-30b-sft-lora-1gpu` (`base_commit` `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, measured code commit `ba40636d00221263f76f45721177019201f5b433`). Each point ran 25 steps at seed 42 with 3 interleaved repeats per side, one discarded warm-up launch per side, and `HALO_ADAPTIVE_SINGLE_GPU_GC=1` passed to both sides. Every repeat passed `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`, stepping the same 728 gradient-bearing parameters on both sides. Peak allocated memory dropped from 165.9 GiB to 153.5 GiB at every largest batch the kit found, while increasing at batch 1 where prefix checkpointing was relaxed. Full 30B step-1 gradient parity against unmodified FlashAttention 2 and FlashAttention 4 lives in `competition/artifacts/opt-meta/parity_30b_summary.json` and `competition/WRITEUP.md`.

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

All B200 runs executed on Modal inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, checking out `base_commit` and the candidate commit cleanly with Volume v2 dataset and weight caching. Five committed `result.json` artifacts account for 6.871 B200 GPU-hours wall time (6.720 launch hours across 202 launches, $42.94 estimated GPU compute at $6.25/h in `competition/artifacts/opt-meta/modal_ledger.json`): 3.478 h ($21.73) for the single-container official run, 1.809 h ($11.30) for independent 6-shape cross-host replication within 1.34% max delta, and 1.584 h across three iterative previews. Standalone public Modal tooling (`bench.py`, `ledger.py`, and read-only FastAPI dashboard `app.py`) lives under `competition/modal/`, and an offline interactive demo lives in `competition/demo/index.html`. GPU containers pin `NVIDIA_VISIBLE_DEVICES=all` so `compare.py --resume` stays deterministic across Modal container restarts without modifying any reference kit file.

## How to reproduce

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

This command needs 1 GPU and was measured on an NVIDIA B200. With a warm HuggingFace cache, both `base_commit` and `ba40636d00221263f76f45721177019201f5b433` run it unchanged under 3 minutes per side with separate scratch roots and emit identical `batch_digests_sha256`; cold model download and data setup budget 10 minutes. On Modal, `modal run competition/modal/bench.py::rerun --ref opt-meta --point 4096x1` reproduces alternating base and head launches from fresh checkouts.

## What it builds on

- `whitecircle/halo` competition branch at `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`AdamWBF16`, `halo.kernels.fused_glu`, `halo.models.gradient_checkpointing_plan`)
- Triton, PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate, Modal

## Limits

These changes target single-GPU dense bf16/fp16 LoRA SFT, with family-specific fusion for Muse Glimmer text layers. `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults to off, applies only to single-GPU text-only runs without an explicit `gradient_checkpointing_plan`, and restores full checkpointing if multimodal inputs appear. Relaxing prefix checkpointing raises batch-1 peak allocated memory (84.7 to 140.2 GiB at sequence length 8k and 111.8 to 154.7 GiB at sequence length 16k) within the device budget. Multi-GPU FSDP, DDP, TP, CP, PP, and evaluation runs fall back to stock Halo paths for fused head cross-entropy and adaptive checkpointing. Packed base projections require frozen bias-free base weights and zero attention dropout when attention `gate_proj` is adapted. All official measurements ran on 1 NVIDIA B200 over the 25-step reference benchmark; no downstream task evaluation was run. Post-Wave-2 hardening lives on separate private branch `opt-meta-wave3` awaiting Modal `space-1` re-enablement.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
