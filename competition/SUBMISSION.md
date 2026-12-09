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

Single-GPU bf16 LoRA SFT on Muse Glimmer 30B runs many small elementwise ops, separate LoRA and base GEMMs, full-vocabulary logits, host-blocking attention mask checks, and full-layer activation recomputation. I added fused Triton kernels for centered RMSNorm, residual-add plus pre-norm splices, QK-norm with RoPE or NoPE, and attention sigmoid gating in `halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py`. Frozen shared-input base weights (`q_proj`, `k_proj`, `v_proj`, `gate_proj` and MLP `gate_proj`, `up_proj`) pack into contiguous row-slice views, while LoRA adapters use cuBLAS `addmm_` with SWAR bit-packed dropout plus fused SwiGLU/down and sigmoid-gate/output paths in `halo/kernels/lora_linear.py` and `halo/models/lora_fast_linear.py`.

For the language-model head, `halo/kernels/head_cross_entropy.py` computes chunked cross-entropy, accuracy, and exact Shannon entropy in Triton without materializing full logits. In `halo/trainers/sft.py`, a single-GPU dataloader wrapper precomputes completion-only active-row indices and all-attended mask flags on CPU before transfer so `halo/models/attention/backend_setup.py` avoids per-step GPU syncs. `halo/optimizers/adamw_bf16.py` adds pinned host-to-device staging paired with single-GPU deferred gradient-norm clipping in `halo/trainers/sft.py` (its static plan cache in `ba40636d` is bypassed under the nonfinite-step guard). Opt-in `HALO_ADAPTIVE_SINGLE_GPU_GC` prefix checkpointing relaxation in `halo/models/gradient_checkpointing_plan.py` and `halo/callbacks/gradient_checkpointing_plan.py` lowers recomputation while keeping large-batch peak memory 12.4 GiB below baseline.

### Sensitive paths modified
Participant approval: `@Pranav-Karra-3301`, 2026-12-06 — `halo/trainers/sft.py` (single-GPU active-row/mask precomputation wrapper, chunked head cross-entropy dispatch, and deferred grad-norm clipping; multi-GPU and eval paths fall back to stock Halo).

## Result

The reference benchmark geometric mean rises from 3,902.0 to 7,210.1 tokens/s/GPU, a gain of 1.8478 or +84.78% across 11 unique shapes with zero slowdowns; `seq 32k, largest batch` aliases `seq 32k, batch 1`. Measurements ran on 1 Modal NVIDIA B200 GPU inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, comparing `base_commit` `4a6c0a604202` against measured commit `ba40636d0022`. The sweep ran two discarded warm-up launches total, one per side, followed by 3 interleaved repeats per side per shape over 25 steps at seed 42 with `HALO_ADAPTIVE_SINGLE_GPU_GC=1` on both sides. Every repeat passed all seven kit checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`) stepping the same 728 gradient-bearing tensor handles. Full per-point tables, separate-container 6-shape replication within 1.34% delta, and Modal compute accounting — 7.153 B200 kit-wall hours across 7 committed runs, $53.75 GPU-only or $63.80 with 8 CPU and 128 GiB at $7.4916/h — live in `competition/WRITEUP.md` and `competition/artifacts/opt-meta/modal_ledger.json`.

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

## How to reproduce

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1 B200 GPU. Measured cold end-to-end on Modal B200 (`GPU-6ef0bf86`) with empty HuggingFace and data caches, `ba40636d0022` finishes in 413.3 s (6.89 min, `run.minutes: 7`) including the 56 GB model download. On a warm cache, live `competition/modal_bench/bench.py::rerun` on a second B200 (`GPU-e938c87d`) reproduced `4096x1` at 2.1669x (`3,962.9 -> 8,587.4 tok/s`, 66–112 s per launch) with identical `batch_digests_sha256` and finite loss across 2 alternating pairs. Standalone Modal tooling (`competition/modal_bench/`) and an offline demo (`competition/demo/index.html`) are included.

## What it builds on

- `whitecircle/halo` competition branch at `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`AdamWBF16`, `halo.kernels.fused_glu`, `halo.models.gradient_checkpointing_plan`)
- Triton, PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal

## Limits

Targets single-GPU dense bf16/fp16 LoRA SFT with Muse Glimmer text-layer fusion. `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults to off, runs only on single-GPU text-only jobs without an explicit `gradient_checkpointing_plan`, restores full checkpointing on multimodal inputs, and raises batch-1 peak memory up to 154.7 GiB at 16k. Multi-GPU FSDP, DDP, TP, CP, PP, and eval fall back to stock Halo for fused head CE and adaptive GC. Five shapes cross the 1.0 gradient-clip boundary on `ba40636d`; FP32 parity bisection and multi-step nonzero-`lora_B` checks remain open (`competition/artifacts/opt-meta/parity_30b_summary.json`). Post-Wave-2 hardening is staged on private branch `opt-meta-wave3` (`dca2b1b9`), verified 7/7 GPU + 10/10 CPU on B200 (`wave3_dca2b1b9_gpu_cpu_tests.log`), while `opt-meta` remains locked to `ba40636d`.

## Platforms used

Modal ran the official 3-repeat B200 sweep in 3.478 B200-hours, the 6-shape replication in 1.809 B200-hours, the cold `run.command` check in 413.3 s, and standalone runner tests inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, totaling 7.153 B200 GPU-hours across 7 committed runs in `competition/artifacts/opt-meta/modal_ledger.json`. The interactive writeup is hosted on HuggingFace Spaces at `https://huggingface.co/spaces/pranavkarra/halo-opt-meta-writeup`.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
