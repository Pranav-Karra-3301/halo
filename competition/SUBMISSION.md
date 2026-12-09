# Submission

## Track

- Track: `opt-meta` | Category: `sft-step-time` | Best-use: `modal`
- Model: `meta-models/Muse-Glimmer-30B` | Row: `muse-glimmer-30b-sft-lora-1gpu`
- Team lead: `@Pranav-Karra-3301` | Public fork branch: `opt-meta`

## What changed and why

Single-GPU bf16 LoRA SFT on Muse Glimmer 30B is bound by elementwise ops, separate base/LoRA GEMMs, full-vocab logits, mask syncs, and full recompute. Fused Triton kernels replace centered RMSNorm, residual/norm splices, QK-norm+RoPE/NoPE, and sigmoid gating (`halo/kernels/muse_glimmer.py`, `halo/models/families/muse_glimmer.py`). Frozen shared-input weights (`q/k/v/gate`, `gate/up`) pack into contiguous views with fused `addmm_` LoRA epilogues (`halo/kernels/lora_linear.py`, `halo/models/lora_fast_linear.py`). A chunked Triton head computes CE, accuracy, and exact entropy without logits (`halo/kernels/head_cross_entropy.py`), fed by CPU active-row/mask metadata (`halo/trainers/sft.py`, `halo/models/attention/backend_setup.py`). `AdamWBF16` adds pinned H2D staging with deferred clipping (`halo/optimizers/adamw_bf16.py`), and opt-in `HALO_ADAPTIVE_SINGLE_GPU_GC=1` relaxes trailing checkpointing (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`).

Sensitive path approval: `@Pranav-Karra-3301`, 2026-12-06 — `halo/trainers/sft.py`.

## Result

Only B200 entry in its category (and highest ratio across GPU types in our Dec 9 census): 3-repeat geomean rises **3,902.0→7,210.1 tokens/s/GPU** (**1.8478×**, **+84.78%**) across 11 unique shapes with zero slowdowns on 1× B200 (`4a6c0a604202` vs locked `ba40636d0022`, seed 42, 25 steps, `HALO_ADAPTIVE_SINGLE_GPU_GC=1`; 7/7 kit checks pass; 728 gradient-bearing tensors). At $7.4916/h B200 GPU rate, **50M tokens drops 3.56h ($26.67)→1.93h ($14.43)** at geomean (−45.9%), **3.54h ($26.52)→1.62h ($12.14)** at `4096x1` (−54.2%), and **3.38h ($25.31)→2.15h ($16.08)** at `16384x2` (−36.5%, kernels-only).

|Shape|Base tok/s|Head tok/s|Peak GiB (base/head)|
|---|---:|---:|---:|
|1k×1 · 1k×32|2,915.8 · 4,103.1|7,340.8 · 6,917.4|61.0/75.0 · 165.9/153.5|
|2k×1 · 2k×16|3,608.5 · 4,095.7|8,299.5 · 6,828.3|64.4/92.3 · 165.9/153.5|
|4k×1 · 4k×8|3,924.0 · 4,054.9|8,571.8 · 6,728.5|71.2/99.5 · 165.9/153.5|
|8k×1 · 8k×4|4,071.2 · 4,165.8|8,645.3 · 6,616.7|84.7/140.2 · 165.9/153.5|
|16k×1 · 16k×2|4,095.5 · 4,111.6|7,207.6 · 6,469.8|111.8/154.7 · 165.9/153.5|
|32k×1 (max)|3,974.2|6,182.9|165.9/153.5|

### Kernels-only vs Adaptive-GC & Parity (`ba40636d`)

- **Ablation (`ablation_ba40636d.json`, 1-repeat B200, identical `batch_digests_sha256`):** Default no-flag (`HALO_ADAPTIVE_SINGLE_GPU_GC=0`, kernels-only) achieves **1.424×** at `1024x1` (4,153.2, 58.8 vs 61.0 GiB), **1.484×** same-container / **1.508×** vs official base at `4096x1` (5,918.5, 61.9 vs 71.2 GiB), **1.507×** at `8192x1` (6,134.3, 65.7 vs 84.7 GiB, −19.0 GiB), and **1.556×–1.686×** at all 6 max-batch shapes (153.5 vs 165.9 GiB, −12.4 GiB; 52/52 checkpointed). At `4096x1` (full 8,779.2 vs base 3,988.6, 2.201×), leave-one-out drops **−32.6%** (`GC=0`), **−31.7%** (`HALO_MUSE_GLIMMER_KERNELS=0`, +29.8 GiB), **−5.1%** (`HALO_FUSED_LORA_LINEAR=0`, +27.4 GiB), and **−2.1%** (`HALO_FUSED_SFT_HEAD_LOSS=0`, +9.3 GiB).
- **FP32 & 5-step parity (`fp32_and_multistep_parity_ba40636d.json`):** At `1024x1` vs full 30.16B IEEE FP32 (`sdpa`, no TF32; loss 0.976716, grad norm 2.3409, 158.4 GiB), `ba40636d` (2.3275 = 0.9943× FP32, cos 0.9578, rel L2 0.2897) is closer to FP32 than stock BF16 FA4 (2.3140, cos 0.9523), SDPA (2.2996, cos 0.9501), and FA2 (2.6325, cos 0.9070). Over 5 steps at `4096x1` (`GC=1`, relaxing to 0/52 checkpointed on steps 3–5): bit-identical init (0.0, 728 tensors), 5/5 digests, max loss diff 0.002492, step-2 nonzero-`lora_B` grad cos 0.9854 (`lora_A` global) / 0.9913 (`lora_B` median), step-5 weight cos 0.999523 (`ΔW` L2 4.4956 vs 4.4962, med cos 0.9252), while stock base spiked to 24.625 on step 5 vs 0.7188 on head.

## How to reproduce

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Needs 1× B200. Cold end-to-end (`bench.py::cold_measure`, 56 GB download): 413.3 s (6.89 min, `run.minutes: 7`, 8,588.7 tok/s). Warm `bench.py::rerun` on a second B200 reproduced 3,962.9→8,587.4 tok/s (2.1669×, 66–112 s/launch) with identical digests.

## What it builds on

- `whitecircle/halo` `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`AdamWBF16`, `fused_glu`, `gradient_checkpointing_plan`); Triton, PyTorch, Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal.

## Limits

Single-GPU dense bf16/fp16 LoRA SFT (Muse Glimmer text fusion); multi-GPU and eval fall back to stock Halo. `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults off, skips multimodal inputs, and raises batch-1 memory (to 154.7 GiB at 16k), while `GC=0` lowers memory at every shape. Full 30B FP32 fits 1× B200 only at `1024x1`. Measured over 25 steps on 1× B200; no downstream eval.

## Platforms used

Modal (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) ran the 3-repeat sweep (3.478 h), 6-shape replication (1.809 h), cold/rerun checks, and audit diagnostics (7.153 B200-hours across 7 committed runs in `modal_ledger.json`, $53.75 GPU / $63.80 with 8 CPU + 128 GiB). Writeup: `https://huggingface.co/spaces/pranavkarra/halo-opt-meta-writeup`.

## Acknowledgment

- Rules read and accepted by: `@Pranav-Karra-3301`, 2026-12-06
