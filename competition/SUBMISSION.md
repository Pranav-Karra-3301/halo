# Submission

## Track

- `opt-meta` (`sft-step-time`, best-use `modal`) | `meta-models/Muse-Glimmer-30B` | `muse-glimmer-30b-sft-lora-1gpu` | Lead: `@Pranav-Karra-3301` | Public branch: `opt-meta`

## What changed and why

Locked `ba40636d0022` removes single-GPU bf16 LoRA SFT bottlenecks on Muse Glimmer 30B: fused Triton centered RMSNorm, residual/norm splices, QK-norm+RoPE/NoPE, and sigmoid gating (`muse_glimmer.py`); packed frozen base weights + fused `addmm_` LoRA (`lora_linear.py`); chunked Triton head CE/accuracy/entropy + CPU active-row/mask metadata (`head_cross_entropy.py`, `halo/trainers/sft.py`); `AdamWBF16` pinned staging + deferred clipping; opt-in `HALO_ADAPTIVE_SINGLE_GPU_GC=1` trailing checkpoint relaxation.

Sensitive path approval: `@Pranav-Karra-3301`, 2026-12-06 — `halo/trainers/sft.py`.

## Result

Only B200 entry in its category (and highest ratio across GPU types in our Dec 9 census): 3-repeat geomean rises **3,902.0→7,210.1 tok/s/GPU** (**1.8478×**, **+84.78%**) across 11 unique shapes, zero slowdowns (`4a6c0a604202` vs `ba40636d0022`, seed 42, 25 steps, `HALO_ADAPTIVE_SINGLE_GPU_GC=1`, 7/7 checks, 728 tensors). Batch-1 hits **1.556×–2.518×**; max-batch **1.556×–1.686×** at **153.5 vs 165.9 GiB**. At $7.4916/h B200 GPU, **50M tokens drops 3.56→1.93h ($26.67→$14.43)** geomean (−45.9%), **3.54→1.62h ($26.52→$12.14)** at `4k×1`, **3.38→2.15h ($25.31→$16.08)** at `16k×2`.

- **Ablation (`ablation_ba40636d.json`, 1-repeat B200, no uncertainty bar):** Default no-flag (`HALO_ADAPTIVE_SINGLE_GPU_GC=0`: kernels+optimizer+input pipeline) was measured at 3 single-row corners (`1k×1` **1.424×**, `4k×1` **1.484×** same-GPU/**1.508×** official, `8k×1` **1.507×**; VRAM 58.8/61.9/65.7 vs 61.0/71.2/84.7 GiB); max-batch GC-off (**1.556×–1.686×**, 153.5 GiB) is inferred since GC-on kept 52/52 checkpointed. `4k×1` LOO (8,779.2 vs 3,988.6, 2.201×): `GC=0` **−32.6%**, `HALO_MUSE_GLIMMER_KERNELS=0` **−31.7%** (+29.8 GiB), `HALO_FUSED_LORA_LINEAR=0` **−5.1%** (+27.4 GiB), `HALO_FUSED_SFT_HEAD_LOSS=0` **−2.1%** (no uncertainty bar, +9.3 GiB).
- **FP32 & 5-step parity (`fp32_and_multistep_parity_ba40636d.json`):** At `1k×1` vs 30.16B IEEE FP32 (`sdpa`, no TF32; grad norm 2.3409; 364 nonzero `lora_B` grads as `lora_B=0` at init), `ba40636d` has slightly larger loss diff (0.000864 vs stock 0.000145–0.000644) while beating all three stock BF16 backends on grad norm (2.3275), global cos (**0.9578** vs 0.9070–0.9523), and rel L2 (**0.2897** vs 0.3073–0.4741). Over 5 `4k×1` steps (`GC=1`, 0/52 checkpointed steps 3–5): 0.0 init diff, 5/5 digests, max loss diff 0.002492, step-2 `lora_B` cos **0.8750** global/**0.9913** med (`lora_A` 0.9854); pure update `ΔW=W_5−W_0` has **global cos 0.8154**, **med 0.9252**, **rel L2 60.76%** (4.4956 vs 4.4962) after stock base clipped at **24.625** on step 5 vs **0.71875** on head.

## How to reproduce

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

1× B200. Cold (`cold_measure`, 56 GB download): 413.3 s (`run.minutes: 7`); warm `rerun` on second B200: 3,962.9→8,587.4 tok/s (2.1669×), identical digests.

## What it builds on

`whitecircle/halo` `4a6c0a604202`, Triton, PyTorch, Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal.

## Limits

Single-GPU dense bf16/fp16 LoRA SFT. Multi-GPU FSDP/DDP/TP/CP/PP and eval fall back to stock Halo for fused head CE and adaptive GC. `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults off, skips multimodal inputs, and raises batch-1 VRAM (to 154.7 GiB at 16k). Full 30B FP32 fits 1× B200 only at `1024x1`. The 7 GPU / 10 CPU tests ran on staged `dca2b1b9`, not `ba40636d`. No downstream eval.

## Platforms used

Modal (`blackwell-1.3.0`): 9 B200 runs (**7.410 B200-h**, 220 launches, $55.68 GPU/$66.14 container, `modal_ledger.json`), incl. 3.478 h official sweep, 1.809 h replication, cold/rerun, and 0.257 B200-h ($1.93 GPU) for both `ba40636d` audit receipts. Writeup: `https://huggingface.co/spaces/pranavkarra/halo-opt-meta-writeup`.

## Acknowledgment

- Rules read and accepted by: `@Pranav-Karra-3301`, 2026-12-06
