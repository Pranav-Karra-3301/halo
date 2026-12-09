# Submission

## Track

- `opt-meta` (`sft-step-time`, best-use `modal`) | `meta-models/Muse-Glimmer-30B` | `muse-glimmer-30b-sft-lora-1gpu` | Lead: `@Pranav-Karra-3301` | Public branch: `opt-meta`

## What changed and why

Locked `ba40636d0022` optimizes Muse Glimmer 30B single-GPU bf16 LoRA SFT: fused Triton centered RMSNorm, residual/norm splices, QK-norm+RoPE/NoPE, sigmoid gating (`muse_glimmer.py`); packed frozen base weights + fused `addmm_` LoRA (`lora_linear.py`); chunked Triton head CE/accuracy/entropy + CPU active-row/mask metadata (`head_cross_entropy.py`, `halo/trainers/sft.py`); `AdamWBF16` pinned staging + deferred clipping; opt-in `HALO_ADAPTIVE_SINGLE_GPU_GC=1` trailing checkpoint relaxation.

Sensitive path approval: `@Pranav-Karra-3301`, 2026-12-06 — `halo/trainers/sft.py`.

## Result

Official 3-repeat geomean rises **3,902.0→7,210.1 tok/s/GPU** (**1.8478×**, **+84.78%**) across 11 unique shapes, zero slowdowns (`4a6c0a604202` vs `ba40636d0022`, seed 42, 25 steps, `HALO_ADAPTIVE_SINGLE_GPU_GC=1`, 7/7 checks, 728 tensors). Batch-1: **1.556×–2.518×**; max-batch: **1.556×–1.686×** at **153.5 vs 165.9 GiB**. At $7.4916/h B200 GPU, **50M tokens drops 3.56→1.93h ($26.67→$14.43)** geomean (−45.9%), **3.54→1.62h ($26.52→$12.14)** (`4k×1`), **3.38→2.15h ($25.31→$16.08)** (`16k×2`).

- **Equivalence (`result.json`, `fp32_and_multistep_parity_ba40636d.json`):** Primary evidence is 3-repeat `loss_mean`: **−0.18% to +0.02%** across all 11 shapes (0.5% bar). Official step-1 grad norms diverge on batched/long shapes (`2048x16` 0.62×, `16384x1` 1.33×, `32768x1` 1.24×). On one `1k×1` batch (733 tok, 364 `lora_B` grads) vs 30.16B FP32 (`sdpa`, norm 2.3409), all BF16 runs sit 0.29–0.47 rel L2 away (gross-bug check): `ba40636d` sits at loss diff 0.000864 (stock 0.000145–0.000644), norm 2.3275, cos 0.9578 (stock 0.9070–0.9523), rel L2 0.2897, `max_abs_diff` 0.0193 (SDPA 0.0168). At `4k×1`, step-1 head-vs-stock cos is 0.9304/0.9531; over 5 steps (`GC=1`, 0.0 init diff, 5/5 digests, max loss diff 0.002492), step-2 p5/min is 0.06/−0.20 (`lora_A` 0.9854) and 0.19/−0.10 (`lora_B` 0.8750/med 0.9913); `ΔW=W_5−W_0` records cos **0.8154** (`lora_A` 0.735), med 0.9252, rel L2 **60.76%** after base clipped at 24.625 vs head 0.71875 (no stock-vs-stock control/batched FP32).
- **Ablation (`ablation_ba40636d.json`, 1-repeat B200, no warm-up/uncertainty bar/standalone `adaptive_gc_only`):** Default no-flag (`GC=0`: kernels+optimizer+input) at 3 single-row corners: `1k×1` **1.424×**, `4k×1` **1.484×**/**1.508×**, `8k×1` **1.507×** (`1k`/`8k` vs separate official base; 58.8/61.9/65.7 vs 61.0/71.2/84.7 GiB); max-batch GC-off (**1.556×–1.686×**) inferred (GC-on kept 52/52 ckpt). `4k×1` LOO (8,779.2 vs 3,988.6, 2.201×): `GC=0` −32.6%, `GLIMMER=0` −31.7% (+29.8 GiB), `LORA=0` −5.1% (+27.4 GiB), `HEAD_LOSS=0` −2.1% (+9.3 GiB).
- **Locked CPU/lint (`cpu_tests_ba40636d.log`):** 9/9 opt, 164/164 conventions (4,198 subtests), `ruff` (0 errors), 184 related CPU tests pass (12 Gloo blocked by Modal `ip_local_port_range=16000`).

## How to reproduce

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

1× B200. Cold (`cold_measure`, 56 GB): 413.3 s (`run.minutes: 7`); warm `rerun` (2nd B200): 3,962.9→8,587.4 tok/s (2.1669×), identical digests. Scripts: `competition/artifacts/opt-meta/scripts/`.

## What it builds on

`whitecircle/halo` `4a6c0a604202`, Triton, PyTorch, Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal.

## Limits

Single-GPU dense bf16/fp16 LoRA SFT. Multi-GPU and eval fall back to stock Halo for fused head CE and adaptive GC. `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults off, skips multimodal inputs, raises batch-1 VRAM (+14–55.5 GiB, up to 154.7 GiB at 16k). Locked `ba40636d` packed-weight LoRA lacks custom `load_state_dict` unpacking (staged Wave 3 only). No GPU unit tests ran on `ba40636d` (7 GPU/10 CPU log: `dca2b1b9`). No downstream eval.

## Platforms used

Modal (`blackwell-1.3.0`): 9 B200 runs (**7.410 B200-h**, 220 launches, $55.68 GPU/$66.14 container, `modal_ledger.json`), incl. 3.478 h official, 1.809 h replication, cold/rerun, 0.257 h ($1.93 GPU) `ba40636d` audits. Writeup: `https://huggingface.co/spaces/pranavkarra/halo-opt-meta-writeup`.

## Acknowledgment

- Rules read and accepted by: `@Pranav-Karra-3301`, 2026-12-06
