# Faster LoRA training on Qwen3-4B

Fusing operations and replaying CUDA graphs raised throughput from 15,134.6 to 28,987.9 tokens per second on one B200. The gain depended on batch size. At 1,024 tokens the speedup was 8.157× for one sequence and 1.520× for a batch of 32.

Team lead: @Pranav-Karra-3301

Twelve workloads fit on both revisions. Each number is the median of three timed launches after a discarded warm-up. The geometric mean uses per-workload ratios. To see how much the smallest batches matter, compare the repeat values in the chart.

## Throughput and memory

Across the 12 points in `qwen3-4b-sft-lora-1gpu`, throughput increased by **1.9153×** (+91.53%). Each shape improved beyond the benchmark’s noise margin. All seven equivalence checks passed on every repeat and both paths updated all 504 expected tensors.

The BF16 LoRA optimizations run by default. They require no changes to the benchmark kit or environment variables. On a single B200, each side ran one discarded warm-up and three interleaved repeats of 100 steps at seed 42. The container was `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.

| Point | Base (`4a6c0a60`) tok/s/GPU | Head (`dfb37473`) tok/s/GPU | Speedup | Peak GiB (Base / Head) | Step-1 Grad Norm (Base / Head) |
|---|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,938.2` | `23,965.4` | `8.157×` | `9.3 / 11.6` | `7.7 / 7.7` |
| `seq 1k, batch 32` (max) | `27,862.0` | `42,336.3` | `1.520×` | `42.0 / 110.5` | `4.4 / 4.4` |
| `seq 2k, batch 1` | `6,121.5` | `30,806.7` | `5.033×` | `10.4 / 15.0` | `6.3 / 6.3` |
| `seq 2k, batch 32` (max) | `27,601.4` | `37,719.9` | `1.367×` | `75.8 / 151.0` | `4.2 / 4.2` |
| `seq 4k, batch 1` | `12,031.6` | `33,139.9` | `2.754×` | `12.5 / 21.9` | `4.0 / 4.0` |
| `seq 4k, batch 16` (max) | `26,031.1` | `35,524.7` | `1.365×` | `75.8 / 151.0` | `3.8 / 3.8` |
| `seq 8k, batch 1` | `20,236.8` | `31,397.6` | `1.552×` | `16.7 / 34.7` | `3.0 / 3.0` |
| `seq 8k, batch 8` (max) | `23,347.8` | `31,673.7` | `1.357×` | `75.8 / 148.6` | `3.4 / 3.5` |
| `seq 16k, batch 1` | `18,367.4` | `26,818.8` | `1.460×` | `25.1 / 59.9` | `2.9 / 2.9` |
| `seq 16k, batch 4` (max) | `19,052.4` | `25,482.3` | `1.337×` | `75.8 / 151.0` | `3.6 / 3.6` |
| `seq 32k, batch 1` | `14,003.0` | `19,710.3` | `1.408×` | `42.0 / 110.5` | `3.0 / 3.0` |
| `seq 32k, batch 2` (max) | `14,399.4` | `18,933.7` | `1.315×` | `75.8 / 151.0` | `3.5 / 3.5` |
| **Geomean (12/12)** | **`15,134.6`** | **`28,987.9`** | **`1.9153×`** | **≤ 151.0 GiB** | **7/7 checks PASS** |

## Where the speedup occurs

The three short batch-one points (1k, 2k and 4k) have a geometric mean speedup of 4.835×. At 8k, 16k and 32k with batch one that drops to 1.472×. Across the six largest batches the mean is 1.375×. Taking all nine points outside the short group gives 1.407×. These are groupings of the same three-repeat run. They do not isolate the effects of individual kernels.

At 4k × 1 the optimized path uses 21.9 GiB versus 12.5 GiB. At 4k × 16 that tradeoff grows to 151.0 GiB versus 75.8 GiB. A device with less memory may choose a different checkpointing schedule. The interactive CSV includes each throughput repeat and the step-one gradient norms.

## Method

The reference row pins `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554` and `HuggingFaceH4/ultrachat_200k` (train_sft) at `8049631c405ae6576f93f445c6b8166f76f5505a`.

1. **Fused Qwen3 Triton kernels (`halo/kernels/qwen3.py`, `halo/models/families/qwen3.py`):** Fuses RMSNorm, inter-layer residual-add + RMSNorm chaining, and single-launch packed QKV split + QK-RMSNorm + RoPE + contiguous V-extract (dropping unused V storage from backward), coexisting cleanly with Liger-replaced RMSNorm/SwiGLUMLP modules.
2. **Packed projections, stateless bijective-hash dropout & `recompute_gu` MLP (`halo/kernels/lora_linear.py`, `halo/models/lora_fast_linear.py`):** Packs frozen QKV and gate+up base weights with cuBLAS `addmm_` LoRA, replaces PyTorch `CUDAGeneratorImpl`-coupled dropout with a stateless device-counter 32-bit bijective-hash dropout (zero mask HBM traffic, `rng_state_lora_dropout.pt` sidecar save/restore for eager checkpoint resume), fuses SwiGLU + down LoRA, and adds sub-layer `recompute_gu` checkpointing dropping only `[N, 2*I]` gate_up activations while leaving attention uncheckpointed.
3. **Chunked head CE & dense FA4 (`halo/kernels/head_cross_entropy.py`, `halo/trainers/single_gpu_sft.py`, `halo/trainers/sft.py`, `halo/models/attention/backend_setup.py`):** Zero-host-sync frozen-head chunked Triton cross-entropy, accuracy, and exact Shannon entropy with CPU-precomputed completion-only active-row compaction, plus stripping redundant one-document varlen kwargs for dense FlashAttention-4.
4. **Two-tier adaptive GC, VRAM-budgeted CUDA Graphs & static-plan `AdamWBF16` (`halo/models/gradient_checkpointing_plan.py`, `halo/models/cuda_graph_backbone.py`, `halo/optimizers/adamw_bf16.py`):** Plans `full` / `recompute_gu` / uncheckpointed layers within an 88% (under 140 GiB) / 90% (>=140 GiB) VRAM budget, unlocks forward+backward backbone CUDA Graphs under active `lora_dropout=0.05` and `expandable_segments:True` (capped at 10% device VRAM with consecutive-shape warmup and a 2-capture anti-thrashing limit), and defers grad-norm clipping into static-plan fused bf16 `AdamWBF16`.

## How to reproduce

- Track: `opt-hf`, category `sft-step-time`, reference row `qwen3-4b-sft-lora-1gpu`, 1× NVIDIA B200
- Partner track: `modal`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Dataset: `HuggingFaceH4/ultrachat_200k` (`train_sft`)
- Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`
- Measured code commit: `dfb37473a27c3ddbacfafe114714ee28d1f42996`, branch `opt-hf-sft`

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Cold zero-cache timing on 1× B200 (`cold_run_cmd_b200.json`): **`105.37 s` (`1.76 min`, `run.minutes: 2`)**.

Run the full paired sweep to recover the geometric mean.

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b
```

## Platforms used

**Modal** (`space-1`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, volume `halo-runs`): all 1× NVIDIA B200 development, GPU kernel/optimizer parity tests, profiling, cold zero-cache `run.command` timing, CPU convention tests, and the official 3-repeat 12-point `compare.py` sweep (completed across 3 resumed Modal legs + 1 billing-cap-interrupted leg via native `compare.py` resume; ~8.95 B200-hours total, ~$75.07 USD; full breakdown in `competition/artifacts/opt-hf-sft/official_3rep/modal_ledger.json`).

**Lovable.** The Halo Studio companion presents recorded results alongside a local manifest checker. This study contains the full measurements and limitations. Training, scoring and timing ran independently of the interface.

## Third-party materials

`whitecircle/halo` (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`), `Qwen/Qwen3-4B-Instruct-2507`, `HuggingFaceH4/ultrachat_200k`, Triton, PyTorch, Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal.

## Scope and limits

Targets single-GPU dense bf16 LoRA SFT on Qwen3 dense decoder architectures. Multi-GPU and eval fall back to stock Halo for adaptive GC, fused AdamW, and CUDA Graphs; Qwen3 Triton kernels stay active across Qwen3 dense loads (`HALO_QWEN3_KERNELS=0` disables). Off-row caveats: (1) Qwen3 tree packing requires `HALO_QWEN3_KERNELS=0`; (2) non-Qwen3 dense runs with active `lora_dropout > 0` should set `HALO_CUDA_GRAPH_BACKBONE=0`; (3) eager resume restores `rng_state_lora_dropout.pt`, while CUDA-graphed runs add a capture-time counter bump and recapture on resume (not bit-exact across recapture). Adaptive GC trades `75.8 → 151.0 GiB` peak VRAM on max-batch shapes (`<= 151.0 GiB` on 178.4 GiB B200). The 3 single-row graphed shapes (`1k×1`, `2k×1`, `4k×1`) carry ~61% of the log-gain while the other 9 shapes average `1.41×`.
