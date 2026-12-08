# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: `@Pranav-Karra-3301`  
Track: `opt-inkling`, category `sft-step-time`, reference row `inkling2-mini-sft-lora-1gpu`, 1× NVIDIA B200  
Partner track: `modal`  
Public fork branch: `opt-inkling-wave2` (`https://github.com/Pranav-Karra-3301/halo`, branch `opt-inkling-wave2`)  
Model: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`  
Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`  
Official 3-repeat measured commit (HEAD `halo/` & `tests/` byte-identical): `2caff3b52198a52878c2c2263340d87056f687b1`

## What changed and why

Inkling-2-Mini is a looped mixture-of-experts language model. Its 24 physical layers execute 48 decoder calls per forward pass because layers 6 through 17 run three recurrent passes with cross-pass message gates. Each layer combines attention residuals over accumulated block states, K=4 causal static and dynamic short convolutions, and L2-clipped projections. Attention mixes five sliding-window layers with one full-attention layer using learned relative position logits and query-conditioned sinks. Each MLP routes to 8 of 128 experts with softcapped SwiGLU, followed by a 200,058-token output head with logit softcap 30.

On unmodified Halo `4a6c0a60` on one NVIDIA B200, the reference LoRA SFT row runs with reentrant gradient checkpointing on and `gradient_checkpointing_plan: off`. That baseline reaches a 9-point geometric mean of `3,519.0 tokens/s/GPU`, peaks at `171.5 GiB` on `4k×7`, and runs out of memory at `32k×1`. Profiling on B200 exposed five independent bottlenecks. Fixing them leaves the reference YAML, batch order, optimizer, and checkpointing setup unchanged while keeping all seven Halo reference equivalence checks intact. Branch `opt-inkling-wave2` pins every `halo/`, `scripts/`, and `tests/` file byte-identically to measured commit `2caff3b5`.

### 1. Batched Relative FlexAttention and Fused Triton Attention Sinks

Files: `halo/models/attention/inkling2_relative_flex.py`, `halo/kernels/attention_sink.py`.

Baseline `inkling2_relative_flex` launched one compiled FlexAttention call per batch row, materialized strided `[B, L, H, 1024]` position-bias tensors, and checked `distance < 1024` inside every sliding tile. We batch unpadded rows that share a `[1, seq]` `position_ids` through a broadcast `B=None` block mask with separate single-row and batched Dynamo caches, transpose narrow `d_rel=16` states before `@ proj` to produce contiguous `[B, H, L, 1024]` biases directly, run a branch-free in-window `score_mod` on sliding layers, and fuse query-conditioned attention-sink merging in a custom Triton kernel under one fp32 softmax normalizer.

### 2. Fused Block and Message Attention Residuals

Files: `halo/kernels/attention_residual.py`, `halo/models/families/inkling2.py`.

Eager residual reads stacked bf16 `block_states` and fp32 `partial_block_states` into temporary fp32 tensors and ran two batched matmuls per sublayer. In the standalone 8,192-token, width-4,608, 8-block benchmark in `tests/gpu/models/test_inkling2_block_residual.py`, upstream took `13.7 ms` and `7.73 GiB` for one query. Our 1D Triton kernel runs unweighted RMSNorm, query dot products, softmax, and weighted mixing directly over the separate bf16 and fp32 buffers, saving only `[N, 3, M]` softmax statistics and cutting that benchmark to `2.1 ms` and `0.99 GiB`.

### 3. Frozen-Head Chunked Softcapped Cross-Entropy

Files: `halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/trainers/sft.py`.

Because Inkling 2 applies logit softcapping and truncates vocabulary from `201,024` down to `200,058`, Liger's `lce_forward` stays inactive. Baseline SFT therefore materializes full `[B, S, 200,058]` fp32 logits, pushing peak memory to `171.5 GiB` at `4k×7` and OOM at `32k×1`. Under `use_liger_kernel: true`, when Liger's `lce_forward` is inactive on a frozen, bias-free, unsharded plain `nn.Linear` head, `DistributedSFTTrainer` routes to our chunked softcapped cross-entropy kernel without materializing full-batch logits while preserving `mean_token_accuracy` and shifted-logit Shannon entropy.

### 4. Token-Major K=4 Convolutions, L2 Clips, and Decoder Gates

Files: `halo/kernels/short_convolution.py`, `halo/kernels/l2_clip.py`, `halo/kernels/inkling2_gates.py`, `halo/models/families/inkling2.py`.

Uncached CUDA decoder layers run static and dynamic K=4 causal short convolutions directly on token-major `[B, L, C]` tensors without transposes or 4× unfold buffers. `QueryProjection` and `KeyValueProjection` fuse `L2Clip`, positional log-scaling, and `UnweightedRMSNorm` directly with the `[B, L, H, D] → [B, H, L, D]` transpose. Decoder patches fuse `GatedOutputProjection`, `MessageGate`, dual RMSNorm, weighted RMSNorm+bf16 cast, and mixed-precision residual adds while calling every linear submodule intact for PEFT and FSDP2 hooks.

### 5. Softcapped SwiGLU and Frozen Grouped-GEMM Saves

Files: `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

We add `GluCombine.softcapped_silu` inside `halo/kernels/fused_glu.py`, keeping Inkling 2's asymmetric 4.0 and 25.0 caps with raw gate input into `sigmoid` in fp32 (`HALO_FUSED_GLU=0` restores eager execution). In `halo/kernels/grouped_mm.py`, backward skips saving `x` when bf16 expert bank weights require no gradient.

## Verified 3-repeat official benchmark (`2caff3b5`)

Measured on `inkling2-mini-sft-lora-1gpu` on one NVIDIA B200 with `seed=42`, 25 steps, one discarded warm-up launch per side, and three interleaved repeats per side inside one container. Comparing `base=4a6c0a60` against `head=2caff3b5` with `head.modified=false` and `kit_modified=false` gives **`3,519.0 → 7,903.9 tokens/s/GPU`**, a **`2.2461×` (`+124.61%`)** geometric mean speedup. `verdict.pass` is `true`, all 9 common-fit points sit outside noise, all 7 reference checks pass (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), and `seq 32k, batch 1` fits at `96.2 GiB` where base runs out of memory.

Raw artifacts committed in the repo: `competition/artifacts/opt-inkling/result.json`, `competition/artifacts/opt-inkling/report.txt`, and all 87 individual launch logs with 78 recordings (the 9 OOM launches emit no recording) compressed in `competition/artifacts/opt-inkling/wave2_launch_logs.tar.xz`.

| Point | Base (`4a6c0a60`) tok/s/GPU | Wave 2 (`2caff3b5`) tok/s/GPU | Paired Speedup | Peak Allocated GiB (Base / Head) | Time to Window s (Base / Head) |
|---|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,212.2` | `3,384.3` | `1.530×` | `53.6 / 50.8` | `35.1 / 33.2` |
| `seq 1k, batch 16` (max) | `3,652.4` | `10,726.8` | `2.937×` | `119.1 / 72.7` | `54.6 / 39.9` |
| `seq 2k, batch 1` | `3,365.1` | `6,253.8` | `1.858×` | `58.0 / 52.3` | `35.8 / 34.5` |
| `seq 2k, batch 12` (max) | `3,816.2` | `10,595.0` | `2.776×` | `154.1 / 84.5` | `65.7 / 43.8` |
| `seq 4k, batch 1` | `3,787.2` | `8,070.2` | `2.131×` | `66.7 / 55.4` | `38.1 / 36.4` |
| `seq 4k, batch 7` (max) | `3,922.0` | `10,026.3` | `2.556×` | `171.5 / 90.3` | `71.0 / 47.3` |
| `seq 8k, batch 1` | `3,831.4` | `8,518.6` | `2.223×` | `84.2 / 61.0` | `43.4 / 36.9` |
| `seq 8k, batch 3` (max) | `3,874.0` | `9,222.2` | `2.381×` | `154.1 / 84.5` | `64.4 / 45.8` |
| `seq 16k, batch 1` (and max) | `3,617.4` | `7,873.8` | `2.177×` | `119.1 / 72.7` | `56.1 / 44.1` |
| `seq 32k, batch 1` (and max) | OOM | `6,427.1` | fits | `OOM / 96.2` | `— / 57.3` |

## Platforms used

- **Modal (`modal` partner track):** Ran the official 3-repeat 12-point B200 sweep (`9,061.8 s`, `2.52 B200-h`, `~$23.33` modeled at 2026-12-07 list rates), profiling traces, per-kernel ablations, and CPU16/B200 unit & GPU tests inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with persistent Volume v2 (`halo-runs`) via `competition/modal_bench.py`.
- **HuggingFace Spaces:** Hosts the interactive static explorer (`index.html`).

## How to reproduce

On a single NVIDIA B200 inside Halo's official container:

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Full 3-repeat paired sweep:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b --repeats 3
```

## Scope and limits

- **Model scale & EP4/EP8:** Throughput measurements cover `Inkling-2-Mini` LoRA SFT at `EP=1` on one B200. Released `Inkling-2-Small` EP4/EP8 throughput and online GRPO were not benchmarked on this single-GPU row.
- **Short-batch overhead:** With reentrant gradient checkpointing unchanged across 48 small-M MoE calls, launch latency, small-M grouped GEMMs, and host syncs dominate `1k×1` (`1.530×` vs `2.937×` at `1k×16`).
- **Frozen-head CE boundary:** Activates under `use_liger_kernel: true` on CUDA for a frozen, bias-free, unsharded plain `nn.Linear` head; trainable heads take the standard path.
- **Follow-up exploration:** An exploratory Wave 3 prototype adding Blackwell Near+Far FA4 splitting was developed on private branch `opt-inkling`, but was intentionally excluded from this judged `opt-inkling-wave2` submission so that `HEAD` matches the complete 3-repeat official B200 measurement (`2caff3b5`) byte for byte.
