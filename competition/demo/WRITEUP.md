# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: @Pranav-Karra-3301
Track: `opt-inkling`, category `sft-step-time`, reference row `inkling2-mini-sft-lora-1gpu`, 1× NVIDIA B200
Partner track: `modal`
Model: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`
Official 3-repeat measured commit (Wave 6A): `023238e97b572e68da21a6256ba07063e09f92bd`

## What changed and why

Inkling-2-Mini is a looped mixture-of-experts language model. Its 24 physical layers execute 48 decoder calls per forward pass because layers 6 through 17 run three recurrent passes with cross-pass message gates. Each layer combines attention residuals over accumulated block states, K=4 causal static and dynamic short convolutions, and L2-clipped projections. Attention mixes five sliding-window layers with one full-attention layer using learned rank-16 relative position logits and query-conditioned sinks. Each MLP routes to 8 of 128 experts with softcapped SwiGLU, followed by a 200,058-token output head with logit softcap 30.

On unmodified Halo `4a6c0a60` on one NVIDIA B200 (`178.4 GiB`), the reference LoRA SFT row reaches a 9-point geometric mean of `3,481.1 tokens/s/GPU` and runs out of memory at 32,768 tokens. Profiling on B200 across `1k×1` through `32k×1` exposed eight independent bottlenecks: `[B, H, Q, 1024]` relative-bias HBM materialization, full 48-call reentrant checkpointing despite 75–114 GiB of idle B200 VRAM, CPU launch latency across ~6,500 kernel launches per step, unaligned `V=200,058` fp32 logit materialization, redundant shared-input linear GEMMs, eager short convolutions/L2-clip/message-gate chains, multi-pass attention-residual stacks, and unoptimized MoE routing/unpermute backward. Wave 6A (`023238e9`) addresses all eight while passing all 7 official `compare.py` equivalence checks across 3 interleaved repeats.

### 1. Factorized Rank-16 Triton FlashAttention & Blackwell Near+Far FA4

Files: `halo/kernels/inkling2_rel_attn.py`, `halo/kernels/attention_sink.py`, `halo/models/attention/inkling2_relative_flex.py`, `halo/models/attention/fa4_entry_points.py`.

Baseline attention materialized full `[B, H, Q, 1024]` bf16 `position_bias` tensors (~800 MB/call at 16k tokens) and ran per-row compiled FlexAttention. Our persistent zero-atomic factorized rank-16 Triton FlashAttention kernel computes `rel_states[BLOCK_M, 16] @ proj[16, BLOCK_N]` directly in SRAM, fuses query-conditioned sinks, writes token-major `[B, Q, H, D]` outputs directly, uses `H_Q`-parallel `BLOCK_N=128` dK/dV backward with deterministic GQA reduction, and guards scratch allocation against CUDA Graph capture. On Blackwell SM100+ CUDA in non-deterministic mode, unpadded single-document full-attention rows (`head_dim` in `{64, 128}`, `length > rel_extent`) split into Near factorized Triton attention plus bias-free Far FA4 (`flash_attn.cute`) merged under one fp32 softmax normalizer. Short `B * S < 2048` shapes and packed/padded rows fall back cleanly to batched FlexAttention.

### 2. Loop-Aware Two-Tier Adaptive 1-GPU Checkpointing & Paired CUDA Graphs

Files: `halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/backbone_graph.py`, `halo/trainers/sft.py`.

Unmodified Halo checkpoints all 48/48 looped decoder calls even when `1k×1..8k×1` leave 94–125 GiB of B200 HBM idle. After measuring step 1–2 memory, our planner resolves a two-tier schedule (`full` / `moe_only` / `none`) across the 48 looped calls targeting an ~88% VRAM cap (capping large shapes at `153.0–154.8 GiB` with OOM backoff, while honoring explicit `every_n_layers`, `offload`, `torch_compile`, `grad_accum > 1`, or `HALO_ADAPTIVE_SINGLE_GPU_GC=0`). Once uncheckpointed static-shape text backbones (`<= 16,384` tokens, zero active dropout) settle, `BackboneGraphRunner` captures paired forward+backward CUDA Graphs with CPU-side batch metadata extraction and replay guards for PEFT state, deterministic mode, hooks, and active MoE balancing biases — eliminating ~92 ms/step of CPU launch overhead on `1k×1` (`2.842×`) and driving `1k×16` to `16,588.8 tok/s/GPU` (`4.565×`).

### 3. 16-Aligned Frozen-Head Chunked Softcapped Cross-Entropy & Entropy

Files: `halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`, `halo/trainers/sft.py`, `halo/trainers/hidden_state_forward.py`.

Because Inkling 2 applies logit softcapping (`30.0`) and truncates vocab to `200,058`, Liger's `lce_forward` stays inactive and baseline SFT materializes full `[B, S, 200,058]` fp32 logits (`171.5 GiB` at `4k×7`, OOM at `32k×1`). Under `use_liger_kernel: true` on a frozen, bias-free, unsharded, unhooked plain `nn.Linear` head, `frozen_head_loss.py` compacts ignored `-100` rows, caches a 16-column-aligned zero-padded weight (`V=200,058 → 200,064`, detached and bounded) to unlock Blackwell SM100 tcgen05 tensor-core GEMMs, writes `dHidden` in-place via `exp2`/`BLOCK_V=8192`, matches `F.cross_entropy` on non-target `NaN`s and wholly `-inf` rows while guarding leading `-inf` tiles, logs shifted-logit Shannon entropy, and honors explicit `liger_kernel_config.fused_linear_cross_entropy: false`.

### 4. Packed Projections, Fast `addmm_` LoRA & Fused Decoder / MoE Kernels

Files: `halo/models/lora_fast_linear.py`, `halo/models/families/inkling2*.py`, `halo/checkpoint/atomic.py`, `halo/kernels/{attention_residual,short_convolution,l2_clip,inkling2_gates,router_topk,moe_permute,fused_glu,grouped_mm}.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

- **Packed projections & fast LoRA:** slice-aliases frozen shared-input weights (`Q+K+V+R+gate+sink` and `forget+message` gates) with `addmm_` LoRA epilogues (`lora_dropout == 0`) and shared-storage deduplication on safetensors save.
- **Attention residuals:** inline `extra_block` in `attention_residual.py` removes inner `torch.cat` copies and loads `block_states` once (`13.7 ms → 2.1 ms`, `7.73 → 0.99 GiB` in the 8k benchmark).
- **Short convolutions, L2Clip & 2-pass gates:** token-major K=4 static/dynamic convolutions (`+29.3%` ablation on `4k×7`), 2D-tiled L2Clip/RMSNorm + BHLD transposes (`+12.5%`), and 2-pass `BLOCK_H=512` single and 3-way QKV message gates (`+27.2%`).
- **MoE routing, permute & SwiGLU:** single-launch TF32 fused sigmoid top-k router, token-centric `MoEGatherPermute` scatter + 2D `MoEWeightedUnpermute` backward, `GluCombine.softcapped_silu` (caps `4.0`/`25.0`), and frozen grouped-MM `x`-save elision.

## Official Results — Wave 6A (`023238e9`, 3 Interleaved Repeats)

Measured inside a single NVIDIA B200 container (`compare.py run inkling2-mini-sft-lora-1gpu`, `seed=42`, 25 steps, 1 discarded warm-up launch + 3 interleaved repeats/side, `base=4a6c0a604202` vs `head=023238e97b57`, `head.modified=false`, `kit_modified=false`, `verdict.pass=true`, `9/9` common-fit points outside noise, all `7/7` checks passing on every repeat). Raw artifacts: `competition/artifacts/opt-inkling/result.json`, `competition/artifacts/opt-inkling/report.txt`, and all 87 launch logs with 78 recordings in `competition/artifacts/opt-inkling/wave6a_launch_logs.tar.xz`.

- **Headline 9-point geometric mean:** **`3,481.1 → 12,114.9 tokens/s/GPU`** (**`3.4802×`, `+248.02%`**)
- **`loss_mean` delta range across all 9 points (3-repeat mean):** **`-0.305%` to `+0.330%`** (all inside the `±0.500%` floor; `16k×1` at `+0.001%`)
- **32k context unlock:** base runs out of memory; Wave 6A fits at **`12,285.2 tokens/s/GPU`** (`153.4 GiB`)

| Point | Base (`4a6c0a60`) tok/s/GPU | Wave 6A (`023238e9`) tok/s/GPU | Paired Speedup | Peak GiB (Base / Head) | Time to Window s (Base / Head) | `loss_mean` Delta |
|---|---:|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,079.0` | `5,909.2` | `2.842×` | `53.6 / 59.1` | `37.1 / 34.7` | `-0.305%` |
| `seq 1k, batch 16` (max) | `3,633.9` | `16,588.8` | `4.565×` | `119.1 / 154.2` | `56.8 / 36.5` | `-0.054%` |
| `seq 2k, batch 1` | `3,363.6` | `9,107.6` | `2.708×` | `58.0 / 67.4` | `36.7 / 33.1` | `+0.091%` |
| `seq 2k, batch 12` (max) | `3,795.6` | `14,658.3` | `3.862×` | `154.1 / 154.8` | `66.0 / 39.6` | `+0.262%` |
| `seq 4k, batch 1` | `3,775.0` | `11,975.0` | `3.172×` | `66.7 / 84.5` | `37.8 / 33.4` | `+0.027%` |
| `seq 4k, batch 7` (max) | `3,900.7` | `13,678.4` | `3.507×` | `171.5 / 154.2` | `72.4 / 41.6` | `+0.330%` |
| `seq 8k, batch 1` | `3,814.5` | `13,908.9` | `3.646×` | `84.2 / 117.9` | `43.8 / 36.5` | `+0.017%` |
| `seq 8k, batch 3` (max) | `3,850.5` | `13,669.2` | `3.550×` | `154.1 / 153.0` | `66.0 / 41.0` | `+0.012%` |
| `seq 16k, batch 1` (and max) | `3,598.6` | `13,794.1` | `3.833×` | `119.1 / 154.6` | `57.2 / 38.4` | `+0.001%` |
| `seq 32k, batch 1` (and max) | OOM | `12,285.2` | fits | `OOM / 153.4` | `— / 45.2` | — |

### Optimization Progression (Wave 2 → Wave 6A)

| Milestone | Commit | Type | Gain | `1k×16` tok/s | `32k×1` tok/s | Key addition |
|---|---|---|---:|---:|---:|---|
| Base | `4a6c0a60` | Official base | `1.000×` | `3,633.9` | OOM | Stock Halo 1.3.0 |
| Wave 2 | `2caff3b5` | Official 3-rep (9-pt) | `2.2461×` | `10,726.8` | `6,427.1` (`96.2 GiB`) | Batched Flex, residuals, K=4 convs, L2Clip, frozen-head CE |
| Wave 3 | `b7383ab2` | 1-rep preview (4-pt) | `2.532×` | `11,854.6` | `10,087.9` (`96.7 GiB`) | Near+Far FA4, shifted entropy, packed K=4 convs |
| Wave 4.1 | `e6ef7881` | 1-rep preview (2-pt) | `3.268×` | `13,436.0` | — | Adaptive 1-GPU GC, paired CUDA Graphs, packed LoRA |
| Wave 5A | `b67da49c` | 1-rep preview (4-pt) | `3.177×` | `14,875.5` | `11,127.1` (`154.4 GiB`) | Factorized rank-16 Triton FlashAttn + two-tier `moe_only` GC |
| **Wave 6A** | **`023238e9`** | **Official 3-rep (9-pt)** | **`3.4802×`** | **`16,588.8`** | **`12,285.2` (`153.4 GiB`)** | **16-aligned `lm_head` tcgen05, zero-atomic attn, TF32 router, 2-pass gates** |

## Correctness, FP32 Oracle & 3-Seed 1-ULP Gradient Audits

All 7 official `compare.py` checks pass on every repeat of every point (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`). Because `compare.py` also prints unjudged Step-1 gradient norms — where Base was elevated at `1k×1` (`0.789` vs head `0.516`) and Head was elevated at `4k×7` (`0.482` vs base `0.199`) and `2k×12` (`0.460` vs base `0.225`) — we ran five live B200 gradient audits archived in `studies/inkling_w6a_fp32_gradient_audit.txt`, `studies/inkling_w6a_head_1ulp_control.py`, and `studies/inkling_w6a_head_1ulp_control_output.txt`:

1. **Isolated real-input Layer 0 / Layer 5 `self_attn` parity (`4k×7`):** Layer 0 sliding (`out rel_l2 = 0.00358`, `dHidden rel_l2 = 0.00507`) and Layer 5 Near+Far FA4 (`out rel_l2 = 0.00154`, `dHidden rel_l2 = 0.00316`) match FlexAttention at `q/k/v/o/rel_bias` `lora_B` cosine `0.99997..1.00000`. Standalone `fused_sigmoid_topk_router` matches the fp32 eager router with `exact_topk_set_match = 1.0000` (`weight_rel_l2 = 3.1e-7..5.7e-5`).
2. **Base-locked routing on `4k×7` (note: `_forced_topk_indices` bypasses `fused_sigmoid_topk_router`):** matches Base (`gn = 0.1992`) at `gn = 0.2009`, global 240-param cosine `0.9974` (Flex) and `gn = 0.2075`, global cosine `0.9584` (factorized Triton).
3. **Unmodified Base Pure FP32 vs BF16 (`1k×1`):** Pure FP32 Base gives `gn = 0.5314`; unmodified Base BF16 jumps to `gn = 0.7890` (`16.96%` top-8 MoE route flips across 48 looped calls). Adding `0.2%` (~1 BF16 ULP) Gaussian noise to Layer 0 `self_attn` drops Base BF16 from `0.7890 → 0.5175`, matching Wave 6A (`0.5164`) and Pure FP32 (`0.5314`).
4. **HEAD 3-seed 1-ULP noise control on `4k×7` and `2k×12` (`ta-01M9EVYESG6964YABSF6WHMPQR`, all 96 `fused_sigmoid_topk_router` calls ACTIVE):**
   - `4k×7`: HEAD natural `gn = 0.4822` drops on 3/3 seeds (`2026..2028`) to **`0.1971`**, **`0.2020`**, **`0.2047`** (`flips = 12.79%..12.86%`), matching Base natural (`0.1992`) and Base + 1-ULP (`0.1985..0.2038`). HEAD natural with eager fp32 router gives `0.2047`; with FlexAttention (`fused_router_calls=96`) gives `0.2596`.
   - `2k×12`: HEAD natural `gn = 0.4617` drops on 3/3 seeds (`2026..2028`) to **`0.2327`**, **`0.2281`**, **`0.2345`** (`flips = 12.84%..13.02%`), matching Base natural (`0.2251`) and Base + 1-ULP (`0.2281..0.2340`). HEAD natural with eager fp32 router gives `0.2320`; with FlexAttention (`fused_router_calls=96`) gives `0.2873`.

**Conclusion:** No backward bug was found in four independent audits. Locked-routing runs (which bypass the fused router) match Base at global cosine `0.9974` (Flex) and `0.9584` (factorized), and 3/3 independent 1-ULP noise seeds with all 96 fused-router calls active collapse HEAD's step-1 `grad_norm` straight back to Base on both `4k×7` and `2k×12` — the same fragile knife-edge routing sensitivity shown by unmodified Base at `1k×1`.

### Independent Verification on `023238e9`

- `tests/gpu/models/test_inkling2_wave5_parity.py`: `6/6 PASS` on B200 (including `B=4/7` Near+Far FA4 vs FlexAttention).
- `tests/gpu/models/test_inkling2_block_residual.py`: `6/6 PASS` on B200 (including 200,058-vocab scaled + accumulated CE, shifted entropy, non-target `NaN` and wholly `-inf` parity, fp16 autocast rejection).
- `_padded_weight_cache` step-2+ cache hit & eviction check: `PASS` on B200 (`step1_ptr == step2_ptr`, `len=1`).
- Local & Modal CPU AST/convention suites + `ruff check`: `PASS`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Verified cold zero-cache B200 timing (`competition/artifacts/opt-inkling/studies/inkling_w6a_cold_measure_receipt.txt`, empty `HF_HOME`, Triton/Inductor caches, and scratch root): **`128.94 s` (`2.15 min` → `run.minutes: 2.2`)** at `11,900.0 tokens/s/GPU` (`84.5 GiB`) vs warm base `81.71 s` (`3,798.1 tokens/s/GPU`), with identical `batch_digests_sha256` (`979e095fce3753e625767aaad8a5210691398d2d988b078601aea163f21d0756`). Full 3-repeat paired sweep:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b
python scripts/benchmarks/reference/compare.py report <scratch>/results/inkling2-mini-sft-lora-1gpu
```

## Platforms used

All GPU benchmarking, profiling, multi-GPU EP/ETP parity runs, variance studies, gradient audits, and the final single-container official 3-repeat sweep ran on **Modal** (`competition/modal_bench.py`, `halo-runs` Volume v2, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). Total modeled compute across Wave 1–6A is `~17.0 B200-h + 2.8 CPU16-h` (`~$161` at published 2026-12-07 list rates: `~$137.5` on `space-1` plus `$23.37` on `pranavkarra001` `credits` — `$0.10` CPU16 warm-cache/data prep, `$22.41` / `145.1 min` single-container official 3-repeat sweep, and `$0.86` / `5.6 min` HEAD 1-ULP noise control; excludes image pull/cold-start overhead and is not yet CSV-reconciled).

## Scope & honest limits

- **Adaptive 1-GPU checkpointing default behavior:** `HALO_ADAPTIVE_SINGLE_GPU_GC` is active by default on plain 1-GPU CUDA SFT runs and relaxes `gradient_checkpointing: true` toward an ~88% VRAM target after step 2 even when `gradient_checkpointing_plan=off` (honoring explicit `every_n_layers`, `offload`, `torch_compile`, `grad_accum > 1`, or `HALO_ADAPTIVE_SINGLE_GPU_GC=0`, and staying fully checkpointed when step 2 uses <25% of `batch * max_length`).
- **Non-measured edge caveats:** the OOM-backoff retry in `halo/trainers/sft.py` runs inside the `except` block and clears gradients without restoring RNG or metric state (never triggered in the 87 official launches); paired CUDA Graph capture requires uncheckpointed single-GPU static-shape text batches (`<= 16,384` tokens, zero dropout) and can bypass hooks attached later to nested submodules; the CPU batch-metadata guard keys on `input_ids` only; `factorized_rel_attn` shares a per-device writable scratch buffer across concurrent CUDA streams; `HALO_FUSED_LORA_LINEAR=0` leaves the fused `o_proj` epilogue active; `save_safetensors_file` clones shared-storage tensors instead of raising; head runs are not bit-reproducible at `seq >= 2k` due to non-deterministic SM100 FA4/Triton reductions; and multi-node / `Inkling-2-Small` EP4/EP8 throughput were not benchmarked on this single-GPU B200 row.
- **Fast-path eligibility:** frozen-head chunked CE requires CUDA under `use_liger_kernel: true` with a frozen, bias-free, unsharded, unhooked plain `nn.Linear` head (bf16/fp32, `torch.long` targets, no fp16 autocast/TP/PP/aux-loss/multimodal/`return_dict=False`/logits-reading losses); factorized Triton attention requires unpadded single-document CUDA bf16/fp16 rows; Near+Far FA4 requires SM100+, non-deterministic mode, `head_dim` in `{64, 128}`, `length > rel_extent`, and unpadded `[1, seq]` `position_ids`. Ineligible setups fall back cleanly.
