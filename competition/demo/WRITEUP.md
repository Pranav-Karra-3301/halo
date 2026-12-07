# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: @Pranav-Karra-3301
Track: `opt-inkling`, category `sft-step-time`, reference row `inkling2-mini-sft-lora-1gpu`, 1× NVIDIA B200
Partner track: `modal`
Model: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`
Official 3-repeat measured commit: `2caff3b52198a52878c2c2263340d87056f687b1`
Wave 3 non-judged preview commit: `b7383ab2aeeb48295597a87e359de9bf85437b8d`
Wave 3.1 sweep status: paused awaiting Modal workspace `space-1` re-enablement

## What changed and why

Inkling-2-Mini is a looped mixture-of-experts language model. Its 24 physical layers execute 48 decoder calls per forward pass because layers 6 through 17 run three recurrent passes with cross-pass message gates. Each layer combines attention residuals over accumulated block states, K=4 causal static and dynamic short convolutions, and L2-clipped projections. Attention mixes five sliding-window layers with one full-attention layer using learned relative position logits and query-conditioned sinks. Each MLP routes to 8 of 128 experts with softcapped SwiGLU, followed by a 200,058-token output head with logit softcap 30.

On unmodified Halo `4a6c0a60` on one NVIDIA B200, the reference LoRA SFT row runs with reentrant gradient checkpointing on and `gradient_checkpointing_plan: off`. That baseline reaches a 9-point geometric mean of `3,519.0 tokens/s/GPU` and runs out of memory at 32,768 tokens. Profiling on B200 across `1k×1`, `1k×16`, `4k×7`, and `16k×1` exposed five independent bottlenecks. Fixing them leaves the reference YAML, batch order, optimizer, and checkpointing setup unchanged while passing Halo's reference equivalence checks.

### 1. Relative FlexAttention, Near+Far FA4 split, and 2D-tiled sinks

Files: `halo/models/attention/inkling2_relative_flex.py`, `halo/models/attention/fa4_entry_points.py`, `halo/kernels/attention_sink.py`.

Baseline `inkling2_relative_flex` launched one compiled FlexAttention call per batch row, copied strided `[B, L, H, 1024]` position-bias tensors, and checked `distance < 1024` inside every sliding tile. On our Wave 2 B200 trace at `16k×1`, FlexAttention across all attention calls took `902.9 ms`, or `44.0%` of `2,051 ms` CUDA time. Most of that time sat in the eight full-attention calls.

We batch unpadded rows that share a `[1, seq]` `position_ids` through a broadcast `B=None` block mask. Padded batches split once with `split(1, dim=0)`. Transposing the narrow `d_rel=16` states before `@ proj` produces contiguous `[B, H, L, 1024]` position biases directly. Sliding layers and short rows at or under `rel_extent` run a branch-free in-window `score_mod` in separate Dynamo caches.

On Blackwell SM100+ CUDA in non-deterministic mode, unpadded single-document full-attention rows with `head_dim` in `{64, 128}` and `length > rel_extent` split across two passes. FlexAttention covers the 1,024-token near window, and FA4 in `flash_attn.cute` covers the bias-free far causal pass `k <= q - 1024`, loaded through `fa4_entry_points.load_fa4_func`. Head width 256 routes to full FlexAttention because pinned FA4 `4.0.0b37` rejects `dLSE` on its 256-wide Blackwell backward. A 2D-tiled Triton epilogue merges near outputs, far outputs, and query-conditioned sinks under one fp32 softmax normalizer and writes contiguous `[B, Q, H, D]`. Placing `batch * heads` on grid-X avoids grid-Y limits on wide batches. Every cache attached to `position_ids` checks `position_ids._version`, so in-place buffer reuse invalidates stale masks, restart flags, log scales, and convolution taps.

### 2. Fused block and message attention residuals

Files: `halo/kernels/attention_residual.py`, `halo/models/families/inkling2.py`.

Eager residual reads stacked bf16 `block_states` and fp32 `partial_block_states` into temporary fp32 tensors and ran two batched matmuls per sublayer. In the standalone 8,192-token, width-4,608, 8-block benchmark in `tests/gpu/models/test_inkling2_block_residual.py`, upstream took `13.7 ms` and `7.73 GiB` for one query. Our 1D Triton kernel runs unweighted RMSNorm, query dot products, softmax, and weighted mixing directly over the separate bf16 and fp32 buffers. It saves only `[N, 3, M]` softmax statistics and cuts that benchmark to `2.1 ms` and `0.99 GiB`.

### 3. Frozen-head chunked softcapped cross-entropy

Files: `halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/trainers/sft.py`.

Because Inkling 2 applies logit softcapping and truncates vocabulary from `201,024` down to `200,058`, Liger's `lce_forward` stays inactive. Baseline SFT therefore materializes full `[B, S, 200,058]` fp32 logits, pushing peak memory to `171.5 GiB` at `4k×7` and OOM at `32k×1`.

Under `use_liger_kernel: true`, when Liger's `lce_forward` is inactive on a frozen, bias-free, unsharded, unhooked plain `nn.Linear` head, `DistributedSFTTrainer._compute_fused_head_loss` activates automatically and reuses `HiddenStateForwardMixin`'s forward redirection. It logs one rank-0 notice on first execution and respects `liger_kernel_config.fused_linear_cross_entropy: false` as an explicit opt-out. If a probed model misses a runtime guard such as `return_dict=False`, eval requiring logits, or a sharded DTensor head, it logs the exact reason once and falls back to the standard forward.

Inside the kernel, one `nonzero` compaction removes ignored `-100` rows before the 200k-wide `lm_head` GEMMs. Running chunk GEMMs outside autocast avoids mixed-dtype `torch.mm(out=...)` errors on direct fp32 calls. Loss and Shannon entropy use shifted logits `z - m` to prevent large-offset cancellation. Each chunk writes `dHidden` in-place, and backward applies external loss scaling in fp32.

### 4. Token-major K=4 convolutions, L2 clips, and decoder gates

Files: `halo/kernels/short_convolution.py`, `halo/kernels/l2_clip.py`, `halo/kernels/inkling2_gates.py`, `halo/models/families/inkling2.py`.

Uncached CUDA decoder layers run static and dynamic K=4 causal short convolutions directly on token-major `[B, L, C]` tensors. On packed `[1, N]` multi-document rows, both the Triton kernels and the static fallback mask cross-document taps in fp32 before accumulation, removing cross-document leakage. `QueryProjection` and `KeyValueProjection` fuse `L2Clip`, version-checked log-scaling, or `UnweightedRMSNorm` with the BHLD transpose, matching upstream's `threshold <= norm + eps` clamp subgradient and guarding both outer and inner wrappers with `_is_plain_tensor`. Decoder layer patches verify upstream `forward` parameters per class with `verify_upstream_parameters` and bind `is_full` and `is_loop` at patch time. They fuse `GatedOutputProjection`, `MessageGate`, weighted `RMSNorm` plus bf16 cast, and mixed-precision residual adds while calling every linear submodule intact for PEFT and FSDP2 hooks.

### 5. Softcapped SwiGLU and frozen grouped-GEMM saves

Files: `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

We add `GluCombine.softcapped_silu` inside `halo/kernels/fused_glu.py`, keeping Inkling 2's asymmetric 4.0 and 25.0 caps with raw gate input into `sigmoid` in fp32. Non-Inkling families keep their existing `GluCombine` entries untouched, and `HALO_FUSED_GLU=0` restores eager execution. In `halo/kernels/grouped_mm.py`, backward skips saving `x` when bf16 expert bank weights require no gradient.

## Modularity and per-kernel ablation

Every optimization sits behind a self-contained module boundary that can land as an independent upstream pull request. On `4k×7` on one B200 during Wave 2.5 and Wave 3 development, disabling each decoder kernel individually slowed the training step by `3.4%` to `29.3%`. The table distinguishes step ablations from standalone microbenchmarks and memory or EP work.

| Module group | Upstream PR boundary | Measured B200 impact (`4k×7` step ablation unless noted) | Sensitive path |
|---|---|---|---|
| `attention_residual.py` | Standalone Inkling 2 residual kernel | Standalone 8k benchmark: `13.7 ms → 2.1 ms`, `7.73 → 0.99 GiB` | No |
| `inkling2_relative_flex.py` + `attention_sink.py` | Batched Flex + contiguous bias + Near/Far FA4 + tiled sinks | Attention microbenchmarks: `4k×7` full `36.5 → 18.7 ms` (`1.95×`); `16k×1` full `73.7 → 15.7 ms` (`4.70×`); sliding `6.41 → 4.83 ms` (`1.33×`) | No |
| `frozen_head_loss.py` + `sft.py` | Trainer frozen-head chunked CE + compaction + entropy | Combined stack cuts `4k×7` peak VRAM `171.5 → 90.3 GiB` W2 / `90.7 GiB` W3 preview and unlocks `32k×1`; compaction alone saves `42.3 ms/step` (`1.5%`) | `halo/trainers/sft.py` |
| `short_convolution.py` | Token-major K=4 static & dynamic convs (unpacked + packed) | Disabling slows `4k×7` by `+838.7 ms` (`+29.3%`) and `1k×1` by `+79.0 ms` (`+11.5%`) | No |
| `inkling2_gates.py` | Fused sigmoid-mul, message mix, dual RMSNorm, norm+cast, add+cast | Disabling gates slows `4k×7` by `+681.4 ms` (`+23.8%`); disabling norm+cast/add slows `4k×7` by `+97.2 ms` (`+3.4%`) | No |
| `l2_clip.py` | Fused L2Clip / log-scale / unweighted RMSNorm + BHLD transpose | Disabling slows `4k×7` by `+357.8 ms` (`+12.5%`) and `1k×1` by `+56.6 ms` (`+8.2%`) | No |
| `fused_glu.py` + `grouped_mm.py` | `GluCombine.softcapped_silu` + frozen-weight save elision | Fuses 288 MoE activations/step on EP/grouped-MM path; not independently timed on 1-GPU LoRA | `halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py` |

## Results

### Verified 3-repeat official benchmark on Wave 2 (`2caff3b5`)

The current verified 3-repeat result on `inkling2-mini-sft-lora-1gpu` ran on one NVIDIA B200 with `seed=42`, 25 steps, one discarded warm-up launch per side, and three interleaved repeats per side inside one container. Comparing `base=4a6c0a60` against `head=2caff3b5` with `head.modified=false` and `kit_modified=false` gives `3,519.0 → 7,903.9 tokens/s/GPU`, a `2.2461×` (`+124.61%`) geometric mean speedup. `verdict.pass` is `true`, all 9 common-fit points sit outside noise, all 7 reference checks pass (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), and `seq 32k, batch 1` fits at `96.2 GiB` where base runs out of memory. Raw artifact: `competition/artifacts/opt-inkling/result.json`.

| Point | Base (`4a6c0a60`) tok/s/GPU | Wave 2 (`2caff3b5`) tok/s/GPU | Paired Speedup | Peak Allocated GiB (Base / W2) | Time to Window s (Base / W2) |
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

### Non-judged Wave 3 1-repeat preview (`b7383ab2`)

Before launching the full Wave 3 sweep, we ran a 5-point 1-repeat `relaxed_repeats.py preview` on Wave 3 commit `b7383ab2`. A 1-repeat preview is never a judged result: it has no noise margin, omits `loss_mean`, and emits no manifest result block. Every ratio below uses the paired same-job base from `b7383ab2`'s `result.json`.

| Point (Preview on `b7383ab2`, 1 rep) | Paired Base tok/s/GPU | Preview Head tok/s/GPU | Paired Ratio | Peak GiB (Base / Head) | Time to Window s (Base / Head) |
|---|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,317.6` | `3,575.8` | `1.543×` | `53.6 / 50.7` | `33.9 / 32.7` |
| `seq 1k, batch 16` (max) | `3,662.0` | `11,854.6` | `3.237×` | `119.1 / 72.7` | `55.1 / 48.0` |
| `seq 4k, batch 7` (max) | `3,928.3` | `11,357.5` | `2.891×` | `171.5 / 90.7` | `70.3 / 52.5` |
| `seq 16k, batch 1` | `3,612.1` | `10,282.9` | `2.847×` | `119.1 / 73.0` | `55.3 / 46.9` |
| `seq 32k, batch 1` | OOM | `10,087.9` | fits (`+57.0%` vs W2) | `OOM / 96.7` | `— / 49.0` |

Across those four paired preview points, the raw geometric mean is `2.532×`. Filling the five unmeasured common-fit points with Wave 2's ratios gives a `2.40×` floor before a 3-repeat sweep runs. Our official 3-repeat all-12-point Wave 3 sweep stopped at 43 minutes during `16k` max-batch discovery when Modal workspace `space-1` hit its spend cap. It awaits workspace re-enablement to run on the hardened Wave 3.1 tree.

## Correctness, numerical equivalence, and first-update analysis

### Investigating the `1024x1` step-1 gradient norm discrepancy

In the official `compare.py` report on `1024x1`, step-1 `grad_norm` moved from `0.789` on base to `0.537` on head. To inspect that shift, we loaded `thinkingmachines/Inkling-2-Mini` with identical LoRA weights on the `s1024` step-1 batch of 773 supervised tokens. We then compared unmodified base `4a6c0a60` eager attention, unmodified base `4a6c0a60` FlexAttention, Wave 3 full (`e5c8bcf5`), and Wave 3 without `frozen_head_loss` across 48 forward MoE router calls, or 49,152 token-layer decisions.

| Comparison on released Mini (`1024x1`, step 1) | Step-1 Loss | Step-1 `grad_norm` | Top-8 Route Set Match / Overlap | Flipped Median Margin vs Overall | LoRA Grad Cosine | AdamW Update Cosine |
|---|---:|---:|---:|---:|---:|---:|
| Base (`4a6c0a60`) Eager (reference) | `1.29115` | `0.5341` | — | — | — | — |
| Base (`4a6c0a60`) Flex vs Base Eager | `1.27592` (`-1.18%`) | `0.7890` (`+47.72%`) | `81.42%` / `97.26%` | `3.36e-3` / `9.28e-3` | `0.5968` | `0.4930` |
| Wave 3 Full vs Base Eager | `1.28386` (`-0.57%`) | `0.5369` (`+0.53%`) | `82.33%` / `97.40%` | `3.25e-3` / `9.28e-3` | `0.8691` | `0.5875` |
| Wave 3 Full vs Base Flex (direct) | `1.28386` (`+0.62%`) | `0.5369` (`-31.94%`) | `82.45%` / `97.41%` | `3.46e-3` / `9.29e-3` | `0.5213` | `0.4244` |
| Wave 3 w/o Frozen CE vs Wave 3 Full | `1.28386` (`+0.000%`) | `0.5363` (`-0.12%`) | `100.00%` / `100.00%` (downstream) | `0` / `9.23e-3` | `1.0000` | `0.9944` |

Disabling `frozen_head_loss` changes step-1 loss by `0.000%` and `grad_norm` by `-0.12%`, with `1.0000` gradient cosine and `0.9944` AdamW update cosine against Wave 3 full. Routing matches identically because the head runs downstream of routing, so the `0.9944` update cosine is the informative check showing that frozen-head CE is not driving the norm shift.

Unmodified `base_flex` at `0.7890` already sits `+47.7%` above stock `base_eager` at `0.5341` due to narrow-margin top-8 routing flips across 48 looped calls, where flipped decisions have a `3.36e-3` median margin against `9.28e-3` overall. At the same time, single-step AdamW update cosines stay low across all attention comparisons: `0.493` for base Flex against eager, `0.588` for Wave 3 against eager, and `0.424` for Wave 3 against base Flex. In the `1024x1` preview recording, step-10 `grad_norm` also differed at `0.302` base versus `0.479` head. Single-step routing on `1024x1` is sensitive to bf16 noise across 48 recurrent passes, while multi-step loss curves stay within Halo's `loss_band` and `loss_mean` checks on every official point.

### Independent numerical and structural verification

- Attention accuracy against fp64 in `tests/gpu/models/test_inkling2_relative_flex.py`: at `L=2,048` exercising the Near+Far FA4 split, relative L2 error against fp64 is about half of eager bf16 (`output` `4.56e-3` vs `8.36e-3`, `dQ` `6.31e-3` vs `1.34e-2`, `dK` `6.11e-3` vs `1.26e-2`, `dRel` `5.85e-3` vs `1.31e-2`, `dSink` `2.40e-3` vs `3.32e-3`). Wave 3.1 adds per-tensor gradient gates, independent fp32 eager checks at `E-1`, `E`, `E+1`, and `1408`, a `head_dim=256` Flex-fallback check, and in-place mutated `position_ids` cache invalidation tests.
- Release-width 200,058-vocab CE oracle in `tests/gpu/models/test_inkling2_block_residual.py`: with softcap `30`, loss scale `1/20,000`, and 2× gradient accumulation, relative L2 error in `dHidden` against fp32 is `4.56e-3` versus baseline `4.40e-3`. Wave 3.1 adds release-width entropy checks against fp32, shifted-logit cancellation coverage at `[16777216, 16777216]` verifying `loss = entropy = ln 2`, and fp32-under-bf16-autocast coverage.
- Packed multi-document isolation: static and dynamic K=4 kernels pass bit-exact cross-document isolation on packed bf16 rows in `test_inkling2_block_residual.py` and in our 64k smoke check. Wave 3.1 also pre-masks the static fallback path in fp32 before accumulation.
- Conventions and synthetic multi-GPU parity: `ruff format --check`, `ruff check`, `./scripts/docs/check_links.sh`, and 10 pure-stdlib Halo AST convention suites (`73 passed, 1,118 subtests`, including `test_import_layering.py`) pass locally on Wave 3.1. On Wave 3 `e5c8bcf5` on Modal, all five sharded suites passed: 255 Inkling/SFT CPU tests, 15 selected static convention files with 115 tests and 1,118 subtests, `5/5` residual+CE checks, `8/8` Flex+FA4 checks, `42/42` GLU checks, `2× B200` `EP=2` and `ETP=2` parity, and synthetic EP2 release-layout NVFP4/MXFP8 frozen-bank loading tests in `test_lazy_load_inkling2_frozen.py`. Wave 3.1 awaits one `test-fanout` re-run once `space-1` re-enables.

## How to reproduce

### Local Halo container on one B200 GPU

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

From an empty scratch root and Hugging Face cache, model download plus canonical data build take about 5 minutes. A warm cached launch takes about 80 to 135 seconds. For the full 3-repeat paired sweep:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b
python scripts/benchmarks/reference/compare.py report <scratch>/results/inkling2-mini-sft-lora-1gpu
```

### Portable Modal runner (`competition/modal_bench.py`)

`competition/modal_bench.py` supports single-side `measure` smoke checks, full paired `compare` sweeps, `CPU16` canonical dataset builds via `--action data`, `.spawn()` variance studies, and 5-shard `.spawn()` test fan-outs. It runs from either a local checkout (`--worktree .`) or a published remote commit (`--repo <public-fork-url> --ref <sha>`).

```bash
# Single-side (head) 4096x1 smoke check on 1x B200 from a local checkout:
modal run competition/modal_bench.py --worktree . --action measure --point 4096x1 --out ./modal_out

# Full paired 3-repeat sweep on one B200 container from a published fork commit:
modal run competition/modal_bench.py \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref <published-commit-sha> \
  --action compare --repeats 3 --points all --out ./modal_out
```

## Platforms used

All GPU benchmarking, profiling, multi-GPU EP/ETP parity runs, variance studies, and remote test suites ran on Modal inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. A persistent Modal Volume v2 named `halo-runs` cached Hugging Face weights, canonical UltraChat datasets, and the base git mirror.

### Modal compute accounting

Costs use Modal's published per-second list rates verified on `https://modal.com/pricing` on 2026-12-07: B200 at `$0.002081/s` or `$7.49/GPU-h`, CPU at `$0.0000131/core-s`, and RAM at `$0.00000222/GiB-s`. That yields `$9.27/h` for 1× B200 with 16 CPUs and 128 GiB RAM, `$18.54/h` for 2× B200 with 32 CPUs and 256 GiB RAM, and `$1.27/h` for CPU16 with 64 GiB RAM. CPU16 runs `7.3×` cheaper per hour than 1× B200, an `86%` hourly saving. Figures below are modeled from these list rates and not yet reconciled against a Modal billing CSV export. The shared `space-1` workspace also hosted parallel competition tracks that collectively exhausted the workspace cap.

| Workload | Modal hardware | Runtime | GPU-h / CPU-h | Modeled USD | Basis |
|---|---|---:|---:|---:|---|
| Official 3-repeat 12-point sweep (Wave 2, `2caff3b5`) | `1× B200` | `9,061.8 s` | `2.52 B200-h` | `$23.33` | Measured (`result.json`) |
| Interrupted Wave 3 3-repeat sweep (paused on `space-1` cap) | `1× B200` | `2,577.0 s` | `0.72 B200-h` | `$6.64` | Measured (`42m57s`) |
| 5-point 1-repeat preview (Wave 3, `b7383ab2`) | `1× B200` | `2,453.8 s` | `0.68 B200-h` | `$6.32` | Measured (`result.json`) |
| Single warm `run.command` check (`4096x1`, base + head) | `1× B200` | `156.7 s` | `0.04 B200-h` | `$0.40` | Measured |
| 5-call `.spawn()` variance study (`4096x1`, `e5c8bcf5`) | `5 calls (4 B200 UUIDs)` | `259.1 s` wall (`772.7 s` sum) | `0.21 B200-h` | `$1.99` | Measured (`variance.json`) |
| 5-shard `.spawn()` test fan-out (`e5c8bcf5`) | `2×CPU16 + 2×(1×B200) + 1×(2×B200)` | `428.0 s` wall (`909.1 s` sum) | `0.12 CPU16 + 0.21 B200-h` | `$2.05` | Measured (`test_fanout.json`) |
| Profiling, ablations & GPU unit suites | `1× B200` | `~1.8 h` | `~1.80 B200-h` | `$16.68` | Estimated |
| Multi-GPU EP=2, ETP=2 & synthetic frozen-bank runs | `2× B200` | `~0.25 h` | `~0.50 B200-h` | `$4.63` | Estimated |
| CPU unit & selected convention suites | `CPU16` | `~1.50 h` | `~1.50 CPU16-h` | `$1.90` | Estimated (`86%` cheaper than B200) |
| **Total modeled `opt-inkling` usage** | **Mixed** | — | **`~6.68 B200-h + 1.62 CPU16-h`** | **`~$63.94`** | List-rate estimate |

### Cold single-launch `.spawn()` variance study

Spawning five `4096x1` `measure` calls concurrently on `e5c8bcf5` completed `772.7 s` of summed container time, including about `571.4 s` of nested launch time, in `259.1 s` wall time at `$1.99` modeled across four distinct physical B200 GPU UUIDs. Worker 5 reused worker 1's warm container, reaching step 1 in `58.8 s` against roughly `101 s` cold on workers 1 through 4.

- Cross-device consistency: all five calls reported identical `peak_mem_allocated_gib = 55.27 GiB`, identical `step1_loss = 1.21077`, and identical `batch_digests_sha256` starting with `979e095f`. Final 25-step loss ranged from `0.56222` to `0.56338`.
- Cold-launch rate spread: single-launch rates spanned `4,394.7` to `7,243.1 tok/s/GPU`, with mean `6,150.1`, std `1,056.7`, and sample CV `17.18%`. Because each call ran one cold launch without a discarded warm-up launch, this spread reflects cold JIT compilation plus cross-device variance. That is consistent with keeping judged repeats warm inside one container, where Wave 2 `result.json` showed `0.08%` to `0.23%` repeat CV on `4096x1` and `3.33%` base / `1.10%` head CV on `1024x1`.

### Heterogeneous `.spawn()` verification fan-out

Running `modal_bench.py --action test-fanout` on `e5c8bcf5` executed five shards concurrently on right-sized containers: `cpu_inkling_sft` on `CPU16` in `190.1 s` covering 255 tests, `cpu_conventions_15` on `CPU16` in `232.1 s` covering 15 selected static convention files out of 74 with 115 tests and 1,118 subtests, `gpu_residual_kernels` on `1× B200` in `52.6 s`, `gpu_flex_and_glu` on `1× B200` in `181.4 s`, and `gpu_ep_etp_2gpu` on `2× B200` in `252.9 s` covering EP=2, ETP=2, and synthetic Small/Mini frozen-bank fixtures.

- Parallelism speedup: `909.1 s` of summed shard time finished in `428.0 s` wall time, a `2.12×` speedup including container cold-start latency on `cpu_conventions_15`.
- Right-sizing cost saving: running CPU, 1-GPU, and 2-GPU shards on right-sized containers cost `$2.05` modeled against `$4.68` modeled to run the same `909.1 s` sequence on one `2× B200` container. That `56%` reduction comes from hardware right-sizing, independent of `.spawn()` parallelism.

### Modal and Halo engineering patterns in `competition/modal_bench.py`

1. Pre-warmed Volume cache and exact git-bundle delivery. Halo's default Modal guide runs baked Halo 1.3.0. `modal_bench.py` warms the pinned base commit by SHA once via a single CPU16 `.remote()` call before any `.spawn()` fan-out to prevent concurrent Volume init races. It then copies to local NVMe at `/tmp/halo-work`, hydrates either `--repo <url> --ref <sha>` or a clean local `git bundle`, and streams child output live so `result.json` records the real commit SHA with `head.modified=false`.
2. Strict single-host default with opt-in diagnostic resume. Judged `compare` runs leave `NVIDIA_VISIBLE_DEVICES` untouched so Halo's `launching.py` never mixes devices across containers. Pinning `NVIDIA_VISIBLE_DEVICES=all` requires passing `--allow-cross-container-resume` explicitly for diagnostic runs.
3. Local NVMe staging and CPU16 dataset preparation. Staging `data/<row>` on `/tmp/ref-root` keeps `create_private_input`'s hard links on one filesystem. `--action data` runs `compare.py data` on `CPU16` and syncs newly built datasets back to `/mnt/halo/ref-data` before `volume.commit()`.

## Third-party materials

| Material | Version / Pinned Revision | License / Role |
|---|---|---|
| `whitecircle/halo` | `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`blackwell-1.3.0`) | Halo License; training framework & frozen reference kit |
| `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | Target model checkpoint |
| `HuggingFaceH4/ultrachat_200k` | `train_sft` (canonical `data_sha256` per sequence length pinned by `rows.yaml`) | Canonical SFT benchmark corpus |
| PyTorch, Triton, `flash_attn.cute` (FA4 `4.0.0b37`), Liger Kernel | Pinned inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` | FlexAttention, Triton JIT, Blackwell FA4 far pass, RMSNorm/CE integration |

## Limits

- Model scale and parallelism scope: throughput measurements cover `thinkingmachines/Inkling-2-Mini` LoRA SFT at `EP=1` on one NVIDIA B200. Released `Inkling-2-Small` EP4/EP8 throughput, adapter save/reload parity, and online or environmental GRPO were not benchmarked on this single-GPU row. `test_lazy_load_inkling2_frozen.py` provides synthetic EP2 release-layout fixture coverage only. Small's frozen NVFP4/MXFP8 banks run through `frozen_banks.py`, so `grouped_mm.py`'s bf16 save elision applies to bf16 expert banks only.
- Attention fast-path boundaries: Near+Far FA4 splitting requires Blackwell SM100+ CUDA, non-deterministic mode, `head_dim` in `{64, 128}`, bf16 or fp16, `length > rel_extent`, and unpadded single-document `[1, seq]` `position_ids`. Head width 256 stays on full FlexAttention due to FA4 `4.0.0b37`'s `dLSE` assertion. Batched `B=None` FlexAttention targets unpadded batches sharing `[1, seq]` `position_ids`, while packed full-attention rows, padded batches via `split(1)`, and KV-cache decode via eager attention take their respective paths.
- Frozen-head CE boundaries: activates under `use_liger_kernel: true` on CUDA for a frozen, bias-free, unsharded, unhooked plain `nn.Linear` head in bf16 or fp32 without fp16, TP, PP, aux loss, multimodal inputs, `return_dict=False`, or logits-reading losses. Full fine-tuning with a trainable head and runs setting `liger_kernel_config.fused_linear_cross_entropy: false` take the existing trainer path.
- Short-batch overhead: on `seq 1k, batch 1`, reentrant gradient checkpointing across 48 small-M MoE calls leaves launch latency, small-M grouped GEMMs, and host syncs such as `nonzero` compaction dominant at `1.53×` Wave 2 and `1.54×` Wave 3 preview. We left `gradient_checkpointing: true` and `gradient_checkpointing_plan: off` untouched.
- Pending Wave 3.1 GPU verification: the hardened Wave 3.1 code passes all local `ruff`, link, voice, and 10 pure-stdlib AST convention suites. It awaits one `test-fanout` re-run and one 3-repeat `compare.py run` once Modal workspace `space-1` re-enables.
