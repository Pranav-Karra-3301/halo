# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: @Pranav-Karra-3301
Track: `opt-inkling`, category `sft-step-time`, reference row `inkling2-mini-sft-lora-1gpu`, 1× NVIDIA B200
Partner track: `modal`
Model: `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`
Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`
Official 3-repeat measured commit (Wave 2): `2caff3b52198a52878c2c2263340d87056f687b1`
Wave 3 non-judged preview snapshot: `b7383ab2aeeb48295597a87e359de9bf85437b8d` (synthetic dirty-mode commit created by `modal_bench.py` prior to `e5c8bcf5`, not in git history)
Current Wave 3.8 code commit: `2dbf7375b342837db0dab0fdd101eea059597983` (3-repeat sweep and GPU fan-out paused awaiting Modal workspace `space-1` re-enablement)

## What changed and why

Inkling-2-Mini is a looped mixture-of-experts language model. Its 24 physical layers execute 48 decoder calls per forward pass because layers 6 through 17 run three recurrent passes with cross-pass message gates. Each layer combines attention residuals over accumulated block states, K=4 causal static and dynamic short convolutions, and L2-clipped projections. Attention mixes five sliding-window layers with one full-attention layer using learned relative position logits and query-conditioned sinks. Each MLP routes to 8 of 128 experts with softcapped SwiGLU, followed by a 200,058-token output head with logit softcap 30.

On unmodified Halo `4a6c0a60` on one NVIDIA B200, the reference LoRA SFT row runs with reentrant gradient checkpointing on and `gradient_checkpointing_plan: off`. That baseline reaches a 9-point geometric mean of `3,519.0 tokens/s/GPU` and runs out of memory at 32,768 tokens. Profiling on B200 across `1k×1`, `1k×16`, `4k×7`, and `16k×1` exposed five independent bottlenecks. Fixing them leaves the reference YAML, batch order, optimizer, and checkpointing setup unchanged while keeping Halo's reference equivalence checks intact.

### 1. Relative FlexAttention, Near+Far FA4 split, and 2D-tiled sinks

Files: `halo/models/attention/inkling2_relative_flex.py`, `halo/models/attention/fa4_entry_points.py`, `halo/kernels/attention_sink.py`.

Baseline `inkling2_relative_flex` launched one compiled FlexAttention call per batch row, copied strided `[B, L, H, 1024]` position-bias tensors, and checked `distance < 1024` inside every sliding tile. On our Wave 2 B200 trace at `16k×1`, FlexAttention across all 48 attention calls took `902.9 ms`, or `44.0%` of `2,051 ms` CUDA time. That trace recorded combined FlexAttention time without a separate full-versus-sliding split, while standalone microbenchmarks showed `4.70×` on 16k full attention and `1.33×` on sliding.

We batch unpadded rows that share a `[1, seq]` `position_ids` through a broadcast `B=None` block mask. Padded batches split once with `split(1, dim=0)`. Transposing the narrow `d_rel=16` states before `@ proj` produces contiguous `[B, H, L, 1024]` position biases directly. Sliding layers and short rows at or under `rel_extent` run a branch-free in-window `score_mod` in separate Dynamo caches.

On Blackwell SM100+ CUDA in non-deterministic mode, unpadded single-document full-attention rows with `head_dim` in `{64, 128}` and `length > rel_extent` split across two passes. FlexAttention covers the 1,024-token near window. FA4 in `flash_attn.cute` covers the bias-free far causal pass `k <= q - 1024`, loaded through `fa4_entry_points.load_fa4_func`. Canonical `FLASH_ATTENTION_DETERMINISTIC_ENV` and `flash_attention_deterministic()` stay solely in `selection.py`, which registers that predicate in `inkling2_relative_flex.py` via `register_fa4_determinism_check` and fails safe by disabling FA4 if unset. Head width 256 routes to full FlexAttention because pinned FA4 `4.0.0b37` rejects `dLSE` on its 256-wide Blackwell backward. A Triton epilogue merges near outputs, far outputs, and query-conditioned sinks under one fp32 softmax normalizer and writes contiguous `[B, Q, H, D]`. Its 1D launch grid (`batch * heads * n_q_tiles`) avoids CUDA's 65,535 grid-Y limit at any sequence length or batch width. All five `position_ids` caches share `tensor_memo.cached_on_tensor`. Normal tensors invalidate on in-place mutation via `_version`, while inference tensors and calls under `torch.is_inference_mode_enabled()` bypass caching so ordinary `position_ids` used during inference never poison later training autograd. Document-restart detection is defined once in leaf `halo/models/attention/layout.py` (`positions_restart`) and shared across attention and packing. Multi-rank runs (`world_size > 1`) warm both single and batched `E + 1` shapes behind a barrier at load and skip fp16 CE warm-up where ineligible. Single-GPU runs compile on first call, matching Halo's base `_warm_then_join` contract (`whole_model.py`, `agent-docs/models/inkling2.md`), since a single rank has no collective peers to stall.

### 2. Fused block and message attention residuals

Files: `halo/kernels/attention_residual.py`, `halo/models/families/inkling2.py`.

Eager residual reads stacked bf16 `block_states` and fp32 `partial_block_states` into temporary fp32 tensors and ran two batched matmuls per sublayer. In the standalone 8,192-token, width-4,608, 8-block benchmark in `tests/gpu/models/test_inkling2_block_residual.py`, upstream took `13.7 ms` and `7.73 GiB` for one query. Our 1D Triton kernel runs unweighted RMSNorm, query dot products, softmax, and weighted mixing directly over the separate bf16 and fp32 buffers. It saves only `[N, 3, M]` softmax statistics and cuts that benchmark to `2.1 ms` and `0.99 GiB`.

### 3. Frozen-head chunked softcapped cross-entropy

Files: `halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`, `halo/trainers/sft.py`, `halo/trainers/hidden_state_forward.py`.

Because Inkling 2 applies logit softcapping and truncates vocabulary from `201,024` down to `200,058`, Liger's `lce_forward` stays inactive. Baseline SFT therefore materializes full `[B, S, 200,058]` fp32 logits, pushing peak memory to `171.5 GiB` at `4k×7` and OOM at `32k×1`.

Under `use_liger_kernel: true`, when Liger's `lce_forward` is inactive on a frozen, bias-free, unsharded, unhooked plain `nn.Linear` head, `DistributedSFTTrainer._compute_fused_head_loss` activates automatically. It routes through the public `forward_redirection` helper in `hidden_state_forward.py`. When a user sets `liger_kernel_config.fused_linear_cross_entropy: false`, `apply_liger_kernel` in `dispatch.py` preserves that `False` on run-scoped `LIGER_APPLIED_CONFIG_ATTR` even when the family's applier omits the kwarg. On preloaded models whose stamp omits that flag, `DistributedSFTTrainer.__init__` also captures an explicit constructor `False` before `DistributedTrainer`'s later `setdefault(..., False)` normalization while wrapping synthesized defaults so untouched reused `training_args` stay eligible and in-place mutations still opt out. Omitted defaults stay unaffected. Activation logs once on rank 0 on the first batch with supervised tokens (`valid_count > 0`, avoiding false banners on all-ignored batches and zero per-step host sync afterward). Preflight misses such as `return_dict=False`, falsy `config.use_return_dict` (`False` or `None`), eval requiring logits, or a sharded DTensor head log their exact reason once through `_log_fused_head_miss_once`. A runtime Liger fallback reuses that helper to report falling back to Liger FLCE without entropy inside the redirected backbone forward.

Inside `fused_head_ce_sum`, non-`torch.long` target tensors raise `RuntimeError` matching `F.cross_entropy` before either `frozen_head_chunked_ce` or Liger FLCE runs. Inside the chunked kernel, one `nonzero` compaction removes ignored `-100` rows before the 200k-wide `lm_head` GEMMs. Under CUDA bf16 autocast, fp32 operands are cast to bf16 before chunk GEMMs to match stock `nn.Linear`, and autograd returns `dHidden` in fp32. FP16 autocast is rejected for both bf16 and fp32 operands via a single shared autocast check so `fused_head_ce_sum` routes to Liger. Loss and Shannon entropy use shifted logits `z - m` with `z != -inf` predicates, `(p != 0.0) & z_valid` masking, and an explicit `l_sum == 0.0` guard. That keeps leading all-`-inf` tiles finite while matching `F.cross_entropy` (`NaN` loss, entropy, and `dHidden`) on non-target `NaN` logits and wholly `-inf` rows. Each chunk writes `dHidden` in-place, and backward applies external loss scaling in fp32.

### 4. Token-major K=4 convolutions, L2 clips, and decoder gates

Files: `halo/kernels/short_convolution.py`, `halo/kernels/l2_clip.py`, `halo/kernels/inkling2_gates.py`, `halo/models/families/inkling2.py`.

Uncached CUDA decoder layers run static and dynamic K=4 causal short convolutions directly on token-major `[B, L, C]` tensors, accumulating `((1 + w3) * x0 + w2 * x1 + w1 * x2 + w0 * x3) * 5^-0.5` in fp32 (closer to fp64 than double-rounded bf16 `F.conv1d` under cancellation). On packed `[1, N]` multi-document rows, both the Triton kernels and the packed fallbacks select valid taps via `torch.where` rather than multiplying by zero, isolating clean-document forward outputs from prior-document `Inf` values (shared weight gradients in backward still propagate non-finite activations from a poisoned document through autograd). The packed fallbacks explicitly refuse `seq_idx` or hooked/sharded `conv1d` weights instead of dropping those contracts. `QueryProjection` and `KeyValueProjection` fuse `L2Clip`, `cached_on_tensor` log-scaling, or `UnweightedRMSNorm` with the BHLD transpose. They match upstream's `threshold <= norm + eps` equality and sub-epsilon derivative while guarding outer and inner wrappers with `_is_plain_tensor`. Decoder layer patches verify upstream `forward` parameters per class with `verify_upstream_parameters`, bind `is_full` and `is_loop` at patch time, unwrap `__wrapped__` only on `GradientCheckpointingLayer` subclasses, and record each patched layer and projection class's pre-patch forward so `unpatched_inkling2_forwards()` restores an independent pure-PyTorch upstream layer for parity testing (leaving base-Halo router and `get_relative_distance` patches untouched). They fuse `GatedOutputProjection`, `MessageGate`, weighted `RMSNorm` plus bf16 cast, and mixed-precision residual adds while calling every linear submodule intact for PEFT and FSDP2 hooks.

### 5. Softcapped SwiGLU and frozen grouped-GEMM saves

Files: `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

We add `GluCombine.softcapped_silu` inside `halo/kernels/fused_glu.py`, keeping Inkling 2's asymmetric 4.0 and 25.0 caps with raw gate input into `sigmoid` in fp32. Non-Inkling families keep their existing `GluCombine` entries untouched, and `HALO_FUSED_GLU=0` restores eager execution. In `halo/kernels/grouped_mm.py`, backward skips saving `x` when bf16 expert bank weights require no gradient.

## Modularity and per-kernel ablation

Every optimization sits behind a self-contained module boundary that can land as an independent upstream pull request. On `4k×7` on one B200 during Wave 2.5 and Wave 3 development, disabling each decoder kernel individually slowed the step by `3.4%` to `29.3%` (transcribed from Modal development logs; those temporary switches are not exposed as production CLI flags). The table separates step ablations from standalone microbenchmarks and memory or EP work.

| Module group | Upstream PR boundary | Measured B200 impact (`4k×7` step ablation unless noted) | Sensitive path |
|---|---|---|---|
| `attention_residual.py` | Standalone Inkling 2 residual kernel | Standalone 8k benchmark: `13.7 ms → 2.1 ms`, `7.73 → 0.99 GiB` | No |
| `inkling2_relative_flex.py` + `attention_sink.py` | Batched Flex + contiguous bias + Near/Far FA4 + tiled sinks | Attention microbenchmarks: `4k×7` full `36.5 → 18.7 ms` (`1.95×`); `16k×1` full `73.7 → 15.7 ms` (`4.70×`); sliding `6.41 → 4.83 ms` (`1.33×`) | No |
| `frozen_head_loss.py` + `sft.py` + `hidden_state_forward.py` | Trainer frozen-head chunked CE + compaction + entropy | Combined stack cuts `4k×7` peak VRAM `171.5 → 90.3 GiB` W2 / `90.7 GiB` W3 preview and unlocks `32k×1`; compaction alone saves `42.3 ms/step` (`1.5%`) | `halo/trainers/sft.py`, `halo/trainers/hidden_state_forward.py` |
| `short_convolution.py` | Token-major K=4 static & dynamic convs (unpacked + packed) | Disabling slows `4k×7` by `+838.7 ms` (`+29.3%`) and `1k×1` by `+79.0 ms` (`+11.5%`) | No |
| `inkling2_gates.py` | Fused sigmoid-mul, message mix, dual RMSNorm, norm+cast, add+cast | Disabling gates slows `4k×7` by `+681.4 ms` (`+23.8%`); disabling norm+cast/add slows `4k×7` by `+97.2 ms` (`+3.4%`) | No |
| `l2_clip.py` | Fused L2Clip / log-scale / unweighted RMSNorm + BHLD transpose | Disabling slows `4k×7` by `+357.8 ms` (`+12.5%`) and `1k×1` by `+56.6 ms` (`+8.2%`) | No |
| `fused_glu.py` + `grouped_mm.py` | `GluCombine.softcapped_silu` + frozen-weight save elision | Fuses Inkling 2 MoE SwiGLU on EP/grouped-MM path and skips frozen `x` saves; not independently timed on 1-GPU LoRA | `halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py` |

## Results

### Verified 3-repeat official benchmark on Wave 2 (`2caff3b5`)

The current verified 3-repeat result on `inkling2-mini-sft-lora-1gpu` ran on one NVIDIA B200 with `seed=42`, 25 steps, one discarded warm-up launch per side, and three interleaved repeats per side inside one container. Comparing `base=4a6c0a60` against `head=2caff3b5` with `head.modified=false` and `kit_modified=false` gives `3,519.0 → 7,903.9 tokens/s/GPU`, a `2.2461×` (`+124.61%`) geometric mean speedup. `verdict.pass` is `true`, all 9 common-fit points sit outside noise, all 7 reference checks pass (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`), and `seq 32k, batch 1` fits at `96.2 GiB` where base runs out of memory. Raw artifacts: `competition/artifacts/opt-inkling/result.json`, `competition/artifacts/opt-inkling/report.txt`, and all 87 individual launch logs with 78 recordings (the 9 OOM launches emit no recording) compressed in `competition/artifacts/opt-inkling/wave2_launch_logs.tar.xz`.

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

Before committing `e5c8bcf5`, we ran a 5-point 1-repeat `relaxed_repeats.py preview` via `modal_bench.py` dirty mode. That run synthesized temporary commit `b7383ab2` inside the container from uncommitted changes; `b7383ab2` is not in git history, and `result.json` holds no tree hash. A 1-repeat preview is never a judged result: it has no noise margin, omits `loss_mean`, and emits no manifest result block. Raw artifact: `competition/artifacts/opt-inkling/studies/inkling_w3_preview_result.json`. Every ratio below uses the paired same-job base from that file.

| Point (Preview on `b7383ab2`, 1 rep) | Paired Base tok/s/GPU | Preview Head tok/s/GPU | Paired Ratio | Peak GiB (Base / Head) | Time to Window s (Base / Head) |
|---|---:|---:|---:|---:|---:|
| `seq 1k, batch 1` | `2,317.6` | `3,575.8` | `1.543×` | `53.6 / 50.7` | `33.9 / 32.7` |
| `seq 1k, batch 16` (max) | `3,662.0` | `11,854.6` | `3.237×` | `119.1 / 72.7` | `55.1 / 48.0` |
| `seq 4k, batch 7` (max) | `3,928.3` | `11,357.5` | `2.891×` | `171.5 / 90.7` | `70.3 / 52.5` |
| `seq 16k, batch 1` | `3,612.1` | `10,282.9` | `2.847×` | `119.1 / 73.0` | `55.3 / 46.9` |
| `seq 32k, batch 1` | OOM | `10,087.9` | capacity only (no base fit) | `OOM / 96.7` | `— / 49.0` |

Across those four paired preview points, the raw geometric mean is `2.532×`, compared with `2.236×` for Wave 2 on the same four shapes. Substituting those four preview ratios into Wave 2's nine common-fit ratios yields an illustrative `2.374×` estimate assuming the five unmeasured points hold at Wave 2 ratios; that is an illustration rather than a floor. `32k×1` at `10,087.9 tok/s` is a capacity measurement with no fitting base denominator. Our official 3-repeat all-12-point Wave 3 sweep stopped at 43 minutes during `16k` max-batch discovery when Modal workspace `space-1` hit its spend cap. It awaits workspace re-enablement to run cleanly on Wave 3.8 code commit `2dbf7375`.

## Correctness, numerical equivalence, and first-update analysis

### Investigating the `1024x1` step-1 gradient norm discrepancy

In the official `compare.py` report on `1024x1`, step-1 `grad_norm` moved from `0.789` on base to `0.537` on head. To inspect that shift, we ran a single-batch probe loading `thinkingmachines/Inkling-2-Mini` with identical LoRA weights on the `s1024` step-1 batch of 773 supervised tokens. FA4 is ineligible at 1,024 tokens. We compared base `4a6c0a60` eager, base `4a6c0a60` FlexAttention, Wave 3 full on `e5c8bcf5`, and Wave 3 without `frozen_head_loss` across 48 decoder calls totaling 49,152 token-layer decisions, reconstructing top-9 margins and stepping AdamW manually. The step-1 norms of `0.7890` versus `0.5369` and step-10 norms of `0.3021` versus `0.4786` are committed directly in `competition/artifacts/opt-inkling/studies/inkling_w3_preview_1024x1_{base,head}_recording.json`, and the verbatim `PROOF` stdout lines backing the single-batch cosine and routing-overlap metrics in the table below are archived in `competition/artifacts/opt-inkling/studies/inkling_w3_proof_1k_output.txt`.

| Comparison on released Mini (`1024x1`, step 1) | Step-1 Loss | Step-1 `grad_norm` | Top-8 Route Set Match / Overlap | Flipped Median Margin vs Overall | LoRA Grad Cosine | AdamW Update Cosine |
|---|---:|---:|---:|---:|---:|---:|
| Base (`4a6c0a60`) Eager (reference) | `1.29115` | `0.5341` | — | — | — | — |
| Base (`4a6c0a60`) Flex vs Base Eager | `1.27592` (`-1.18%`) | `0.7890` (`+47.72%`) | `81.42%` / `97.26%` | `3.36e-3` / `9.28e-3` | `0.5968` | `0.4930` |
| Wave 3 Full vs Base Eager | `1.28386` (`-0.57%`) | `0.5369` (`+0.53%`) | `82.33%` / `97.40%` | `3.25e-3` / `9.28e-3` | `0.8691` | `0.5875` |
| Wave 3 Full vs Base Flex (direct) | `1.28386` (`+0.62%`) | `0.5369` (`-31.94%`) | `82.45%` / `97.41%` | `3.46e-3` / `9.29e-3` | `0.5213` | `0.4244` |
| Wave 3 w/o Frozen CE vs Wave 3 Full | `1.28386` (`+0.000%`) | `0.5363` (`-0.12%`) | `100.00%` / `100.00%` (downstream) | `0` / `9.23e-3` | `1.0002` (≈ `1.0` fp32) | `0.9944` |

Disabling `frozen_head_loss` on this batch changes step-1 loss by `0.000%` and `grad_norm` by `-0.12%`, with `0.9944` AdamW update cosine against Wave 3 full. Its gradient cosine is approximately `1.0` (`inkling_w3_proof_1k_output.txt` logs `1.00020`, an fp32 inner-product rounding overshoot slightly above `1.0`). That narrows attribution away from the head CE kernel.

Across the attention comparisons, unmodified `base_flex` at `0.7890` already sits `+47.7%` above stock `base_eager` at `0.5341`. That shift coincides with narrow-margin top-8 routing flips across 48 looped calls, where flipped decisions had a `3.36e-3` median margin against `9.28e-3` overall. Single-step AdamW update cosines stay low across all attention comparisons: `0.4930` for base Flex against eager, `0.5875` for Wave 3 against eager, and `0.4244` for Wave 3 directly against base Flex. In the `1024x1` preview recording, step-10 `grad_norm` also varied at `0.3021` base versus `0.4786` head. These observations point to high single-step routing sensitivity to bf16 arithmetic on `1024x1` across 48 decoder calls across three core passes, without proving one causal factor. Multi-step loss curves stayed within Halo's `loss_band` and `loss_mean` checks on every Wave 2 official point.

### Independent numerical and structural verification

- Attention accuracy against the historical oracle in `tests/gpu/models/test_inkling2_relative_flex.py`: at `L=2,048` exercising the Near+Far FA4 split, relative L2 error in the historical fp32-softmax oracle was roughly half of eager bf16, with `output` `4.56e-3` vs `8.36e-3`, `dQ` `6.31e-3` vs `1.34e-2`, `dK` `6.11e-3` vs `1.26e-2`, `dRel` `5.85e-3` vs `1.31e-2`, and `dSink` `2.40e-3` vs `3.32e-3`. Wave 3 hardening upgrades that oracle to a pure fp64 softmax reference with explicit output and per-tensor gradient gates, fixes dynamic GQA ratio handling in `_eager_attention`, requires FA4 on SM100+ with positive, batched `(2, E+1)`, and veto dispatch assertions for `head_dim=256`, sliding window, `L <= E`, padded, packed, and both determinism switches, adds bf16 padded and KV-cache decode parity asserting cache existence and sequence-length growth on both sides, and covers ordinary `position_ids` inference-to-training reuse plus same-key in-place invalidation; all new GPU legs await `space-1` re-enablement.
- Release-width 200,058-vocab CE oracle in `tests/gpu/models/test_inkling2_block_residual.py`: with softcap `30`, loss scale `1/20,000`, and 2× gradient accumulation, relative L2 error in `dHidden` against fp32 was `4.56e-3` versus baseline `4.40e-3`. Wave 3 hardening expands this to shared-parameter unequal-supervised-count two-microbatch accumulation, release-width entropy checks against fp32, shifted-logit cancellation at `[16777216, 16777216]`, leading all-`-inf` tile stability alongside non-target `NaN` propagation and wholly `-inf` row `NaN` parity, pre-Liger non-`torch.long` target rejection, nonzero fp32-under-bf16-autocast gradient parity, and fp16 autocast rejection on both bf16 and fp32 operands.
- Packed multi-document isolation and independent upstream decoder parity: static and dynamic K=4 kernels pass bit-exact cross-document isolation on packed bf16 rows in the 95-token unit test in `test_inkling2_block_residual.py`, alongside a 64k forward/backward smoke check. Wave 3 hardening adds `Inf` prior-document forward-output poison tests on both packed fallbacks, a native bf16 static-convolution cancellation witness (`[0, 0, 1, 1]` with `[0, 0, 1/512, -1]`) pinning exact 0-ULP nearest-bf16 forward (`0.0008735657`) and exact `0.0` last-input gradient against pinned Transformers 5.24's shared-fp32 bf16 `F.conv1d` plus fp32 residual (`0.0` forward, `-5.1975e-5` gradient, bounded within `1e-3` and `1e-4`), exact L2-clip equality and sub-epsilon derivative parity tests, and a dedicated `patched_decoder_layers_match_upstream` check using pinned Transformers' `hybrid_sliding` and `hybrid` layer types that asserts all 6 Inkling 2 and Loop decoder class names (4 Mini + 2 text) before comparing outputs, input gradients, and parameter gradients against an independent unpatched pure-PyTorch upstream copy.
- Local and Modal verification: locally on Wave 3.8 code commit `2dbf7375`, pinned `ruff==0.9.10 format --check` and `check`, `./scripts/docs/check_links.sh`, the voice scanner, the exact 14 hosted CI convention suites from `.github/workflows/lint.yml` on Python 3.12 with locked `pytest==9.0.3` at `185 passed, 4,023 subtests passed` with an acyclic module graph and resolved references, and 5 additional AST convention suites (`test_mutable_module_state_names`, `test_module_names`, `test_module_docstring_length`, `test_class_forwards_through_helper`, `test_flat_rope_attributes`, `19 passed, 13 subtests passed`) all pass. On Modal, with reported provenance of Wave 3 `e5c8bcf5`, the committed `inkling_w3_test_fanout_v3_test_fanout.json` artifact records `status: "ok"` on all 5 shards: `cpu_inkling_sft`, `cpu_conventions`, `gpu_residual_kernels`, `gpu_flex_and_glu`, and `gpu_ep_etp_2gpu`. Because that earlier runner version did not record per-shard test counts or worker SHAs in JSON, Wave 3.8 `2dbf7375` awaits one `test-fanout` re-run with the committed runner saving `head_sha`, `summary_lines`, and full gzip-transferred shard logs once `space-1` re-enables.

## How to reproduce

### Local Halo container on one B200 GPU

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Cold duration from an empty scratch root and Hugging Face cache is not yet measured (estimated at about 5 minutes for model download plus canonical data build, so `run.minutes` is left empty in `competition/submission.yaml`). On Wave 2 `2caff3b5`, the recorded warm pair transcribed from Modal smoke logs took `135.8 s` base plus `88.7 s` head, `224.5 s` total, with identical `batch_digests_sha256` `979e095f...`; raw `runner.json` will be archived on the Wave 3.8 re-run. For the full 3-repeat paired sweep:

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu \
  --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b
python scripts/benchmarks/reference/compare.py report <scratch>/results/inkling2-mini-sft-lora-1gpu
```

### Portable Modal runner (`competition/modal_bench.py`)

`competition/modal_bench.py` runs on Python 3.11.4+ clients with `modal>=1.3`, enforced strictly at import time because `single_use_containers=True` requires Modal 1.3+ (Halo's host uses Python 3.12+). It supports `warm-cache` (base repo and HF model snapshot on `CPU16`, reading `rows.yaml` from `base_commit`, plus a `require_data` guard verifying `canonical.jsonl` and its matching `.sha256` sidecar) and base-scoped `data` on `CPU16`. It also runs single-side `measure` smoke checks, full paired `compare` sweeps on clean commits or 40-hex remote SHAs, single-use `.spawn()` `variance` studies with strict SHA/digest/rate/container validation, and 5-shard `.spawn()` `test-fanout` with full gzip-compressed logs and submission error capture. Default `--out` writes outside the checkout (`/tmp/halo_modal_out`), and `measure`, `preview`, and `compare` persist a `runner.json` provenance sidecar (with `result_sha256` and per-invocation `volume_output_dir`) locally and on the Volume only after classification succeeds.

```bash
# 1. Warm base repo + HF model snapshot and build base-scoped canonical UltraChat datasets on CPU16:
modal run competition/modal_bench.py --worktree . --action warm-cache --run-name init_cache
modal run competition/modal_bench.py --worktree . --action data --run-name init_data

# 2. Single-side (head) 4096x1 smoke check on 1x B200 from a local checkout:
modal run competition/modal_bench.py --worktree . --action measure --point 4096x1 \
  --run-name smoke_4k --out /tmp/halo_modal_out

# 3. Full paired 3-repeat sweep on one B200 container from a published 40-hex fork commit:
modal run competition/modal_bench.py \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref <published-40-hex-sha> \
  --action compare --repeats 3 --points all \
  --run-name official_all12 --out /tmp/halo_modal_out

# 4. Promote the scored sweep into the demo bundle (verifies result_sha256 in sibling runner.json):
python3 competition/demo/build_data.py \
  --w3-official /tmp/halo_modal_out/official_all12/compare/result.json \
  --head-sha <published-40-hex-sha>
```

## Platforms used

All GPU benchmarking, profiling, multi-GPU EP/ETP parity runs, variance studies, and remote test suites ran on Modal inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. A persistent Modal Volume v2 named `halo-runs` cached Hugging Face weights, canonical UltraChat datasets, and the base git mirror.

### Modal compute accounting

Costs use Modal's published per-second list rates verified on `https://modal.com/pricing` on 2026-12-07: B200 at `$0.002081/s` (`$7.49/GPU-h`), CPU at `$0.0000131/core-s`, and RAM at `$0.00000222/GiB-s`. That yields `$9.27/h` for 1× B200 with 16 CPUs and 128 GiB RAM, `$18.54/h` for 2× B200 with 32 CPUs and 256 GiB RAM, and `$1.27/h` for CPU16 with 64 GiB RAM (`86%` cheaper per hour than 1× B200). These figures are a requested-resource list-rate model. They exclude image pull and container cold-start overhead and are not yet reconciled against a Modal billing CSV export. The full-precision modeled total is `$64.12`, split into `$40.91` measured plus `$23.22` estimated across prior dev buckets separate from the timed fan-out. That sits around a third of Modal's `$200` competition credit; the shared `space-1` workspace also hosted parallel tracks that collectively hit the workspace cap.

| Workload | Modal hardware | Runtime | GPU-h / CPU-h | Modeled USD | Basis |
|---|---|---:|---:|---:|---|
| Official 3-repeat 12-point sweep (Wave 2, `2caff3b5`) | `1× B200` | `9,061.8 s` | `2.52 B200-h` | `$23.33` | Measured (`result.json`) |
| Interrupted Wave 3 3-repeat sweep (paused on `space-1` cap) | `1× B200` | `2,577.0 s` | `0.72 B200-h` | `$6.64` | Measured (`42m57s`) |
| 5-point 1-repeat preview (Wave 3 dirty snapshot, `b7383ab2`) | `1× B200` | `2,453.8 s` | `0.68 B200-h` | `$6.32` | Measured (`studies/inkling_w3_preview_result.json`) |
| Recorded warm `run.command` pair (`4096x1`: `135.8 s` base + `88.7 s` head) | `1× B200` | `224.5 s` | `0.06 B200-h` | `$0.58` | Measured (`SUBMISSION.md`) |
| 5-call `.spawn()` variance study (`4096x1`, `e5c8bcf5`) | `5 calls (4 B200 UUIDs)` | `259.1 s` wall (`772.7 s` sum) | `0.21 B200-h` | `$1.99` | Measured (`studies/inkling_w3_var5_variance.json`) |
| 5-shard `.spawn()` test fan-out (`e5c8bcf5`) | `2×CPU16 + 2×(1×B200) + 1×(2×B200)` | `428.0 s` wall (`909.1 s` sum) | `0.12 CPU16 + 0.21 B200-h` | `$2.05` | Measured (`studies/inkling_w3_test_fanout_v3_test_fanout.json`) |
| Prior profiling, ablations & single-GPU dev suites (separate from fan-out) | `1× B200` | `~1.80 h` | `~1.80 B200-h` | `$16.68` | Estimated |
| Prior 2× B200 EP=2/ETP=2 & frozen-bank dev runs (separate from fan-out) | `2× B200` | `~0.25 h` | `~0.50 B200-h` | `$4.63` | Estimated |
| Prior CPU16 unit, data prep & convention dev runs (separate from fan-out) | `CPU16` | `~1.50 h` | `~1.50 CPU16-h` | `$1.90` | Estimated (`86%` cheaper than B200) |
| **Total modeled `opt-inkling` usage** | **Mixed** | — | **`~6.70 B200-h + 1.62 CPU16-h`** | **`~$64.12`** | `$40.91` measured + `$23.22` estimated (`$200` credit) |

### Cold single-launch `.spawn()` variance study

Spawning five `4096x1` `measure` calls concurrently on `e5c8bcf5` (`studies/inkling_w3_var5_variance.json`) ran `772.7 s` of summed container time in `259.1 s` wall time at `$1.99` modeled across four physical B200 GPU UUIDs. Nested launches took about `571.4 s` of that sum. Worker 5 ran on worker 1's physical GPU UUID and reached step 1 in `58.8 s` versus roughly `101 s` on workers 1 through 4, consistent with warm container reuse. Container task IDs were unrecorded in that run; the committed runner now uses `single_use_containers=True` and logs `MODAL_TASK_ID`.

- Cross-device consistency: all five calls reported identical `peak_mem_allocated_gib = 55.27 GiB`, identical `step1_loss = 1.21077`, and identical `batch_digests_sha256` starting with `979e095f`. Final 25-step loss ranged from `0.56224` to `0.56338`.
- Cold-launch rate spread: single-launch rates spanned `4,394.7` to `7,243.1 tok/s/GPU`, with mean `6,150.1`, std `1,056.7`, and sample CV `17.18%`. One plausible hypothesis is that un-warmed JIT compilation plus cross-device variance widened this spread relative to warm same-container repeats (`0.08%` base / `0.23%` head CV at `4096x1` and `3.33%` base / `1.10%` head CV at `1024x1` in Wave 2 `result.json`), which the pending same-container `compare.py` run on Wave 3.8 will test directly.

### Heterogeneous `.spawn()` verification fan-out

Running `modal_bench.py --action test-fanout` (reported provenance: `e5c8bcf5`; `studies/inkling_w3_test_fanout_v3_test_fanout.json`) ran five shards concurrently on right-sized containers, all returning `status: "ok"`. Wall times were `190.1 s` for `cpu_inkling_sft` and `232.1 s` for `cpu_conventions` on `CPU16`, `52.6 s` for `gpu_residual_kernels` and `181.4 s` for `gpu_flex_and_glu` on `1× B200`, and `252.9 s` for `gpu_ep_etp_2gpu` on `2× B200`.

- Parallelism speedup: `909.1 s` of summed shard duration divided by `428.0 s` parallel elapsed wall time gives `2.12×` (excluding the preceding CPU cache warm-up).
- Right-sizing cost model: running CPU, 1-GPU, and 2-GPU shards on right-sized containers models to `$2.05` against `$4.68` for running the same `909.1 s` serially on a single `2× B200` container (`56.14%` requested-resource cost reduction, excluding preceding warm-up and container cold-start billing).

### Modal and Halo engineering patterns in `competition/modal_bench.py`

1. Pre-warmed Volume cache and clean git-bundle delivery. Halo's default Modal guide runs baked Halo 1.3.0. `modal_bench.py` warms both the pinned base commit and the row's Hugging Face model snapshot once via a single `CPU16` `.remote()` call (reading `rows.yaml` from `base_commit`) before any `.spawn()` fan-out so concurrent B200 workers never race initializing the Volume or downloading 53 GB weights. For scored `compare` and `variance`, it requires either `--repo <url> --ref <40-hex-sha>` or a clean local `git bundle`, screens NUL-delimited tracked, untracked, and full bundle commit-history paths (`git log --name-only base..HEAD`) for secrets (matching `.env*`, `.envrc`, `.netrc`, `.pypirc`, `.npmrc`, `id_rsa*`, `id_ed25519*`, `id_ecdsa*`, `.pem`, `.key`, `.p12`, `.pfx`, `*secret*`, `*credential*` without false-matching `tokenizer_*.py`), verifies the hydrated and `result.json` commit SHAs, stream-redacts URL, Bearer, `ghp_`, `github_pat_`, and `hf_` tokens across live output, `run_error`, and exported `*.log` files of any size, and enforces `modal>=1.3` strictly at import time.
2. Strict single-host default, per-invocation Volume isolation, and post-classification publish. Judged `compare` runs leave `NVIDIA_VISIBLE_DEVICES` untouched, reject `NVIDIA_*` in `--extra-env`, refuse cross-invocation `--resume` without `--allow-cross-container-resume`, and require `--repeats >= 3`. Every invocation publishes into a unique `ref-results/<run>/<action>/inv_<id>` directory to avoid Modal Volume v2 last-write-wins clobbering across concurrent containers, while `--resume` hydrates top-level kit state directly from the newest prior `inv_*` directory. `result.json` and `report.txt` publish only when classification returns `ok`, `preview_complete` (accepting `compare.py report`'s expected preview exit `1` with its `No result block:` / `PREVIEW at ` marker while rejecting exceptions or crashes), or `diagnostic_ok`. Failed scored runs return only `runner.json`; failed resumable runs (`preview` or diagnostic resume) still withhold `result.json` and `report.txt` while keeping completed launch subdirectories on the Volume for `--resume` (hard Modal container timeouts exit before cleanup and resume from the last committed `inv_*`). Diagnostic reports capture `compare.py report` silently before stripping YAML and emitting, and `runner.json` binds `result_sha256` cryptographically to `result.json`.
3. Local NVMe staging, single-use variance containers, and strict base-scoped CPU16 dataset prep. Staging `data/<row>` on `/tmp/ref-root` keeps `create_private_input`'s hard links on one filesystem; `--action data` checks out `base_commit` on `CPU16` and stores datasets strictly under base-scoped `/mnt/halo/ref-data/<base12>` with no legacy unscoped fallback or base-side measure sync-back; `--action variance` refuses `-cpu16` rows, dirty worktrees, and mutable `--ref` names, verifies `canonical.jsonl` and its matching `.sha256` sidecar during warm-up, uses `single_use_containers=True`, validates exact `expected_head_sha`, 64-hex `batch_digests_sha256`, positive finite rates, `unique_containers == workers`, and `status == "ok"` (omitting pooled stats on failure), and captures per-shard `.spawn()` submission errors cleanly alongside `test-fanout`.

## Third-party materials

| Material | Version / Pinned Revision | License / Role |
|---|---|---|
| `whitecircle/halo` | `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`blackwell-1.3.0`) | Halo License; training framework & frozen reference kit |
| `thinkingmachines/Inkling-2-Mini` | `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | Target model checkpoint |
| `HuggingFaceH4/ultrachat_200k` | `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a` pinned in `rows.yaml` (`compare.py data` records per-sequence `data_sha256` hashes) | Canonical SFT benchmark corpus |
| PyTorch, Triton, `flash_attn.cute` (FA4 `4.0.0b37`), Liger Kernel | Pinned inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` | FlexAttention, Triton JIT, Blackwell FA4 far pass, RMSNorm/CE integration |

## Limits

- Model scale and parallelism scope: throughput measurements cover `thinkingmachines/Inkling-2-Mini` LoRA SFT at `EP=1` on one NVIDIA B200. Released `Inkling-2-Small` EP4/EP8 throughput, adapter save/reload parity, and online or environmental GRPO were not benchmarked on this single-GPU row. `test_lazy_load_inkling2_frozen.py` provides synthetic EP2 release-layout fixture coverage only. Small's frozen NVFP4/MXFP8 banks run through `frozen_banks.py`, so `grouped_mm.py`'s bf16 save elision applies to bf16 expert banks only.
- Attention fast-path boundaries: Near+Far FA4 splitting requires Blackwell SM100+ CUDA, non-deterministic mode, `head_dim` in `{64, 128}`, bf16 or fp16, `length > rel_extent`, and unpadded single-document `[1, seq]` `position_ids`. Head width 256 stays on full FlexAttention due to FA4 `4.0.0b37`'s `dLSE` assertion. Batched `B=None` FlexAttention targets unpadded batches sharing `[1, seq]` `position_ids`, while packed full-attention rows, padded batches via `split(1)`, and KV-cache decode via eager attention take their respective paths.
- Frozen-head CE boundaries: activates under `use_liger_kernel: true` on CUDA for a frozen, bias-free, unsharded, unhooked plain `nn.Linear` head in bf16 or fp32 without fp16 autocast, TP, PP, aux loss, multimodal inputs, `return_dict=False`, falsy `config.use_return_dict`, or logits-reading losses. Full fine-tuning with a trainable head and runs setting `liger_kernel_config.fused_linear_cross_entropy: false` take the existing trainer path.
- Short-batch overhead: on `seq 1k, batch 1`, reentrant gradient checkpointing across 48 small-M MoE calls leaves launch latency, small-M grouped GEMMs, and host syncs such as `nonzero` compaction dominant at `1.53×` Wave 2 and `1.54×` Wave 3 preview. We left `gradient_checkpointing: true` and `gradient_checkpointing_plan: off` untouched.
- Pending Wave 3.8 GPU verification: the hardened Wave 3.8 code commit (`2dbf7375`) passes all local `ruff`, link, voice, exact 14 CI-hosted stdlib convention suites (`185 passed, 4,023 subtests` on Python 3.12 + `pytest==9.0.3`), and 5 extra AST convention suites (`19 passed, 13 subtests`). It awaits one `test-fanout` re-run and one 3-repeat `compare.py run` once Modal workspace `space-1` re-enables.
