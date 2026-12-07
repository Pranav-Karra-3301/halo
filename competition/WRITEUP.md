# Optimizing Muse Glimmer 30B single-GPU LoRA SFT in Halo

Team lead: @Pranav-Karra-3301
Track: `opt-meta`, reference row `muse-glimmer-30b-sft-lora-1gpu`, category `sft-step-time`
Partner track: `modal`
Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`
Measured code commit: `ba40636d00221263f76f45721177019201f5b433`, branch `opt-meta`

## Headline result

On 1 NVIDIA B200 GPU, the reference benchmark geometric mean increases from 3,902.0 to 7,210.1 tokens/s/GPU, a gain of 1.8478 or +84.78% across all 11 unique shapes. The row prints 12 labels because sequence length 32,768 at batch 1 and largest batch share one run. Every point sits outside the noise margin with zero slowdowns. Every repeat passes all seven equivalence checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`) while stepping the same 728 gradient-bearing parameters on both sides. At every largest-batch shape, peak allocated GPU memory drops from 165.9 GiB to 153.5 GiB, saving 12.4 GiB.

Each point ran 25 steps at seed 42 with one discarded warm-up launch per side and 3 interleaved repeats per side inside one Modal B200 container running `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Both base and head received `HALO_ADAPTIVE_SINGLE_GPU_GC=1` in the environment. At Modal's published on-demand B200 rate of $6.25/h from `https://modal.com/pricing`, the geometric-mean throughput gain lowers illustrative training compute cost from $0.4449 to $0.2408 per million tokens, a 45.88% reduction.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Speedup | Peak GiB (base/head) | Base $/M tok | Head $/M tok | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| seq 1k, batch 1 | 2,915.8 | 7,340.8 | 2.5176x | 61.0 / 75.0 | $0.5954 | $0.2365 | 7/7 ok |
| seq 1k, largest batch (32) | 4,103.1 | 6,917.4 | 1.6859x | 165.9 / 153.5 | $0.4231 | $0.2510 | 7/7 ok |
| seq 2k, batch 1 | 3,608.5 | 8,299.5 | 2.3000x | 64.4 / 92.3 | $0.4811 | $0.2092 | 7/7 ok |
| seq 2k, largest batch (16) | 4,095.7 | 6,828.3 | 1.6672x | 165.9 / 153.5 | $0.4239 | $0.2542 | 7/7 ok |
| seq 4k, batch 1 | 3,924.0 | 8,571.8 | 2.1844x | 71.2 / 99.5 | $0.4424 | $0.2025 | 7/7 ok |
| seq 4k, largest batch (8) | 4,054.9 | 6,728.5 | 1.6593x | 165.9 / 153.5 | $0.4281 | $0.2580 | 7/7 ok |
| seq 8k, batch 1 | 4,071.2 | 8,645.3 | 2.1235x | 84.7 / 140.2 | $0.4264 | $0.2008 | 7/7 ok |
| seq 8k, largest batch (4) | 4,165.8 | 6,616.7 | 1.5883x | 165.9 / 153.5 | $0.4167 | $0.2624 | 7/7 ok |
| seq 16k, batch 1 | 4,095.5 | 7,207.6 | 1.7599x | 111.8 / 154.7 | $0.4239 | $0.2409 | 7/7 ok |
| seq 16k, largest batch (2) | 4,111.6 | 6,469.8 | 1.5736x | 165.9 / 153.5 | $0.4222 | $0.2683 | 7/7 ok |
| seq 32k, batch 1 | 3,974.2 | 6,182.9 | 1.5558x | 165.9 / 153.5 | $0.4368 | $0.2808 | 7/7 ok |
| seq 32k, largest batch (1) | 3,974.2 | 6,182.9 | 1.5558x | 165.9 / 153.5 | $0.4368 | $0.2808 | 7/7 ok |
| Geometric mean (11 unique) | 3,902.0 | 7,210.1 | 1.8478x | — | $0.4449 | $0.2408 | 77/77 ok |

Full benchmark outputs live in `competition/artifacts/opt-meta/result.json` and `competition/artifacts/opt-meta/report.txt`.

## Bottlenecks in stock Halo on Muse Glimmer 30B

Muse Glimmer 30B runs 52 hybrid text decoder layers: 39 sliding-window layers at window 2,048 with RoPE, and 13 global layers with NoPE. The text path holds 25.16 billion frozen linear weights and 383.39 million trainable rank-64 LoRA parameters across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Baseline profiling on 1 B200 GPU at `4a6c0a604202` exposed five bottlenecks.

1. Every decoder layer launches four centered RMSNorm ops with `1 + w` scaling, two sandwich residual additions, unscaled QK-RMSNorm with a `3.87` query multiplier, RoPE on sliding layers, and `x * sigmoid(gate)` before `o_proj` as separate PyTorch kernels.
2. Shared-input projections (`q_proj`, `k_proj`, `v_proj`, `gate_proj` in attention, and `gate_proj`, `up_proj` in the MLP) execute separate frozen-base GEMMs and separate PEFT LoRA passes. Each layer also retains the full `[M, 19968]` SwiGLU tensor, the `[M, 4096]` attention gated tensor, and seven byte-wide dropout masks.
3. The reference row disables Liger (`use_liger_kernel: false`), so the language-model head materializes full `[tokens, 202048]` logits in bf16 with tanh softcap `20 * tanh(0.1961161351 * logits / 20)`. It also evaluates cross-entropy, accuracy, and entropy over masked prompt tokens.
4. Per-step `attention_mask` checks trigger host-device synchronization before FlashAttention. `AdamWBF16` also rebuilds launch metadata across 728 adapter tensors every step beside a multi-pass gradient clipping path.
5. Full-layer gradient checkpointing runs on all 52 layers at every batch size. At batch 1, it replays forward projections and attention even when 70 to 118 GiB of B200 memory sits idle.

## Method

The measured commit `ba40636d0022` targets each of those five bottlenecks with scoped changes.

### Muse Glimmer Triton layer fusions

`halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py` register patched forwards through `patch_layer_forward` and `verify_upstream_parameters`, with load-time kernel warm-up through `register_kernel_warmup`. The Triton kernels fuse centered RMSNorm, post-norm plus residual addition, post-norm plus residual addition plus pre-norm, QK-RMSNorm with query scaling and RoPE or NoPE directly into contiguous `[B, S, H, D]` storage for FlashAttention 4, and the attention sigmoid output gate. Off CUDA or on DTensors, hooks, cached decoding, or non-matching dtypes, dispatch falls back to stock `transformers` forwards.

### Packed frozen base weights and fused LoRA paths

For single-adapter frozen-base PEFT LoRA models, `halo/models/families/muse_glimmer.py` packs frozen shared-input weights (`q_proj`/`k_proj`/`v_proj`/`gate_proj` and MLP `gate_proj`/`up_proj`) into contiguous matrices aliased back onto their frozen `nn.Linear` parameters. `halo/kernels/lora_linear.py` and `halo/models/lora_fast_linear.py` run one wide base GEMM followed by cuBLAS `addmm_` LoRA epilogues. Dropout still calls `torch.ops.aten.native_dropout` so the CUDA Philox RNG stream matches stock PyTorch, and packs bool masks into 1-bit `uint8` words via SWAR above 2,048 tokens. Fused `PackedSiLUGLU + down_proj` and `MulSigmoid + o_proj` autograd functions drop intermediate activation tensors from the backward tape and reconstruct them in single-pass Triton backward kernels. Together they cut per-layer saved activation memory by about 19%.

### Zero-sync chunked head cross-entropy and CPU metadata

`halo/kernels/head_cross_entropy.py` computes chunked head projections, logit scaling, tanh softcap, cross-entropy loss, top-1 accuracy, and exact Shannon entropy in Triton without materializing full logits. In `halo/trainers/sft.py`, a single-GPU dataloader wrapper inspects each CPU batch before transfer and attaches two memos. One records whether `attention_mask` is all-attended, eliminating per-step `.all().item()` GPU syncs in `halo/models/attention/backend_setup.py`. The other stores compact indices of non-ignored completion targets so the head GEMMs skip masked prompt tokens.

### Optimizer staging and single-GPU deferred clipping

`halo/optimizers/adamw_bf16.py` adds a pinned host-to-device staging ring and static launch caching with rollback guards, paired with single-GPU deferred gradient-norm clipping in `halo/trainers/sft.py`. One audit finding applies to `ba40636d0022`: `NonFiniteStepGuardMixin` passes a device skip tensor on every step, which causes `ba40636d0022` to bypass the static plan cache. On `ba40636d0022`, the optimizer speedup comes from the pinned staging ring and deferred clipping. We fixed the static plan to accept the live skip tensor on the staged `opt-meta-wave3` branch described later in this writeup.

### Opt-in single-GPU prefix checkpointing relaxation

`halo/models/gradient_checkpointing_plan.py` and `halo/callbacks/gradient_checkpointing_plan.py` implement an opt-in prefix checkpointing planner enabled by `HALO_ADAPTIVE_SINGLE_GPU_GC=1`. It defaults to off and is documented in `agent-docs/reference/configuration-reference.md`. After measuring step 2 fully checkpointed, it scales the dynamic activation delta to `per_device_train_batch_size * max_length` and relaxes trailing layers within the device budget. Leading layers stay checkpointed so backward frees relaxed activations before prefix recomputation starts, and any multimodal batch restores full checkpointing immediately. At batch 1, relaxing trailing layers delivers much of the gain while using spare VRAM headroom (84.7 to 140.2 GiB at sequence length 8,192). At every largest-batch shape, peak memory still finishes 12.4 GiB below unmodified Halo (153.5 vs 165.9 GiB).

### Iterative progression on B200

Five recorded `compare.py` runs trace throughput from Wave 1 through the official 3-repeat run and the staged Wave 3 branch. All five `result.json` files live under `competition/artifacts/opt-meta/`.

| Run | Commit / branch | Points & repeats | Gain | Notable change |
| --- | --- | --- | ---: | --- |
| Wave 1 preview | `ab55502a` (`opt-meta`) | 5 pts, 1 rep (preview) | 1.7652x (raw) | Initial Glimmer fusions, chunked head CE, prefix GC |
| Wave 2.5 preview | `f41be3bd` (`opt-meta`) | 5 pts, 1 rep (preview) | 2.1008x (raw) | Packed QKVG/GU, SWAR 1-bit dropout, fused GLU/gate LoRA |
| Official 3-repeat | `ba40636d` (`opt-meta`) | 11 unique pts, 3 reps | 1.8478x (PASS) | Gate 2 hardening; locked manifest result |
| Independent B200 host | `ba40636d` (`opt-meta`) | 6 pts (1k..4k), 3 reps | 1.9821x (PASS) | Cross-host check (`<= 1.34%` delta on all 6 shapes) |
| Staged Wave 3 preview | `c7bb2c19` (`opt-meta-wave3`) | 5 pts, 1 rep (preview) | 1.9192x (raw) | Sub-layer `recompute_gu` (`16k×1` +7.2%, `32k×1` +5.4%) |

A no-`HALO_ADAPTIVE_SINGLE_GPU_GC` ablation and per-component breakdown are scripted in `competition/modal/bench.py` and queued to run once Modal workspace `space-1` re-enables.

## Step-1 gradient norm and training parity analysis

In the official 3-repeat `result.json`, all seven checks pass on every repeat, including `step1_loss`, `loss_band`, and `loss_mean`. Two points show repeatable shifts in the unjudged step-1 pre-clip gradient norm: `2048x16` moves from 1.500 on base to 0.934 on head, and `16384x1` moves from 0.973 on base to 1.289 on head.

To separate any gradient bug from Muse Glimmer's documented bf16 single-row sensitivity (`agent-docs/models/muse-glimmer.md`, Known limits), we ran a 30B 728-parameter step-1 gradient comparison on 1 NVIDIA B200 GPU. We compared our head against both unmodified Halo on FlashAttention 4 (`base_fa4`) and unmodified Halo on FlashAttention 2 (`base_fa2`). Full numbers live in `competition/artifacts/opt-meta/parity_30b_summary.json`.

| Shape | Comparison | Loss (ref -> cand) | Step-1 grad norm | Active tensors (nonzero / total) | Per-tensor cosine (min / p5 / median) |
| --- | --- | ---: | ---: | ---: | ---: |
| `2048x16` | Unmodified FA4 vs unmodified FA2 | 0.905404 -> 0.905305 | 1.5022 -> 0.9485 | 364 / 728 | -0.37483 / +0.00364 / 0.99869 |
| `2048x16` | Unmodified FA2 vs optimized head | 0.905305 -> 0.905515 | 0.9485 -> 0.9314 | 364 / 728 | +0.23726 / +0.44197 / 0.99871 |
| `2048x16` | Unmodified FA4 vs optimized head | 0.905404 -> 0.905515 | 1.5022 -> 0.9314 | 364 / 728 | -0.37540 / -0.05749 / 0.99815 |
| `16384x1` | Unmodified FA4 vs optimized head | 0.882558 -> 0.882909 | 0.9736 -> 1.2756 | 364 / 728 | -0.03342 / +0.16564 / 0.99042 |

At `2048x16`, unmodified stock Halo on FA4 spikes to gradient norm 1.5022 while unmodified stock Halo on FA2 sits at 0.9485. The optimized path lands at 0.9314, within 1.8% of stock FA2. Every active tensor has positive cosine against stock FA2, with a minimum of +0.237 and a median of 0.99871. Our optimized head agrees more closely with stock FA2 than stock FA4 does.

At `16384x1`, disabling fused head cross-entropy (`HALO_FUSED_SFT_HEAD_LOSS=0`) moves the head gradient norm from 1.2756 to 1.273, a delta of 0.0026. That rules out the head cross-entropy kernel as the source. Median per-tensor cosine across all 364 active LoRA `lora_B` gradients stays at 0.99042, and the remaining norm spread reflects bf16 GEMM accumulation ordering on Muse Glimmer's sensitive single-row path.

Fresh PEFT initializes `lora_B` to zero, so step 1 has 364 nonzero `lora_B` gradients while `lora_A` gradients stay zero. On the staged `opt-meta-wave3` branch at `c7bb2c19`, a 7-test B200 GPU suite in `tests/gpu/kernels/test_muse_glimmer_optimizations.py` (registered in `tests/gpu/manifest.py`) verifies nonzero-`lora_B` forward and backward parity, dropout masks, empty-target NaN handling, out-of-range label errors, `copy.deepcopy`, `unapply_packed_muse_glimmer_projections`, `merge_and_unload`, and 3-step save/resume bit-exactness. All 7 checks passed on B200 alongside `tests/gpu/data/test_family_packing_isolation.py --family muse_glimmer` (7/7 PASS, `drift_rel=0.0`), `tests/gpu/optimizers/test_adamw_bf16.py` (13/13 PASS), and 138 CPU and convention tests covering 3,926 subtests.

## Platforms used

All GPU profiling, kernel verification, parity checks, and reference benchmark sweeps ran on Modal inside the official White Circle Halo container image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Rather than running the image's pre-installed Halo 1.3.0 wheel, each container checks out `base_commit` plus the candidate commit cleanly, caches prepared datasets and model weights on a Modal Volume v2, and records launch and wall times.

Standalone public Modal tooling lives under `competition/modal/`:

- `competition/modal/bench.py` defines one configurable worker `run_bench` specialized through `.with_options(gpu=..., image=...)` for B200 on `blackwell-1.3.0` and H200 or H100 on `hopper-1.3.0`. It clones directly from GitHub (`--repo`, `--ref`, `--base-commit`), commits Volume outputs periodically with `retries=modal.Retries(...)`, and appends one JSONL ledger entry per call. It exposes `::row` for a single-container official sweep, `::sweep` for an 11-container `.starmap` parallel fan-out across all 11 unique shapes taking about 25 to 35 minutes wall clock, and `::rerun` for a one-command under-$2 alternating `base, head, base, head` judge verifier.
- `competition/modal/ledger.py` records and summarizes per-call GPU-hours, USD compute costs, and per-point `$/M tokens` economics using published Modal rates of $6.25/h for B200, $4.54/h for H200, and $3.95/h for H100.
- `competition/modal/app.py` serves a CPU-only read-only FastAPI ASGI dashboard (`competition/demo/index.html`) and JSON artifact endpoints, plus an auth-gated `POST /api/rerun` route capped at `max_containers=1`.

### Auditable Modal compute ledger

Every row below comes directly from a committed `result.json` file in `competition/artifacts/opt-meta/` and is summarized in `competition/artifacts/opt-meta/modal_ledger.json`. Interactive profiling, parity, and GPU test runs executed on Modal `space-1` are left out of these totals because no per-container billing export is committed here.

| Run ID | Purpose | GPU | Launches | Launch hours | Wall hours | Est. GPU USD ($6.25/h) | Committed artifact |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `meta_official_r3` | Official 11-shape 3-repeat manifest run (`ba40636d`) | 1x B200 | 98 | 3.410 h | 3.478 h | $21.73 | `result.json` |
| `meta_final_r3_host_replication` | Independent B200 host 6-shape 3-repeat replication (`ba40636d`) | 1x B200 | 56 | 1.767 h | 1.809 h | $11.30 | `replication_6pt_result.json` |
| `meta_wave1_preview5` | Wave 1 5-shape 1-repeat preview (`ab55502a`) | 1x B200 | 24 | 0.788 h | 0.807 h | $5.05 | `wave1_preview5_result.json` |
| `meta_wave25_preview5` | Wave 2.5 5-shape 1-repeat preview (`f41be3bd`) | 1x B200 | 12 | 0.387 h | 0.399 h | $2.49 | `wave25_preview5_result.json` |
| `meta_wave3_preview5` | Staged `opt-meta-wave3` 5-shape 1-repeat preview (`c7bb2c19`) | 1x B200 | 12 | 0.369 h | 0.378 h | $2.36 | `wave3_preview5_result.json` |
| **Artifact-backed total** | **5 recorded B200 benchmark runs** | **1x B200** | **202** | **6.720 h** | **6.871 h** | **$42.94** | `modal_ledger.json` |

### Cross-host B200 replication

Comparing the six 3-repeat shapes measured on an independent B200 container (`replication_6pt_result.json`) against the official single-container run (`result.json`) on identical commit `ba40636d` shows that every replicated shape holds within 1.34% speedup variance across physical hosts.

| Shape | Official host speedup | Independent host speedup | Speedup delta | Official head (tok/s) | Independent head (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1024x1` | 2.5176x | 2.5056x | 0.48% | 7,340.8 | 7,316.4 |
| `1024x32` | 1.6859x | 1.7062x | 1.21% | 6,917.4 | 7,008.2 |
| `2048x1` | 2.3000x | 2.2958x | 0.18% | 8,299.5 | 8,425.6 |
| `2048x16` | 1.6672x | 1.6895x | 1.34% | 6,828.3 | 6,923.9 |
| `4096x1` | 2.1844x | 2.1900x | 0.26% | 8,571.8 | 8,673.5 |
| `4096x8` | 1.6593x | 1.6698x | 0.63% | 6,728.5 | 6,812.4 |

### Disclosed Modal runner details

Modal injects a fresh per-container GPU UUID into `NVIDIA_VISIBLE_DEVICES` on every container start. Halo's reference kit hashes `NVIDIA_VISIBLE_DEVICES` into its launch identity, so preempted or resumed containers otherwise fail to match earlier checkpoints. Both the development runner and `competition/modal/bench.py` pin `NVIDIA_VISIBLE_DEVICES=all` on GPU containers so `compare.py --resume` stays deterministic across containers without editing any reference kit file.

Every manifest number in `competition/submission.yaml` comes solely from the single-container `meta_official_r3` run (`result.json`). The `::sweep` fan-out and `replication_6pt_result.json` serve as fast iteration and cross-host replication evidence only.

Modal workspace `space-1` hit its spend limit before running the 11-container `::sweep`, the H200 SM90 cross-GPU check (`4096x1,4096xmax` on `hopper-1.3.0`), the cold-cache timing check, and the full 3-repeat 12-point sweep of staged `opt-meta-wave3`. Branch `opt-meta` therefore stays locked to its verified `ba40636d` training code and official 1.8478x manifest until `space-1` re-enables.

## How to reproduce

Run on 1 NVIDIA B200 GPU inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

With a warm HuggingFace cache, both `4a6c0a604202` and `ba40636d0022` finish in under 3 minutes per side with separate scratch roots and emit identical `batch_digests_sha256`. Including a cold download of the 56 GB Muse Glimmer 30B checkpoint and UltraChat preparation on a fresh machine, budget about 10 minutes, as recorded in `run.minutes: 10` in `competition/submission.yaml`.

On Modal, any judge can run an alternating `base, head, base, head` verification on `4096x1` from fresh GitHub checkouts for under $2 (about 12 to 15 minutes on 1 B200 at $6.25/h):

```bash
modal run competition/modal/bench.py::rerun \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

To inspect the interactive local dashboard without Modal credentials, run `uvicorn competition.modal.app:web_app --port 8080` or open `competition/demo/index.html` directly in a browser.

## Staged Wave 3 hardening on branch `opt-meta-wave3`

To keep `opt-meta` identical to its official 3-repeat manifest SHA `ba40636d`, all post-Wave-2 refactoring and new kernels live on a separate private branch `opt-meta-wave3` at `c7bb2c19`, descending from `opt-meta`.

- Unified `GradientCheckpointingPlanCallback` with persisted crash-floor backoff and sub-layer `recompute_gu` MLP checkpointing improves 1-repeat B200 preview throughput on long sequences: `16384x1` rises from 7,207.6 to 7,727.6 tokens/s (+7.2%), `32768x1` from 6,182.9 to 6,518.3 tokens/s (+5.4%), and `4096x8` from 6,728.5 to 7,008.1 tokens/s (+4.2%).
- `AdamWBF16._static_plan` now runs live under `NonFiniteStepGuardMixin`'s device skip tensor (`static_plan=[True, True, True]` on 30B B200 runs). Single-GPU deferred clipping moves into `halo/trainers/parallelism/grad_clipping.py`, dataloader metadata uses a `DataLoaderShard` subclass without mutating `loader.device`, LoRA dispatch uses class-level `patch_layer_forward`, `unapply_packed_muse_glimmer_projections` restores unaliased weights before full-weight export, and `head_cross_entropy.py` matches stock NaN and out-of-range label errors.
- `tests/gpu/kernels/test_muse_glimmer_optimizations.py` is registered in `tests/gpu/manifest.py`, alongside updated ownership, model, troubleshooting, and environment-variable docs.

Once `space-1` re-enables, we will add our B200-microbenchmarked Wave 3.5 kernels (single-doc `cu_seq_lens_q` direct dense FA4 dispatch, coalesced bit-packed mask loads that cut 3-branch LoRA `dA` from 1.001 ms to 0.390 ms on B200, and scoped CUDA Graphs for `1024x1` through `8192x1`), run the full 3-repeat 12-point B200 sweep, and fast-forward `opt-meta`.

## Third-party materials and limits

This submission builds on the `whitecircle/halo` competition branch (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`), Triton, PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate, FlashAttention 4, and Modal.

- Optimizations target single-GPU dense bf16/fp16 LoRA SFT, with family-specific fusion for Muse Glimmer text decoder layers.
- `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults to off, applies only to single-GPU text-only runs without an explicit `gradient_checkpointing_plan`, and reverts to full checkpointing if multimodal keys appear. Relaxing prefix checkpointing raises batch-1 peak memory up to 154.7 GiB at `16384x1` while cutting largest-batch peak memory by 12.4 GiB.
- Multi-GPU FSDP2, DDP, TP, CP, PP, and evaluation runs fall back to stock Halo paths for fused head cross-entropy and adaptive checkpointing.
- Packed frozen base projections require bias-free frozen weights and zero attention dropout when attention `gate_proj` is adapted. On `ba40636d`, full-weight safetensors export requires unaliasing or `opt-meta-wave3`'s `unapply_packed_muse_glimmer_projections`.
- All official numbers come from 1 NVIDIA B200 over the 25-step reference row. No downstream task evaluation or multi-GPU sweep was run.
