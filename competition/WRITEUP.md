# Optimizing Muse Glimmer 30B single-GPU LoRA SFT in Halo

Team lead: @Pranav-Karra-3301
Track: `opt-meta`, reference row `muse-glimmer-30b-sft-lora-1gpu`, category `sft-step-time`
Partner track: `modal`
Model: `meta-models/Muse-Glimmer-30B`, revision `1297fd7dfeac4598948a5d15886968435c81c2b7`
Dataset: `HuggingFaceH4/ultrachat_200k` split `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`
Base commit: `4a6c0a60420262c1da8de11b32277a0d1bc1581b`
Measured code commit: `ba40636d00221263f76f45721177019201f5b433`, branch `opt-meta`

## Headline result

On 1 NVIDIA B200 GPU, the reference benchmark geometric mean increases from 3,902.0 to 7,210.1 attended tokens/s/GPU, a gain of 1.8478 or +84.78% across all 11 unique shapes. The row prints 12 labels because sequence length 32,768 at batch 1 and largest batch share one run. Every point sits outside the noise margin with zero slowdowns. Every repeat passes all seven kit equivalence checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`) while stepping the same 728 gradient-bearing tensor handles on both sides. At every largest-batch shape, peak allocated GPU memory drops from 165.9 GiB to 153.5 GiB, saving 12.4 GiB across the measured stack.

The sweep ran inside one Modal B200 container using `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Each side ran one discarded warm-up launch, followed by 3 interleaved repeats per shape at seed 42 over 25 steps. Throughput was timed over steps 6 to 25, and `loss_mean` was checked over steps 2 to 25. Both base and head received `HALO_ADAPTIVE_SINGLE_GPU_GC=1` in the environment. At Modal's published on-demand B200 GPU rate of $0.002081/s or $7.4916/h, verified 2026-12-07 at `https://modal.com/pricing`, the geometric-mean throughput gain lowers illustrative GPU compute cost from $0.5333 to $0.2886 per million attended tokens, a 45.88% reduction.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) | Speedup | Peak GiB (base/head) | Base $/M tok | Head $/M tok | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| seq 1k, batch 1 | 2,915.8 | 7,340.8 | 2.5176x | 61.0 / 75.0 | $0.7137 | $0.2835 | 7/7 ok |
| seq 1k, largest batch (32) | 4,103.1 | 6,917.4 | 1.6859x | 165.9 / 153.5 | $0.5072 | $0.3008 | 7/7 ok |
| seq 2k, batch 1 | 3,608.5 | 8,299.5 | 2.3000x | 64.4 / 92.3 | $0.5767 | $0.2507 | 7/7 ok |
| seq 2k, largest batch (16) | 4,095.7 | 6,828.3 | 1.6672x | 165.9 / 153.5 | $0.5081 | $0.3048 | 7/7 ok |
| seq 4k, batch 1 | 3,924.0 | 8,571.8 | 2.1844x | 71.2 / 99.5 | $0.5303 | $0.2428 | 7/7 ok |
| seq 4k, largest batch (8) | 4,054.9 | 6,728.5 | 1.6593x | 165.9 / 153.5 | $0.5132 | $0.3093 | 7/7 ok |
| seq 8k, batch 1 | 4,071.2 | 8,645.3 | 2.1235x | 84.7 / 140.2 | $0.5112 | $0.2407 | 7/7 ok |
| seq 8k, largest batch (4) | 4,165.8 | 6,616.7 | 1.5883x | 165.9 / 153.5 | $0.4995 | $0.3145 | 7/7 ok |
| seq 16k, batch 1 | 4,095.5 | 7,207.6 | 1.7599x | 111.8 / 154.7 | $0.5081 | $0.2887 | 7/7 ok |
| seq 16k, largest batch (2) | 4,111.6 | 6,469.8 | 1.5736x | 165.9 / 153.5 | $0.5061 | $0.3216 | 7/7 ok |
| seq 32k, batch 1 | 3,974.2 | 6,182.9 | 1.5558x | 165.9 / 153.5 | $0.5236 | $0.3366 | 7/7 ok |
| seq 32k, largest batch (1) | 3,974.2 | 6,182.9 | 1.5558x | 165.9 / 153.5 | $0.5236 | $0.3366 | 7/7 ok |
| Geometric mean (11 unique) | 3,902.0 | 7,210.1 | 1.8478x | — | $0.5333 | $0.2886 | 77/77 ok |

Full benchmark outputs live in `competition/artifacts/opt-meta/result.json` and `competition/artifacts/opt-meta/report.txt`.

## Bottlenecks in stock Halo on Muse Glimmer 30B

Muse Glimmer 30B runs 52 hybrid text decoder layers: 39 sliding-window layers at window 2,048 with RoPE, and 13 global layers with NoPE. The text path holds 25.16 billion frozen linear weights and 383.39 million trainable rank-64 LoRA parameters across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`. Baseline profiling on 1 B200 GPU at `4a6c0a604202` exposed five bottlenecks.

1. Every decoder layer launches four centered RMSNorm ops with `1 + w` scaling, two sandwich residual additions, unscaled QK-RMSNorm with a `3.87` query multiplier, RoPE on sliding layers, and `x * sigmoid(gate)` before `o_proj` as separate PyTorch kernels.
2. Shared-input projections (`q_proj`, `k_proj`, `v_proj`, `gate_proj` in attention, and `gate_proj`, `up_proj` in the MLP) execute separate frozen-base GEMMs and separate PEFT LoRA passes. Each layer also retains the full `[M, 19968]` SwiGLU tensor, the `[M, 4096]` attention gated tensor, and seven byte-wide dropout masks.
3. The reference row disables Liger (`use_liger_kernel: false`), so the language-model head materializes full `[tokens, 202048]` logits in bf16 with tanh softcap `20 * tanh(0.1961161351 * logits / 20)`. It also evaluates cross-entropy, accuracy, and entropy over masked prompt tokens.
4. Per-step `attention_mask` checks trigger host-device synchronization before FlashAttention. `AdamWBF16` also stages host-to-device metadata across 728 adapter tensors every step beside a multi-pass gradient clipping path.
5. Full-layer gradient checkpointing runs on all 52 layers at every batch size. At batch 1, it replays forward projections and attention even when 70 to 118 GiB of B200 memory sits idle.

## Method

The measured commit `ba40636d0022` addresses each of those five bottlenecks with scoped changes.

### Muse Glimmer Triton layer fusions

`halo/kernels/muse_glimmer.py` and `halo/models/families/muse_glimmer.py` register patched forwards through `patch_layer_forward` and `verify_upstream_parameters`, with load-time kernel warm-up through `register_kernel_warmup`. The Triton kernels fuse centered RMSNorm, post-norm plus residual addition, post-norm plus residual addition plus pre-norm, and the attention sigmoid output gate. They also fuse QK-RMSNorm with query scaling and RoPE or NoPE directly into contiguous `[B, S, H, D]` storage for FlashAttention 4. Off CUDA or on DTensors, hooks, cached decoding, or non-matching dtypes, dispatch falls back to stock `transformers` forwards.

### Packed frozen base weights and fused LoRA paths

For single-adapter frozen-base PEFT LoRA models, `halo/models/families/muse_glimmer.py` packs frozen shared-input weights (`q_proj`, `k_proj`, `v_proj`, `gate_proj` and MLP `gate_proj`, `up_proj`) into contiguous matrices aliased back onto their frozen `nn.Linear` parameters. `halo/kernels/lora_linear.py` and `halo/models/lora_fast_linear.py` run one wide base GEMM followed by cuBLAS `addmm_` LoRA epilogues. Dropout still calls `torch.ops.aten.native_dropout` so the CUDA Philox RNG stream matches stock PyTorch, and packs bool masks into 1-bit `uint8` words via SWAR above 2,048 tokens. Fused `PackedSiLUGLU + down_proj` and `MulSigmoid + o_proj` autograd functions drop `[M, 19968]` and `[M, 4096]` intermediate tensors from the backward tape and reconstruct them in single-pass Triton backward kernels. Together with chunked head cross-entropy and bit-packed dropout masks, the measured stack lowers peak allocated memory by 12.4 GiB at every largest-batch shape; per-component memory shares await the queued ablation run.

### Zero-sync chunked head cross-entropy and CPU metadata

`halo/kernels/head_cross_entropy.py` computes chunked head projections, logit scaling, tanh softcap, cross-entropy loss, top-1 accuracy, and exact Shannon entropy in Triton without materializing full logits. In `halo/trainers/sft.py`, a single-GPU dataloader wrapper inspects each CPU batch before transfer and attaches two memos. One records whether `attention_mask` is all-attended, eliminating per-step `.all().item()` GPU syncs in `halo/models/attention/backend_setup.py`. The other stores compact indices of non-ignored completion targets so the head GEMMs skip masked prompt tokens.

### Optimizer pinned staging and single-GPU deferred clipping

`halo/optimizers/adamw_bf16.py` adds a pinned host-to-device staging ring and static launch caching with rollback guards, paired with single-GPU deferred gradient-norm clipping in `halo/trainers/sft.py`. One audit finding applies to `ba40636d0022`: `NonFiniteStepGuardMixin` supplies a device skip tensor on every step, so the static plan cache in `ba40636d0022` is bypassed on the measured path. The active optimizer changes in `ba40636d0022` are the pinned staging ring and single-GPU deferred clipping, whose separate speed shares have not yet been isolated. We fixed the static plan to accept the live skip tensor on the staged `opt-meta-wave3` branch described later in this writeup.

### Opt-in single-GPU prefix checkpointing relaxation

`halo/models/gradient_checkpointing_plan.py` and `halo/callbacks/gradient_checkpointing_plan.py` implement an opt-in prefix checkpointing planner enabled by `HALO_ADAPTIVE_SINGLE_GPU_GC=1`. It defaults to off and is documented in `agent-docs/reference/configuration-reference.md`. After measuring step 2 fully checkpointed, it scales the dynamic activation delta to `per_device_train_batch_size * max_length` and relaxes trailing layers within the device budget. Leading layers stay checkpointed so backward frees relaxed activations before prefix recomputation starts, and any multimodal batch restores full checkpointing immediately. At batch 1, relaxing trailing layers accounts for a large share of the gain while using spare VRAM headroom: 84.7 to 140.2 GiB at sequence length 8,192. At every largest-batch shape, peak memory still finishes 12.4 GiB below unmodified Halo at 153.5 vs 165.9 GiB.

### Recorded B200 runs across development waves

Two `compare.py run` sweeps and three 1-repeat `relaxed_repeats.py preview` runs are committed under `competition/artifacts/opt-meta/`. Each preview evaluated a different 5-shape subset, so preview geometric means are not directly comparable to the official 11-shape sweep.

| Run | Tool | Commit | Shapes & repeats | Raw or judged gain | Note on scope |
| --- | --- | --- | --- | ---: | --- |
| Wave 1 preview | `relaxed_repeats.py preview` | `ab55502a` | 5 shapes (`1k×1, 1k×32, 4k×1, 4k×8, 16k×1`), 1 rep | 1.7652x (raw) | Preview only, no noise band |
| Wave 2.5 preview | `relaxed_repeats.py preview` | `f41be3bd` | 5 shapes (`1k×1, 4k×1, 8k×1, 16k×1, 4k×8`), 1 rep | 2.1008x (raw) | Four batch-1 shapes; not comparable to 11-shape row |
| Official 3-repeat | `compare.py run` | `ba40636d` | All 11 unique shapes (12 labels), 3 reps | 1.8478x (PASS) | Locked manifest result in `submission.yaml` |
| Separate container | `compare.py run` | `ba40636d` | 6 shortest shapes (`1k×1`..`4k×8`), 3 reps | 1.9821x (partial) | Matches locked 6-shape subset (`1.9730x`) within 1.34% |
| Wave 3 preview | `relaxed_repeats.py preview` | `bf947590` | 5 shapes (`1k×1, 4k×1, 16k×1, 4k×8, 32k×1`), 1 rep | 1.9192x (raw) | Matched-5 locked geomean is 1.9034x (+0.83%, within 1.34% container spread) |

A no-`HALO_ADAPTIVE_SINGLE_GPU_GC` ablation and per-component breakdown are implemented in `competition/modal_bench/bench.py::ablation` and queued to run once Modal workspace `space-1` re-enables.

## Step-1 gradient norm diagnostic and open parity items

In the official 3-repeat `result.json` on `ba40636d`, all seven kit checks pass on every repeat, including `step1_loss`, `loss_band`, and `loss_mean`. However, head step-1 pre-clip gradient norm is higher than base at 8 of 11 shapes by +3.1% to +32.5%, up +0.7% at 1, and lower at 2. Five shapes cross the `max_grad_norm: 1.0` clipping threshold across all three repeats: `2048x16` drops from 1.500 base to 0.934 head, while four shapes rise above 1.0 (`4096x8` 0.949 to 1.063, `8192x1` 0.949 to 1.016, `16384x1` 0.973 to 1.289, and `32768x1` 0.973 to 1.203).

To inspect `2048x16` and `16384x1` on 1 NVIDIA B200 GPU, we ran a 30B 728-tensor step-1 gradient diagnostic on temporary container commit `bf947590`. That commit was built from the pre-commit Wave 3 working tree before `opt-meta-wave3` `c7bb2c19` and `21090693`, not `ba40636d`, and exact tree equivalence between `bf947590` and `c7bb2c19` was not archived. Verbatim stdout lines are committed in `competition/artifacts/opt-meta/parity_30b_wave3_diagnostic.log` and summarized in `competition/artifacts/opt-meta/parity_30b_summary.json`.

| Shape | Comparison | Loss (ref -> cand) | Step-1 grad norm | Active / total | Per-tensor cosine (min / p5 / median) |
| --- | --- | ---: | ---: | ---: | ---: |
| `2048x16` | Unmodified FA4 vs unmodified FA2 | 0.905404 -> 0.905305 | 1.5022 -> 0.9485 | 364 / 728 | -0.37483 / +0.00364 / 0.99869 |
| `2048x16` | Unmodified FA2 vs Wave 3 head (`bf947590`, `fa4_hits=104`) | 0.905305 -> 0.905515 | 0.9485 -> 0.9314 | 364 / 728 | +0.23726 / +0.44197 / 0.99871 |
| `2048x16` | Unmodified FA4 vs Wave 3 head (`bf947590`, `fa4_hits=104`) | 0.905404 -> 0.905515 | 1.5022 -> 0.9314 | 364 / 728 | -0.37540 / -0.05749 / 0.99815 |
| `16384x1` | Unmodified FA4 vs Wave 3 head (`bf947590`, `fa4_hits=0`) | 0.882558 -> 0.882909 | 0.9736 -> 1.2756 | 364 / 728 | -0.03342 / +0.16564 / 0.99042 |

What this diagnostic establishes and what remains open:

- At `2048x16`, switching unmodified stock Halo from FA4 to FA2 lowers step-1 gradient norm by 36.9% relative to FA4, from 1.5022 to 0.9485, and crosses the same 1.0 clip boundary. That matches Muse Glimmer's documented bf16 backend sensitivity in `agent-docs/models/muse-glimmer.md` under Known limits. Wave 3 head sits within 1.8% of unmodified FA2 at 0.9314 with median cosine 0.99871 and p5 cosine 0.442, but the log records `fa4_hits=104` on Wave 3's direct dense FA4 path absent from locked `ba40636d`. Because of that path difference and the missing FP32 anchor, the diagnostic does not directly validate `ba40636d` at `2048x16`.
- At `16384x1`, the log records `fa4_hits=0`, which rules out direct dense FA4 dispatch as the driver of the 0.9736 to 1.2756 shift. Interactive unlogged B200 spot checks not present in the committed 14-line log excerpt observed stock FA2 near 1.008 and CE-off head near 1.273, a 0.0026 aggregate shift that does not by itself isolate per-tensor or attention interactions. Full bisections across `HALO_FUSED_LORA_LINEAR=0`, `HALO_MUSE_GLIMMER_KERNELS=0`, and unpacked base GEMMs, an FP32 anchor covering all five clip crossings, and nonzero-`lora_B` multi-step update parity on the exact shipped SHA remain open until `space-1` re-enables.

## Platforms used

All GPU profiling, kernel verification, parity diagnostics, and reference benchmark runs executed on Modal inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Rather than running the image's pre-installed Halo 1.3.0 wheel, each container checked out `base_commit` plus the candidate commit cleanly, cached datasets and model weights on a Modal Volume v2, and recorded benchmark durations.

Standalone public Modal tooling lives under `competition/modal_bench/`:

- `competition/modal_bench/bench.py` defines a CPU-only cache warmer `prepare_cache_cpu` running `base_commit` data preparation plus `snapshot_download`, alongside separate Blackwell `run_bench_blackwell` and Hopper `run_bench_hopper` workers sharing `_execute_bench`. It includes the `human-docs/modal.md` legacy Image Builder fix for `aiohttp` and `typing_extensions`, resolves `--ref` to one commit SHA before fan-out, runs 11 read-only offline-HF sweep workers with zero concurrent Volume writes, captures uncapped `compare.py report` output, and exposes `::prepare`, `::cold_measure`, `::row`, `::sweep`, `::rerun`, and base-vs-head `::ablation`.
- `competition/modal_bench/ledger.py` rebuilds `competition/artifacts/opt-meta/modal_ledger.json` deterministically via `python3 -m competition.modal_bench.ledger rebuild --check` and verifies that `competition/demo/index.html` carries the identical ledger, using published Modal rates verified 2026-12-07: $7.4916/h B200, $4.9896/h H200, and $4.2912/h H100.
- `competition/modal_bench/app.py` defines a module-level CPU-only read-only FastAPI ASGI dashboard serving `competition/demo/index.html` and JSON APIs, plus auth-gated `POST /api/rerun` and `GET /api/rerun/{call_id}` routes pinned to `DEFAULT_REPO_URL` and `DEFAULT_MEASURED_SHA`, fixed-batch `ALLOWED_MEASURE_POINTS`, `max_containers=1`, and single-outstanding-job concurrency gating.
- `competition/modal_bench/test_modal_bench.py` verifies Modal 1.x image build-graph ordering, FastAPI routes and auth guards, fixed-batch allowlisting, and ledger determinism locally without Modal credentials.

Execution status: `bench.py::cold_measure` and `bench.py::rerun` executed live end-to-end on Modal Blackwell B200 across two distinct GPU UUIDs (`GPU-6ef0bf86-d73e-fe08-3685-6c88f64be25f` and `GPU-e938c87d-18a6-b43a-940b-2607c774c7d4`), with raw outputs committed in `modal_live_cold_measure_4096x1.json`, `modal_live_rerun_4096x1.json`, and `modal_live_calls.json`. The five historical benchmark sweeps below came from the earlier private development runner (`halo-opt-ref-bench`, `modal_ref_bench.py::run_b200_remote`). Optional 11-container `::sweep`, H200 `hopper-1.3.0`, `::ablation`, and live `modal deploy app.py` remain unexecuted due to shared workspace budget allocation.

### Auditable Modal compute ledger

Every row below is derived deterministically from committed JSON artifacts in `competition/artifacts/opt-meta/` via `python3 -m competition.modal_bench.ledger rebuild`. For historical `compare.py` runs, `Kit wall h` is `compare.py` process wall time, a lower bound on billed container time because it excludes startup and staging. For the two live `halo-opt-meta-bench` runs, full container wall time, GPU UUID, container ID, and UTC timestamps are recorded in `modal_live_calls.json`. Interactive profiling, parity, and test runs are omitted because no per-container billing export is committed here.

| Run ID | Runner / tool | Commit | Launches | Launch h | Kit wall h | Est. GPU USD ($7.4916/h) | Est. 8CPU+128GiB USD | Artifact |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `meta_official_r3` | `halo-opt-ref-bench` (`compare.py run`) | `ba40636d` | 98 | 3.410 h | 3.478 h | $26.05 | $30.92 | `result.json` |
| `meta_final_r3_separate_container` | `halo-opt-ref-bench` (`compare.py run`) | `ba40636d` | 56 | 1.767 h | 1.809 h | $13.55 | $16.08 | `replication_6pt_result.json` |
| `meta_wave1_preview5` | `halo-opt-ref-bench` (`preview`) | `ab55502a` | 24 | 0.788 h | 0.807 h | $6.05 | $7.18 | `wave1_preview5_result.json` |
| `meta_wave25_preview5` | `halo-opt-ref-bench` (`preview`) | `f41be3bd` | 12 | 0.387 h | 0.399 h | $2.99 | $3.55 | `wave25_preview5_result.json` |
| `meta_wave3_preview5` | `halo-opt-ref-bench` (`preview`) | `bf947590` | 12 | 0.369 h | 0.378 h | $2.83 | $3.36 | `wave3_preview5_result.json` |
| `opt_meta_cold_measure` (live) | `halo-opt-meta-bench` (`cold_measure`) | `ba40636d` | 1 | 0.115 h | 0.115 h (0.137 h cont.) | $1.02 | $1.22 | `modal_live_cold_measure_4096x1.json` |
| `opt_meta_judge_rerun` (live) | `halo-opt-meta-bench` (`rerun`) | `ba40636d` | 6 | 0.152 h | 0.167 h (0.167 h cont.) | $1.25 | $1.49 | `modal_live_rerun_4096x1.json` |
| **Committed artifact total** | **7 recorded B200 runs** | — | **209** | **6.987 h** | **7.153 h** | **$53.75** | **$63.80** | `modal_ledger.json` |

### Live standalone Modal verification across two distinct B200 GPUs

Running `competition/modal_bench/bench.py` live on Modal Blackwell B200 proved end-to-end execution across two distinct physical GPU UUIDs:

- **Cold-cache `run.command` (`GPU-6ef0bf86-d73e-fe08-3685-6c88f64be25f`, `modal_live_cold_measure_4096x1.json`):** Started with `hf_cache_was_empty: true` and an empty `REF_ROOT`. Downloading the 56 GB Muse Glimmer 30B checkpoint, preparing UltraChat data, compiling Triton kernels cold, and completing 25 steps on `4096x1` took **413.3 s (6.89 min)**, establishing **`run.minutes: 7`** in `competition/submission.yaml`. Sustained throughput reached 8,588.7 tokens/s/GPU at 99.53 GiB peak allocated memory ($1.02 GPU / $1.22 total).
- **Alternating base-vs-head judge rerun (`GPU-e938c87d-18a6-b43a-940b-2607c774c7d4`, `modal_live_rerun_4096x1.json`):** Executed 1 discarded warm-up launch per side plus 2 alternating measured pairs on `4096x1` from fresh `4a6c0a60` and `ba40636d` checkouts with separate scratch roots (`601.5 s` warm container wall, $1.25 GPU / $1.49 total). Base median reached 3,962.9 tokens/s (71.16 GiB) and head median reached 8,587.4 tokens/s (99.53 GiB), a **2.1669x** gain matching the official `4096x1` result (2.1844x) within 0.80%, with `digests_match: true`, `all_finite_loss: true`, and identical `batch_digests_sha256` (`b9797a680eb998c6...`).

### Separate-container B200 replication (6 shortest shapes)

Comparing the six shortest 3-repeat shapes (`1024x1` through `4096x8`) from a separate Modal B200 container in `replication_6pt_result.json` against the official single-container run in `result.json` on commit `ba40636d` shows every replicated speedup holds within 1.34%. The 6-shape geometric mean moves from 1.9730x to 1.9821x. Because the historical runner did not log hostnames or GPU UUIDs, these runs prove separate-container repeatability rather than distinct physical hosts.

| Shape | Official run speedup | Separate container speedup | Speedup delta | Official head (tok/s) | Separate container head (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1024x1` | 2.5176x | 2.5056x | 0.48% | 7,340.8 | 7,316.4 |
| `1024x32` | 1.6859x | 1.7062x | 1.21% | 6,917.4 | 7,008.2 |
| `2048x1` | 2.3000x | 2.2958x | 0.18% | 8,299.5 | 8,425.6 |
| `2048x16` | 1.6672x | 1.6895x | 1.34% | 6,828.3 | 6,923.9 |
| `4096x1` | 2.1844x | 2.1900x | 0.26% | 8,571.8 | 8,673.5 |
| `4096x8` | 1.6593x | 1.6698x | 0.63% | 6,728.5 | 6,812.4 |

### Disclosed Modal runner details and pending GPU jobs

Modal injects a fresh per-container GPU UUID into `NVIDIA_VISIBLE_DEVICES` on startup, which Halo's reference kit hashes into launch identity (`launching.py`). The historical development runner pinned `NVIDIA_VISIBLE_DEVICES=all` on GPU runs so resume worked across containers. In the standalone `competition/modal_bench/bench.py`, the runner queries and logs the real GPU UUID and hostname via `nvidia-smi` first, then pins `NVIDIA_VISIBLE_DEVICES=all` on `row` and `point` GPU containers so preempted runs can resume cleanly. Every manifest number in `competition/submission.yaml` comes strictly from the single-container `meta_official_r3` run (`result.json`), which completed in one 8-hour container without cross-container resume.

Remaining optional GPU jobs not yet run under the shared workspace budget: the 11-container `bench.py::sweep` estimated at 25 to 35 minutes wall clock, an H200 SM90 cross-GPU check on `hopper-1.3.0`, `bench.py::ablation` including no-`HALO_ADAPTIVE_SINGLE_GPU_GC`, and a full 3-repeat 12-point sweep of staged `opt-meta-wave3`. Branch `opt-meta` stays locked to its verified `ba40636d` code and official 1.8478x manifest.

## How to reproduce

Run on 1 NVIDIA B200 GPU inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`:

```bash
HALO_ADAPTIVE_SINGLE_GPU_GC=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Measured end-to-end on Modal B200 (`modal_live_cold_measure_4096x1.json`), a cold cache including the 56 GB model download and dataset preparation takes 413.3 s (6.89 min, `run.minutes: 7`). With a warm cache (`modal_live_rerun_4096x1.json`), both `4a6c0a604202` and `ba40636d0022` finish in 66 to 112 s per launch with separate scratch roots and identical `batch_digests_sha256`.

On Modal (verified live on B200 in 601.5 s warm / $1.25 GPU for 6 launches, or add 413.3 s / $1.02 GPU on a cold Volume):

```bash
modal run competition/modal_bench/bench.py::rerun \
  --repo https://github.com/Pranav-Karra-3301/halo.git \
  --ref opt-meta \
  --point 4096x1
```

To verify the ledger or inspect the local dashboard without Modal credentials, run `python3 -m competition.modal_bench.ledger rebuild --check`, start `uvicorn competition.modal_bench.app:web_app --port 8080`, or open `competition/demo/index.html` in any browser.

## Staged Wave 3 hardening on branch `opt-meta-wave3`

To keep `opt-meta` aligned with its locked 3-repeat manifest SHA `ba40636d`, post-Wave-2 refactoring and sub-layer `recompute_gu` code are isolated on private branch `opt-meta-wave3` (`dca2b1b9`, branched from `5e783137` with draft empty `result:` until measured). Exact-SHA GPU and CPU test suites on `dca2b1b9` passed on NVIDIA B200 (`competition/artifacts/opt-meta/wave3_dca2b1b9_gpu_cpu_tests.log`: 7/7 GPU kernel, bf16 PEFT, `recompute_gu`, packed `deepcopy`, and bit-exact 3-step `load_state_dict` resume checks plus 10/10 CPU checks).

A 1-repeat preview on temporary container commit `bf947590`, built from the pre-commit Wave 3 working tree before `c7bb2c19`, yielded 1.9192x raw across 5 shapes vs 1.9034x matched-5 on locked `ba40636d`, a +0.83% difference within the 1.34% separate-container spread:

- Long-sequence gains: `16384x1` rose from 7,207.6 to 7,727.6 tokens/s, +7.21%. `32768x1` rose from 6,182.9 to 6,518.3 tokens/s, +5.43%. `4096x8` rose from 6,728.5 to 7,008.1 tokens/s, +4.15%.
- Short-sequence regressions: `1024x1` dropped from 7,340.8 to 7,132.2 tokens/s, -2.84%. `4096x1` dropped from 8,571.8 to 8,508.1 tokens/s, -0.74%.
- Maintainability and bug fixes on `opt-meta-wave3` (`dca2b1b9`): live `AdamWBF16._static_plan` under `NonFiniteStepGuardMixin`, unified `GradientCheckpointingPlanCallback` with persisted crash-floor backoff and realistic `recompute_gu` backward workspace sizing, deferred clipping in `halo/trainers/parallelism/grad_clipping.py`, `put_on_device=False` guarded against `dispatch_batches=True`, one-shot single-doc stamp ownership, removal of the global `FLASH_ATTENTION_BWD_PACK_GQA` backward hook, `direct_mask` dropout=0 fallback and `adapter_names`/tensor `logits_to_keep` guards, `unapply_packed_muse_glimmer_projections` plus `_refresh_packed_group_after_load` post-hook for bit-exact bf16 `load_state_dict` resume, verified bf16-adapter GPU tests in `tests/gpu/kernels/test_muse_glimmer_optimizations.py` registered in `tests/gpu/manifest.py`, and updated docs.

Once `space-1` re-enables, we will fix the remaining Wave 3 test and dispatch items and apply our B200-microbenchmarked Wave 3.5 follow-ups. Those follow-ups include single-doc `cu_seq_lens_q` direct dense FA4 dispatch, coalesced bit-packed mask loads that cut 3-branch LoRA `dA` from 1.001 ms to 0.390 ms on B200, and scoped CUDA Graphs for short batch-1 shapes. We will then complete the 16k and 32k gradient bisection against an FP32 anchor and run the full 3-repeat 12-point B200 sweep before promoting to `opt-meta`.

## Third-party materials and limits

This submission builds on the `whitecircle/halo` competition branch (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`), Triton, PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate, FlashAttention 4, and Modal.

- Optimizations target single-GPU dense bf16/fp16 LoRA SFT, with family-specific fusion for Muse Glimmer text decoder layers.
- `HALO_ADAPTIVE_SINGLE_GPU_GC` defaults to off, applies only to single-GPU text-only runs without an explicit `gradient_checkpointing_plan`, and reverts to full checkpointing if multimodal keys appear. Relaxing prefix checkpointing raises batch-1 peak memory up to 154.7 GiB at `16384x1` while cutting largest-batch peak memory by 12.4 GiB.
- Multi-GPU FSDP2, DDP, TP, CP, PP, and evaluation runs fall back to stock Halo paths for fused head cross-entropy and adaptive checkpointing.
- Packed frozen base projections require bias-free frozen weights and zero attention dropout when attention `gate_proj` is adapted. On `ba40636d`, full-weight safetensors export requires unaliasing or `opt-meta-wave3`'s `unapply_packed_muse_glimmer_projections`.
- All official numbers come from 1 NVIDIA B200 over the 25-step reference row, supplemented by live standalone Modal `cold_measure` and `rerun` runs across two distinct B200 GPU UUIDs. No downstream task evaluation or multi-GPU sweep was run.
