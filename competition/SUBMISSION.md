# Submission

## Track
`opt-inkling` | `thinkingmachines/Inkling-2-Mini` | `sft-step-time` | `inkling2-mini-sft-lora-1gpu` | partner: `modal` | lead: `@Pranav-Karra-3301` | public fork: `Pranav-Karra-3301/halo` @ `opt-inkling` (pending push)

## What changed and why
Accelerates Inkling-2-Mini LoRA SFT on one B200 GPU (`023238e9`, 7/7 `compare.py` checks):
- **Factorized Triton attention & Near+Far FA4** (`halo/kernels/{inkling2_rel_attn,attention_sink}.py`, `halo/models/attention/`): zero-atomic rank-16 Triton FlashAttention drops `[B, H, Q, 1024]` bias materialization (fused sinks, `H_Q`-parallel `BLOCK_N=128` bwd); SM100+ full layers (`head_dim` `{64, 128}`) split Near Triton + Far FA4.
- **Two-tier adaptive 1-GPU GC & paired CUDA Graphs** (`halo/models/{gradient_checkpointing_plan,backbone_graph}.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/trainers/sft.py`): picks `full`/`moe_only`/`none` schedules within an 88% VRAM target, stamps CPU batch metadata, and captures paired fwd+bwd CUDA Graphs on static-shape backbones.
- **Aligned frozen-head chunked CE** (`halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/`, `halo/trainers/{sft,hidden_state_forward}.py`): compacts ignored tokens, caches a 16-aligned padded weight (`200058->200064`) for SM100 tcgen05 GEMMs, writes `dHidden` in-place (`exp2`/`BLOCK_V=8192`), and logs shifted-logit entropy.
- **Packed projections & fused decoder/MoE kernels** (`halo/models/{lora_fast_linear,families/inkling2*}.py`, `halo/checkpoint/atomic.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/`): packed projections with `addmm_` LoRA (safetensors shared-storage clone), inline-`extra_block` residuals, softcapped SwiGLU, 2D L2-clip/RMSNorm transposes, 2-pass message gates, K=4 convs, token-centric MoE scatter/unpermute, and TF32 fused top-k routing.

Sensitive paths (`@Pranav-Karra-3301`, 2026-12-06): `halo/trainers/{sft,hidden_state_forward}.py`, `halo/kernels/{fused_glu,moe_permute}.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

## Result
1× B200, seed 42, 25 steps, 3 interleaved repeats/side, `4a6c0a604202` vs `023238e97b57`: **`3481.1 -> 12114.9` tokens/s/GPU (`3.4802×`, `+248.02%`)**, 9/9 outside noise, 7/7 checks PASS (`loss_mean` `-0.305%` to `+0.330%` vs `±0.500%`). No backward bug found in four independent audits (`studies/inkling_w6a_fp32_gradient_audit.txt`, `studies/inkling_w6a_head_1ulp_control{.py,_output.txt}`): locked-routing runs (bypassing fused router) match base at global cosine `0.9974` (Flex) / `0.9584` (factorized); base Pure FP32 vs BF16 on `1k×1` moves `grad_norm` `0.5314 -> 0.7890` (`16.96%` flips); 3/3 1-ULP (`0.2%`) L00-attn noise seeds with all 96 fused-router calls active drop head `grad_norm` `0.4822 -> 0.1971`/`0.2020`/`0.2047` on `4k×7` (base `0.1992`) and `0.4617 -> 0.2327`/`0.2281`/`0.2345` on `2k×12` (base `0.2251`).

| Point | Base (tok/s) | Head (tok/s) | Peak GiB (base/head) |
|---|---:|---:|---:|
| 1k×1 / max(16) | 2079.0 / 3633.9 | 5909.2 / 16588.8 | 53.6/59.1; 119.1/154.2 |
| 2k×1 / max(12) | 3363.6 / 3795.6 | 9107.6 / 14658.3 | 58.0/67.4; 154.1/154.8 |
| 4k×1 / max(7) | 3775.0 / 3900.7 | 11975.0 / 13678.4 | 66.7/84.5; 171.5/154.2 |
| 8k×1 / max(3) | 3814.5 / 3850.5 | 13908.9 / 13669.2 | 84.2/117.9; 154.1/153.0 |
| 16k×1 / max(1) | 3598.6 / 3598.6 | 13794.1 / 13794.1 | 119.1/154.6; 119.1/154.6 |
| 32k×1 / max(1) | OOM | 12285.2 / 12285.2 | -/153.4; -/153.4 |

## How to reproduce
```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```
Cold zero-cache B200 run: `128.94 s` (`2.15 min`, `run.minutes: 2.2`, `11,900.0` tok/s, `84.5` GiB) vs warm base `81.71 s` (`3,798.1` tok/s), identical `batch_digests_sha256` (`studies/inkling_w6a_cold_measure_receipt.txt`). Artifacts: `competition/artifacts/opt-inkling/{result.json,report.txt,wave6a_launch_logs.tar.xz,studies/*}`.

## Builds on & limits
Built solely on Halo (`4a6c0a604202`) and image packages (PyTorch, FlexAttention, Triton, FA4, Liger). Adaptive 1-GPU GC relaxes `gradient_checkpointing: true` toward 88% VRAM after step 2 even with `gradient_checkpointing_plan=off` (honoring `every_n_layers`). Non-measured caveats (manifest `limitations`): OOM-retry inside `except` (no RNG/metric restore); graph replay skips later nested hooks; metadata guard keys on `input_ids`; shared per-device attention scratch across streams; non-bit-reproducible at `>=2k`; multi-node and Inkling-2-Small EP4/EP8 unbenchmarked.

## Platforms used
Modal (`competition/modal_bench.py`, `halo-runs` Volume v2): `~17.0 B200-h + 2.8 CPU16-h` (`~$161` modeled across Wave 1–6A on `space-1` plus `$23.37` on `credits` including 145.1 min official sweep and 5.6 min 1-ULP control, not CSV-reconciled).

## Acknowledgment
- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
