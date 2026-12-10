# Submission

## Track
`opt-inkling` | `thinkingmachines/Inkling-2-Mini` | `sft-step-time` | `inkling2-mini-sft-lora-1gpu` | partner: `modal` | lead: `@Pranav-Karra-3301` | public fork branch: `Pranav-Karra-3301/halo` @ `opt-inkling` (pending participant push)

## What changed and why
Accelerates Inkling-2-Mini LoRA SFT on one B200 GPU while preserving Halo's BF16/fp32-accumulated training math and passing all 7 official `compare.py` checks on commit `023238e9`:
- **Factorized Triton attention & Near+Far FA4** (`halo/kernels/{inkling2_rel_attn,attention_sink}.py`, `halo/models/attention/`): persistent zero-atomic rank-16 Triton FlashAttention eliminates `[B, H, Q, 1024]` HBM bias materialization (fused sinks, token-major output, `H_Q`-parallel `BLOCK_N=128` dK/dV backward, capture-safe scratch); splits SM100+ non-deterministic full layers (`head_dim` `{64, 128}`) into Near Triton + Far FA4.
- **Two-tier adaptive 1-GPU GC & paired CUDA Graphs** (`halo/models/{gradient_checkpointing_plan,backbone_graph}.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/trainers/sft.py`): resolves `full`/`moe_only`/`none` schedules across looped passes within an 88% VRAM budget (with OOM backoff), stamps CPU batch metadata, and captures paired fwd+bwd CUDA Graphs on uncheckpointed static-shape backbones with PEFT/hook/determinism/balancing guards.
- **Aligned frozen-head chunked CE** (`halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/`, `halo/trainers/{sft,hidden_state_forward}.py`): compacts ignored tokens, caches a 16-aligned padded weight (`200058->200064`) for SM100 tcgen05 GEMMs, writes `dHidden` in-place (`exp2`/`BLOCK_V=8192`) without `[B, S, 200k]` fp32 logits, respects opt-outs, and logs shifted-logit entropy.
- **Packed projections & fused decoder/MoE kernels** (`halo/models/{lora_fast_linear,families/inkling2*}.py`, `halo/checkpoint/atomic.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/`): slice-aliased packed projections with `addmm_` LoRA (safetensors shared-storage deduplication), inline-`extra_block` attention residuals, softcapped SwiGLU, 2D L2-clip/RMSNorm BHLD transposes, 2-pass `BLOCK_H=512` message gates, K=4 short convs, token-centric MoE scatter/unpermute, and TF32 fused sigmoid top-k routing.

Sensitive paths modified (`@Pranav-Karra-3301`, 2026-12-06): `halo/trainers/{sft,hidden_state_forward}.py`, `halo/kernels/{fused_glu,moe_permute}.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

## Result
1× B200, seed 42, 25 steps, 3 interleaved repeats/side, base `4a6c0a604202` vs `023238e97b57`: **`3481.1 -> 12114.9` tokens/s/GPU (`3.4802×`, `+248.02%`)**, 9/9 outside noise, 7/7 checks PASS (`loss_mean` `-0.305%` to `+0.330%` vs `±0.500%`). Pure FP32 and 1-ULP locked-routing audits (`studies/inkling_w6a_fp32_gradient_audit.txt`) confirm zero backward bugs (unmodified base Pure FP32 vs BF16 on `1k×1` moves step-1 `grad_norm` `0.5314 -> 0.7890`, `16.96%` MoE route flips across 48 looped calls).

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
Cold zero-cache B200 run: `128.94 s` (`2.15 min`, `run.minutes: 2.2`, `11,900.0` tok/s, `84.5` GiB) vs base warm `81.71 s` (`3,798.1` tok/s), identical `batch_digests_sha256` (`studies/inkling_w6a_cold_measure_receipt.txt`). Artifacts: `competition/artifacts/opt-inkling/{result.json,report.txt,wave6a_launch_logs.tar.xz,studies/*}`.

## Builds on & limits
Built solely on Halo (`4a6c0a604202`) and PyTorch, FlexAttention, Triton, FA4, and Liger in the Halo image. Fast paths apply to eligible 1-GPU CUDA BF16/FP16 SFT runs and fall back unchanged otherwise; multi-node and Inkling-2-Small EP4/EP8 were not benchmarked here.

## Platforms used
Modal (`competition/modal_bench.py`, `halo-runs` Volume v2): `~16.9 B200-h + 2.8 CPU16-h` (`~$160` modeled across Wave 1–6A on `space-1` plus `$22.51` CPU16 prep + 145.1 min official 3-repeat sweep on `pranavkarra001` `credits`, not yet CSV-reconciled).

## Acknowledgment
- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
