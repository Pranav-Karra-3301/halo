# Submission

## Track
- Track: `opt-inkling` | Model: `thinkingmachines/Inkling-2-Mini` | Category: `sft-step-time` | Row: `inkling2-mini-sft-lora-1gpu` | Partner: `modal` | Lead: `@Pranav-Karra-3301` | Public fork branch: `Pranav-Karra-3301/halo` @ `opt-inkling-wave2`

## What changed and why
This submission accelerates Inkling-2-Mini LoRA SFT on one NVIDIA B200 GPU and cuts peak allocated GPU memory while passing every reference equivalence check of Halo's official kit. Every `halo/` and `tests/` file on this branch is byte-identical to measured Wave 2 commit `2caff3b52198a52878c2c2263340d87056f687b1`.

- **Batched FlexAttention and fused attention sinks** (`halo/models/attention/inkling2_relative_flex.py`, `halo/kernels/attention_sink.py`): batches unpadded CUDA rows over a broadcast `B=None` block mask with tuned forward tiles (`BLOCK_M=64, BLOCK_N=128`), separates single-batch and batched Dynamo caches, fixes padded `split(1)` autograd slicing, and merges attention sinks in one fp32 softmax Triton epilogue.
- **Fused attention residuals** (`halo/kernels/attention_residual.py`): Triton kernel directly over bf16 `block_states` and fp32 `partial_block_states`, saving only compact softmax statistics.
- **Frozen-head chunked softcapped cross-entropy** (`halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/trainers/sft.py`): activates automatically under `use_liger_kernel: true` on CUDA for frozen, bias-free unsharded plain `nn.Linear` heads, writing `dHidden` in-place without materializing `[B, S, 200k]` fp32 logits while logging exact `mean_token_accuracy` (without full-logit `entropy`).
- **Fused MoE and decoder kernels** (`halo/kernels/{fused_glu,grouped_mm,short_convolution,l2_clip,inkling2_gates}.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/models/families/inkling2.py`): fuses softcapped SwiGLU, token-major K=4 short convolutions, L2-clip/RMSNorm BHLD transposes, gates, RMSNorm casts, and mixed-precision adds while skipping unnecessary frozen-expert backward saves.

### Sensitive paths modified

Participant approval: `@Pranav-Karra-3301`, 2026-12-06.
1. `halo/trainers/sft.py`: dispatches frozen-head chunked CE; blast radius is Liger SFT runs with frozen, bias-free unsharded plain `nn.Linear` heads.
2. `halo/kernels/fused_glu.py`: adds `GluCombine.softcapped_silu` for Inkling 2 and two runtime softcap parameters to the Triton GLU kernel signature, bypassed under `HALO_FUSED_GLU=0`; behavioral blast radius is Inkling 2 MoE layers only.
3. `halo/distributed/expert_parallel/families/inkling2.py`: routes `EPInkling2MoELayer` to `GluCombine.softcapped_silu`; blast radius is Inkling 2 EP layers only.

## Result
1× NVIDIA B200, seed 42, 25 steps, 3 interleaved repeats per side, base `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, measured head `2caff3b52198a52878c2c2263340d87056f687b1`: **`3519.0` to `7903.9` tokens/s/GPU (`2.2461×`, `+124.61%`)**, 9/9 fitting points outside noise, all 7 checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak GiB (base/head) |
|---|---:|---:|---:|
| seq 1k, batch 1 / max (16) | 2212.2 / 3652.4 | 3384.3 / 10726.8 | 53.6/50.8 ; 119.1/72.7 |
| seq 2k, batch 1 / max (12) | 3365.1 / 3816.2 | 6253.8 / 10595.0 | 58.0/52.3 ; 154.1/84.5 |
| seq 4k, batch 1 / max (7) | 3787.2 / 3922.0 | 8070.2 / 10026.3 | 66.7/55.4 ; 171.5/90.3 |
| seq 8k, batch 1 / max (3) | 3831.4 / 3874.0 | 8518.6 / 9222.2 | 84.2/61.0 ; 154.1/84.5 |
| seq 16k, batch 1 / max (1) | 3617.4 / 3617.4 | 7873.8 / 7873.8 | 119.1/72.7 ; 119.1/72.7 |
| seq 32k, batch 1 / max (1) | does not fit on base | 6427.1 | -/96.2 ; -/96.2 |

## How to reproduce
```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```
Needs 1 B200 GPU. Cold duration from an empty scratch root and Hugging Face cache is unmeasured, so `run.minutes` stays empty in `competition/submission.yaml`. Warm cached `measure` took 135.8s on base and 88.7s on head `2caff3b5` with identical `batch_digests_sha256`. Artifacts live in `competition/artifacts/opt-inkling/result.json`, `report.txt`, and `wave2_launch_logs.tar.xz` (all 87 Wave 2 launch logs and 78 recordings).

## What it builds on
Nothing beyond Halo (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`) and the PyTorch FlexAttention, Triton, and Liger libraries in the Halo image.

## Limits
Frozen-head SFT chunked CE applies on CUDA under `use_liger_kernel: true` with a frozen bias-free plain `nn.Linear` head; ineligible setups fall back unchanged. Batched `B=None` FlexAttention targets unpadded CUDA batches sharing a `[1, seq]` `position_ids` row; padded batches use `split(1)` and KV-cache decode uses eager attention. Multi-node or released Inkling-2-Small EP4/EP8 throughput was not benchmarked on this single-GPU row.

## Platforms used
Modal via `competition/modal_bench.py` and `halo-runs` Volume v2: official 3-repeat B200 sweep, warm `run.command` verification, CPU16 data preparation, and prior profiling/EP tests (~$85.09 modeled across the full `opt-inkling` campaign at 2026-12-07 list rates, well within Modal's $200 credit).

## Acknowledgment
- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
