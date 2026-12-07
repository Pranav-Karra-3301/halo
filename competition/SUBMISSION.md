# Submission

## Track
- Track: `opt-inkling` | Model: `thinkingmachines/Inkling-2-Mini` | Category: `sft-step-time` | Row: `inkling2-mini-sft-lora-1gpu` | Partner: `modal` | Lead: `@Pranav-Karra-3301` | Branch: `opt-inkling`

## What changed and why
This submission speeds up Inkling-2-Mini LoRA SFT on one B200 GPU and cuts peak allocated GPU memory while passing all seven reference equivalence checks.
- **Batched FlexAttention and sink epilogue** (`halo/models/attention/inkling2_relative_flex.py`, `halo/kernels/attention_sink.py`): runs unpadded CUDA batches through one batched `B=None` FlexAttention launch with `64x128` tiles, separate single/batched Dynamo caches, `split(1)` padded fallback, and a fused Triton attention-sink scaling and transpose kernel.
- **Fused attention residuals** (`halo/kernels/attention_residual.py`): replaces eager fp32 stacks and batched matmuls with a register-spill-free 1D Triton kernel directly over bf16 `block_states` and fp32 `partial_block_states`.
- **Frozen-head chunked CE** (`halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/trainers/sft.py`): opt-in `DistributedSFTTrainer` path writes `dHidden` in-place without `[B, S, 200k]` fp32 logits, logging `mean_token_accuracy` without `entropy` like Halo's other Liger FLCE families.
- **Fused MoE and decoder kernels** (`halo/kernels/{fused_glu,grouped_mm,short_convolution,l2_clip,inkling2_gates}.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/models/families/inkling2.py`): fuses softcapped SwiGLU, token-major K=4 convolutions, L2-clip/RMSNorm BHLD transposes, gates, RMSNorm casts, and mixed-precision adds while skipping frozen backward saves.

## Result
1× NVIDIA B200, seed 42, 25 steps, 3 interleaved repeats per side, base `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, measured head `2caff3b52198a52878c2c2263340d87056f687b1`: **`3519.0` to `7903.9` tokens/s/GPU (`2.2461×`, `+124.61%`)**, 9/9 fitting points outside noise, all 7 checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Peak GiB (base/head) |
|---|---:|---:|---:|
| seq 1k, batch 1 / max (16) | 2212.2 / 3652.4 | 3384.3 / 10726.8 | 53.6/50.8 ; 119.1/72.7 |
| seq 2k, batch 1 / max (12) | 3365.1 / 3816.2 | 6253.8 / 10595.0 | 58.0/52.3 ; 154.1/84.5 |
| seq 4k, batch 1 / max (7) | 3787.2 / 3922.0 | 8070.2 / 10026.3 | 66.7/55.4 ; 171.5/90.3 |
| seq 8k, batch 1 / max (3) | 3831.4 / 3874.0 | 8518.6 / 9222.2 | 84.2/61.0 ; 154.1/84.5 |
| seq 16k, batch 1 / max (1) | 3617.4 / 3617.4 | 7873.8 / 7873.8 | 119.1/72.7 ; 119.1/72.7 |
| seq 32k, batch 1 / max (1) | does not fit on base | fits on head | -/96.2 ; -/96.2 |

## How to reproduce
```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```
Needs 1 B200 GPU; estimated 5 minutes from an empty scratch root and Hugging Face cache (warm cached `measure`: 135.8s base, 88.7s head, identical `batch_digests_sha256`). Artifacts: `competition/artifacts/opt-inkling/result.json` and `competition/artifacts/opt-inkling/report.txt`.

## What it builds on
Nothing beyond Halo (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`) and the PyTorch FlexAttention, Triton, and Liger libraries in the Halo image.

## Limits
Frozen-head SFT chunked CE requires CUDA with a frozen bias-free plain `nn.Linear` head (bf16/fp32, no hooks/DTensor/fp16/TP/PP/aux-loss); other setups fall back unchanged. Batched `B=None` FlexAttention targets unpadded CUDA batches sharing one `[1, seq]` `position_ids` row; padded batches use `split(1)` and KV-cache decode uses eager attention. Inkling-2-Small EP4/EP8 throughput was not benchmarked on this single-GPU row, though EP=2/ETP=2 parity tests and `M_PAD=16` residual warm-up are covered.

## Platforms used
Modal: one B200 GPU ran the official 3-repeat benchmark, profiling, single-GPU tests, and `run.command` verification; CPU16 and 2× B200 containers ran dataset preparation, `ruff`/CPU tests, and EP=2/ETP=2 parity tests.

## Acknowledgment
- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
