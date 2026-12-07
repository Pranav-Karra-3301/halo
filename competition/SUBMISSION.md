# Submission

## Track
- Track: `opt-inkling` | Model: `thinkingmachines/Inkling-2-Mini` | Category: `sft-step-time` | Row: `inkling2-mini-sft-lora-1gpu` | Partner: `modal` | Lead: `@Pranav-Karra-3301` | Public fork branch: `Pranav-Karra-3301/halo` @ `opt-inkling` (pending final sweep and participant push)

## What changed and why
This submission accelerates Inkling-2-Mini LoRA SFT on one B200 GPU and cuts peak allocated GPU memory while preserving Halo's reference equivalence checks on Wave 2 (`2caff3b5`). The verified 3-repeat table below measures Wave 2 (`2caff3b5`); the branch carries Wave 3.4 code commit `34138a5d`, awaiting 3-repeat re-measurement once Modal workspace `space-1` re-enables.
- **Batched FlexAttention, Near+Far FA4, and 1D-grid sinks** (`halo/models/attention/inkling2_relative_flex.py`, `fa4_entry_points.py`, `layout.py`, `tensor_memo.py`, `selection.py`, `halo/kernels/attention_sink.py`): batches unpadded CUDA rows over a broadcast `B=None` block mask with contiguous relative logits, splits SM100+ non-deterministic full-attention rows with `head_dim` in `{64, 128}` and `length > rel_extent` into Near Flex + Far FA4 wired to `selection.flash_attention_deterministic` via `configure_fa4_determinism_check`, merges with sinks in one fp32 softmax epilogue on a 1D launch grid with no grid-Y cap, consolidates all `position_ids` caches in `cached_on_tensor` with mutation and `torch.is_inference_mode_enabled()` guards, and warms Inkling kernels at single-rank `DistributedSFTTrainer.__init__`.
- **Fused attention residuals** (`halo/kernels/attention_residual.py`): 1D Triton kernel directly over bf16 `block_states` and fp32 `partial_block_states`, saving only compact softmax statistics.
- **Frozen-head chunked CE with entropy** (`halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/trainers/sft.py`, `halo/trainers/hidden_state_forward.py`): activates automatically under `use_liger_kernel: true` on CUDA for frozen, bias-free plain `nn.Linear` heads (honoring user `liger_kernel_config.fused_linear_cross_entropy: false` before applier filtering), compacts ignored targets before 200k GEMMs, rejects non-`torch.long` targets, writes `dHidden` in-place without `[B, S, 200k]` fp32 logits, preserves bf16 autocast casting while rejecting fp16 autocast via shared `supports_frozen_head_ce_operands`, propagates non-target `NaN`s alongside leading `-inf` tile safety, and logs both `mean_token_accuracy` and shifted-logit `entropy`.
- **Fused MoE and decoder kernels** (`halo/kernels/{fused_glu,grouped_mm,short_convolution,l2_clip,inkling2_gates}.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/models/families/inkling2.py`): fuses softcapped SwiGLU, unpacked and packed token-major K=4 convolutions (with `torch.where` packed fallbacks isolating forward outputs), L2-clip/RMSNorm BHLD transposes, gates, RMSNorm casts, and mixed-precision adds while skipping frozen backward saves.

### Sensitive paths modified

Participant approval: `@Pranav-Karra-3301`, 2026-12-06.
1. `halo/trainers/sft.py`: dispatches frozen-head chunked CE (honoring user `liger_kernel_config.fused_linear_cross_entropy=false`), deduplicates activation/miss logging, and warms Inkling CUDA kernels at init on single-rank SFT runs; blast radius is single-rank Inkling SFT init and Liger SFT runs with frozen, bias-free plain `nn.Linear` heads.
2. `halo/trainers/hidden_state_forward.py`: extracts `_chunked_forward_redirection` into public `forward_redirection(trainer)` shared with `sft.py`; blast radius is trainers using TRL forward redirection, with no behavioral change.
3. `halo/kernels/fused_glu.py`: adds `GluCombine.softcapped_silu` for Inkling 2 and two runtime softcap parameters to the Triton GLU kernel signature, covered by warm-up and bypassed under `HALO_FUSED_GLU=0`; behavioral blast radius is Inkling 2 MoE layers only.
4. `halo/distributed/expert_parallel/families/inkling2.py`: routes `EPInkling2MoELayer` to `GluCombine.softcapped_silu`; blast radius is Inkling 2 EP layers only.

## Result
1× NVIDIA B200, seed 42, 25 steps, 3 interleaved repeats per side, base `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, measured Wave 2 head `2caff3b52198a52878c2c2263340d87056f687b1`; Wave 3.4 code commit `34138a5d` awaits re-measurement after `space-1` re-enablement: **`3519.0` to `7903.9` tokens/s/GPU (`2.2461×`, `+124.61%`)**, 9/9 fitting points outside noise, all 7 checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).

| Point | Base (tok/s/GPU) | Wave 2 Head (tok/s/GPU) | Peak GiB (base/head) |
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
Needs 1 B200 GPU. Cold duration from an empty scratch root and Hugging Face cache is not yet measured, so `run.minutes` is left empty in `competition/submission.yaml`; warm cached `measure` took 135.8s base and 88.7s head on `2caff3b5` with identical `batch_digests_sha256`, and re-verification on `34138a5d` awaits `space-1`. Artifacts: `competition/artifacts/opt-inkling/result.json`, `report.txt`, `wave2_launch_logs.tar.xz` for all 87 Wave 2 launch logs, and `studies/*` including `inkling_w3_proof_1k_output.txt`.

## What it builds on
Nothing beyond Halo (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`) and the PyTorch FlexAttention, Triton, FA4 (`flash_attn.cute`), and Liger libraries in the Halo image.

## Limits
Frozen-head SFT chunked CE requires CUDA under `use_liger_kernel: true` with a frozen bias-free plain `nn.Linear` head (bf16/fp32, `torch.long` targets, no hooks/DTensor/fp16 autocast/TP/PP/aux-loss/multimodal/`return_dict=False`/falsy `config.use_return_dict`/logits-reading losses); ineligible runs and `liger_kernel_config.fused_linear_cross_entropy: false` fall back unchanged. Near+Far FA4 requires Blackwell SM100+ CUDA, non-deterministic mode, `head_dim` in `{64, 128}`, bf16/fp16, `length > rel_extent`, and unpadded single-document `[1, seq]` `position_ids`. Released Inkling-2-Small EP4/EP8 throughput was not benchmarked on this single-GPU row; `test_lazy_load_inkling2_frozen.py` covers synthetic EP2 fixtures only. Wave 3.4 code commit `34138a5d` awaits GPU `test-fanout` and 3-repeat `compare.py` sweep once `space-1` re-enables.

## Platforms used
Modal via `competition/modal_bench.py` and `halo-runs` Volume v2: `~6.70 B200-h + 1.62 CPU16-h`, `~$64.12` modeled at 2026-12-07 published list rates. That covers `$40.91` measured across sweeps and studies plus `$23.22` estimated across prior profiling, EP=2/ETP=2, and CPU16 runs, excluding image pull and cold-start overhead and not yet CSV-reconciled, within Modal's `$200` credit.

## Acknowledgment
- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
