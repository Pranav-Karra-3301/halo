# Submission

## Track
- Track: `opt-inkling` | Model: `thinkingmachines/Inkling-2-Mini` | Category: `sft-step-time` | Row: `inkling2-mini-sft-lora-1gpu` | Partner: `modal` | Lead: `@Pranav-Karra-3301` | Public fork branch: `Pranav-Karra-3301/halo` @ `opt-inkling` (pending final sweep and participant push)

## What changed and why
This submission accelerates Inkling-2-Mini LoRA SFT on one B200 GPU and cuts peak allocated GPU memory while preserving Halo's reference equivalence checks on Wave 2 (`2caff3b5`). The verified 3-repeat table below measures Wave 2 (`2caff3b5`). The branch now carries Wave 5A code commit `b67da49c` (CPU/GPU fp64-oracle parity verified on Modal B200 plus 1-repeat previews archived under `studies/`), awaiting a full 3-repeat `compare.py` sweep.
- **Batched FlexAttention, Near+Far FA4, and 1D-grid sinks** (`halo/models/attention/inkling2_relative_flex.py`, `fa4_entry_points.py`, `layout.py`, `tensor_memo.py`, `selection.py`, `halo/kernels/attention_sink.py`): batches unpadded CUDA rows over a broadcast `B=None` block mask with contiguous relative logits, splits SM100+ non-deterministic full-attention rows with `head_dim` in `{64, 128}` and `length > rel_extent` into Near Flex + Far FA4 wired to `selection.flash_attention_deterministic` via `register_fa4_determinism_check`, merges with sinks in one fp32 softmax epilogue on a 1D launch grid with no grid-Y cap, and consolidates all `position_ids` caches in `cached_on_tensor` with mutation and `torch.is_inference_mode_enabled()` guards.
- **Fused attention residuals** (`halo/kernels/attention_residual.py`): 1D Triton kernel directly over bf16 `block_states` and fp32 `partial_block_states`, saving only compact softmax statistics.
- **Frozen-head chunked CE with entropy** (`halo/kernels/frozen_head_loss.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/dispatch.py`, `halo/trainers/sft.py`, `halo/trainers/hidden_state_forward.py`): activates automatically under `use_liger_kernel: true` on CUDA for frozen, bias-free plain `nn.Linear` heads (preserving explicit user `liger_kernel_config.fused_linear_cross_entropy: false` in `dispatch.py`), validates `torch.long` targets before either fused path, compacts ignored targets before 200k GEMMs, writes `dHidden` in-place without `[B, S, 200k]` fp32 logits, preserves bf16 autocast casting while rejecting fp16 autocast, matches `F.cross_entropy` on non-target `NaN`s and wholly `-inf` rows alongside leading `-inf` tile safety, and logs both `mean_token_accuracy` and shifted-logit `entropy`.
- **Fused MoE and decoder kernels** (`halo/kernels/{fused_glu,grouped_mm,short_convolution,l2_clip,inkling2_gates,moe_permute,router_topk}.py`, `halo/distributed/expert_parallel/families/inkling2.py`, `halo/models/families/inkling2.py`): fuses softcapped SwiGLU, unpacked and packed token-major K=4 convolutions (with row-strided zero-copy input and `torch.where` packed fallbacks), L2-clip/RMSNorm BHLD transposes, single and 3-way QKV message gates + RMSNorm + cast (recomputing gate activations from rank-64 `z`), token-centric `MoEWeightedUnpermute` backward, TF32 fused sigmoid top-k router, and mixed-precision adds while skipping frozen backward saves.
- **Factorized rank-`d_rel` Triton FlashAttention, packed frozen projections, fast `addmm_` LoRA, two-tier adaptive 1-GPU GC, and paired CUDA Graph backbone** (`halo/kernels/{inkling2_rel_attn,lora_linear}.py`, `halo/models/{lora_fast_linear,backbone_graph,gradient_checkpointing_plan}.py`, `halo/models/families/inkling2_packing.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/trainers/sft.py`): replaces materialized `[B, H, Q, W]` relative-position logits on unpadded single-document CUDA rows with a persistent zero-atomic Triton FlashAttention kernel fusing rank-16 relative bias, query sinks, and token-major output (plus `grad_lse` for Near+Far FA4 splits, `HALO_FACTORIZED_REL_ATTN`); packs frozen shared-input attention/dynamic-KV/message-gate projections by slice aliasing with `addmm_` LoRA epilogues; profiles step 2 full vs MLP activations across looped passes to resolve a two-tier `full` / `moe_only` / `none` checkpointing schedule within an 88% single-GPU VRAM budget with OOM backoff (`HALO_ADAPTIVE_SINGLE_GPU_GC`); extracts CPU-side batch metadata to eliminate host syncs; and captures paired forward+backward CUDA Graphs for uncheckpointed static-shape text backbones (`HALO_CUDA_GRAPH_BACKBONE`).

### Sensitive paths modified

Participant approval: `@Pranav-Karra-3301`, 2026-12-06.
1. `halo/trainers/sft.py`: dispatches frozen-head chunked CE, single-GPU CPU batch metadata extraction, packed/fast LoRA setup, loop-aware adaptive 1-GPU GC, and paired CUDA Graph backbone replay; guarded to single-GPU plain CUDA SFT runs with eager fallbacks.
2. `halo/trainers/hidden_state_forward.py`: extracts `_chunked_forward_redirection` into public `forward_redirection(trainer)` shared with `sft.py`; blast radius is trainers using TRL forward redirection, with no behavioral change.
3. `halo/kernels/fused_glu.py`: adds `GluCombine.softcapped_silu` for Inkling 2 and two runtime softcap parameters to the Triton GLU kernel signature, covered by warm-up and bypassed under `HALO_FUSED_GLU=0`; behavioral blast radius is Inkling 2 MoE layers only.
4. `halo/distributed/expert_parallel/families/inkling2.py`: routes `EPInkling2MoELayer` to `GluCombine.softcapped_silu` and `fused_sigmoid_topk_router`; blast radius is Inkling 2 EP layers only.
5. `halo/kernels/moe_permute.py`: switches CUDA `MoEWeightedUnpermute` backward to token-centric `inv_map` traversal (reading `grad_out` once per token while keeping CPU fallback unchanged).

## Result
1× NVIDIA B200, seed 42, 25 steps, 3 interleaved repeats per side, base `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, measured Wave 2 head `2caff3b52198a52878c2c2263340d87056f687b1`; Wave 5A code commit `b67da49c` awaits a full 3-repeat `compare.py` sweep: **`3519.0` to `7903.9` tokens/s/GPU (`2.2461×`, `+124.61%`)**, 9/9 fitting points outside noise, all 7 checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).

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
Needs 1 B200 GPU. Cold duration from an empty scratch root and Hugging Face cache is not yet measured, so `run.minutes` is left empty in `competition/submission.yaml`; warm cached `measure` took 135.8s base and 88.7s head on `2caff3b5` with identical `batch_digests_sha256`. Artifacts: `competition/artifacts/opt-inkling/result.json`, `report.txt`, `wave2_launch_logs.tar.xz` for all 87 Wave 2 launch logs and 78 recordings, and `studies/*` including `inkling_w4_1_preview_*` and `inkling_w5a_preview_{result.json,report.txt,*_head_recording.json}`.

## What it builds on
Nothing beyond Halo (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`) and the PyTorch FlexAttention, Triton, FA4 (`flash_attn.cute`), and Liger libraries in the Halo image.

## Limits
Frozen-head SFT chunked CE requires CUDA under `use_liger_kernel: true` with a frozen bias-free plain `nn.Linear` head (bf16/fp32, `torch.long` targets, no hooks/DTensor/fp16 autocast/TP/PP/aux-loss/multimodal/`return_dict=False`/falsy `config.use_return_dict`/logits-reading losses); ineligible runs and `liger_kernel_config.fused_linear_cross_entropy: false` fall back unchanged. Factorized rank-`d_rel` Triton FlashAttention requires unpadded single-document CUDA bf16/fp16 rows (`HALO_FACTORIZED_REL_ATTN=0` or packed/padded rows fall back to FlexAttention). Near+Far FA4 requires Blackwell SM100+ CUDA, non-deterministic mode, `head_dim` in `{64, 128}`, bf16/fp16, `length > rel_extent`, and unpadded single-document `[1, seq]` `position_ids`. Paired CUDA Graph capture requires uncheckpointed single-GPU static-shape text batches with zero active dropout and falls back cleanly to eager on any ineligible step or capture failure. Released Inkling-2-Small EP4/EP8 throughput was not benchmarked on this single-GPU row. Wave 5A code commit `b67da49c` passes CPU/GPU parity and 5-point 1-repeat previews on B200 and awaits a full 3-repeat `compare.py` sweep.

## Platforms used
Modal via `competition/modal_bench.py` and `halo-runs` Volume v2: `~10.66 B200-h + 2.29 CPU16-h`, `~$101.71` modeled at 2026-12-07 published list rates (prior Wave 1–4 `~$93.83` plus Wave 5A CPU/GPU parity, microbenchmarks, and 5-point 1-repeat preview `$7.88`, excluding image pull and cold-start overhead and not yet CSV-reconciled, within Modal's `$200` credit).

## Acknowledgment
- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
