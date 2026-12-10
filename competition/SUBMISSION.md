# Submission

## Track

- Track: `opt-hf` | Category: `sft-step-time` | Row: `qwen3-4b-sft-lora-1gpu`
- Model: `Qwen/Qwen3-4B-Instruct-2507` | Partner track: `modal`
- Team lead: `@Pranav-Karra-3301` | Public fork branch: TBD (private `origin/opt-hf-sft`, `final_review: false`)

## What changed and why

Single-GPU bf16 LoRA SFT on `Qwen/Qwen3-4B-Instruct-2507` is bottlenecked by elementwise launches, separate base/LoRA GEMMs, full-vocabulary logits, host syncs, and full-layer activation recomputation. This default-on stack (zero env vars, zero kit edits, measured commit `dfb37473a27c3ddbacfafe114714ee28d1f42996`) adds:

- **Fused Qwen3 kernels** (`halo/kernels/qwen3.py`, `halo/models/families/qwen3.py`, `halo/model_loading/model_preparation.py`): RMSNorm, inter-layer residual-add + RMSNorm chaining, and packed QKV split + QK-RMSNorm + RoPE + contiguous V-extract (dropping unused V from backward), coexisting with Liger.
- **Packed projections, stateless dropout, `recompute_gu` MLP** (`halo/kernels/lora_linear.py`, `halo/models/lora_fast_linear.py`): packed frozen QKV and gate+up weights; cuBLAS `addmm_` LoRA with stateless 32-bit bijective-hash dropout (zero mask HBM traffic, zero `CUDAGeneratorImpl` capture state, checkpoint-persisted RNG sidecar); fused SwiGLU + down LoRA; in-place sub-layer `recompute_gu` MLP checkpointing.
- **Chunked head CE & CPU metadata** (`halo/kernels/head_cross_entropy.py`, `halo/trainers/single_gpu_sft.py`, `halo/trainers/sft.py`, `halo/models/attention/backend_setup.py`): frozen-head chunked Triton CE, accuracy, and exact entropy with CPU-precomputed active-row compaction; strips redundant one-document varlen kwargs for dense FlashAttention-4.
- **Two-tier adaptive GC, VRAM-budgeted CUDA Graphs, static-plan `AdamWBF16`** (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/cuda_graph_backbone.py`, `halo/optimizers/adamw_bf16.py`, `halo/optimizers/stochastic_rounding.py`): plans full-GC / `recompute_gu` / uncheckpointed layers within 88% (<=96 GiB) / 90% (>=140 GiB) VRAM; captures backbone CUDA Graphs when activations stay <=10% VRAM on consecutive stable shapes (2-capture cap); defers clipping into static-plan fused bf16 `AdamWBF16`.

## Result

Official 3-repeat `compare.py run` (100 steps, seed 42, base `4a6c0a60420262c1da8de11b32277a0d1bc1581b`, 1x B200): geometric mean **15134.6 -> 28987.9 tokens/s/GPU (1.9153x, +91.53%)** across 12/12 points outside noise; all 7 checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) pass on every repeat (`504/504` updates).

|Point|Base|Head|Peak GiB|
|---|---:|---:|---:|
|1k, b1|2938.2|23965.4|9.3/11.6|
|1k, b32|27862.0|42336.3|42.0/110.5|
|2k, b1|6121.5|30806.7|10.4/15.0|
|2k, b32|27601.4|37719.9|75.8/151.0|
|4k, b1|12031.6|33139.9|12.5/21.9|
|4k, b16|26031.1|35524.7|75.8/151.0|
|8k, b1|20236.8|31397.6|16.7/34.7|
|8k, b8|23347.8|31673.7|75.8/148.6|
|16k, b1|18367.4|26818.8|25.1/59.9|
|16k, b4|19052.4|25482.3|75.8/151.0|
|32k, b1|14003.0|19710.3|42.0/110.5|
|32k, b2|14399.4|18933.7|75.8/151.0|

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Cold zero-cache runtime on 1x B200 (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`): 2 minutes.

## Platforms used

**Modal** (`space-1`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, volume `halo-runs`): all 1x B200 development, parity tests, profiling, cold `run.command` timing (2 min), CPU convention tests, and the official 3-repeat 12-point sweep (~8.95 B200-hours, ~$75.07 USD; `competition/artifacts/opt-hf-sft/official_3rep/modal_ledger.json`).

## What it builds on

`whitecircle/halo` (`4a6c0a60420262c1da8de11b32277a0d1bc1581b`), Triton, PyTorch, Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal.

## Limits

Single-GPU dense bf16/fp16 LoRA SFT on Qwen3 dense decoders; multi-GPU FSDP/DDP/TP/CP/PP and eval fall back to stock Halo. CUDA Graphs skip non-fast-LoRA `nn.Dropout`, `attention_dropout > 0`, checkpointed/`recompute_gu` layers, or activations >10% VRAM. Adaptive GC raises peak memory within 88% (<=96 GiB) / 90% (>=140 GiB) VRAM (<=151.0 GiB on 178.4 GiB B200).

## Acknowledgment

- Rules accepted: @Pranav-Karra-3301, 2026-12-06
- Sensitive path (`halo/trainers/sft.py`) approved: @Pranav-Karra-3301, 2026-12-09
