# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: none (preview branch)
- Team lead: @Pranav-Karra-3301
- Branch of the public fork that holds the final code: TBD (staged privately on `opt-hf-sft`, `final_review: false`)

## What changed and why

Single-GPU bf16 LoRA SFT on `Qwen/Qwen3-4B-Instruct-2507` runs many small per-layer elementwise kernels, separate base and LoRA GEMMs, full-vocabulary fp32 logits (`[B, S, 151936]`), per-step mask and varlen overhead, and full-layer activation recomputation even on 178 GiB Blackwell GPUs. This branch adds a default-on, auto-guarded single-GPU optimization stack requiring zero environment variables and zero kit modifications:

- **Fused Qwen3 Triton kernels** (`halo/kernels/qwen3.py`, `halo/models/families/qwen3.py`, `halo/model_loading/model_preparation.py`): fuses `Qwen3RMSNorm`, inter-layer `residual + mlp_out -> next input_layernorm` chaining, and single-launch packed QKV split + QK-RMSNorm + RoPE + contiguous V-extract, while coexisting cleanly with Liger-replaced `LigerRMSNorm` and `LigerSwiGLUMLP` instances.
- **Packed frozen base projections, stateless 32-bit bijective-hash dropout, and sub-layer `recompute_gu` MLP** (`halo/kernels/lora_linear.py`, `halo/models/lora_fast_linear.py`): packs frozen shared-input `q/k/v` and `gate/up` base weights into contiguous row-slice GEMMs, fuses LoRA with cuBLAS `addmm_` and a stateless device-counter 32-bit bijective-hash dropout kernel (zero HBM mask traffic, zero global RNG mutation, fused multi-branch `dx` dropout-add, zero PyTorch `CUDAGeneratorImpl` capture state, and checkpoint-persisted `rng_state_lora_dropout.pt` sidecar for exact resume), fuses packed SwiGLU + `down_proj` LoRA without saving the intermediate activation tensor, and provides in-place sub-layer `recompute_gu` fused MLP checkpointing that drops only `[N, 2*I]` `gate_up` activations while keeping all attention layers uncheckpointed.
- **Frozen-head chunked Triton cross-entropy & CPU batch precomputation** (`halo/kernels/head_cross_entropy.py`, `halo/trainers/single_gpu_sft.py`, `halo/trainers/sft.py`, `halo/models/attention/backend_setup.py`): computes chunked cross-entropy, accuracy, and exact Shannon entropy directly from hidden states with CPU-precomputed completion-only active-row compaction, eliminates per-step FlashAttention mask host syncs, and strips redundant one-document varlen kwargs on uniform single-document rows to use dense FlashAttention-4 cleanly.
- **Two-tier adaptive single-GPU GC, VRAM-budgeted CUDA Graph backbone, and static-plan AdamWBF16** (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/models/cuda_graph_backbone.py`, `halo/optimizers/adamw_bf16.py`, `halo/optimizers/stochastic_rounding.py`): measures step 2 once and plans leading full-GC, middle `recompute_gu`, and trailing uncheckpointed layers within an 88% (<=96 GiB) / 90% (>=140 GiB) VRAM budget accounting for `recompute_gu` backward workspace, captures and replays forward+backward backbone CUDA Graphs under active `lora_dropout=0.05` and `expandable_segments:True` when forward activations stay within 10% of device VRAM on consecutive stable shapes (with a 2-capture budget disabling capture permanently on variable-shape runs to prevent thrashing), and defers single-GPU grad-norm clipping into a pinned/static-plan fused bf16 `AdamWBF16` step.

## Result

Pending official 3-repeat full-12-point `compare.py run` sweep. Per competition rules, `result.*` in `competition/submission.yaml` is intentionally left empty on this preview-only branch (`final_review: false`). Raw 1-repeat preview artifacts on 1× NVIDIA B200 (`competition/relaxed_repeats.py preview run`) are saved under `competition/artifacts/opt-hf-sft/` (`preview3_wave2_4pt_report.txt` and `preview3_wave2_4pt_result.json`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Requires 1× NVIDIA B200 GPU inside the public Halo Blackwell image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`). Cold end-to-end runtime (`run.minutes`) will be measured if promoted to an official submission.

## What it builds on

- `whitecircle/halo` competition branch at `4a6c0a60420262c1da8de11b32277a0d1bc1581b` (`AdamWBF16`, `halo.kernels.fused_glu`, `halo.models.gradient_checkpointing_plan`)
- Triton, PyTorch, HuggingFace Transformers, PEFT, TRL, Accelerate, FlashAttention 4, Modal

## Limits

Targets single-GPU dense bf16/fp16 LoRA SFT on Qwen3 dense decoder models; multi-GPU FSDP/DDP/TP/CP/PP and eval paths fall back to stock Halo. `BackboneCudaGraphRunner` supports stateless fast-LoRA dropout when activation memory is `<= 10%` of device VRAM on stable shapes (consecutive-shape warmup + 2-capture budget disables capture permanently on variable-shape runs) and skips capture when non-fast-LoRA `nn.Dropout`, `attention_dropout > 0`, checkpointed/`recompute_gu` layers, or activation footprints above 10% of device VRAM are present. Two-tier adaptive 1-GPU GC trades idle VRAM for lower recomputation (increasing peak memory relative to fully checkpointed baseline while staying within 88% on <=96 GiB GPUs / 90% on >=140 GiB GPUs).

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
- Sensitive path modification (`halo/trainers/sft.py`, minimized via `halo/trainers/single_gpu_sft.py`) approved by: @Pranav-Karra-3301, 2026-12-09
