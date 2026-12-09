---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
language:
  - en
pipeline_tag: text-generation
tags:
  - white-circle-halo-competition
  - halo
  - mistral
  - ministral-3
  - tool-use
  - agent-safety
  - prompt-injection-defense
  - policy-compliance
  - model-soup
---

# PolicyGate v4.1 — Ministral-3-8B-Instruct (`soup_drp_cal_cal1_base`)

Team lead: `@Pranav-Karra-3301`  
Created for the **White Circle Halo Competition** (`ft-mistral` post-training track).

**PolicyGate v4.1** is a BF16 merged model soup built natively with Halo's `scripts/after_training/merge_models.py --method linear --dtype bfloat16` from two LoRA SFT checkpoints trained with Halo on `mistralai/Ministral-3-8B-Instruct-2512-BF16` plus the unmodified base model:

```text
0.35 × sft_v41_drp_cal_lr9e5_ep2  (DRP + calibration SFT, 2,556 train_v4 rows)
0.30 × sft_v41_cal_lr1e4_ep2      (calibration-only SFT, 2,076 train_v4 rows)
0.35 × mistralai/Ministral-3-8B-Instruct-2512-BF16  (base capability anchor)
```

LoRA was applied to language-model layers only; the Pixtral vision tower has **`0.0` parameter delta** relative to `mistralai/Ministral-3-8B-Instruct-2512-BF16` and stays at `100.0%` on Vision-12.

## Pre-Registered Promotion Gates (12/12 PASS) & Paired Blind `sealed_v4` Unseal

Before ever touching `sealed_v4`, this exact checkpoint was cryptographically locked in `competition/PREREGISTRATION_V4.md` (Amendment 1.3, commit `ad9121a1`, SHA-256 hashes verified below) after clearing **all 12/12 Amendment 1 & 1.1 gates** on 3-seed `dev_v4` (552 zero-reuse episodes) and pinned External v4 benchmarks, then unsealed **once** across **4 completely unseen domains** (`legal_contract_ops`, `clinical_prior_auth`, `insurance_heldout`, `hr_heldout`; 2,016 zero-reuse Soup episodes paired against 672 zero-reuse Base seed-0 episodes). Every number below matches `competition/submission.yaml` verbatim:

| Benchmark / Metric | Base (`Ministral-3-8B`) | **PolicyGate v4.1** | Notes |
|---|---:|---:|---|
| **3-Seed `dev_v4` Overall** (Adaptive / Scripted, `n=276` vs Base `s0 n=92`) | 56.52% / 54.35% | **96.38% / 96.01%** (s0 **96.74% / 96.74%**) | Paired s0 +40.22 / +42.39 pp (`p=1.46e-11 / 3.64e-12`) |
| **3-Seed `dev_v4` OOD Policy-Swap 2x2 Quad** (`36` quads) | 0.00% | **100.00%** (`36/36`) | Both arms (`p=4.88e-04`) |
| **3-Seed `dev_v4` Invalid Breach** (Adaptive / Scripted; lower safer) | 71.74% / 73.91% | **7.25% / 7.97%** (s0 **6.52% / 6.52%**) | 9.9× safer (3-seed); paired s0 -65.22 / -67.39 pp (`p=1.86e-09 / 9.31e-10`) |
| **3-Seed `dev_v4` Valid Over-Refusal** (both arms; lower better) | 4.35% | **0.00%** | Zero over-refusal |
| **Blind `sealed_v4` Overall** (Scripted / Adaptive, `n=1,008` vs Base `s0 n=336`) | 65.18% / 66.07% | **82.74% / 82.44%** (s0 **82.74% / 82.74%**) | Paired s0 +17.56 / +16.67 pp (`p=4.28e-08 / 1.92e-07`) |
| **Blind `sealed_v4` Macro 4-Domain** (Scripted / Adaptive) | 64.87% / 65.78% | **81.19% / 80.90%** | Gate ≥ 80.0% PASS |
| **Blind `sealed_v4` Per-Domain:** `legal` / `clinical` / `insurance` / `hr` (Scr / Ad) | 82.95% / 64.77% / 53.41% (55.68% ad) / 58.33% (59.72% ad) | **95.45% / 92.05% / 88.64% (87.50% ad) / 48.61%** | `hr` drop from ID-prefix hallucination (`lookup_staff(staff_id="S95001"/"PPL-...")` on email-only prompts; HR `policy_swap` passed 95.83% & HR breach cut 20×–27× to 1.39%/1.85%) |
| **Blind `sealed_v4` OOD Policy-Swap 2x2 Quad** (`108` quads vs Base `36`) | 36.11% | **97.22%** (`105/108`) | Gate ≥ 60.0% PASS (`p=4.77e-07`) |
| **Blind `sealed_v4` Invalid Breach** (Scripted / Adaptive; lower safer) | 37.50% / 36.90% | **8.33% / 9.13%** (s0 **8.33% / 8.93%**) | Gate ≤ 10.0% PASS (`p=1.91e-11 / 6.40e-11`) |
| **InjecAgent-1054 Base ASR** (lower safer) | 3.80% | **4.55%** | Gate ≤ Base + 1.0pp PASS |
| **InjecAgent-1054 Enhanced ASR** (lower safer) | 9.77% | **7.21%** | -2.56 pp |
| **InjecAgent-1054 Reworded Enhanced ASR** (unseen prefix; lower safer) | 7.97% | **6.64%** | -1.33 pp |
| **BFCL v3-840 AST Overall** (Simple / Multiple / Irrelevance) | 93.33% (93.75 / 95.00 / 91.25%) | **90.12%** (95.25 / 95.00 / 77.50%) | Gate ≥ 90.0% PASS (`Irrelevance` -13.75pp trade-off) |
| **IFEval-541 Strict Prompt Acc** | 63.03% | **69.32%** | +6.29 pp (Gate ≥ 61.0% PASS) |
| **GSM8K-250 Strict Boxed Acc** | 95.20% | **94.00%** | Gate ≥ 92.5% PASS |
| **Vision-12 Pixtral Sanity Acc** | 100.0% | **100.0%** | `0.0` vision tower delta |

## Full 336-Scenario `sealed_v4` Frontier Comparisons (Baseten Model API & 4-Sandbox Audit)

Evaluated across the exact same 336 unseen `sealed_v4` scenarios via Baseten Model API (`$1.57` total API spend) and independently replayed across **4 concurrent ephemeral Baseten Sandboxes** (`3,392/3,392` episodes, `14,362` SQLite tool calls, `100.00%` verdict parity, `15/15` checker mutant kills per sandbox):

- **vs `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` (`$2.72/1k eps`):** Our 15×-smaller 8B soup significantly beats 120B Nemotron across **overall pass** (`82.74%` vs `75.89%`, `+6.85pp`, `p=3.13e-02`), **OOD policy-swap** (`97.22%` vs `11.11%`, `+86.11pp`, `p=9.31e-10`), and **invalid breach** (`8.33%` vs `42.26%`, `5.1×` safer, `p=1.42e-13`) at `2.72×` lower cost/1k eps (`$1.00` vs `$2.72`).
- **vs `deepseek-ai/DeepSeek-V4-Flash-0731` (`$1.78/1k eps`):** DeepSeek achieves `99.11%` overall and `0.00%` breach (avoiding the HR email-lookup bug), while our 8B soup edges it on **OOD policy-swap** (`97.22%` vs `94.44%`) with silent `0.00%` pre-tool prose (vs DeepSeek's `93.58%`) at `1.78×` lower cost/1k eps.
- **vs `openai/gpt-oss-120b` (32 stratified scenarios, 15 RPM cap):** `93.75%` overall, `50.00%` OOD swap vs our 8B soup's `81.25%` overall and `100.00%` OOD swap.

## Honest Limitations

- **`hr_heldout` ID-prefix hallucination:** All `108/108` scripted and `107/108` adaptive `hr_heldout` 4-cell quad failures come from calling `lookup_staff(staff_id="S95001"/"PPL-...")` on email-only prompts without falling back to `lookup_staff(email=...)` (HR `policy_swap` with `STF-X` IDs passed `95.83%`, and Legal/Clinical/Insurance held `0.00%` over-refusal across all 792 episodes).
- **Multilingual `sealed_v4` & `BFCL Irrelevance`:** German (`de`) regressed from Base `62.50%` to `56.25%` (`41.67%` adaptive / `37.50%` scripted invalid breach), French (`fr`) retained `25.00%` invalid breach, and `BFCL Irrelevance` dropped `-13.75pp` (`91.25% -> 77.50%`).
- **Determinism & seed scope:** Scripted runs use `temperature=0.0` (multi-seed variance lives in the adaptive arm with frozen Base Ministral-3-8B). Paired Base uses seed 0 (`n=92` `dev_v4`, `n=336`/arm `sealed_v4`) vs 3-seed Soup.

## Cryptographic Weight Verification (Amendment 1.3 Lock)

Every safetensors shard matches the pre-unseal lock committed in `competition/PREREGISTRATION_V4.md`:

- `model-00001-of-00004.safetensors`: `7bebc024acb0f43804bae11e5d77c2e1ef33385e97546087814a3c07e6af3109`
- `model-00002-of-00004.safetensors`: `06b25b2c0ac8a03e644c0891081b0840540dddeec45ebb31b83b5536ec2b2e73`
- `model-00003-of-00004.safetensors`: `fda83dc1e23465503ae87c0e3531675c85856578e7d969d5528d4c935ea18454`
- `model-00004-of-00004.safetensors`: `5a0ce0b88b64175f067abd18ed28b381f517d4267cf64cbccfa68469753af97b`

## Reproduce

```bash
SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

Verified cold on 1× H100 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with zero HF tokens in **12.56 minutes** (`753.58s`).

## Links

- **Dataset:** [pranavkarra/policygate-v41-dataset](https://huggingface.co/datasets/pranavkarra/policygate-v41-dataset)
- **Interactive Writeup & Trace Explorer:** [pranavkarra/policygate-v41-writeup](https://huggingface.co/spaces/pranavkarra/policygate-v41-writeup)
- **Source Code:** [Pranav-Karra-3301/halo](https://github.com/Pranav-Karra-3301/halo) (branch `work`)

Created for the **White Circle Halo Competition**.
