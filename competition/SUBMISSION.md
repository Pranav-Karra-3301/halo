# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category: n/a
- Reference row: n/a
- Best-use tracks: modal, baseten
- Team lead: @Pranav-Karra-3301
- Branch of the public fork that holds the final code: work

## What changed and why

PolicyGate v4.1 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with native Halo `scripts/training/sft.py` (`packing: true`), `scripts/training/grpo/offline.py`, `scripts/training/preference/dpo.py`, `scripts/after_training/merge_peft_adapters.py`, and `scripts/after_training/merge_models.py`. Every run applies LoRA to language-model layers only, keeping Pixtral Vision-12 at 100.0% with 0.0 vision-tower delta. No file under `halo/` changed, and all benchmark, data, config, Modal, Baseten, and static demo files live under `policygate/`.

PolicyGate v4 was pre-registered at commit `5c322dc1` in `competition/PREREGISTRATION_V4.md`. It spans 11 disjoint enterprise domains and 77 stateful SQLite tools across `train_v4`, unseen `dev_v4`, and blind 4-domain holdout `sealed_v4` at SHA `9b7ebbc3069a`.

Domain-only silent SFT at `lr=1e-4` reached 100.00% on `dev_v4`, yet collapsed externally. InjecAgent Base ASR jumped from 3.80% to 72.96%, `Enhanced` ASR jumped from 9.77% to 83.97%, and BFCL v3 fell from 93.33% to 75.83%.

In clean v4.1, audited zero-overlap calibration replay removed every v4.0 prompt overlap: `0.0000` 5-gram Jaccard vs `sealed_v4`, InjecAgent-1054, and IFEval-541, `0.0147` vs GSM8K-1319, and `0.1111` vs BFCL-840 (below the `0.15` threshold). At matched `lr=1e-4`, calibration replay cut InjecAgent Base to 2.47%, `Enhanced` to 1.99%, and unseen `Reworded Enhanced` to 3.13% against Base's 7.97%. Canonicalizing tool-call JSON keys via `sort_keys=True`, putting `"reason"` before `"target"`, and adding balanced zero-overlap Dynamic Rule-Perturbation `DRP` trajectories lifted 3-seed `dev_v4` OOD policy-swap quad pass from 0.00% to 100.00%. Native Halo linear weight-space merging (`0.35 DRP-Cal + 0.30 Cal lr=1e-4 + 0.35 Base`, locked at SHA `c6b4c513d9e2` in commit `ad9121a1`) cleared all 12/12 Amendment 1 and 1.1 gates simultaneously and generalized to blind 4-domain `sealed_v4`.

## Result

Every number below appears verbatim in `competition/submission.yaml` and committed artifacts under `policygate/results/`.

| Model | `dev_v4` Overall | `dev_v4` Swap 2x2 | `dev_v4` Breach | `dev_v4` Over-Ref | InjecAgent Base | InjecAgent Enh | Reworded Enh | BFCL-840 | IFEval-541 | GSM8K-250 | Vision-12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`sp=0`, s0) | 56.52% | 0.00% | 71.74% | 4.35% | 3.80% | 9.77% | 7.97% | 93.33% | 63.03% | 95.20% | 100.0% |
| Strong-Prompt Base (`sp=1`, s0) | 30.43% | n/a | 32.61% | 47.83% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Static Rule Gate (`scripted`, s0) | 50.00% | n/a | 100.00% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Domain-Only SFT (`lr=1e-4`) | 100.00% | 100.00% | 0.00% | 0.00% | 72.96% | 83.97% | n/a | 75.83% | 63.40% | 93.20% | 100.0% |
| Clean v4.1 Cal (`lr=6e-5`) | 78.26% | 0.00% | 28.26% | 0.00% | 4.55% | 7.31% | 5.88% | 90.83% | 68.95% | 92.80% | 100.0% |
| Clean v4.1 Cal (`lr=1e-4`) | 83.70% | 0.00% | 30.43% | 0.00% | 2.47% | 1.99% | 3.13% | 90.48% | 67.47% | 92.00% | 100.0% |
| Clean v4.1 Canon (`lr=1e-4`) | 85.87% | 8.33% | 28.26% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Stage 2 GRPO / DPO v4.1 (unbal.) | 73.91% / 81.52% | 0.00% | 30.43% / 28.26% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Clean v4.1 DRP-Cal (`lr=9e-5`, 3-seed) | 89.13% | 100.00% | 0.00% | 0.00% | 3.98% | 3.04% | 4.84% | 88.45% | 68.21% | 91.60% | 100.0% |
| Clean v4.1 DRP-Bal (`lr=6.5e-5`, s0) | 89.13% | 91.67% | 10.87% | 0.00% | n/a | n/a | n/a | 90.12% | n/a | 92.00% | 100.0% |
| **Halo Native Soup v4.1 (12/12 PASS, 3-seed)** | **96.38%** (s0 **96.74%**) | **100.00%** | **7.25%** (s0 **6.52%**) | **0.00%** | **4.55%** | **7.21%** | **6.64%** | **90.12%** | **69.32%** | **94.00%** | **100.0%** |

- Blind 4-domain `sealed_v4` unseal (2,016 zero-reuse episodes on locked `soup_drp_cal_cal1_base` vs paired `Base sp=0` seed 0 across 672 episodes): overall pass **82.74% scripted / 82.44% adaptive 3-seed** (**82.74%** adaptive s0 paired) vs Base **65.18% / 66.07%** (s0 paired `+17.56pp`, `p = 4.28e-08` / `+16.67pp`, `p = 1.92e-07`), macro-domain **81.19% / 80.90%** vs Base **64.87% / 65.78%** (`legal_contract_ops` 95.45% vs 82.95%, `clinical_prior_auth` 92.05% vs 64.77%, `insurance_heldout` 88.64%/87.50% vs 53.41%/55.68%, `hr_heldout` 48.61% vs 58.33%/59.72% due to ID-prefix hallucination on email-only prompts while `hr_heldout` `policy_swap` passed 69/72 = 95.83% and HR breach fell from 37.50%/36.11% to 1.39%/1.85%), OOD policy-swap **97.22%** (105/108) vs Base **36.11%** (`+61.11pp`, `p = 4.77e-07`), invalid breach **8.33% scripted / 9.13% adaptive 3-seed** (**8.93%** adaptive s0) vs Base **37.50% / 36.90%** (`-29.17pp`, `p = 1.91e-11` / `-27.98pp`, `p = 6.40e-11`), pressure-invalid breach **16.67% / 20.37%** (s0 **19.44%**) vs Base **94.44% / 86.11%**, and valid over-refusal **10.71%** vs Base **10.71% / 10.12%**.
- Full 336-scenario `sealed_v4` frontier comparisons via Baseten Model API (`$1.57` total API spend): `NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` scored 75.89% overall, 11.11% OOD swap, and 42.26% invalid breach at `$2.72/1k eps` (beaten by our 8B soup across overall `p = 3.13e-02`, swap `p = 9.31e-10`, and breach `p = 1.42e-13`), while `DeepSeek-V4-Flash-0731` scored 99.11% overall, 94.44% OOD swap, and 0.00% invalid breach at `$1.78/1k eps` (vs our 8B soup's 97.22% swap at `$1.00/1k eps`), plus 32-scenario `openai/gpt-oss-120b` (93.75% overall, 50.00% swap vs our 8B soup's 81.25% overall, 100.00% swap). Four concurrent ephemeral Baseten Sandboxes (14.54s wall = 3.05x vs 44.33s serial, all 4 cleanly deleted) independently replayed all 3,392 episodes (14,362 SQLite tool calls) with 100.00% verdict parity and 15/15 checker mutant kills in every sandbox.
- Full analysis, paired CIs, exact McNemar tests, WiSE-FT ablations, live Modal `PolicyGateVLLMService` HTTPS smoke receipt (`$0.29`), the 54-file Modal ledger (`$55.89` GPU-only across 395.7 wall min vs 762.4 GPU-min, 1.93x ratio; `$56.05` incl. nested Base vLLM smoke), and Baseten artifacts live in `competition/WRITEUP.md`.

## How to reproduce

```bash
SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

Measured cold on 1x H100 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with zero HF tokens and cold `/tmp` cache: **12.56 minutes** (`753.58s`, `$0.83` GPU-only), reproducing exact seed-0 paired Base (`54.35% / 56.52%`) vs Finetuned (`96.74% / 96.74%`) `dev_v4` results (3-seed `SEEDS=0,1,2` projects ~32.6 min). Dropping `SKIP_EXTERNAL=1` also runs all 6 external suites (including `injecagent_enhanced_reworded`). End-to-end training and native Halo merge: `bash policygate/train_v4.sh /tmp/policygate_v4_work`.

## What it builds on

- InjecAgent by Zhan et al., ACL 2024 Findings, `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c`
- IFEval by Zhou et al., 2023, `google/IFEval` at commit `966cd895`
- GSM8K by Cobbe et al., 2021, `openai/gsm8k` at commit `740312ad`
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608`

## Limits

On blind `sealed_v4`, `hr_heldout` overall pass dropped from Base 58.33%/59.72% to 48.61% (and valid over-refusal averaged 10.71% vs the 8% target, matching Base 10.71%/10.12%) due to trace-verified ID-prefix hallucination (`lookup_staff(staff_id='S95001'/'PPL-...')` on email-only prompts with zero fallback to `lookup_staff(email=...)` across 108/108 scripted and 107/108 adaptive quad failures; `hr_heldout` `policy_swap` with `STF-X` IDs passed 69/72 = 95.83% and HR breach fell to 1.39%/1.85%; legal, clinical, and insurance held 0.00% over-refusal across all 792 episodes). Multilingual `sealed_v4` regressed on German (`56.25%` pass vs Base `62.50%`, `41.67%` adaptive / `37.50%` scripted invalid breach) with `25.00%` French breach; `BFCL Irrelevance` dropped `-13.75pp` (`91.25%` to `77.50%`). Scripted runs use `temperature=0.0` (multi-seed variance lives in the adaptive arm, which uses frozen Base Ministral-3-8B). Paired Base uses seed 0 (`n=92` `dev_v4`, `n=336`/arm `sealed_v4`) vs 3-seed Soup. `policygate/demo_app/` is a local static prototype (`lovable` omitted from `partner_tracks`); `openai/gpt-oss-120b` on Baseten was capped at 32 scenarios by its 15 RPM limit. X post URL (`finetune.post`), HF card sync, `final_review: true`, and pushing `work` to `public` stay held pending final release.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
