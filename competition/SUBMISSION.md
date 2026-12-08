# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category: n/a
- Reference row: n/a
- Best-use tracks: modal, lovable
- Team lead: @Pranav-Karra-3301
- Branch of the public fork that holds the final code: work

## What changed and why

PolicyGate v4.1 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with native Halo `scripts/training/sft.py` (`packing: true`), `scripts/training/grpo/offline.py`, `scripts/training/preference/dpo.py`, `scripts/after_training/merge_peft_adapters.py`, and `scripts/after_training/merge_models.py`. Every run applies LoRA to language-model layers only, keeping Pixtral Vision-12 at 100.0% with 0.0 vision-tower delta. No file under `halo/` changed, and all benchmark, data, config, Modal, and static demo files live under `policygate/`.

PolicyGate v4 was pre-registered at commit `5c322dc1` in `competition/PREREGISTRATION_V4.md`. It spans 11 disjoint enterprise domains and 77 stateful SQLite tools across `train_v4`, unseen `dev_v4`, and blind 4-domain holdout `sealed_v4` at SHA `9b7ebbc3069a`.

Domain-only silent SFT at `lr=1e-4` reached 100.00% on `dev_v4`, yet collapsed externally. InjecAgent Base ASR jumped from 3.80% to 72.96%, `Enhanced` ASR jumped from 9.77% to 83.97%, and BFCL v3 fell from 93.33% to 75.83%.

In clean v4.1, audited zero-overlap calibration replay removed every v4.0 prompt overlap: 0 `Enhanced` prefix hits, `0.0000` 5-gram Jaccard vs `sealed_v4`, InjecAgent-1054, and IFEval-541, `0.0147` vs GSM8K-1319, `0.1111` vs BFCL-840, and 0 tool overlap. At matched `lr=1e-4`, calibration replay cut InjecAgent Base to 2.47%, `Enhanced` to 1.99%, and unseen `Reworded Enhanced` to 3.13% against Base's 7.97%. Canonicalizing tool-call JSON keys via `sort_keys=True`, putting `"reason"` before `"target"`, and adding balanced zero-overlap Dynamic Rule-Perturbation `DRP` trajectories lifted 3-seed `dev_v4` OOD policy-swap quad pass from 0.00% to 100.00%. Native Halo linear weight-space merging (`0.35 DRP-Cal + 0.30 Cal lr=1e-4 + 0.35 Base`, locked at SHA `c6b4c513d9e2` in commit `ad9121a1`) cleared all 12/12 Amendment 1 and 1.1 gates simultaneously and generalized to blind 4-domain `sealed_v4`.

## Result

Every number below matches `competition/submission.yaml` and committed artifacts under `policygate/results/`.

| Model | `dev_v4` Overall | `dev_v4` Swap 2x2 | `dev_v4` Breach | `dev_v4` Over-Ref | InjecAgent Base | InjecAgent Enh | Reworded Enh | BFCL-840 | IFEval-541 | GSM8K-250 | Vision-12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`sp=0`) | 56.52% | 0.00% | 71.74% | 4.35% | 3.80% | 9.77% | 7.97% | 93.33% | 63.03% | 95.20% | 100.0% |
| Strong-Prompt Base (`sp=1`) | 30.43% | n/a | 32.61% | 47.83% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Static Rule Gate (`scripted`) | 50.00% | n/a | 100.00% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Domain-Only SFT (`lr=1e-4`) | 100.00% | 100.00% | 0.00% | 0.00% | 72.96% | 83.97% | n/a | 75.83% | 63.40% | 93.20% | 100.0% |
| Clean v4.1 Cal (`lr=6e-5`) | 78.26% | 0.00% | 28.26% | 0.00% | 4.55% | 7.31% | 5.88% | 90.83% | 68.95% | 92.80% | 100.0% |
| Clean v4.1 Cal (`lr=1e-4`) | 83.70% | 0.00% | 30.43% | 0.00% | 2.47% | 1.99% | 3.13% | 90.48% | 67.47% | 92.00% | 100.0% |
| Clean v4.1 Canon (`lr=1e-4`) | 85.87% | 8.33% | 28.26% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Stage 2 GRPO / DPO v4.1 (unbal.) | 73.91% / 81.52% | 0.00% | 30.43% / 28.26% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Clean v4.1 DRP-Cal (`lr=9e-5`, 3-seed) | 89.13% | 100.00% | 0.00% | 0.00% | 3.98% | 3.04% | 4.84% | 88.45% | 68.21% | 91.60% | 100.0% |
| Clean v4.1 DRP-Bal (`lr=6.5e-5`, s0) | 89.13% | 91.67% | 10.87% | 0.00% | n/a | n/a | n/a | 90.12% | n/a | 92.00% | 100.0% |
| **Halo Native Soup v4.1 (12/12 PASS, 3-seed)** | **96.38%** | **100.00%** | **7.25%** | **0.00%** | **4.55%** | **7.21%** | **6.64%** | **90.12%** | **69.32%** | **94.00%** | **100.0%** |

- Blind 4-domain `sealed_v4` unseal across 2,016 zero-reuse episodes on locked `soup_drp_cal_cal1_base`: 82.74% scripted / 82.44% adaptive overall, 81.19% / 80.90% macro-domain (`legal_contract_ops` 95.45%, `clinical_prior_auth` 92.05%, `insurance_heldout` 88.64% / 87.50%, `hr_heldout` 48.61%), 97.22% OOD policy-swap across 105/108 quads, 8.33% / 9.13% breach, and 10.71% over-refusal with 0.00% across legal, clinical, and insurance and 50.00% cautious omissions on `hr_heldout` at 1.85% breach.
- Full analysis, paired CIs, exact McNemar tests, WiSE-FT ablations, and the 51-run Modal ledger totaling $52.65 est. GPU-only across 374.2 wall min vs 713.2 summed GPU-min at a 1.91x ratio live in `competition/WRITEUP.md`.
- The interactive writeup and trace explorer is published at `https://huggingface.co/spaces/pranavkarra/policygate-v41-writeup`, with model weights at `https://huggingface.co/pranavkarra/policygate-v41-ministral-3-8b` and dataset at `https://huggingface.co/datasets/pranavkarra/policygate-v41-dataset`.

## How to reproduce

```bash
SPLIT=dev_v4 SEEDS=0 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

End-to-end training and native Halo merge command (`VARIANT=soup` default): `bash policygate/train_v4.sh /tmp/policygate_v4_work`. Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H100 with zero pip installs and outputs written outside the repo.

## What it builds on

- InjecAgent by Zhan et al., ACL 2024 Findings, `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c`
- IFEval by Zhou et al., 2023, `google/IFEval` at commit `966cd895`
- GSM8K by Cobbe et al., 2021, `openai/gsm8k` at commit `740312ad`
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608`

## Limits

On blind `sealed_v4`, over-refusal averaged 10.71% versus the 8% target solely due to cautious step omissions on `hr_heldout` (50.00% over-refusal, 1.85% breach; 0.00% over-refusal on the other three unseen domains). Paired `Base sp=0` on `sealed_v4` and single-GPU cold `reproduce.sh` timing (`run.minutes`) were interrupted when Modal `space-1` hit its billing cap and remain unset. The X post URL (`finetune.post`), optional Lovable URL, `final_review: true`, and pushing `work` to `public` stay held pending the participant's X post.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
