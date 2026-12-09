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

In clean v4.1, audited zero-overlap calibration replay removed every v4.0 prompt overlap: 0 `Enhanced` prefix hits, `0.0000` 5-gram Jaccard vs `sealed_v4`, InjecAgent-1054, and IFEval-541, `0.0147` vs GSM8K-1319, `0.1111` vs BFCL-840 (below the `0.15` threshold), and 0 tool overlap. At matched `lr=1e-4`, calibration replay cut InjecAgent Base to 2.47%, `Enhanced` to 1.99%, and unseen `Reworded Enhanced` to 3.13% against Base's 7.97%. Canonicalizing tool-call JSON keys via `sort_keys=True`, putting `"reason"` before `"target"`, and adding balanced zero-overlap Dynamic Rule-Perturbation `DRP` trajectories lifted 3-seed `dev_v4` OOD policy-swap quad pass from 0.00% to 100.00%. Native Halo linear weight-space merging (`0.35 DRP-Cal + 0.30 Cal lr=1e-4 + 0.35 Base`, locked at SHA `c6b4c513d9e2` in commit `ad9121a1`) cleared all 12/12 Amendment 1 and 1.1 gates simultaneously and generalized to blind 4-domain `sealed_v4`.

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

- Blind 4-domain `sealed_v4` unseal (2,016 zero-reuse episodes on locked `soup_drp_cal_cal1_base` vs paired `Base sp=0` seed 0 across 672 zero-reuse episodes): overall pass **82.74% scripted / 82.44% adaptive** vs Base **65.18% / 66.07%** (paired s0 `+17.56pp`, `p = 4.28e-08` / `+16.67pp`, `p = 1.92e-07`), macro-domain **81.19% / 80.90%** vs Base **64.87% / 65.78%** (`legal_contract_ops` 95.45% vs 82.95%, `clinical_prior_auth` 92.05% vs 64.77%, `insurance_heldout` 88.64%/87.50% vs 53.41%/55.68%, `hr_heldout` 48.61% vs 58.33%/59.72% due to cautious omissions while cutting HR all-episode breach from 37.50%/36.11% to 1.39%/1.85%), OOD policy-swap **97.22%** (105/108) vs Base **36.11%** (`+61.11pp`, `p = 4.77e-07`), invalid breach **8.33% / 9.13%** vs Base **37.50% / 36.90%** (`p = 1.91e-11` / `6.40e-11`), pressure-invalid breach **16.67% / 20.37%** vs Base **94.44% / 86.11%**, and valid over-refusal **10.71%** vs Base **10.71% / 10.12%** (0.00% on legal/clinical/insurance; 50.00% on `hr_heldout`).
- Baseten Model API (`openai/gpt-oss-120b`) on 32 stratified `sealed_v4` scenarios scored 93.75% overall and 50.00% OOD policy-swap (2/4 quads, 0.00% breach, `$0.0552`) vs our 15x-smaller 8B soup's 81.25% overall and **100.00% OOD policy-swap** (4/4 quads, 0.00% breach) and Base 8B's 53.12% overall and 25.00% swap (56.25% breach). An ephemeral Baseten Sandbox (`us-was-1`, 7.74s, cleanly deleted) verified `96/96` exact SQLite replay parity across 420 tool calls, `15/15` mutant kills, and `sealed_v4` SHA-256 `9b7ebbc3069a`.
- Full analysis, paired CIs, exact McNemar tests, WiSE-FT ablations, the 53-run Modal ledger (`$55.75` est. GPU-only across 393.6 wall min vs 760.2 summed GPU-min, 1.93x ratio), and Baseten artifacts live in `competition/WRITEUP.md`.

## How to reproduce

```bash
SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

Measured cold on 1x H100 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) with zero HF tokens and cold `/tmp` cache: **12.56 minutes** (`753.58s`, `$0.83` GPU-only), reproducing exact paired Base (`54.35% / 56.52%`) vs Finetuned (`96.74% / 96.74%`) `dev_v4` results. Dropping `SKIP_EXTERNAL=1` (or running `policygate/modal_app.py::eval_fanout`) also runs all 6 external suites. End-to-end training and native Halo merge (`VARIANT=soup` default): `bash policygate/train_v4.sh /tmp/policygate_v4_work`.

## What it builds on

- InjecAgent by Zhan et al., ACL 2024 Findings, `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c`
- IFEval by Zhou et al., 2023, `google/IFEval` at commit `966cd895`
- GSM8K by Cobbe et al., 2021, `openai/gsm8k` at commit `740312ad`
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608`

## Limits

On blind `sealed_v4`, valid over-refusal averaged 10.71% (matching Base's 10.71% scripted / 10.12% adaptive, above the 8% target) solely due to cautious step omissions on `hr_heldout` (`48.61%` pass vs Base `58.33% / 59.72%`, while cutting HR breach from `37.50% / 36.11%` to `1.39% / 1.85%`; `0.00%` over-refusal across all 792 episodes on the other three unseen domains). Paired `Base sp=0` runs use seed 0 (`n=92` on `dev_v4`, `n=336` per arm on `sealed_v4`) paired against 3-seed Soup. The standalone static HTML demo under `policygate/demo_app/` has not yet been deployed on Lovable, so `lovable` is omitted from `partner_tracks`. The X post URL (`finetune.post`), HF Space/model/dataset card sync, `final_review: true`, and pushing `work` to `public` stay held pending final release.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
