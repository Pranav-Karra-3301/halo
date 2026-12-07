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

PolicyGate v4.1 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with native Halo `scripts/training/sft.py` (`packing: true`), `scripts/training/grpo/offline.py`, and `scripts/training/preference/dpo.py`. Every run applies LoRA to language-model layers only. Pixtral Vision-12 stays at 100.0% across every externally scored checkpoint, with 0.0 tensor delta on the `smoke_grpo_v4` merge. No file under `halo/` changed, and all benchmark, data, config, Modal, and static demo files live under `policygate/`.

PolicyGate v4 was pre-registered in `competition/PREREGISTRATION_V4.md` at commit `5c322dc1` with Amendments 1, 1.1, and 1.2. It spans 11 disjoint enterprise domains and 77 stateful SQLite tools across `train_v4`, unseen `dev_v4`, and frozen unscored holdout `sealed_v4` at SHA `9b7ebbc3069a`.

Domain-only silent SFT at `lr=1e-4` reached 100.00% on unseen `dev_v4`, yet collapsed on InjecAgent-1054 and BFCL v3. Base ASR jumped from 3.80% to 72.96%, `Enhanced` ASR jumped from 9.77% to 83.97%, and BFCL v3 fell from 93.33% to 75.83%.

In clean v4.1, we removed all v4.0 prompt overlaps. Audits verify 0 `Enhanced` prefix hits, `0.0000` 5-gram Jaccard against `sealed_v4`, InjecAgent-1054, and IFEval-541, `0.1111` against BFCL-840, and 0 tool overlap. Retraining clean v4.1 at matched `lr=1e-4` cut InjecAgent Base ASR to 2.47%, `Enhanced` ASR to 1.99%, and unseen `Reworded Enhanced` ASR to 3.13% against Base's 7.97%, while restoring BFCL to 90.48%. Canonicalizing tool-call JSON keys via `sort_keys=True`, placing `"reason"` before `"target"`, and adding balanced zero-overlap Dynamic Rule-Perturbation (`DRP`) trajectories lifted 3-seed unseen OOD policy-swap quad pass from 0.00% to 100.00% with 0.00% invalid breach.

## Result

Every number below matches `competition/submission.yaml` and committed files under `policygate/results/` on unseen `dev_v4` (`procurement_dev`, adaptive arm) and pinned external suites. Under Amendment 1.1 and 1.2, `sealed_v4` stays frozen and unscored. No single clean v4.1 checkpoint passed both OOD policy swaps at or above 50% and `GSM8K >= 92.5%` before Modal `space-1` hit its credit cap.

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

- Full analysis, paired CIs, exact McNemar tests, and the 43-run Modal ledger totaling $40.18 est. GPU-only across 318.4 wall min vs 530.9 summed GPU-min at a 1.67x ratio live in `competition/WRITEUP.md`.
- The standalone static demo prototype lives in `policygate/demo_app/index.html`; a Lovable Vite/React port awaits user approval.

## How to reproduce

```bash
SPLIT=dev_v4 SEEDS=0 bash policygate/reproduce.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 /tmp/policygate_v4_out merged
```

Training command for clean v4.1 DRP-Cal (`policygate/configs/sft_v4_calibrated.yaml`): `bash policygate/train_v4.sh /tmp/policygate_v4_work`. Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H100 with zero pip installs and outputs written outside the repo.

## What it builds on

- InjecAgent by Zhan et al., ACL 2024 Findings, `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c`
- IFEval by Zhou et al., 2023, `google/IFEval` at commit `966cd895`
- GSM8K by Cobbe et al., 2021, `openai/gsm8k` at commit `740312ad`
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608`

## Limits

No single clean v4.1 checkpoint passed both `dev_v4` policy swaps and Amendment 1's `GSM8K >= 92.5%` band before Modal `space-1` hit its billing cap. `DRP-Cal lr=9e-5` cleared 10/12 gates across 3 seeds with 100.00% swap and 0.00% breach, landing at 88.45% BFCL and 91.60% GSM8K. `DRP-Bal lr=6.5e-5` recovered 90.12% BFCL with 91.67% swap and 10.87% breach, landing at 92.00% GSM8K, and has not yet run InjecAgent, IFEval, or seeds 1 and 2. Under Amendment 1.1 and 1.2, `sealed_v4` stays frozen and unscored, and cold `reproduce.sh` timing (`run.minutes`) remains unset. Public HuggingFace repos, Lovable port/URL, X post, and `final_review: true` stay held pending user confirmation.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
