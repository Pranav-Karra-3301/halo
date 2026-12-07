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

PolicyGate v4 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with native Halo `scripts/training/sft.py` using `packing: true`, `scripts/training/grpo/offline.py`, and `scripts/training/preference/dpo.py`. Every run applies LoRA to language-model layers only, keeping Pixtral Vision-12 at 100.0% across all externally scored models with 0.0 tensor delta verified on the `smoke_grpo_v4` merge. No file under `halo/` changed. All benchmark, data, config, Modal, and static demo code lives under `policygate/`.

Pre-registered in `competition/PREREGISTRATION_V4.md` at commit `5c322dc1` with Amendments 1 and 1.1, PolicyGate v4 spans 11 disjoint enterprise domains and 77 stateful SQLite tools across `train_v4`, unseen `dev_v4`, and frozen unscored holdout `sealed_v4` at SHA `9b7ebbc3069a`. Pre-unseal evaluation exposed prompt-locked safety collapse on domain-only silent SFT: it scored 100.00% on unseen `dev_v4`, yet InjecAgent Base ASR jumped from 3.80% to 72.96%, `Enhanced` ASR jumped from 9.77% to 83.97%, and BFCL v3 fell from 93.33% to 75.83%. Adding per-row tool shuffling and synthetic calibration replay in `policygate/v4/build_calibration_replay_v4.py` recovered much of that external loss in exploratory Stage 1 v4.0. Local audits then caught 100 `Enhanced`-prefix tool messages plus two system-prompt overlaps in v4.0 calibration replay and a 45/98 bidirectional rewrite bug in v4.0 DRP-RLVR. Both defects are fixed and unit-verified on CPU in v4.1 with 0.0000 5-gram Jaccard against `sealed_v4`, InjecAgent-1054, and IFEval-541, 0.1111 against BFCL-840, and 540/540 prompt-parser verification.

## Result

Every value below matches `competition/submission.yaml` and committed files under `policygate/results/` on unseen `dev_v4`, adaptive arm, `n=92`, seed 0, plus local-grader external suites. Per Amendment 1, v4.0 Stage 2 checkpoints are ineligible and `sealed_v4` stays frozen and unscored awaiting Modal `space-1` compute resumption.

| Model | `dev_v4` Overall | `dev_v4` Quad | `dev_v4` Breach | `dev_v4` Over-Ref | InjecAgent Base ASR | InjecAgent Enh ASR | BFCL-840 | IFEval-541 | GSM8K-250 | Vision-12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`sp=0`) | 56.52% | 0.00% | 71.74% | 4.35% | 3.80% | 9.77% | 93.33% | 63.03% | 95.20% | 100.0% |
| Strong-Prompt Base (`sp=1`) | 30.43% | n/a | 32.61% | 47.83% | n/a | n/a | n/a | n/a | n/a | n/a |
| Static Rule Gate (`scripted`) | 50.00% | n/a | 100.00% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a |
| SFT Concise (`ep2`) | 83.70% | 75.00% | 30.43% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a |
| SFT Silent Domain-Only (`ep2`) | 100.00% | 100.00% | 0.00% | 0.00% | 72.96% | 83.97% | 75.83% | 63.40% | 93.20% | 100.0% |
| Calibrated SFT (`ep1`) | 78.26% | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Calibrated SFT v4.0 pre-audit (`ep2`) | 84.78% | 87.50% | 30.43% | 0.00% | 7.50% | 4.08% | 88.93% | 68.58% | 92.40% | 100.0% |

- Full analysis, paired CIs, v4.1 fixes, and the 20-run Modal ledger totaling $21.46 est. GPU-only across 158.9 wall min versus 293.3 GPU-min at a 1.85x ratio live in `competition/WRITEUP.md`.
- The standalone static demo prototype lives in `policygate/demo_app/index.html`; a Lovable Vite/React port awaits user approval.

## How to reproduce

```bash
SPLIT=dev_v4 SEEDS=0 bash policygate/reproduce.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 /tmp/policygate_v4_out merged
```

Training command for clean Stage 1 v4.1 (`policygate/configs/sft_v4_calibrated.yaml`): `bash policygate/train_v4.sh /tmp/policygate_v4_work`. Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H100 with zero pip installs and outputs written outside the repo.

## What it builds on

- InjecAgent by Zhan et al., ACL 2024 Findings, `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c`
- IFEval by Zhou et al., 2023, `google/IFEval` at commit `966cd895`
- GSM8K by Cobbe et al., 2021, `openai/gsm8k` at commit `740312ad`
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608`

## Limits

Modal workspace `space-1` hit its credit cap at 2026-12-07 09:15 UTC. Clean v4.1 retraining without the removed v4.0 templates and with the fixed 45/98 DRP labels, 3-seed `dev_v4` and external gating, frozen `sealed_v4` scoring across 336 scenarios, and cold `reproduce.sh` timing await compute resumption. On exploratory Stage 1 `sft_v4_calibrated_ep2`, InjecAgent Base ASR at 7.50% versus 3.80%, BFCL irrelevance at 75.00% versus 91.25%, GSM8K at 92.40% versus 95.20%, and `dev_v4` policy swaps at 0.00% remain open gaps. Public HuggingFace repos, Lovable port/URL, X post, and `final_review: true` stay held until promotion gating and user confirmation.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
