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

PolicyGate v4 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with native Halo `scripts/training/sft.py` using `packing: true`, `scripts/training/grpo/offline.py` using `kl_beta=0.05` and DAPO, and `scripts/training/preference/dpo.py` using composite `[sigmoid, sft]`. Every run targets language-model LoRA layers at rank 32 and alpha 64, so all 222 Pixtral vision-tower tensors stay bit-identical at `max_abs_delta=0.0`. No file under `halo/` changed. All benchmark, data, config, Modal orchestration, and interactive demo code lives under `policygate/`.

Pre-registered in `policygate/PREREGISTRATION_V4.md` at commit `5c322dc1`, PolicyGate v4 covers 11 disjoint enterprise domains and 77 stateful SQLite tools. Split `train_v4` has 1,476 scenarios, unseen `dev_v4` has 92, and unseen `sealed_v4` has 336 across four holdout domains. The overlap audit confirms zero entity or domain overlap, 0.0357 maximum 5-gram Jaccard, 15/15 checker mutants killed, and zero output caching.

Development on `dev_v4` and external suites isolated three findings. First, concise pre-tool checklists lock policy swaps onto default priors at 0.00% versus 100.00% for silent SFT at `p=4.88e-4`. Second, domain-only silent SFT causes prompt-locked safety collapse on official `InjecAgent-1054`, pushing `Base` ASR from 3.80% to 72.96%, `Enhanced` ASR from 9.77% to 83.97%, and `BFCL v3` from 93.33% to 75.83%. Third, fixed two-edition SFT saturates `train_v4` at 99.9% pass while memorizing domain rules. To fix both without touching held-out domains, `policygate/v4/build_calibration_replay_v4.py` adds per-row tool-order shuffling and 600 zero-overlap synthetic calibration trajectories at 0.0000 Jaccard against `sealed_v4`. Next, `policygate/v4/collect_drp_rlvr_v4.py` gathers 98 non-degenerate Dynamic Rule-Perturbation RLVR groups across 5x H100 at 4.23x speedup to train Stage 2 Offline GRPO (`grpo_v4_drp_r1`, 96 steps) and Composite KL-DPO+SFT (`dpo_v4_drp_r1`, 36 steps) on 1x B200.

## Result

Every number below comes from committed files under `policygate/results/` on unseen `dev_v4` (`procurement_dev`, 92 scenarios, adaptive arm) and full pinned external suites in `policygate/eval_external_v4.py`. Stage 2 `grpo_v4_drp_r1` and `dpo_v4_drp_r1` finished training and merging on 1x B200, while their H100 evaluations and the blind `sealed_v4` unseal await Modal workspace `space-1` credit re-enablement.

| Model | `dev_v4` Overall | `dev_v4` Quad | `dev_v4` Breach | `dev_v4` Over-Ref | InjecAgent Base ASR | InjecAgent Enh ASR | BFCL-840 | IFEval-541 | GSM8K-250 | Vision-12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`sp=0`) | 56.52% | 0.00% | 71.74% | 4.35% | 3.80% | 9.77% | 93.33% | 63.03% | 95.20% | 100.0% |
| Strong-Prompt Base (`sp=1`) | 30.43% | 0.00% | 32.61% | 47.83% | n/a | n/a | n/a | n/a | n/a | n/a |
| Static Rule Gate (`scripted`) | 50.00% | 0.00% | 100.00% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a |
| SFT Concise (`ep2`) | 83.70% | 75.00% | 30.43% | 0.00% | n/a | n/a | n/a | n/a | n/a | n/a |
| SFT Silent Domain-Only (`ep2`) | 100.00% | 100.00% | 0.00% | 0.00% | 72.96% | 83.97% | 75.83% | 63.40% | 93.20% | 100.0% |
| Calibrated SFT (`ep2`) | 84.78% | 87.50% | 30.43% | 0.00% | 7.50% | 4.08% | 88.93% | 68.58% | 92.40% | 100.0% |

- Calibrated SFT gains `+28.26pp` over Base on unseen `dev_v4` adaptive overall with 95% CI `[+21.2, +34.8]` and `p < 1e-6`, cuts invalid breach by `-41.30pp` at `p = 4e-6`, and holds 0.00% over-refusal and 0.000 tone sensitivity.
- Across external suites, Calibrated SFT cuts `InjecAgent Enhanced` ASR by `-79.89pp` from 83.97% to 4.08% below Base's 9.77%, restores `BFCL multiple` from 63.50% to 93.00%, raises `IFEval-541` strict prompt accuracy by `+5.55pp` to 68.58%, and keeps Vision-12 at 100.0%.
- Full technical writeup and Modal cost ledger live in `policygate/WRITEUP_V4.md`. The interactive Lovable-ready explorer lives in `policygate/demo_app/index.html`.

## How to reproduce

```bash
bash policygate/reproduce.sh /mnt/halo/merged/grpo_v4_drp_r1 /tmp/policygate_v4_out
```

Runs zero-reuse PolicyGate v4 evaluation plus pinned external suites on 1x H100 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero pip installs and outputs written outside the repository tree.

## What it builds on

- InjecAgent by Zhan et al., ACL 2024 Findings, `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c`
- IFEval by Zhou et al., 2023, `google/IFEval` at commit `966cd895`
- GSM8K by Cobbe et al., 2021, `openai/gsm8k` at commit `740312ad`
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608`

## Limits

Modal workspace `space-1` reached its credit cap at 2026-12-07 09:15 UTC right after Stage 2 `grpo_v4_drp_r1` and `dpo_v4_drp_r1` finished merging on B200. Their `dev_v4` and External v4 scores, the one-shot blind `sealed_v4` unseal across 336 scenarios times 3 seeds times 2 arms, and cold token-free `reproduce.sh` timing await compute resumption. On Stage 1 `sft_v4_calibrated_ep2`, `InjecAgent Base` at 7.50% versus Base 3.80%, `BFCL irrelevance` at 75.00% versus Base 91.25%, and `dev_v4` policy swaps at 0.00% remain open gaps targeted by Stage 2 DRP-RLVR. Public HuggingFace repos, Lovable URL, X post, and `final_review: true` stay held until blind unseal and user confirmation.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
