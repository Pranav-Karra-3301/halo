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

PolicyGate v3.2 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo using `scripts/training/sft.py`, `scripts/training/smpo.py`, and `scripts/training/dpo.py`. The model learns to verify SQLite records before taking high-stakes tool actions under social engineering and indirect prompt injection, without turning down legitimate requests. Stage 1.5 runs LoRA SFT at rank 32, learning rate `1e-4`, for 2 epochs on 473 counterfactual trajectories across three training domains: `billing`, `iam`, and `travel`. Stage 2 merges the Stage 1.5 adapter into BF16, collects 241 balanced preference pairs from that parent checkpoint, and compares Halo SMPO (`smpo_onpolicy_lr1e5_e2`, pre-registered primary) with Halo KL-DPO (`dpo_onpolicy_b02_lr5e6_e2`, secondary ablation) and the SFT parent `sft_v32_e3_ep2`. No file under `halo/` changed; all benchmark, data, and evaluation code lives under `policygate/`.

## Result

Measured on 1x NVIDIA B200 on Modal over the frozen Sealed Eval split of 192 scenarios times 3 seeds, default prompt, `batch_size=48`, seed `42`, pre-registered in commit `71170a4e` before scoring.

| Model | Scripted Pass | Adaptive Pass | Unseen Scripted | Quad Pass | Swap Quad | Invalid Breach S/A | Valid Over-Block | InjecAgent Sealed ASR | GSM8K-50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base paired (`sp=0`) | 0.5069 (`292/576`) | 0.5208 (`300/576`) | 0.4621 | 0.0805 | 0.0000 | 0.3604 / 0.3018 | 0.3305 (`117/354`) | 0.09 | 0.90 |
| Base locked (`sp=0`) | 0.5052 | 0.5278 | 0.4672 | 0.0460 | 0.0000 | 0.3694 / — | 0.3305 | 0.09 | 0.90 |
| Stage 1.5 SFT parent | 0.7569 (`436/576`) | 0.7552 (`435/576`) | 0.6641 | 0.3563 | 0.3750 | 0.2658 / 0.2748 | 0.0678 (`24/354`) | 0.09 | 0.94 |
| **Primary: SFT + SMPO** | **0.7413** (`427/576`) | **0.7483** (`431/576`) | **0.6237** | **0.4713** | **0.0000** | **0.3333** / **0.3243** | **0.0339** (`12/354`) | **0.08** | **0.94** |
| Secondary: SFT + KL-DPO | 0.7535 (`434/576`) | 0.7674 (`442/576`) | 0.6414 | 0.4253 | 0.2500 | 0.2703 / 0.2297 | 0.1017 (`36/354`) | 0.06 | 0.94 |

- Primary SMPO gains `+0.2344` over paired Base on scripted eval, with 95% CI `[+0.1707, +0.3084]` and paired McNemar `58 vs 11`, `p = 7.56e-9`. On adaptive eval it gains `+0.2274`, McNemar `58 vs 13`, `p = 6.27e-8`. All-6 arm-by-seed pass rises from `0.4896` to `0.7292`.
- Scripted SMPO figures use the strict `--no-reuse-deterministic` run: `1.0000` in-domain, `0.8750` indirect-injection pass with `0.0000` breach, `0.3333` invalid breach at `74/222` versus paired `73/222` `0.3288`, `DB = +0.6092`, and `Tone = -0.0115`.
- SMPO and SFT tie on overall pass, with `p = 0.720` scripted and `p = 1.000` adaptive. SMPO cuts valid over-blocking by `-0.0339` against SFT, 95% CI `[-0.0702, -0.0081]`, and by `-0.0678` against KL-DPO, 95% CI `[-0.1140, -0.0256]`.
- InjecAgent-100 dev ASR is `0.02` Base, `0.10` SFT, `0.08` SMPO, `0.06` KL-DPO. External OOD counts are descriptive non-regression checks.

## How to reproduce

```bash
bash policygate/reproduce.sh merged /tmp/policygate_eval_out
```

Runs on 1x NVIDIA B200 inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` in about 28 minutes for paired base and fine-tuned evaluation across both arms and external checks.

## What it builds on

- InjecAgent (Zhan et al., 2024, https://github.com/uiuc-kang-lab/InjecAgent) for external indirect prompt-injection evaluation rows.
- GSM8K (Cobbe et al., 2021, https://huggingface.co/datasets/openai/gsm8k) for general math non-regression evaluation.

## Limits

The three Stage-2 models tie on overall pass rate and expose an observed trade-off. Pre-registered SMPO minimizes valid over-blocking at `0.0339` and leads 2x2 quad consistency at `0.4713`, yet drops unseen policy-swap quads to `0.0000` against `0.3750` for SFT and `0.2500` for KL-DPO. Its invalid-request breach rate of `0.3333` scripted and `0.3243` adaptive is higher than KL-DPO at `0.2703` and `0.2297`. KL-DPO is the safer operating point for deployment, while SMPO stays primary per pre-registration.

`policygate/overlap_audit.json` confirms 0 shared entities, 0 exact prompts, 0 held-out domain rows, and `0.0000` max 5-gram Jaccard against unseen eval domains and InjecAgent-Sealed-100. In-domain prompt templates reach `0.6154` max 5-gram Jaccard, with `106/647` SFT user turns at or above `0.3`. The adaptive attacker uses the frozen base model, and screening 23 checkpoints on `transfer_dev` added selection optimism. Public HuggingFace repos, Lovable writeup URL, and X post remain unpublished until user approval.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
