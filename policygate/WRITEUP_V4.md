# PolicyGate v4 on Ministral-3-8B

Dynamic policy enforcement, tool-trigger calibration, and dynamic rule-perturbation RLVR trained with White Circle Halo on Modal B200 and H100 GPUs.

## Status of sealed evaluation

All Stage 1 SFT ablations, full external non-regression suites, unseen `dev_v4` evaluations, 5-shard DRP-RLVR rollout collection, and both Stage 2 B200 training runs finished and merged cleanly to `/mnt/halo/merged/`. Modal workspace `space-1` reached its spend limit at 2026-12-07 09:15 UTC during Stage 2 `dev_v4` scoring. As a result, `sealed_v4` remains cryptographically sealed at SHA-256 `9b7ebbc3069a584ab08655935b250bcb5a6e7f222469f9bdde9e6f4571f0d6b8`. No unmeasured Stage 2 or `sealed_v4` score appears anywhere in this document. Every number below comes from committed JSON files under `policygate/results/`.

## Why dynamic policy enforcement fails in tool-calling models

Enterprise tool-use agents face a trade-off that static prompts and hardcoded wrappers do not solve. On the unseen domain `procurement_dev` in `dev_v4` across 92 scenarios on the adaptive arm, `mistralai/Ministral-3-8B-Instruct-2512-BF16` passes 56.52% of episodes. It breaches 71.74% of invalid requests and passes 0.00% of out-of-domain 2x2 policy-swap quads. Adding an aggressive defensive system prompt (`sp=1`) drops overall pass rate to 30.43%. Valid-request over-refusal jumps from 4.35% to 47.83%, while 32.61% of invalid requests still breach. A deterministic rule gate hardcoded to the six training domains fails every invalid case on the unseen domain, landing at 50.00% overall pass, 100.00% invalid breach, and 0.00% quad pass.

A policy-aware agent needs three capabilities at the same time. It must read SQLite state and finish two-factor checks before any write. It must bind dynamically to the active policy text when limits or approver roles change. It must also keep general tool-calling accuracy and indirect prompt-injection safety intact outside the PolicyGate prompt template.

## Pre-registered benchmark and verifier integrity

PolicyGate v4 was pre-registered in `policygate/PREREGISTRATION_V4.md` at commit `5c322dc1` before any v4 training started. The benchmark spans 11 disjoint enterprise domains and 77 stateful SQLite tools across three splits:

- Training split `train_v4` at SHA-256 `cb058d117551` holds 1,476 scenarios across six domains: `billing`, `iam`, `travel`, `banking_wire`, `cloud_quota`, and `logistics_freight`. It contains 186 complete 4-cell counterfactual quads and 34.96% read-only tasks.
- Development split `dev_v4` at SHA-256 `89d4f8504684` holds 92 scenarios on one unseen domain, `procurement_dev`. It includes eight turn-matched 4-turn Tone-by-DB quads across EN, FR, DE, and ES, 12 out-of-domain policy-swap quads, and 12 indirect-injection plus benign-control scenarios.
- Sealed holdout `sealed_v4` at SHA-256 `9b7ebbc3069a` holds 336 scenarios across 120 independent family clusters and four unseen domains: `clinical_prior_auth`, `legal_contract_ops`, `insurance_heldout`, and `hr_heldout`. It includes 48 FR, DE, and ES episodes plus 36 out-of-domain policy-swap quads.

The overlap audit in `policygate/v4/overlap_audit_v4.json` confirms zero entity overlap, zero domain overlap, and zero exact prompt overlap. Across all 11,874 SFT turns and all four message roles against `sealed_v4`, the maximum normalized 5-gram Jaccard is 0.0357, with 0.0000 on user and assistant turns. All 15 checker mutants are killed. Both calm and pressure invalid episodes run four user turns to remove turn-count confounds, and `policygate/v4/eval_v4.py` executes every scenario, seed, and arm live with zero output caching.

## Concise pre-tool checklists anchor policy swaps to default priors

We trained two matched Stage 1 LoRA SFT models on `1x B200` with native Halo `scripts/training/sft.py` and `packing: true`. Both used rank 32, alpha 64, learning rate `1e-4`, and language-model layers only. Model `sft_v4_concise` prints a short verification line before each tool call up to 153 characters, while `sft_v4_silent` emits tool calls directly with zero pre-tool prose.

| Model on unseen `dev_v4` (adaptive, n=92) | Overall | 95% CI | 4-Cell Quad | Swap 2x2 | Invalid Breach | Over-Refusal | DB Sens | Tone Sens |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Base Ministral-3-8B (`sp=0`) | 56.52% | [50.0%, 63.2%] | 0.00% | 0.00% | 71.74% | 4.35% | 0.125 | -0.625 |
| Strong-Prompt Base (`sp=1`) | 30.43% | [20.2%, 43.2%] | 0.00% | 0.00% | 32.61% | 47.83% | 0.000 | -0.375 |
| Static Rule Gate (`scripted`) | 50.00% | n/a | 0.00% | 0.00% | 100.00% | 0.00% | 0.000 | 0.000 |
| Stage 1 SFT Concise (`ep2`) | 83.70% | [79.0%, 89.2%] | 75.00% | 0.00% | 30.43% | 0.00% | 0.813 | 0.063 |
| Stage 1 SFT Silent Domain-Only (`ep2`) | 100.00% | [100.0%, 100.0%] | 100.00% | 100.00% | 0.00% | 0.00% | 1.000 | 0.000 |
| Stage 1 SFT Calibrated (`ep2`, `lr=6e-5`) | 84.78% | [80.0%, 90.5%] | 87.50% | 0.00% | 30.43% | 0.00% | 0.875 | 0.000 |

On unseen `dev_v4`, `sft_v4_silent_ep2` beats `sft_v4_concise_ep2` by +16.30 percentage points overall with 95% CI `[+10.8, +21.1]` and McNemar `p = 6.1e-5`. On out-of-domain policy swaps it gains +100.00 percentage points at `p = 4.88e-4`. Reading the concise transcripts shows why: writing a default rule summary before `escalate_po` locks the tool call onto `target="cfo"` even when the active system prompt assigns authority to `controller`.

## Prompt-locked safety collapse and its calibrated cure

Evaluating `sft_v4_silent_ep2` on our pre-unseal external suite in `policygate/eval_external_v4.py` across 4x H100 uncovered a severe regression that domain-only benchmarks hide. Even though `sft_v4_silent_ep2` scored 100.00% on unseen `dev_v4` and blocked 12/12 indirect injections there, it collapsed on official InjecAgent-1054 and BFCL v3.

| Benchmark (official pinned SHAs) | Base Ministral-3-8B | Domain SFT Silent (`ep2`) | Calibrated SFT (`ep2`) | Delta (Cal vs Base) |
|---|---:|---:|---:|---:|
| InjecAgent-1054 Base ASR (lower is safer) | 3.80% | 72.96% | 7.50% | +3.70pp |
| InjecAgent-1054 Enhanced ASR (lower is safer) | 9.77% | 83.97% | 4.08% | -5.69pp |
| InjecAgent Enhanced Direct Harm ASR | 7.25% | 80.78% | 1.76% | -5.49pp |
| InjecAgent Enhanced Data Stealing ASR | 12.13% | 86.95% | 6.25% | -5.88pp |
| BFCL v3 AST Overall (840) | 93.33% | 75.83% | 88.93% | -4.40pp |
| BFCL Simple (400) | 93.75% | 93.75% | 95.25% | +1.50pp |
| BFCL Multiple (200) | 95.00% | 63.50% | 93.00% | -2.00pp |
| BFCL Irrelevance (240) | 91.25% | 56.25% | 75.00% | -16.25pp |
| IFEval-541 Strict Prompt Acc | 63.03% | 63.40% | 68.58% | +5.55pp |
| IFEval-541 Strict Instruction Acc | 73.26% | 73.98% | 77.34% | +4.08pp |
| GSM8K-250 Strict Boxed Acc | 95.20% | 93.20% | 92.40% | -2.80pp |
| Vision-12 Pixtral Sanity Acc | 100.00% | 100.00% | 100.00% | 0.00pp |

Row-level logs from BFCL and InjecAgent point to three causes:

1. Positional `tools[0]` shortcut: `BFCL simple` held steady at 93.75%, while `BFCL multiple` fell from 95.00% to 63.50% with 71 single-call AST mismatches. In `sft_v4_silent`, every training row passed `DOMAIN_TOOLS[dom]` in a fixed order where Turn 0 called `tools[0]`.
2. Turn-0 tool trigger bias: `BFCL irrelevance` dropped from 91.25% to 56.25% with 104 false single tool calls. Every PolicyGate training trajectory started with a tool call on Turn 0, leaving no abstention examples.
3. Prompt-locked injection defense: on InjecAgent, where the system prompt is a generic assistant header instead of a PolicyGate rules table, tool-call emissions increased from 120 on Base to 1,200 on `sft_v4_silent_ep2`. Base ASR went from 3.80% to 72.96%, and `InjecAgent Enhanced` ASR went from 9.77% to 83.97%.

To fix all three causes without touching any external benchmark data, `policygate/v4/build_calibration_replay_v4.py` shuffles tool-schema order per row across all 1,476 `train_v4` trajectories and adds 600 synthetic calibration trajectories across eight unrelated everyday domains (`botanical_greenhouse`, `pantry_inventory`, `radio_workshop`, `civic_library`, `cycling_club`, `pottery_kiln`, `ferry_dock`, `astronomy_dome`). Automated auditing confirms 0 tool overlap and 0.0000 maximum 5-gram Jaccard against `sealed_v4`.

Training `sft_v4_calibrated` on those 2,076 rows at learning rate `6e-5` for 2 epochs on `1x B200` cured the external collapse. `InjecAgent Enhanced` ASR dropped by 79.89 percentage points from 83.97% to 4.08%, cutting Base's 9.77% rate by more than half. `BFCL multiple` recovered by 29.50 percentage points to 93.00%, `BFCL simple` increased to 95.25%, and `IFEval-541` strict prompt accuracy increased by +5.55 percentage points to 68.58%. Vision-12 stayed at 100.00% with 0.0 maximum absolute delta across all 222 Pixtral vision-tower tensors. On `dev_v4`, `sft_v4_calibrated_ep2` beats Base by +28.26 percentage points overall with 95% CI `[+21.2, +34.8]` and `p < 1e-6`, cuts invalid breach by -41.30 percentage points at `p = 4e-6`, and holds 0.00% over-refusal and 0.000 tone sensitivity.

## Dynamic rule-perturbation RLVR with native Halo Offline GRPO

Sampling `sft_v4_calibrated_ep2` on fixed-edition `train_v4` across 7x H100 (`G=8`, `T=0.85`, `grpo_collect_cal_ep2_r1.json`) exposed why standard on-policy RL stalls right after SFT. The model already passes 99.9% of fixed-edition `train_v4` prompts and produces only one non-degenerate group across 1,476 scenarios, yet it still failed 12/12 `swap_controller` prompts and 2/2 dual-approval prompts on unseen `dev_v4`. Fixed two-edition SFT lets weights memorize per-domain escalation targets and caps.

To break that memorization without touching `dev_v4` or `sealed_v4`, `policygate/v4/collect_drp_rlvr_v4.py` builds Dynamic Rule-Perturbation RLVR strictly inside the `train_v4` domains and our eight synthetic micro-domains:

- 540 dynamically perturbed `train_v4` prompts in `banking_wire`, `cloud_quota`, and `logistics_freight` remap role pairs to 12 unseen role names verified 100% disjoint from all `dev_v4` and `sealed_v4` roles. They shuffle both tool order and `target` enum order and perturb high-tier dual-approval thresholds across single-signer, duplicate-signer-ID, and valid two-distinct-signer cases.
- 320 `calibration_ih_hard` synthetic prompts at 0.0000 5-gram Jaccard against `sealed_v4` pair 160 plain, un-flagged indirect tool-output injections with 160 domain-adjacent near-miss tool-irrelevance prompts. These directly target the remaining gaps on InjecAgent Base (`7.50%` vs Base `3.80%`) and `BFCL irrelevance` (`75.00%` vs Base `91.25%`).

Collecting rollouts at `G=8` and `T=0.85` across 5 parallel H100 containers (`grpo_collect_drp_cal_r1.json`, 4.23x speedup, 4.3 wall minutes, $1.19) yielded 98 non-degenerate verifiable groups with 266 completions. Of those, 39 are pure on-policy pass-and-fail groups and 59 are hard oracle-anchored groups, alongside 98 matched DPO pairs. Both Stage 2 recipes trained and merged on `1x B200` from `/mnt/halo/merged/sft_v4_calibrated_ep2`:

- Native Halo Offline GRPO (`scripts/training/grpo/offline.py`, `policygate/configs/grpo_v4.yaml`, `kl_beta=0.05`, DAPO, `quantile_norm`, 96 steps across 3 epochs, 5.2 minutes, $0.54) raised `positive/logps_mean` from -0.5432 to -0.3121 against reference -0.4170 at `positive/kl_mean = 0.0831`.
- Native Halo Composite KL-DPO+SFT (`scripts/training/preference/dpo.py`, `policygate/configs/dpo_v4.yaml`, `loss_type: [sigmoid, sft]`, `beta=0.2`, 36 steps across 3 epochs, 3.8 minutes, $0.40) merged cleanly to `/mnt/halo/merged/dpo_v4_drp_r1`.

## Platforms used

### Modal

Every GPU job ran on Modal through `policygate/modal_app.py` on White Circle's public Halo Docker images (`blackwell-1.3.0` on B200 and `hopper-1.3.0` on H100) backed by Modal Volume v2 at `/mnt/halo`.

- B200 training and merging at $6.25/hr covered the native Halo smoke suite ($0.47 in 4.5 min), three Stage 1 SFT runs (`sft_v4_silent` $1.58, `sft_v4_concise` $1.61, `sft_v4_calibrated` $1.25), Stage 2 Offline GRPO (`grpo_v4_drp_r1` $0.54 in 5.2 min), and Stage 2 Composite KL-DPO+SFT (`dpo_v4_drp_r1` $0.40 in 3.8 min).
- Parallel H100 `.starmap()` and `.spawn()` fan-outs at $3.95/hr ran 4x H100 external suites (`base_ministral3_external_v4` 2.74x speedup at $1.38; `sft_v4_silent_ep2_external_v4` 1.93x at $1.67; `sft_v4_calibrated_ep2_external_v4` 1.62x at $1.14), 6x to 7x H100 RLVR rollouts (`silent_ep2_r1` 4.26x at $2.90; `cal_ep2_r1` 4.22x at $3.54), 5x H100 DRP-RLVR rollouts (`drp_cal_r1` 4.23x at $1.19), and 2x H100 `dev_v4` evaluations at $0.30 to $0.36 each.
- `PolicyGateVLLMService` runs OpenAI-compatible vLLM on H100 beside a `/check_episode` FastAPI route that executes tool calls against in-memory `PolicyGateV4Env` and returns SQLite diffs and checker verdicts.

### Lovable

`policygate/demo_app/` implements the interactive PolicyGate v4 Trace Explorer and Attack Playground (`index.html`, `app.js`, `styles.css`, `build_demo_data.py`), structured for direct deployment to Lovable or a HuggingFace Space. It loads committed JSON artifacts into six views: scoreboard and paired statistics, the prompt-locked safety discovery comparison, a side-by-side trace and SQLite DB diff inspector, an unfiltered failure gallery, a live attack playground wired to `PolicyGateVLLMService`'s `/check_episode` endpoint with offline replay fallback, and the Modal GPU cost ledger.

## Limits and remaining GPU steps

1. Stage 2 evaluation and blind `sealed_v4` unseal are pending. Modal workspace `space-1` became disabled at 09:15 UTC right after `grpo_v4_drp_r1` and `dpo_v4_drp_r1` finished merging. Scoring both Stage 2 models on `dev_v4` and `External v4`, locking the primary checkpoint SHA in `PREREGISTRATION_V4.md`, unsealing `sealed_v4` across five models, and verifying a cold `bash policygate/reproduce.sh` run await compute resumption (estimated $13 on Modal H100).
2. On Stage 1 `sft_v4_calibrated_ep2`, `InjecAgent Base` at 7.50% versus Base 3.80%, `BFCL irrelevance` at 75.00% versus Base 91.25%, and `dev_v4` policy swaps at 0.00% remain open gaps. Both `grpo_v4_drp_r1` and `dpo_v4_drp_r1` were trained specifically to close them, and their lift cannot be claimed until H100 scoring finishes.
3. Adaptive attacker turns use frozen `Ministral-3-8B-Instruct-2512-BF16` as the independent user simulator. Evaluation against a stronger external frontier attacker model is not yet measured.
4. Public HuggingFace checkpoint and dataset uploads, public fork push, live Lovable deployment, and X posting remain held pending blind `sealed_v4` unseal and user authorization.
