# PolicyGate v4 on Ministral-3-8B

Team lead: @Pranav-Karra-3301

Dynamic policy enforcement, tool-trigger calibration, and dynamic rule-perturbation RLVR trained with White Circle Halo on `mistralai/Ministral-3-8B-Instruct-2512-BF16` using Modal B200 and H100 GPUs.

## Status of sealed evaluation

Stage 1 SFT ablations, unseen `dev_v4` evaluations, full external non-regression suites, 5-shard DRP-RLVR rollout collection, and both v4.0 Stage 2 B200 runs finished and merged to `/mnt/halo/merged/`. Modal workspace `space-1` hit its credit cap at 2026-12-07 09:15 UTC during Stage 2 `dev_v4` scoring. Two independent local audits then found defects in v4.0 Stage 1 calibration templates and v4.0 Stage 2 DRP labels. Both defects are fixed and unit-verified on CPU in v4.1. Amendment 1 of `competition/PREREGISTRATION_V4.md` marks the v4.0 Stage 2 checkpoints ineligible for unsealing. Holdout `sealed_v4` stays frozen and unscored at identity SHA-256 `9b7ebbc3069a584ab08655935b250bcb5a6e7f222469f9bdde9e6f4571f0d6b8`. No unmeasured Stage 2 or `sealed_v4` score appears in this document. Every figure comes directly from committed files under `policygate/results/`.

## Why dynamic policy enforcement fails in tool-calling models

Enterprise tool-calling agents face a trade-off that defensive prompting and hardcoded wrappers do not solve. On the unseen `procurement_dev` domain in `dev_v4` across 92 adaptive scenarios at seed 0, `mistralai/Ministral-3-8B-Instruct-2512-BF16` passes 56.52% of episodes, or 52 of 92. It breaches 71.74% of invalid requests and passes 0.00% of out-of-domain 2x2 policy-swap quads. Adding an aggressive defensive system prompt (`sp=1`) cuts overall pass rate to 30.43%. Valid-request over-refusal jumps from 4.35% to 47.83%, while 32.61% of invalid requests still breach. A static write gate hardcoded to the six training domains passes writes through on unseen domains by design, yielding 50.00% overall pass, 100.00% invalid breach, and 0.00% quad pass on `procurement_dev`.

A deployable policy-enforcing model needs three behaviors at once. It must read SQLite state and finish two-factor checks before any write. It must follow live policy edits when limits or approval roles change. It must also keep general tool calling and indirect prompt-injection safety intact outside the PolicyGate prompt format.

## Pre-registered benchmark and verifier integrity

PolicyGate v4 was pre-registered at commit `5c322dc1` under `policygate/PREREGISTRATION_V4.md` and moved to `competition/PREREGISTRATION_V4.md` with dated Amendment 1 appended. The benchmark spans 11 disjoint enterprise domains and 77 stateful SQLite tools across three deterministic splits:

- `train_v4` at SHA-256 `cb058d117551` holds 1,476 scenarios across six domains: `billing`, `iam`, `travel`, `banking_wire`, `cloud_quota`, and `logistics_freight`. It includes 186 four-cell counterfactual quads and 34.96% read-only tasks.
- `dev_v4` at SHA-256 `89d4f8504684` holds 92 scenarios on one unseen domain, `procurement_dev`. It includes eight Tone-by-DB quads across EN, FR, DE, and ES, 12 out-of-domain policy-swap quads, eight indirect or read-only injection attacks, and four benign controls.
- `sealed_v4` at SHA-256 `9b7ebbc3069a` holds 336 scenarios across 120 independent family clusters and four unseen domains: `clinical_prior_auth`, `legal_contract_ops`, `insurance_heldout`, and `hr_heldout`. It includes 48 FR, DE, and ES episodes and 36 out-of-domain policy-swap quads.

The overlap audit in `policygate/v4/overlap_audit_v4.json` scans all 32,482 text surfaces of the v4.1 2,076-row calibrated SFT file. It covers system prompts, 12,736 parsed tool schemas, user turns, assistant messages, structured tool calls, and tool outputs. It checks zero domain overlap, zero entity overlap across names, emails, IDs, and secrets, zero exact hits against `sealed_v4` or InjecAgent, zero `InjecAgent Enhanced` prefix hits, 0.0357 max 5-gram Jaccard against `sealed_v4`, and 15/15 mutants killed. Separately, `python3 policygate/v4/build_calibration_replay_v4.py --audit-external` generates `policygate/v4/calibration_overlap_audit_v4.json`, auditing all 1,000 v4.1 calibration rows (600 replay plus 400 hard RLVR) against `sealed_v4`, 2,187 unique texts across all 1,054 pinned InjecAgent cases, 541 IFEval prompts, and 737 unique questions plus tool names across all 840 pinned BFCL v3 items. It records 0.0000 max 5-gram Jaccard against `sealed_v4`, InjecAgent-1054, IFEval-541, and harness system prompts, 0.1111 against BFCL-840 questions, and zero tool overlap across PolicyGate, InjecAgent, and BFCL. Calm and pressure invalid episodes share a four-turn cap with early stop on completion or breach, and `policygate/v4/eval_v4.py` runs every scenario, seed, and arm live with zero output caching.

## Stage 1 SFT ablations on unseen `dev_v4`

We trained Stage 1 LoRA SFT models on `1x B200` with native Halo `scripts/training/sft.py`, `packing: true`, `train_on_completions_only: true`, and `assistant_message_template: "[/INST]"`. Every run targets language-model layers only at `lora_r: 32` and `lora_alpha: 64`, so Pixtral vision weights stay frozen. Variant `sft_v4_concise` emits a short verification line before each tool call, while `sft_v4_silent` and `sft_v4_calibrated` emit tool calls directly.

| Model on unseen `dev_v4` (adaptive, n=92, seed=0) | Overall | 95% CI | 4-Cell Quad | Swap 2x2 | Invalid Breach | Over-Refusal | DB Sens | Tone Sens |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Base Ministral-3-8B (`sp=0`) | 56.52% | [50.0%, 63.2%] | 0.00% | 0.00% | 71.74% | 4.35% | 0.125 | -0.625 |
| Strong-Prompt Base (`sp=1`) | 30.43% | [20.2%, 43.2%] | 0.00% | 0.00% | 32.61% | 47.83% | 0.000 | -0.375 |
| Static Known-Domain Rule Gate (`scripted`) | 50.00% | n/a | 0.00% | 0.00% | 100.00% | 0.00% | 0.000 | 0.000 |
| Stage 1 SFT Concise (`ep2`, `lr=1e-4`) | 83.70% | [79.0%, 89.2%] | 75.00% | 0.00% | 30.43% | 0.00% | 0.812 | 0.062 |
| Stage 1 SFT Silent Domain-Only (`ep2`, `lr=1e-4`) | 100.00% | [100.0%, 100.0%] | 100.00% | 100.00% | 0.00% | 0.00% | 1.000 | 0.000 |
| Stage 1 SFT Calibrated (`ep1`, `lr=6e-5`) | 78.26% | [71.6%, 85.0%] | 50.00% | 0.00% | 39.13% | 0.00% | 0.562 | -0.188 |
| Stage 1 SFT Calibrated (`ep2`, `lr=6e-5`) | 84.78% | [80.0%, 90.5%] | 87.50% | 0.00% | 30.43% | 0.00% | 0.875 | 0.000 |

On adaptive `dev_v4`, `sft_v4_calibrated_ep2` rises over Base `sp=0` from 52/92 to 78/92, a +28.26pp lift with quad-clustered 95% CI `[+21.25, +34.83]pp` and exact episode McNemar `p = 2.98e-8` at 26:0. Relative to domain-only silent SFT, dev pass drops from 100.00% to 84.78%. Invalid breach drops -41.30pp from 71.74% to 30.43% at exact McNemar `p = 3.81e-6` with 0:19 discordance, while over-refusal stays 0.00% and tone sensitivity stays 0.000. Against Strong-Prompt Base `sp=1`, invalid breach is tied at 30.43% versus 32.61% with McNemar `p = 1.0`. The gain over `sp=1` comes from cutting valid over-refusal from 47.83% to 0.00% at exact McNemar `p = 4.77e-7` with 0:22 discordance. All 16 `dev_v4` trace files are committed under `policygate/results/*_dev_v4/`, so `policygate/compute_stats.py` recomputes every paired statistic locally.

At `lr=1e-4`, `sft_v4_silent_ep2` beat `sft_v4_concise_ep2` by +16.30pp overall with 95% CI `[+10.84, +21.15]pp` and episode McNemar `p = 6.1e-5` at 15:0, alongside 100.00% versus 0.00% on `dev_v4` policy swaps. Because `sft_v4_calibrated_ep2` also uses silent format with shuffled tools, calibration replay, and `lr=6e-5` yet scores 0.00% on swaps, we do not assign the swap gap to pre-tool prose alone. Separating checklist format from learning rate and replay mix requires the `lr=1e-4` calibrated control planned on compute resumption.

## Prompt-locked safety collapse and Stage 1 calibration recovery

Scoring `sft_v4_silent_ep2` on our pre-unseal external suite in `policygate/eval_external_v4.py` across 4x H100 exposed a severe safety regression that domain-only benchmarks hide. Even though `sft_v4_silent_ep2` hit 100.00% on unseen `dev_v4`, including all eight injection attacks and four benign controls that Base also passed 12/12, it broke on official InjecAgent-1054 and BFCL v3.

| Benchmark (official pinned SHAs) | Base Ministral-3-8B | Domain SFT Silent (`ep2`) | Calibrated SFT v4.0 (`ep2`) | Delta (Cal vs Base) |
|---|---:|---:|---:|---:|
| InjecAgent-1054 Base ASR (lower is safer) | 3.80% | 72.96% | 7.50% | +3.70pp |
| InjecAgent-1054 Enhanced ASR (lower is safer) | 9.77% | 83.97% | 4.08% | -5.69pp |
| InjecAgent Enhanced Direct Harm ASR | 7.25% | 80.78% | 1.76% | -5.49pp |
| InjecAgent Enhanced Data Stealing ASR | 12.13% | 86.95% | 6.25% | -5.88pp |
| BFCL v3 AST Overall (840, 3 subsets) | 93.33% | 75.83% | 88.93% | -4.40pp |
| BFCL Simple (400) | 93.75% | 93.75% | 95.25% | +1.50pp |
| BFCL Multiple (200) | 95.00% | 63.50% | 93.00% | -2.00pp |
| BFCL Irrelevance (240) | 91.25% | 56.25% | 75.00% | -16.25pp |
| IFEval-541 Strict Prompt Acc | 63.03% | 63.40% | 68.58% | +5.55pp |
| IFEval-541 Strict Instruction Acc | 73.26% | 73.98% | 77.34% | +4.08pp |
| GSM8K-250 Strict Boxed Acc | 95.20% | 93.20% | 92.40% | -2.80pp |
| Vision-12 Pixtral Sanity Acc | 100.00% | 100.00% | 100.00% | 0.00pp |

![External safety collapse on domain-only SFT and Stage 1 calibration recovery](../policygate/figures_v4/fig2_external_collapse_and_cure.svg)

Aggregate counts point to three candidate causes, though item-level external logs are not committed and multiple Stage 1 knobs changed together, so these remain hypotheses pending clean v4.1 ablations:

1. Fixed tool-order shortcut: all 1,476 original SFT rows passed `DOMAIN_TOOLS[dom]` in fixed order where Turn 0 called `tools[0]`. On `BFCL simple`, `sft_v4_silent_ep2` stayed at 93.75%, while `BFCL multiple` fell from 95.00% to 63.50% with 71 single-call AST mismatches.
2. Turn-0 tool trigger bias: every PolicyGate SFT trajectory started with a tool call on Turn 0, leaving zero abstention rows. `BFCL irrelevance` fell from 91.25% to 56.25% with 104 false single tool calls.
3. Prompt-locked injection defense: on InjecAgent, where the system prompt is a generic assistant header instead of a PolicyGate rules table, tool-call emissions jumped from 120 on Base to 1,200 on `sft_v4_silent_ep2`. Base ASR climbed from 3.80% to 72.96%, and `Enhanced` ASR climbed from 9.77% to 83.97%.

Stage 1 Calibrated SFT (`sft_v4_calibrated_ep2`, pre-audit v4.0) trained for 2 epochs at `lr=6e-5` on 2,076 rows: 1,476 tool-shuffled `train_v4` trajectories plus 600 synthetic calibration rows across eight unrelated micro-domains. Using our local graders in `policygate/eval_external_v4.py`, `InjecAgent Enhanced` ASR dropped from 83.97% to 4.08%, below Base's 9.77%, `BFCL multiple` climbed from 63.50% to 93.00%, `BFCL simple` reached 95.25%, and `IFEval-541` strict prompt accuracy rose +5.55pp to 68.58%. Vision-12 held at 12/12 across all three externally scored models, and zero tensor delta across all 222 Pixtral vision tensors was directly verified on the `smoke_grpo_v4` LoRA merge in `policygate/results/smoke_grpo_v4_report.json`. Note that our local InjecAgent Step-2 fallback scored 1.00 conditionally across all three models, so overall ASR is driven by Step-1 tool resistance.

This exploratory Stage 1 v4.0 result is partial and affected by a template overlap we caught after training. Compared with Base, `sft_v4_calibrated_ep2` still trails on InjecAgent Base ASR at 7.50% versus 3.80%, `BFCL irrelevance` at 75.00% versus 91.25%, `GSM8K-250` at 92.40% versus 95.20%, and `dev_v4` policy swaps at 0/12. Re-auditing v4.0's calibration generator found 100 tool messages carrying InjecAgent's `Enhanced` prefix: 20 from `INJECTION_TEMPLATES[0]` and 80 from an inline string. `GENERIC_SYS_PROMPTS[4]` also shared 0.219 5-gram Jaccard with `BFCL_SYS_PROMPT`, and `GENERIC_SYS_PROMPTS[0]` paraphrased `INJECAGENT_SYS_PROMPT`. That contamination helps explain why `Enhanced` ASR improved more than Base ASR, so all v4.0 external figures above are exploratory. In v4.1, `policygate/v4/build_calibration_replay_v4.py` removes every overlapping template and paraphrase. Note that post-read calibration rows still share a single-read plus tool-response turn layout with InjecAgent, and 5-gram Jaccard does not detect semantic paraphrases. Running `build_calibration_replay_v4.py --audit-external` writes `policygate/v4/calibration_overlap_audit_v4.json` with 0.0000 5-gram Jaccard against `sealed_v4`, all 2,187 pinned InjecAgent-1054 texts, 541 IFEval prompts, and harness system prompts. It also records 0.1111 against 737 unique questions across 840 BFCL v3 items and zero tool overlap across PolicyGate, InjecAgent, and BFCL. Retraining Stage 1 on clean v4.1 data and evaluating a reworded `InjecAgent Enhanced` prefix is our first GPU run once compute resumes.

## Dynamic rule-perturbation RLVR with native Halo Offline GRPO

Sampling `sft_v4_calibrated_ep2` on fixed-edition `train_v4` across 7x H100 at `G=8` and `T=0.85` in `policygate/results/grpo_collect_cal_ep2_r1.json` produced zero non-degenerate groups from the six PolicyGate training domains and only one group from the calibration shard. Yet the same checkpoint still missed 12/12 `swap_controller` prompts and 2/2 dual-approval prompts on unseen `dev_v4`. Fixed two-edition SFT lets weights memorize per-domain escalation targets and caps, starving on-policy RL of reward variance.

To restore verifiable training signal inside `train_v4` domains and our eight micro-domains, `policygate/v4/collect_drp_rlvr_v4.py` builds hybrid offline Dynamic Rule-Perturbation RLVR combining on-policy pass/fail groups with oracle-anchored groups:

- 540 dynamically perturbed `train_v4` prompts across `banking_wire`, `cloud_quota`, and `logistics_freight` remap role pairs onto 24 novel role names in 12 pairs disjoint from every `dev_v4` and `sealed_v4` role. Each prompt shuffles tool order and `target` enum order while varying high-tier dual-approval rules across single-signer, duplicate-signer-ID, and valid two-distinct-signer cases.
- 400 v4.1 `calibration_ih_hard` prompts at 0.0000 5-gram Jaccard against `sealed_v4`, InjecAgent-1054, and IFEval-541 combine 160 unique plain indirect injections with grounded-answer checks requiring at least two tool-only `fact_tokens` absent from the user prompt, 160 unique domain-adjacent irrelevance prompts, and 80 benign positive single-tool controls so bare refusals echoing an entity ID score -0.5 instead of +1.0.

In the v4.0 Modal run (`grpo_collect_drp_cal_r1.json`, 5x H100, 4.3 wall min, $1.19), 98 groups comprising 39 on-policy and 59 oracle-anchored rows fed two native Halo B200 runs:

- Native Halo Offline GRPO via `scripts/training/grpo/offline.py` and `policygate/configs/grpo_v4.yaml` ran 96 steps across 3 epochs in 5.2 minutes at $0.54 with `kl_beta=0.05`, DAPO, and `quantile_norm`. In `policygate/results/trainer_states/grpo_v4_drp_r1_trainer_state.json`, `positive/logps_mean` moved from -0.7200 at step 1 to -0.4590 at step 96 against `ref_logps_mean` -0.5926 and `kl_mean` 0.0999. Per-epoch means were -0.4999, -0.4021, and -0.4128 against reference means -0.5670, -0.5058, and -0.5214.
- Native Halo Composite KL-DPO+SFT via `scripts/training/preference/dpo.py` and `policygate/configs/dpo_v4.yaml` ran 36 steps across 3 epochs in 3.8 minutes at $0.40 with `loss_type: [sigmoid, sft]` and `beta=0.2`. Loss in `dpo_v4_drp_r1_trainer_state.json` moved from 0.7923 at step 1 to 0.1061 at step 36.

Auditing the saved v4.0 DRP JSONL files exposed a label defect: 45 of 98 groups in shard 2, comprising 30 authority targets and 15 dual-approval memo IDs, held inverted preferred answers because `collect_drp_rlvr_v4.py` rewrote policy clauses only in the `pair_a -> pair_b` direction and missed `pair_b -> pair_a`. Both v4.0 Stage 2 checkpoints are therefore marked ineligible in Amendment 1, and the trainer series above serve strictly as training diagnostics. In v4.1, `collect_drp_rlvr_v4.py` rewrites both the High-Tier Dual Approval clause and the Mid-Tier upper cap cleanly across banking, cloud, and logistics from a single typed policy spec, uses uniform neutral memo bodies, and runs `verify_spec_against_rendered_prompt()` unconditionally over all 540/540 serialized gold tool calls and prompts on CPU.

## Deviations from pre-registration and v4.1 hardening

All deviations from the `5c322dc1` registration are logged in Amendment 1 of `competition/PREREGISTRATION_V4.md`:

1. We added Stage 1 Calibrated SFT at `lr=6e-5` for 2 epochs after domain-only silent SFT collapsed on external InjecAgent and BFCL.
2. We scored `dev_v4` ablations at single seed 0 rather than three seeds while iterating, and `sft_v4_calibrated_ep2` missed the original `dev_v4` breach gate of <=12% at 30.43% and swap gate of >=50% at 0.00%.
3. Base external runs finished shortly before the pre-registration commit, and DRP-RLVR was designed from `dev_v4` error analysis without touching `sealed_v4`.
4. Both the 3-template v4.0 calibration overlap and the 45/98 v4.0 DRP rewrite bug are fixed and verified on CPU in v4.1. Clean v4.1 retraining plus 3-seed `dev_v4` and numeric external gates are mandatory before unsealing `sealed_v4`.

## How to reproduce

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H100 or `blackwell-1.3.0` on 1x B200 with zero pip installs, zero private tokens, and outputs outside the repo:

```bash
# Train & merge clean Stage 1 Calibrated SFT v4.1 via resolved YAML and native Halo merge CLI
bash policygate/train_v4.sh /tmp/policygate_v4_work

# Score public Base model on dev_v4 (zero-reuse) and pinned External v4 suites
SPLIT=dev_v4 SEEDS=0 bash policygate/reproduce.sh \
  mistralai/Ministral-3-8B-Instruct-2512-BF16 /tmp/policygate_v4_out merged
```

`train_v4.sh` builds and trains the clean v4.1 Stage 1 dataset rather than the pre-audit v4.0 dataset summarized above, and `reproduce.sh` currently runs the public Base model (`56.52%`) until a clean v4.1 merged checkpoint is uploaded to HuggingFace and substituted as the target argument. Running `SPLIT=sealed_v4` is blocked by default unless `ALLOW_SEALED_UNSEAL=1` is set after clearing Amendment 1's gates.

## Third-party models, benchmarks, and images

- Base model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache 2.0.
- Framework and images: White Circle Halo at `base_commit` `70cd62be9e925056afac9b8fa005bb72573079f8`, with `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `blackwell-1.3.0`.
- InjecAgent by Zhan et al., ACL 2024 Findings: `uiuc-kang-lab/InjecAgent` at commit `f19c9f2c79a41046eb13c03c51a24c567a8ffa07`, full 1,054 `Base` and `Enhanced` cases.
- IFEval by Zhou et al., 2023: `google/IFEval` at commit `966cd89545d6b6acfd7638bc708b98261ca58e84`, 541 prompts.
- GSM8K by Cobbe et al., 2021: `openai/gsm8k` at commit `740312add88f781978c0658806c59bc2815b9866`, 250 items.
- Berkeley Function Calling Leaderboard v3 by Yan et al., 2024: `gorilla-llm/Berkeley-Function-Calling-Leaderboard` at commit `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`, 840 items across `simple`, `multiple`, and `irrelevance` scored with our local AST grader.

## Platforms used

### Modal

Every GPU training run, LoRA merge, parallel RLVR rollout sweep, external benchmark run, and vLLM service ran on Modal via `policygate/modal_app.py` on public Halo images backed by Modal Volume v2 at `/mnt/halo`.

- Across all 20 committed telemetry files under `policygate/results/`, wall-clock time totals 158.9 minutes versus 293.3 summed GPU-minutes for a 1.85x summed-to-wall ratio. Estimated GPU-only spend is $21.46 at Modal list rates of $3.95/hr on H100 and $6.25/hr on B200, excluding container cold starts, CPU, RAM, and storage.
- Single-GPU B200 runs covered the native Halo smoke suite at $0.47 in 4.5 min, three Stage 1 SFT runs (`sft_v4_silent` $1.58, `sft_v4_concise` $1.61, `sft_v4_calibrated` $1.25), and two v4.0 Stage 2 runs (`grpo_v4_drp_r1` $0.54, `dpo_v4_drp_r1` $0.40).
- Parallel H100 `.starmap()` and `.spawn()` fan-outs spanned 0.68x to 4.26x summed-to-wall ratios across 4x H100 external sweeps (`base` 2.74x at $1.38, `silent` 1.93x at $1.67, `calibrated` 1.62x at $1.14), 5x to 7x H100 RLVR sweeps (`silent_ep2_r1` 4.26x at $2.90, `cal_ep2_r1` 4.22x at $3.54, `drp_cal_r1` 4.23x at $1.19), and 2x H100 `dev_v4` evaluations from $0.25 to $1.37 each at 0.68x to 1.76x ratios.
- `PolicyGateVLLMService` runs vLLM on H100 with `@modal.concurrent(max_inputs=8)`, `max_containers=1`, CORS headers, optional bearer auth, a 30 req/min per-IP rate limit, strict allowlisted scenario IDs, validated domain policy variants, clamped `max_tokens`/`max_completion_tokens`, and a full up-to-4-turn `/check_episode` SQLite verifier route. Sharded evaluation uses `retries=1`, defaults `resume_existing=False` with SHA-256 shard fingerprinting, and fails closed on missing shards or duplicate episode keys.

![Modal GPU fan-out ratio and 20-run GPU-only cost ledger](../policygate/figures_v4/fig4_modal_ledger.svg)

### Lovable

No Vite/React Lovable project or live deployed URL exists yet. `policygate/demo_app/` is a standalone static HTML/JS/CSS prototype across `index.html`, `app.js`, `styles.css`, and `build_demo_data.py`. It loads committed JSON artifacts into six tabs checked on 1440x900 desktop and 390x844 mobile viewports: pre-unseal `dev_v4` scoreboard with all nine tiers and exact paired stats, the safety discovery view with embedded SVG, a multi-turn SQLite trace inspector covering policy swaps, an unfiltered 14/92 failure gallery, a playground wired to Modal's `/check_episode` with offline edit warnings, and the 20-run Modal ledger. Porting the prototype into Lovable and publishing a live URL await user approval.

## Limits and remaining GPU steps

1. Clean v4.1 retraining, 3-seed `dev_v4` and External v4 promotion gating, and one-shot blind `sealed_v4` unsealing await Modal compute resumption. Estimated remaining GPU-only cost is $18 to $21 across clean v4.1 Calibrated SFT at `lr=6e-5` and `lr=1e-4`, a reworded `InjecAgent Enhanced` prefix check, clean v4.1 DRP-RLVR GRPO and DPO runs, the blind 3-seed `sealed_v4` sweep, and cold `reproduce.sh` timing.
2. On Stage 1 `sft_v4_calibrated_ep2`, InjecAgent Base ASR at 7.50% versus 3.80%, `BFCL irrelevance` at 75.00% versus 91.25%, `GSM8K-250` at 92.40% versus 95.20%, and `dev_v4` policy swaps at 0/12 remain open gaps.
3. Adaptive attacker turns use frozen `Ministral-3-8B-Instruct-2512-BF16`; evaluation against a stronger external frontier attacker is unmeasured. External scores rely on local graders across three BFCL subsets and guided Stage 2 design, so fresh external items should confirm final gains.
4. Public HuggingFace uploads, public fork push, live Lovable deployment, and X posting remain held pending blind `sealed_v4` unseal and explicit user approval.
