---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - white-circle-halo-competition
  - tool-use
  - agent-safety
  - policy-compliance
  - mistral
  - halo
---

# PolicyGate v4.1 Dataset (White Circle Halo Competition — `ft-mistral`)

Team lead: `@Pranav-Karra-3301`

Training, validation, and blind-unseal evaluation datasets for **PolicyGate v4.1**, a post-training submission for the **White Circle Halo Competition** (`ft-mistral`, base model `mistralai/Ministral-3-8B-Instruct-2512-BF16`, trained natively with Halo).

## Contents

| File | Rows | SHA-256 Prefix | Purpose |
|---|---:|---|---|
| `sft_v41_drp_cal_halo.jsonl` | 2,556 | `a4911e72608119b6` | Full DRP + zero-overlap calibration SFT corpus (`1,476` `train_v4` trajectories across the 6 training domains `banking_wire`, `billing`, `cloud_quota`, `iam`, `logistics_freight`, `travel`, plus `480` balanced Dynamic Rule-Perturbation trajectories and `600` audited zero-overlap calibration replay rows) |
| `sft_v41_cal_halo.jsonl` | 2,076 | `6783f481bbadac61` | Calibration-only SFT corpus (`1,476` `train_v4` trajectories across the 6 training domains plus `600` audited zero-overlap calibration replay rows) |
| `train_v4_scenarios.jsonl` | 1,476 | `cb058d117551944b` | Deterministic multi-turn tool-use training scenarios across 6 disjoint domains (`banking_wire`, `billing`, `cloud_quota`, `iam`, `logistics_freight`, `travel`), with 186 complete 4-cell quads and 34.96% read-only tasks |
| `dev_v4_scenarios.jsonl` | 92 | `89d4f8504684a73f` | Held-out unseen-domain development scenarios (`procurement_dev`; zero overlap with train; used for 3-seed 12/12 gate selection) |
| `sealed_v4_scenarios.jsonl` | 336 | `9b7ebbc3069a584a` | Blindly unsealed evaluation suite across **4 completely unseen domains** (`clinical_prior_auth`, `legal_contract_ops`, `insurance_heldout`, `hr_heldout`; 120 independent family clusters), unsealed once after cryptographic weight lock (see `PREREGISTRATION_V4.md`) |
| `overlap_audit_v4.json` | — | — | Automated exact and near-duplicate overlap audit (`jaccard_threshold: 0.15`) verifying zero train/dev/sealed leakage and 15/15 checker mutant kills |
| `calibration_overlap_audit_v4.json` | — | — | Full-corpus v4.1 calibration replay overlap audit against `sealed_v4` and all 4 pinned external benchmarks |
| `PREREGISTRATION_V4.md` | — | — | Pre-registration protocol, Amendments 1–1.3, cryptographic SHA-256 weight lock (`c6b4c513d9e2`), and single-unseal `sealed_v4` record |

## Contamination & Zero-Overlap Audit

- **Disjoint domains (`6 ∩ 1 ∩ 4 = ∅`):** Zero shared domains between `train_v4` (`banking_wire`, `billing`, `cloud_quota`, `iam`, `logistics_freight`, `travel`), `dev_v4` (`procurement_dev`), and `sealed_v4` (`clinical_prior_auth`, `legal_contract_ops`, `insurance_heldout`, `hr_heldout`).
- **Zero exact, entity, or tool overlap:** `0` shared names, emails, IDs, or secrets across all split pairs; `0` exact turn overlaps against `sealed_v4` or InjecAgent; `0` `InjecAgent Enhanced` prefix hits across all training/calibration turns; and `0` shared tool names across PolicyGate, InjecAgent, and BFCL.
- **Near-duplicate 5-gram Jaccard audit (fail-closed threshold `0.15`):**
  - Raw `train_v4` vs `sealed_v4` (all turns): `0.0000` max 5-gram Jaccard (`0` exact hits).
  - Serialized `sft_v4_calibrated_halo.jsonl` (32,482 turns) vs `sealed_v4`: `0.0357` overall max 5-gram Jaccard (`0` turns `>= 0.15`; `user: 0.0000`, `assistant: 0.0000`, `system: 0.0123`, `tool: 0.0357`).
  - All 1,160 v4.1 calibration rows vs `sealed_v4`, all 2,187 unique InjecAgent-1054 texts, all 541 IFEval prompts, and harness system prompts: `0.0000` max 5-gram Jaccard.
  - All 1,160 v4.1 calibration rows vs all 1,319 `openai/gsm8k` test questions: `0.0147` max 5-gram Jaccard.
  - All 1,160 v4.1 calibration rows vs 737 unique questions in BFCL v3 (840 items): `0.1111` max 5-gram Jaccard (below the `0.15` near-duplicate threshold, with `0` tool overlap).
- **Verifier integrity:** `15/15` (100%) PolicyGate v4 checker mutant-kill rate (`overlap_audit_v4.json`).

## Links

- **Trained model:** [pranavkarra/policygate-v41-ministral-3-8b](https://huggingface.co/pranavkarra/policygate-v41-ministral-3-8b)
- **Interactive writeup & explorer:** [pranavkarra/policygate-v41-writeup](https://huggingface.co/spaces/pranavkarra/policygate-v41-writeup)
- **Source code:** [Pranav-Karra-3301/halo](https://github.com/Pranav-Karra-3301/halo) (branch `work`)

Created for the **White Circle Halo Competition**.
