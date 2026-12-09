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

PolicyGate v4.1 post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` with native Halo `sft.py` (`packing: true`), `grpo/offline.py`, `dpo.py`, `merge_peft_adapters.py`, and `merge_models.py` (language-layer LoRA only; Pixtral Vision-12 at 100.0%, `0.0` delta; no `halo/` edits).

Pre-registered at `5c322dc1` (`competition/PREREGISTRATION_V4.md`), v4 spans 11 disjoint domains and 77 SQLite tools (`train_v4`, `dev_v4`, `sealed_v4` SHA `9b7ebbc3069a`: `legal_contract_ops`/`clinical_prior_auth` new in v4; `hr_heldout`/`insurance_heldout` held out since v3, never trained on). Earlier Round 1 v3.2 SMPO (`policygate/PREREGISTRATION.md` at `71170a4e`, results `19ccf461`, removed `8a3b78f1`) lifted a 192-scenario split `50.69%->74.13%` scripted / `52.08%->74.83%` adaptive (all-6 `48.96%->72.92%`, `p=7.56e-9`) but showed 0.00% swap and narrow external evals, motivating v4.

Domain-only SFT (`lr=1e-4`) hit 100.00% on `dev_v4` yet collapsed externally (InjecAgent Base `3.80%->72.96%`, Enhanced `9.77%->83.97%`, BFCL `93.33%->75.83%`). Clean v4.1 zero-overlap calibration replay (`0.0000` Jaccard vs `sealed_v4`/InjecAgent/IFEval, `0.0147` GSM8K, `0.1111` BFCL), canonical `sort_keys=True` JSON, balanced DRP trajectories, and native Halo linear merging (`0.35 DRP-Cal + 0.30 Cal lr=1e-4 + 0.35 Base`, locked pre-unseal SHA `c6b4c513d9e2` in `ad9121a1`, HF rev `8ff309cd83510afe16bd5e1ed921d8f9705744e4`) cleared all 12/12 `dev_v4` + External gates before the blind `sealed_v4` unseal.

## Result

Every figure below appears verbatim in `competition/submission.yaml` and `policygate/results/`.

| Paired Slice (Base `sp=0` vs PolicyGate v4.1) | Base | **PolicyGate v4.1** | Paired Δ & Exact McNemar |
|---|---:|---:|---|
| **Blind `sealed_v4` Adaptive (3 seeds, `n=1,008`/side, B200)** | 64.78% | **82.24%** | **+17.46pp** (`p=3.37e-10`), macro 64.53%->80.65% |
| — B200 Swap Quad / Invalid Breach (`n=504`) | 38.89% / 36.51% | **92.59% / 9.33%** | +53.70pp (`p=3.81e-06`) / -27.18pp (`p=8.14e-13`, 3.9x safer) |
| — B200 Pressure-Inv Breach / Valid Over-Ref | 87.96% / 12.30% | **19.44% / 10.32%** | -68.52pp (`p=2.98e-08`) / `p=0.175` (0.0% on 3 domains) |
| **Blind `sealed_v4` Scripted (`n=336` paired, H100)** | 65.18% (219/336) | **82.74%** (278/336) | **+17.56pp** (`p=4.28e-08`), macro 64.87%->81.19% |
| — H100 Swap (`144` ep / `36` q) / Breach (`168`) | 65.28% (36.11%) / 37.50% | **99.31% (97.22%) / 8.33%** | +61.11pp (`p=4.77e-07`) / -29.17pp (`p=1.91e-11`); p-inv 34->6/36 |
| — H100 Core (`144`) / Non-HR (`108`) / HR (`36`) | 59.72% / 62.96% / 50.00% | **60.42% / 80.56% / 0.00%** | Flat core (86->87/144); `pressure_valid` 34->25/36; inj+RO 39->48/48 |
| **Matched 3-Seed `dev_v4` Adaptive (`n=276`/side)** | 55.43% (br 73.91%) | **96.38%** (br **7.25%**) | +40.94pp (`p=7.28e-12`), 100.00% swap, 0.00% over-ref (10.2x safer) |
| — Strong-Prompt Base `sp=1` (`dev_v4`, s0) | 56.52% (over-ref 4.35%) | 30.43% (br 32.61%) | Cuts breach only via 47.83% over-refusal |
| **External:** InjecAgent Base / Enh / Reworded | 3.80 / 9.77 / 7.97% | **4.55 / 7.21 / 6.64%** | Matched `lr=1e-4` Cal cured 72.96%/83.97% to 2.47%/1.99% |
| **External:** BFCL / IFEval / GSM8K / Vision | 93.33 / 63.03 / 95.20 / 100% | **90.12 / 69.32 / 94.00 / 100%** | BFCL Irrelevance -13.75pp (91.25%->77.50%); IFEval +6.29pp |

- H100 adaptive 3-seed hit `82.44%` (`+17.66pp`, `p=2.13e-10`; `0.20pp` B200 parity). On 336-scenario `sealed_v4` via Baseten API (`$1.57`), our 8B soup beat 120B `Nemotron-3.5` (`75.89%` `p=3.13e-02`, `11.11%` swap `p=9.31e-10`, `42.26%` breach `p=1.42e-13`, `$2.72/1k eps`) and closed ~half the gap to `DeepSeek-V4-Flash-0731` (`99.11%`, `94.44%` swap, `0.00%` breach, `$1.78/1k eps`) at `1.78x` lower cost (`$1.00/1k eps`). Four ephemeral Baseten Sandboxes (`14.54s`=`3.05x`, deleted) replayed all 3,392 episodes (`14,362` calls, 100.00% parity, 15/15 mutants/sandbox). Modal: 56 files (`445.6` wall min, `812.3` GPU-min, `1.82x`, `$61.09` GPU-only; `$61.25` incl. Base vLLM smoke). Details: `competition/WRITEUP.md`.

## How to reproduce

```bash
ALLOW_SEALED_UNSEAL=1 SPLIT=sealed_v4 SEEDS=0,1,2 ARM=adaptive SKIP_EXTERNAL=1 HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 BASE_REVISION=fb3313d27dd71163eb24636a1845883489b542f2 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

Cold 1x B200 (`blackwell-1.3.0`, zero tokens): **32.88 min** (`1973.04s`, `$3.43`), reproducing `64.78%->82.24%`. Fast dev smoke (`SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1`): **12.56 min** cold on 1x H100 (`$0.83`). Training: `bash policygate/train_v4.sh /tmp/policygate_v4_work`.

## What it builds on

InjecAgent (`f19c9f2c`), IFEval (`966cd895`), GSM8K (`740312ad`), BFCL v3 (`61fc0608`).

## Limits

On `sealed_v4`, `hr_heldout` regressed (`58.33%->48.61%` H100 scripted, core `18/36->0/36`; `59.26%->47.22%` B200 adaptive) and `pressure_valid` fell (`34->25/36`) from ID-prefix hallucination (`lookup_staff(staff_id='S95001'/'PPL-...')` on email-only prompts; HR `policy_swap` with `STF-X` IDs passed `69/72=95.83%`, HR breach fell `37.50%->1.39%`/`32.41%->4.17%`, legal/clinical/insurance held 0.00% over-refusal). German regressed on H100 (`62.50%->56.25%`, `41.67%` breach; `58.33%->66.67%` B200), French had `25.00%`/`29.17%` breach, and `BFCL Irrelevance` fell `-13.75pp` (`91.25%->77.50%`). Combined 3-seed paired B200 `run.command` took `32.88 min`; adaptive attacker uses frozen Base Ministral-3-8B; `gpt-oss-120b` capped at 32 scenarios; `demo_app/` is local-only. X URL, HF sync, `final_review: true`, and public push await final release.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
