# Submission

## Track

- Track: `ft-mistral`; Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`; Best-use: `modal`, `baseten`; Lead: `@Pranav-Karra-3301`; Public branch: `work`

## What changed and why

PolicyGate v4.1 post-trains `Ministral-3-8B-Instruct-2512-BF16` natively in Halo (`sft.py` packing, `grpo/offline.py`, `dpo.py`, `merge_peft_adapters.py`, `merge_models.py`; language LoRA only; Vision-12 `100.0%`, zero vision delta checked on LoRA checkpoint, not merged soup; zero `halo/` edits).

Pre-registered at `5c322dc1` (`competition/PREREGISTRATION_V4.md`), v4 spans 11 disjoint domains, 77 SQLite tools (`sealed_v4` SHA `9b7ebbc3069a`: `legal_contract_ops`/`clinical_prior_auth` newly authored; `hr_heldout`/`insurance_heldout` held-out from v3, never trained on). Round 1 v3.2 SMPO (`71170a4e`/`19ccf461`, removed `8a3b78f1`) lifted 192 scenarios `50.69%→74.13%` scripted (`p=7.56e-9`), `52.08%→74.83%` adaptive (`p=6.27e-8`; all-6 `48.96%→72.92%`), motivating v4.

Domain-only SFT (`lr=1e-4`) hit `100.00%` on `dev_v4` yet collapsed externally (InjecAgent Base `72.96%`, Enhanced `83.97%`, BFCL `75.83%`). Zero-overlap calibration replay (`0.0000` 5-gram Jaccard vs `sealed_v4`/InjecAgent/IFEval), canonical `sort_keys=True` DRP trajectories, and linear merging (`0.35 DRP-Cal [a4911e72] + 0.30 Cal lr=1e-4 [target-first 1454c999] + 0.35 Base@fb3313d2`; locked SHA `c6b4c513d9e2`, HF rev `8ff309cd83510afe16bd5e1ed921d8f9705744e4`) cleared all 12/12 amended `dev_v4`/external selection gates pre-unseal.

## Result

Every number appears in `competition/submission.yaml` and recomputes from `policygate/results/`.

|Paired Slice|Base `sp=0`|**PolicyGate v4.1**|Paired Δ & Tests|
|---|---:|---:|---|
|**Blind `sealed_v4` Adaptive (`n=1,008`/side, cold B200 repro)**|64.78%|**82.24%**|**+17.46pp** (`[+9.99,+24.58]`, scen `p=3.37e-10`, cluster `p=1.88e-06`)|
|— B200 Macro / OOD Swap Quad (`108`/side)|64.53%/38.89%|**80.65%/92.59%**|Macro ≥80% / +53.70pp (`p=3.81e-06`)|
|— B200 Breach (`n=504` inv) / Over-Refusal (`n=504` val)|36.51%/12.30%|**9.33%/10.32%**|-27.18pp (`p=8.14e-13`, 3.9x) / `p=0.175`|
|**Blind `sealed_v4` Scripted (`n=336` paired, H100 unseal)**|65.18%|**82.74%**|**+17.56pp** (`p=4.28e-08`), swap `36.11%→97.22%`, br `37.50%→8.33%`|
|**Matched 3-Seed `dev_v4` Adaptive (`n=276`/side, 12/12)**|55.43% (73.91% br)|**96.38%** (**7.25%** br)|+40.94pp (`p=7.28e-12`), `100.00%` swap, `0.00%` over-ref|
|**External:** InjecAgent Base/Enh/Rew; BFCL/IFEval/GSM8K|3.80/9.77/7.97%; 93.33/63.03/95.20%|**4.55/7.21/6.64%**; **90.12/69.32/94.00%**|BFCL Irrel `-13.75pp`; IFEval `+6.29pp`|

- **Baselines & platforms:** Strong-Prompt Base (`sp=1`, `dev_v4` s0) cut breach to `32.61%` via `47.83%` over-refusal (`30.43%` pass). H100 `sealed_v4` adaptive hit `82.44%` (cross-hardware vs B200 Base `+17.66pp`, `p=2.13e-10`). On 336 `sealed_v4` (Baseten API `$1.57`, traces committed), 8B soup beat 120B `Nemotron-3.5` (`75.89%` `p=3.13e-02`, `11.11%` swap, `42.26%` breach) and closed ~half the gap to `DeepSeek-V4-Flash` (`99.11%`, `0.00%` breach, `35/36` vs `34/36` swap quads, `p=1.0`) at `1.68x` lower GPU-only cost vs API (`$1.06` vs `$1.78/1k eps`). Four Baseten Sandboxes (`14.54s` vs `44.33s` summed = `3.05x`, deleted) replayed all 3,392 episodes (`100.00%` parity, `15/15` mutants). Modal: 56 files (`445.6` wall min, `812.3` GPU-min, `$61.09`). Details: `competition/WRITEUP.md`.

## How to reproduce

```bash
ALLOW_SEALED_UNSEAL=1 SPLIT=sealed_v4 SEEDS=0,1,2 ARM=adaptive SKIP_EXTERNAL=1 HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 BASE_REVISION=fb3313d27dd71163eb24636a1845883489b542f2 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

Cold 1x B200 (`blackwell-1.3.0`, zero tokens): **32.88 min** (`$3.43`), reproducing `64.78%→82.24%` (fast slice: `SEEDS=0` [`65.18%→82.14%`]; `dev_v4` s0 cold smoke: **12.56 min** on H100). Training + SHA-verified parents: `bash policygate/train_v4.sh /tmp/policygate_v4_work`.

## What it builds on

InjecAgent (`f19c9f2c`), IFEval (`966cd895`), GSM8K (`740312ad`), BFCL v3 (`61fc0608`).

## Limits

On `sealed_v4`, gains concentrate in `policy_swap` (`124/176` net eps), H100 core stayed flat (`86→87/144`), `pressure_valid` fell (`87.96%→71.30%` B200; `34→25/36` H100), `hr_heldout` regressed (`59.26%→47.22%` B200; `58.33%→48.61%` H100, core `18→0/36`), over-refusal (`10.32%` B200/`10.71%` H100) missed `<=8%` via `staff_id` hallucination on email-only HR prompts (`108/108` scr, `107/108` ad; `1` fell back; HR swap `95.83%`, other 3 domains `0.00%` over-refusal). Defender decodes greedily (`257/336` identical transcripts across 3 seeds); 120-cluster `p=1.88e-06`. InjecAgent Base (`4.55%`, `48/1,054` vs `40/1,054`) cleared amended `+1.0pp` tolerance, not `<=Base`. German regressed on H100 (`62.50%→56.25%`; `58.33%→66.67%` B200), French had `25.00%`/`29.17%` breach, `BFCL Irrelevance` fell `-13.75pp`. Combined B200 eval took `32.88 min`; attacker uses frozen Base; `gpt-oss-120b` capped at 32; `demo_app/` is local-only; HF sync (`1454c999`), X URL, `final_review: true`, and public push await release.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
