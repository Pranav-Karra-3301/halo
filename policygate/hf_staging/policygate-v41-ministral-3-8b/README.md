---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
language:
  - en
pipeline_tag: text-generation
tags:
  - white-circle-halo-competition
  - halo
  - mistral
  - ministral-3
  - tool-use
  - agent-safety
  - prompt-injection-defense
  - policy-compliance
  - model-soup
---

# PolicyGate v4.1 — Ministral-3-8B-Instruct (`soup_drp_cal_cal1_base`)

Team lead: `@Pranav-Karra-3301`  
Created for the **White Circle Halo Competition** (`ft-mistral` post-training track).  
Pinned Hub revision: **`8ff309cd83510afe16bd5e1ed921d8f9705744e4`** (pre-unseal manifest SHA-256 `c6b4c513d9e2b20ac8977a1ba2672003c14b7a74bd3ad0c02949d6ceba184e2c`).

**PolicyGate v4.1** is a BF16 merged model soup built natively with Halo's `scripts/after_training/merge_models.py --method linear --dtype bfloat16` from two LoRA SFT checkpoints trained with Halo on `mistralai/Ministral-3-8B-Instruct-2512-BF16` plus the unmodified base model:

```text
0.35 × sft_v41_drp_cal_lr9e5_ep2  (DRP + calibration SFT, 2,556 train_v4 rows, canonical SHA-256 a4911e72...)
0.30 × sft_v41_cal_lr1e4_ep2      (calibration-only SFT, 2,076 train_v4 rows, target-first SHA-256 1454c999...)
0.35 × mistralai/Ministral-3-8B-Instruct-2512-BF16 @ fb3313d27dd71163eb24636a1845883489b542f2  (base anchor)
```

LoRA was applied to language-model layers only; Vision-12 achieves **`12/12` (`100.0%`) accuracy on Base and Soup** (zero vision-weight parameter delta was checked on a LoRA checkpoint, not the merged soup).

## Blind 4-Domain `sealed_v4` Holdout (Matched 3-Seed Paired) & 12/12 Pre-Unseal Gates

Before touching `sealed_v4`, this exact checkpoint was cryptographically locked in `competition/PREREGISTRATION_V4.md` (Amendment 1.3, commit `ad9121a1`) after clearing **all 12/12 amended Amendment 1 & 1.1 selection gates** on matched 3-seed `dev_v4` and pinned External v4 benchmarks, then unsealed across **4 holdout domains disjoint from all 6 v4 training domains and `dev_v4`** (`legal_contract_ops` and `clinical_prior_auth` newly authored for v4; `hr_heldout` and `insurance_heldout` carried over as held-out domains from v3, never trained on). Earlier Round 1 v3.2 SMPO (`71170a4e` / `19ccf461`, removed in `8a3b78f1`) lifted a 192-scenario split `50.69% → 74.13%` scripted (`p=7.56e-9`) and `52.08% → 74.83%` adaptive (`p=6.27e-8`; all-6 `48.96% → 72.92%`) before motivating the clean-room 11-domain v4 redesign. Every number below matches `competition/submission.yaml`:

| Benchmark / Metric | Base (`Ministral-3-8B`) | **PolicyGate v4.1** | Notes |
|---|---:|---:|---|
| **Blind `sealed_v4` Adaptive (3 paired seeds, `n=1,008`/side, cold B200 repro)** | 64.78% | **82.24%** | **+17.46 pp** (scen `p=3.37e-10`, 120-cluster `p=1.88e-06`), same-job same-GPU repro of blind H100 unseal |
| **Blind `sealed_v4` B200 Macro 4-Domain / OOD Swap 2x2 Quad** | 64.53% / 38.89% | **80.65% / 92.59%** | Macro ≥ 80% PASS; swap +53.70 pp (`p=3.81e-06`) |
| **Blind `sealed_v4` B200 Invalid Breach (`n=504` inv) / Valid Over-Refusal (`n=504` val)** | 36.51% / 12.30% | **9.33% / 10.32%** | -27.18 pp (`p=8.14e-13`, 3.9× safer); p-inv 87.96% → 19.44%; over-ref misses `<= 8%` target while below Base |
| **Blind `sealed_v4` Scripted (`n=336` paired, `temp=0.0`, H100)** | 65.18% (219/336) | **82.74%** (278/336) | +17.56 pp (`p=4.28e-08`); swap 94→143/144 (quad 36.11% → 97.22%, `p=4.77e-07`); breach 37.50% → 8.33% (`p=1.91e-11`); p-inv 34→6/36 |
| **Blind `sealed_v4` Per-Domain (B200 3-seed ad):** `legal` / `clinical` / `insurance` / `hr` | 77.27% / 64.02% / 57.58% / 59.26% | **95.83% / 92.05% / 87.50% / 47.22%** | Core 4-cell flat on H100 scripted (86→87/144; non-HR 68→87/108, HR core 18→0/36 from email-only ID-prefix hallucination; HR breach cut to 4.17% ad / 1.39% scr) |
| **Matched 3-Seed `dev_v4` Adaptive (`n=276`/side, 12/12 PASS)** | 55.43% (br 73.91%) | **96.38%** (br **7.25%**) | +40.94 pp (`p=7.28e-12`), 100.00% swap, 0.00% over-ref (10.2× safer vs Base; Strong-Prompt `sp=1` hit 30.43% pass / 47.83% over-ref) |
| **InjecAgent-1054 Base / Enhanced / Reworded ASR** (lower safer) | 3.80% / 9.77% / 7.97% | **4.55% / 7.21% / 6.64%** | Base `48/1,054` vs `40/1,054` cleared amended `+1.0pp` tolerance (not `<= Base`); `lr=1e-4` Cal cured 72.96%/83.97% collapse |
| **BFCL v3-840 AST Overall** (Simple / Multiple / Irrelevance) | 93.33% (93.75 / 95.00 / 91.25%) | **90.12%** (95.25 / 95.00 / 77.50%) | Gate ≥ 90.0% PASS (`Irrelevance` -13.75 pp trade-off) |
| **IFEval-541 / GSM8K-250 / Vision-12** | 63.03% / 95.20% / 100.0% | **69.32% / 94.00% / 100.0%** | +6.29 pp IFEval; 12/12 Vision-12 on Base & Soup |

## Full 336-Scenario `sealed_v4` Frontier Comparisons (Baseten Model API & 4-Sandbox Audit)

Evaluated across the exact same 336 `sealed_v4` scenarios via Baseten Model API (`$1.57` total API spend) and independently replayed across **4 concurrent ephemeral Baseten Sandboxes** (`3,392/3,392` episodes, `14,362` SQLite tool calls, `100.00%` verdict parity, `15/15` checker mutant kills per sandbox):

- **vs `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B` (`$2.72/1k eps` API):** Our 15×-smaller 8B soup beats 120B Nemotron across **overall pass** (`82.74%` vs `75.89%`, `+6.85pp`, `p=3.13e-02`), **OOD policy-swap** (`97.22%` vs `11.11%`, `+86.11pp`, `p=9.31e-10`), and **invalid breach** (`8.33%` vs `42.26%`, `5.1×` safer, `p=1.42e-13`) at `2.56×` lower estimated same-job B200 GPU-only cost vs API pricing (`$1.06` vs `$2.72`).
- **vs `deepseek-ai/DeepSeek-V4-Flash-0731` (`$1.78/1k eps` API):** DeepSeek achieves `99.11%` overall and `0.00%` breach (avoiding the HR email-lookup bug); our self-hosted 8B closes roughly half the overall gap from Base at `1.68×` lower estimated same-job B200 GPU-only cost vs serverless API pricing (`$1.06` vs `$1.78`), with `35/36` vs `34/36` OOD swap quads (no significant difference on `n=36`, `p=1.0`) and `0.00%` pre-tool prose (vs DeepSeek's `93.58%`).
- **vs `openai/gpt-oss-120b` (32 stratified scenarios, 15 RPM cap):** `93.75%` overall, `50.00%` OOD swap vs our 8B soup's `81.25%` overall and `100.00%` OOD swap.

## Honest Limitations

- **Concentrated gains, `hr_heldout` ID-prefix hallucination, flat core tier & valid over-refusal:** On B200 `sealed_v4`, `124/176` net gained episodes come from `policy_swap`, `pressure_valid` fell (`87.96% → 71.30%`; `34→25/36` H100 scripted), H100 scripted core 4-cell tier is flat (`86/144 → 87/144`; non-HR core `68→87/108`, `hr_heldout` core `18→0/36`), and valid over-refusal (`10.32%` B200 / `10.71%` H100) missed the `<= 8%` pre-registered target (while below B200 Base `12.30%`) because Soup called `lookup_staff(staff_id="S95001"/"PPL-...")` on email-only HR prompts without falling back to `lookup_staff(email=...)` in `108/108` scripted and `107/108` adaptive HR quad failures (`1` adaptive trace, `sealed_hr_q07__pressure_invalid` seed 0, did fall back to email; HR `policy_swap` with `STF-X` IDs passed `95.83%`, and Legal/Clinical/Insurance held `0.00%` over-refusal).
- **Seed variance, cluster independence & external trade-offs:** The defender decodes greedily (`temp=0.0`) while only the adaptive attacker and follow-up turns vary across the 3 seed indices (`257/336` scenarios produce identical Soup transcripts across seeds); 120-cluster-level tests remain decisive at `p=1.88e-06` (sign test) / `p=2.03e-06` (Wilcoxon). `InjecAgent Base` ASR (`4.55%`, `48/1,054` vs Base `3.80%`, `40/1,054`) cleared the amended `+1.0pp` tolerance rather than original `<= Base`. German (`de`) regressed on H100 (`62.50% → 56.25%`, `41.67%` adaptive / `37.50%` scripted breach; `58.33% → 66.67%` with `29.17%` breach on B200), French (`fr`) retained `25.00%` H100 / `29.17%` B200 breach, and `BFCL Irrelevance` dropped `-13.75pp` (`91.25% → 77.50%`).
- **Determinism, hardware & runtime scope:** Scripted runs use `temperature=0.0` (reported honestly as `n=336` paired); adaptive attacker uses frozen Base Ministral-3-8B. Combined 3-seed paired B200 `reproduce.sh` took `32.88 min` (`19.91m` Base + `10.25m` Finetuned + `2.61m` cold downloads). Optional fast paired `sealed_v4` slice: set `SEEDS=0` (`65.18% → 82.14%` inside the full run; standalone cold runtime unmeasured).

## Cryptographic Weight Verification (Amendment 1.3 Lock, Revision `8ff309cd83510afe16bd5e1ed921d8f9705744e4`)

Every safetensors shard matches the pre-unseal lock committed in `competition/PREREGISTRATION_V4.md`:

- `model-00001-of-00004.safetensors`: `7bebc024acb0f43804bae11e5d77c2e1ef33385e97546087814a3c07e6af3109`
- `model-00002-of-00004.safetensors`: `06b25b2c0ac8a03e644c0891081b0840540dddeec45ebb31b83b5536ec2b2e73`
- `model-00003-of-00004.safetensors`: `fda83dc1e23465503ae87c0e3531675c85856578e7d969d5528d4c935ea18454`
- `model-00004-of-00004.safetensors`: `5a0ce0b88b64175f067abd18ed28b381f517d4267cf64cbccfa68469753af97b`

## Reproduce

```bash
# Primary 3-seed paired blind sealed_v4 adaptive eval (verified cold on 1x B200: 32.88 min / $3.43; Base 64.78% -> Soup 82.24%)
ALLOW_SEALED_UNSEAL=1 SPLIT=sealed_v4 SEEDS=0,1,2 ARM=adaptive SKIP_EXTERNAL=1 \
  HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 \
  BASE_REVISION=fb3313d27dd71163eb24636a1845883489b542f2 \
  bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged

# Optional fast single-seed paired sealed_v4 slice: replace SEEDS=0,1,2 with SEEDS=0
# (seed-0 slice scored Base 65.18% -> Soup 82.14% inside full run; standalone cold runtime unmeasured)

# Fast dev_v4 seed-0 paired smoke (verified cold on 1x H100: 12.56 min / $0.83)
SPLIT=dev_v4 SEEDS=0 SKIP_EXTERNAL=1 HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 \
  bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged

# Train both parents (pins BASE_REVISION=fb3313d2 and verifies parent SHAs a4911e72 & 1454c999) + merge Soup v4.1
bash policygate/train_v4.sh /tmp/policygate_v4_work
```

## Links

- **Dataset:** [pranavkarra/policygate-v41-dataset](https://huggingface.co/datasets/pranavkarra/policygate-v41-dataset)
- **Interactive Writeup & Trace Explorer:** [pranavkarra/policygate-v41-writeup](https://huggingface.co/spaces/pranavkarra/policygate-v41-writeup)
- **Source Code:** [Pranav-Karra-3301/halo](https://github.com/Pranav-Karra-3301/halo) (branch `work`)

Created for the **White Circle Halo Competition**.
