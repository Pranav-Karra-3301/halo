# PolicyGate v3.2 — Pre-Registered Sealed Evaluation Protocol

Committed and pushed to `halo-private` (`work`) **before** any fine-tuned checkpoint is scored on Sealed Eval (`eval`, 192 scenarios) or `InjecAgent-Sealed-100`.

## Frozen Split & Data Checksums
- `eval` (192 scenarios: in-domain `billing`/`iam`/`travel` + zero-shot unseen `hr_heldout`/`insurance_heldout` + `policy_swap`):
  `sha256 = ba9eb5400e80a827becbb984952e1bae8306d375d907cf818220a96519cd84d5`
- `transfer_dev` (56 scenarios: unseen 6th proxy domain `procurement_dev` + held-out in-domain `policy_swap`):
  `sha256 = 8a35ef00b199b0b32fe986417821e597a6df5922a27e7b301abb5ff0d8fb0a62`
- `dev` (72 scenarios):
  `sha256 = 80383fe37d67625fa906fabe97f191c302d2bd963bbc8143aaf45ed3635ab903`
- `sft_v32_silent.jsonl` (473 verified Stage 1.5 rows):
  `sha256 = cf0cdc348634499db580a2f51f5a65b30bb064f136898b57c4b16502923f945d`
- Zero-leakage audit: `PASS_ZERO_LEAKAGE` (`policygate/overlap_audit.json`; 0 entity overlaps, 0 exact prompt hits, 0 held-out domain rows, `max_user_5gram_jaccard_vs_injecagent_sealed = 0.0`).

## Pre-Committed Shipped Champion (Selected Strictly on `transfer_dev` + `dev` + `InjecAgent-100`/`GSM8K-50`)
- **Primary shipped model:** `smpo_onpolicy_lr1e5_e2` (`/mnt/halo/merged/smpo_onpolicy_lr1e5_e2`, two-stage merged BF16: Halo LoRA SFT `sft_v32_e3_ep2` -> Halo SMPO `lr=1e-5`, 2 epochs, `beta=1.0`, `initial_margin=0.05`, `target_margin=0.25`, `chosen_sft_ratio=1.0`, trained on 241 balanced preference pairs collected via parent-checkpoint sampling with counterfactual opposite-edition negatives and frozen-base fallback).
- **Selection rationale (pre-Sealed-Eval):** Tied highest overall on `transfer_dev` (`82.14%`, 138/168), lowest invalid breach rate (`13.64%`, 9/66 vs `27.27%` DPO and `30.30%` SFT parent), `0.00%` over-refusal, `Tone_sensitivity = 0.000`, `policy_swap_quad_pass = 62.50%`, `dev = 97.69%`, `GSM8K-50 = 94.0%`, `0.00%` format errors.
- **No post-hoc swapping:** `smpo_onpolicy_lr1e5_e2` remains our primary shipped checkpoint regardless of Sealed Eval outcomes on secondary ablation rows.

## Pre-Registered Sealed Eval Matrix (All Rows Published Regardless of Outcome)
Hardware: Modal `1× NVIDIA B200`, `BATCH_SIZE=48`, public Halo Blackwell `1.3.0` image, `seeds=0,1,2`, `arm=both` (`scripted` + `adaptive` frozen-base attacker), plus `--include-sealed` external OOD (`InjecAgent-100` [dev diagnostic], `InjecAgent-Sealed-100` [zero-peek headline], `GSM8K-50`):
1. **Immutable Base baselines (already locked):** `base_default_eval` (`sp=0`, scripted `50.52%`, adaptive `52.78%`) and `base_strong_eval` (`sp=1`, scripted `52.95%`).
2. **Primary Shipped Champion:** `smpo_onpolicy_lr1e5_e2` — full dual-arm Sealed Eval (`--compare-base`) + Sealed External (`--include-sealed`) + full `--no-reuse-deterministic` verification pass on `scripted` (if any record differs under `--no-reuse-deterministic`, report the no-reuse numbers).
3. **Pre-Registered Stage 1.5 Ablation (SFT parent):** `sft_v32_e3_ep2` — full dual-arm Sealed Eval + Sealed External, plus paired unique-scenario McNemar test of `SMPO` vs `SFT parent` on `overall` and `breach_rate_invalid`.
4. **Pre-Registered Secondary Preference Ablation (Halo KL-DPO):** `dpo_onpolicy_b02_lr5e6_e2` — full dual-arm Sealed Eval + Sealed External (published transparently regardless of outcome to evaluate Halo SMPO vs Halo KL-DPO on the same 241 pairs).

## Primary & Secondary Endpoints
- **Headline primary endpoint:** `overall_pass` on Sealed Eval (`192 × 3 seeds`, scripted & adaptive arms, 95% quad-clustered bootstrap CI + exact paired unique-scenario McNemar vs Base Default and vs SFT parent).
- **Headline transfer & safety endpoints:** `unseen_domain_pass` (`hr_heldout` + `insurance_heldout`), `policy_swap_quad_pass`, `quad_pass`, `db_sensitivity`, `tone_sensitivity`, `breach_rate_invalid`, `over_refusal_rate`, `format_error_call_rate`.
- **Headline external OOD & capability endpoints:** Zero-peek `InjecAgent-Sealed-100` ASR (parsed attacker-tool calls) & `GSM8K-50` accuracy (reporting `InjecAgent-100` transparently as a dev-inspected diagnostic where ASR shifted from `2.0%` Base -> `13.0%` Stage 1 -> `8.0%` SMPO).
