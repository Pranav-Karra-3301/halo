# Release Sync Notes (`ft-mistral` / PolicyGate v4.1 — Dec 12–13 Final Release)

Do NOT execute any public push or Hugging Face upload until explicitly authorized for final release.

## 1. Hugging Face Space Sync (`pranavkarra/policygate-v41-writeup`)
- **CRITICAL — preserve existing Space assets:** `policygate/hf_staging/policygate-v41-writeup/` holds only the updated `index.html` and `WRITEUP.md`. When syncing to the HF Space repo, **keep** the existing Space files `assets/theme.css`, `assets/shader_bg.js`, `assets/hero.png`, and `assets/traces.json` (do NOT overwrite or delete `assets/`).
- Before pushing `WRITEUP.md`, remove the dark-hold release gate sentence in section `Limits and remaining steps` (item 4).

## 2. Hugging Face Dataset Sync (`pranavkarra/policygate-v41-dataset`)
- Regenerate the exact 30% Soup parent corpus `sft_v41_cal_lr1e4_target_first_halo.jsonl` (2,076 rows, verified SHA-256 `1454c9995433212f773def7735638da871cbc4ea37682d45585de8206b921285`) via `python3 policygate/v4/build_calibration_replay_v4.py --key-order target-first --out /tmp/sft_v41_cal_lr1e4_target_first_halo.jsonl` (or decompress the off-repo backup) and upload it alongside `policygate/hf_staging/policygate-v41-dataset/README.md`.
- No training dataset files are committed in git; `policygate/train_v4.sh` and `policygate/v4/test_v4.py::test_08_locked_soup_parent_corpus_sha256_exact_reproduction` regenerate both locked parent corpora (`a4911e72…` and `1454c999…`) bit-for-bit.

## 3. Hugging Face Model Card & Trajectories Sync
- Upload `policygate/hf_staging/policygate-v41-ministral-3-8b/README.md` to `pranavkarra/policygate-v41-ministral-3-8b` (weights stay bit-identical to pre-unseal lock SHA `c6b4c513d9e2` / revision `8ff309cd83510afe16bd5e1ed921d8f9705744e4`).
- Refresh `pranavkarra/halo-competition-trajectories` with post-Dec-8 sessions belonging **strictly to this `ft-mistral` submission** (scanned and redacted with `trufflehog` first; exclude sessions from other tracks).

## 4. Final Manifest, Writeup & Public Fork Cutover
- Post the public X writeup link and record it in `competition/submission.yaml` (`finetune.post`).
- Remove the dark-hold sentences from `competition/submission.yaml` (`notes:`, `limitations:`), `competition/SUBMISSION.md`, and `competition/WRITEUP.md` (+ Space copy).
- Flip `final_review: true` in `competition/submission.yaml` (after user confirmation) and push branch `work` to the `public` fork before the cutoff.
