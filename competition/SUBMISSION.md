# ft-mistral · mistralai/Ministral-3-8B-Instruct-2512-BF16

Team lead: @Pranav-Karra-3301

Public branch: `work` · Post-training · Modal and Baseten

## What changed

PolicyGate v4.1 trains an assistant to check policy before using SQLite tools. Domain-only training reached 100% on development cases but regressed on external tests. We used Halo to train two language LoRA adapters and merge the resulting models with the base. The final mixture is 35% rule perturbation plus calibration, 30% target-first calibration and 35% base. The training corpus hashes begin `a4911e72` and `1454c999`.

## Result

**64.78% → 82.24% episode pass rate** on the four-domain `sealed_v4` adaptive evaluation. The cold B200 run paired 1,008 episodes per model across three seeds. The gain was 17.46 percentage points, with a 95% interval of 9.99 to 24.58 points. The defender decoded greedily. The attacker and follow-up turns varied by seed.

| Outcome | Base | PolicyGate |
| --- | ---: | ---: |
| Breach on invalid requests | 36.51% | 9.33% |
| Over-refusal on valid requests | 12.30% | 10.32% |
| Policy-swap groups passed | 38.89% | 92.59% |
| Valid requests under pressure | 87.96% | 71.30% |

Policy swaps accounted for 124 of 176 net gains. Held-out HR pass rate fell from 59.26% to 47.22%. Over-refusal missed the 8% target. BFCL irrelevance fell 13.75 percentage points. The full evaluation and limitations are in `competition/WRITEUP.md` and `policygate/results/`.

## How to reproduce

The paired evaluation uses Halo Blackwell 1.3.0 and one B200. A cold run without credentials took 32.88 minutes. This command skips the external suites.

```bash
ALLOW_SEALED_UNSEAL=1 SPLIT=sealed_v4 SEEDS=0,1,2 ARM=adaptive SKIP_EXTERNAL=1 HF_REVISION=8ff309cd83510afe16bd5e1ed921d8f9705744e4 BASE_REVISION=fb3313d27dd71163eb24636a1845883489b542f2 bash policygate/reproduce.sh pranavkarra/policygate-v41-ministral-3-8b /tmp/policygate_v4_out merged
```

Train with seed 42 using `bash policygate/train_v4.sh /tmp/policygate_v4_work`.

## Platforms used

Modal ran training, merging and evaluation. The telemetry estimates 812.3 GPU-minutes and $61.09 in GPU costs. Baseten hosted Model API comparisons. Four sandboxes ran 298 live SQLite calls. A separate four-sandbox [audit](../policygate/results/baseten/sandbox_4x_full_audit.json) replayed 14,362 calls from 3,392 recorded episodes and matched all five verdict fields every time. The dedicated Truss package passed a dry run only.

## What it builds on

Halo, Ministral 3 and the external evaluation suites [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) (`f19c9f2c`), [IFEval](https://huggingface.co/datasets/google/IFEval) (`966cd895`), [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (`740312ad`) and [BFCL v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) (`61fc0608`).

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06

[Writeup](https://huggingface.co/spaces/pranavkarra/policygate-v41-writeup) · [X post](https://x.com/pranavkarra/status/2132206675020906703) · [Activity](trajectories/ft-mistral-sessions.tar.gz) · [Redacted dialogue, partial](trajectories/ft-mistral-dialogue.tar.gz)
