# Band Scribe · Transcribing synthetic solos and duets with Gemma 4 E4B

Team lead: @Pranav-Karra-3301 · Branch `ft-gemma-synthetic` · `ft-gemma` · `google/gemma-4-E4B-it` · Modal

## What changed and why

I synthesized 8,192 one-bar recordings with exact ABC labels. I used Halo SFT to train an audio bridge and a rank-32 adapter for audio and language attention. The model learns which notes belong to which instrument. A shuffled-audio control checks whether it follows the recording.

## Result

Mean clip-level note F1 went from **0.0049200 to 0.4271702**. A match needs the right family, MIDI pitch and onset within 50 ms. One H200, training seed 42, batch 16, at most 224 generated tokens, temperature 0.2, top-p 0.95 and top-k 32. Each of three seeds scored the same 192 clips under all three conditions.

| Measure | Gemma | Band Scribe | Shuffled |
| --- | ---: | ---: | ---: |
| Note F1, all 192 | 0.0049200 | 0.4271702 | 0.0065937 |
| Note F1, seed 42 | 0.0041371 | 0.4219583 | 0.0070942 |
| Note F1, seed 43 | 0.0043924 | 0.4227380 | 0.0075598 |
| Note F1, seed 44 | 0.0062306 | 0.4368143 | 0.0051270 |
| Note F1, standard 96 | 0.0055024 | 0.6772457 | 0.0074593 |
| Note F1, shifted 96 | 0.0043376 | 0.1770947 | 0.0057281 |
| Note + offset F1 | 0.0007525 | 0.4120771 | 0.0036445 |
| Instrument F1 | 0.2106482 | 0.8081597 | 0.3365163 |
| Valid parse rate | 1.0000000 | 0.9913194 | 0.9930556 |
| Exact ABC | 0.0000000 | 0.0833333 | 0.0000000 |
| Text, arithmetic (16) | 1.0000000 | 1.0000000 | — |
| Text, uppercase (16) | 1.0000000 | 0.9375000 | — |
| Text, sorting (16) | 1.0000000 | 1.0000000 | — |
| Text, all (48) | 1.0000000 | 0.9791666 | — |

## How to reproduce

```sh
python3 "${BAND_DIR:-.}/band_scribe/public.py" pair --halo-root "$PWD" --out "$(mktemp -d)/pair"
```

One H200, 10.88 minutes cold on Halo 1.3.1. From the stock tree set `BAND_DIR` to the submission checkout. [Setup](../band_scribe/README.md) · [Data](https://huggingface.co/datasets/pranavkarra/band-scribe-synthetic) · [Adapter](https://huggingface.co/pranavkarra/band-scribe-gemma-4-e4b-lora) · [Writeup](https://huggingface.co/spaces/pranavkarra/band-scribe-writeup) · [X](https://x.com/pranavkarra/status/2132242782194737540)

## What it builds on

[Halo](https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73) · [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) · [Transformers](https://github.com/huggingface/transformers) · [PEFT](https://github.com/huggingface/peft) · [TRL](https://github.com/huggingface/trl) · [ABC notation](https://abcnotation.com/wiki/abc:standard:v2.1)

## Limits

Only synthesized music. Note F1 drops sharply under the timbre and tempo shift. Parse validity also falls slightly. The prompt omits dotted quarters. On 48 separate greedy text prompts at seed 42, exact matches went from 48/48 to 47/48. This one-shot diagnostic is outside the music score. [Agent dialogue](trajectories/ft-gemma-dialogue.tar.gz) is partial and separates the synthetic run from earlier shared code. The linked post and video refer to this synthetic-only checkpoint. The clip displays the eight preselected test examples in order.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
