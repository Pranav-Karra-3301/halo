# ScoreLens · Synthetic training

**Team lead: @Pranav-Karra-3301** · Public branch `ft-meta-scorelens` · `ft-meta` · `meta-models/Muse-Glimmer-30B` · Modal

## What changed and why

I trained a LoRA from the base model on 7,500 synthetic piano systems. Scan and camera effects teach the model to read distorted notation without training on real scans. Halo SFT learns the Linearized MusicXML response. I kept the last checkpoint and tested on historical print.

## Result

Mean per-system note F1 rose from **0.0203562 to 0.5645156** on the stock check. Seed 42 for training. One B200 per scope, three pairs with seeds 42, 43 and 44, greedy decoding up to 1,536 tokens. Batch 16 on Transformers. The base gets three demonstrations and ScoreLens gets none.

| Scan set | Note F1 ↑ | Token error ↓ |
| --- | ---: | ---: |
| HF Transformers, paired check, n=32 | 0.0203562 → 0.5645156 | 1.3974472 → 0.2452685 |
| vLLM, withheld systems, n=1293 | 0.0230514 → 0.5616859 | 1.5449635 → 0.2288622 |
| vLLM, fixed strict subset, n=1125 | 0.0229046 → 0.5757911 | 1.5301957 → 0.2197981 |
| vLLM, excluding current motif flags, n=1247 | 0.0233720 → 0.5704967 | 1.5488778 → 0.2210442 |

With the [same zero-shot prompt](evidence/matched.json) on the same 32 scans, note F1 went from 0.00% to 56.45%. On [100 GSM8K questions](evidence/retention.json), numeric accuracy was 96% and 98% respectively. Both supplementary checks used three greedy pairs. They reuse one adapter and provide no evidence about other general tasks.

## How to reproduce

```bash
bash sightread/reproduce.sh pranavkarra/scorelens-olimpic-30b-lora
```

One B200, median 4.82 minutes per pair. Set `SEED` for each repeat. [Full training set](https://huggingface.co/datasets/pranavkarra/scorelens-olimpic-synthetic) · [Adapter](https://huggingface.co/pranavkarra/scorelens-olimpic-30b-lora) · [Larger check](../sightread/BLIND_REPLAY.md) · [Writeup](https://huggingface.co/spaces/pranavkarra/sightread-glimmer-writeup)

Check the file hashes, paired prompts and reported averages offline with `python -m sightread.check_controls`. Reproduce the controls in the same image with `python -m sightread.matched_prompt --out matched-results` and `python sightread/gsm8k_retention.py --out retention.json`.

## What it builds on

[Halo](https://github.com/whitecircle/halo/tree/f46dfdbb0bd1217101ed308fd449485d0602d01e) · [Muse Glimmer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) · [OLiMPiC](https://github.com/ufal/olimpic-icdar24#licenses) · [Mirror](https://huggingface.co/datasets/zzsi/olimpic/tree/f267af6c946503e1562fe7ef4110a407038504dc) · [OpenScore](https://fourscoreandmore.org/openscore/) · [PEFT](https://github.com/huggingface/peft) · [Transformers](https://github.com/huggingface/transformers) · [vLLM](https://github.com/vllm-project/vllm) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)

## Limits

These are replays of one trained adapter on overlapping checks. Earlier experiments used other systems from the same works. The stricter checks exclude suspected motif overlaps. The [original X post](https://x.com/pranavkarra/status/2132206661888790843) describes the earlier mixed-data run and links to this project's Space. The 10,926-example result and adapter are outside this entry. [Agent dialogue](trajectories/ft-meta-dialogue.tar.gz) is partial and separates the synthetic run from earlier shared code.

## Acknowledgment

- Rules read and accepted by: @Pranav-Karra-3301, 2026-12-06
