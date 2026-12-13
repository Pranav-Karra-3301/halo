# ScoreLens

This entry fine-tunes Muse Glimmer 30B from its public base revision using only synthetic OLiMPiC systems. The [full training set](https://huggingface.co/datasets/pranavkarra/scorelens-olimpic-synthetic/tree/335e403390a284c6c5e9d0814b9158a2a2e6aaa8) includes the transformed images, labels, provenance, split audit and recipe.

## Reproduce the entry

Use a clean checkout of this branch and one B200 with `public.ecr.aws/whitecircle/halo:blackwell-1.3.1`. Run commands at the repository root with the image's Python environment. No additional installs or access tokens are required. Each call scores the public base and the [new adapter](https://huggingface.co/pranavkarra/scorelens-olimpic-30b-lora) on exactly the same 32 systems. The script prints the location of the paired summary and per-system predictions.

```bash
for seed in 42 43 44
do
  SEED=$seed bash sightread/reproduce.sh pranavkarra/scorelens-olimpic-30b-lora
done
```

The base receives three training demonstrations. The adapter receives none. Each repeat uses greedy decoding and can return identical predictions. These are three measurements of one fine-tune. See the [recorded results](../competition/evidence/stock.json) for all three pairs, and the [separate larger check](BLIND_REPLAY.md) for 1,293 scans including these 32.

## Train from the base

```bash
python -m sightread.train_synthetic
```

Use a fresh output directory. The wrapper checks the trainer, template and full dataset, rebuilds the local Arrow splits and calls the repository’s unchanged SFT trainer. For a CPU-only data check, use `python -m sightread.train_synthetic --prepare-only --out /tmp/scorelens-data-check`. The model is the final checkpoint of one epoch. The released PEFT configuration pins the base revision and the weights are byte-identical to that checkpoint. The measured training recipe is [here](configs/scorelens_synthetic.yaml).

## Why older file names appear

This code retains the earlier SightRead module name. The public [run manifest](../competition/submission.yaml) identifies the current checkpoint and dataset. The historical examples in comments in `reproduce.sh`, the Gate 2 report script and the old demo templates remain for source verification. The older mixed-data checkpoint is a separate research experiment. This entry contains no GrandStaff examples. The [Space](https://huggingface.co/spaces/pranavkarra/sightread-glimmer-writeup) distinguishes both experiments and links their sources.
