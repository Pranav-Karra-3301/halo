# Band Scribe

A narrow test of whether Gemma 4 E4B can transcribe one bar of synthesized music into multi-voice ABC notation. Each piece has one or two monophonic parts. The five patch labels are Piano, Guitar, Bass, Strings and Winds. This White Circle Halo Competition study tests instrument attribution, pitch and timing on generated audio. It establishes no claim about live performers or real recordings.

## Reproduce

Run from the checkout root on one H200 in the unchanged `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image, Python 3.12. The commands use the packages already in that image. The working directory must contain the pinned Halo sources plus `band_study/`, `gemma_scribe/` and `band_scribe/`. Use `--halo-root /path/to/checkout` when keeping stock Halo separately. Allocate at least 30 GiB of scratch per cold run, more for retraining. Every action uses a fresh output directory. No login, private token, service logging or network upload is needed.

```sh
python3 band_scribe/public.py source
python3 band_scribe/public.py pair --out /scratch/band-pair
```

The first command checks all 607 stock Halo Python files and all 14 frozen study files against [source.json](source.json). The second stages the public model, adapter and sealed data by immutable revision, checks SHA-256, switches to offline mode and runs nine genuine generations on one GPU. It loads the base, adapter and shuffled-audio control separately at each of seeds 42, 43 and 44. Scores and raw predictions are in `evaluation/`. The summary is `evaluation/summary.json`. To recompute all scores from those outputs on CPU, run

```sh
python3 -m band_study.replay --data /scratch/band-pair/data --out /scratch/band-pair/evaluation
```

For a single-model run, choose `base` or `adapter` and one seed. The same evaluation routine scores both.

```sh
python3 band_scribe/public.py score --model base --seed 42 --out /scratch/band-base-42
python3 band_scribe/public.py score --model adapter --seed 42 --out /scratch/band-adapter-42
```

A host with Docker and the NVIDIA container runtime can start the cold paired check from the checkout with

```sh
mkdir -p "$PWD/band-output"
docker run --rm --gpus device=0 --ipc=host --entrypoint python3 \
  -v "$PWD:/study:ro" -v "$PWD/band-output:/scratch" -w /study \
  public.ecr.aws/whitecircle/halo:hopper-1.3.1 \
  band_scribe/public.py pair --out /scratch/pair
```

## Verify the release

The public commands require a pinned release.json containing the actual model and dataset commit IDs and the two adapter file hashes. They refuse a missing or incomplete release. The public model repository holds adapter_config.json and adapter_model.safetensors at the root. The dataset has train.parquet, validation.parquet and test.parquet under data/. The pinning utility only records provenance. It accepts the original full training receipt and rejects the short validation pilot.

## Rebuild the adapter

```sh
python3 band_scribe/public.py train --out /scratch/band-train
```

This command downloads only the pinned public Gemma and the training and validation partitions. It checks the input masks, then starts the original [training program](../band_study/train.py) with the [frozen settings](../band_study/settings.json). Halo's distributed model loader, adapter configuration and SFT trainer use a separate audio collator that calls Google's processor. The Halo sources and loss remain unchanged. Prompt and padding tokens are masked. Both training and generation receive 16 kHz samples with no side information.

The BF16 run trains attention LoRA in the decoder and audio tower, plus the audio bridge. It uses rank 32, alpha 64, 0.05 dropout, seed 42, a single GPU batch of eight and gradient accumulation of two. The learning rate reaches 0.00016 after 32 warmup steps, then follows a cosine schedule. The final checkpoint is fixed at 1,024 updates over two epochs. The output includes `training/adapter/`, a training receipt, trainer history and the trainable parameter inventory. Floating-point training can vary across systems.

### Checkpoints and recovery

The long training schedule saves a full native Halo checkpoint every 160 optimizer updates and retains three. The checkpoint includes model adapters, the trained audio bridge, optimizer state, scheduler, random-number generator state and trainer state. The completion marker band-complete.json is written only after the trainer finishes the checkpoint. It contains the recipe identity and hashes of every stored file. The optional remote runner additionally waits for a storage acknowledgment before proceeding. Neither storage step changes the data, optimizer, learning-rate schedule or scoring code.

To continue a run interrupted before completion, use the latest complete checkpoint from that run and the same verified training data. Supply a fresh output path. The example below uses the 800-step checkpoint. This command validates the stored hashes, restores the complete state through Halo and keeps the original 1,024-step horizon with data skipping enabled. Only use checkpoints that you produced or explicitly trust. A checksum alone does not make third-party optimizer files safe.

```sh
HF_HOME=/scratch/band-train/cache HF_HUB_OFFLINE=1 python3 -m band_study.train \
  --data /scratch/band-train/data --out /scratch/band-restored \
  --resume-from /scratch/band-train/training/working/checkpoint-800
```

When training completes, use the final exported adapter. An intermediate checkpoint is not a substitute for the complete run. The local replay does not need the storage-specific acknowledgment flag. Recovery is designed to preserve the optimizer, schedule, sample order and RNG state. GPU kernels can still introduce numerical differences.

To run the full training and evaluation chain in one command from the original Gemma without downloading the published adapter, use

```sh
python3 band_scribe/public.py retrain-eval --out /scratch/band-new
```

This runs the original paired evaluator on the newly fitted adapter. It places retraining results in their own directory. Keep these separate from the published checkpoint's measurements.

## Data and rendering

The [corpus builder](../band_study/corpus.py) draws new motifs and renders each voice by summing sine partials, applying a time envelope and, where applicable, vibrato. The music uses no third-party recordings, soundfonts or score files. Ground truth is derived directly from the timed note events, encoded in ABC and checked by round-tripping each reference. The earlier ABC codec and instrument taxonomy are retained at the revision recorded in the source inventory. No earlier corpus, checkpoint or cached prediction is loaded.

| Partition | Clips | Purpose |
| --- | ---: | --- |
| Train | 8,192 | Fitting the adapter |
| Validation | 128 | Pilot and preflight |
| Test | 192 | 65 solos and 127 duets |

The test has 96 examples from the standard synthesizer and 96 with a second harmonic bank, new tempi, mild echo and noise. The partitions contain no shared six-note pitch interval window, even under transposition, inversion or reversal. Each window is assigned before audio synthesis. Shorter fragments can recur. The split tests fresh synthetic compositions within this exercise. It does not measure arbitrary musical complexity, chords within a voice, drums, long-form timing or live audio.

To verify all public artifacts and inspect the dataset on CPU, run

```sh
python3 band_scribe/public.py fetch --out /scratch/band-public
python3 band_scribe/audit.py --data /scratch/band-public/data
python3 band_scribe/test_metrics.py --data /scratch/band-public/data
python3 band_scribe/render.py --data /scratch/band-public/data --split validation --index 2 --out /scratch/sample
```

The renderer exports the exact PCM as a WAV plus a reference ABC file. Each row holds signed little-endian 16-bit mono PCM at 16,000 samples per second, a hash of the PCM, the ABC score, the patch group, tempo and reproducibility metadata. Inference only receives decoded audio and the same fixed instruction. The syntax example in the prompt has four notes, shorter than every corpus melody.

The fixed prompt mentions eighth and quarter notes. When two adjacent subdivisions are omitted, a dotted quarter can occur too. This affects 1,328 of 95,412 training notes and 17 of 1,500 validation notes. The reference codec retains these durations, and the same prompt is used for both models. Interpret duration errors with that limitation in mind.

The public Parquet files in [digests.json](../band_study/digests.json) are authoritative for judging. For an independent rebuild, use Python 3.12, NumPy 2.5.5 and PyArrow 26.0.1, the original generation environment, outside the judge image.

```sh
python3 -m band_study.corpus --out /scratch/rebuilt
```

The original environment reproduced all three SHA-256 digests on a clean second generation. Different NumPy builds, floating-point implementations or Parquet encoders can produce different bytes. The measured path refuses any unrecognized digest.

## Measurement

The primary metric is the arithmetic mean of clip-level note F1, on a scale from zero to one. A match requires the same instrument family and MIDI pitch and an absolute onset difference of at most 50 ms. Each prediction earns credit at most once. The score is twice the matched count divided by the total number of predicted and reference notes. There is no tempo correction or reference-based alignment. An invalid or empty transcription receives zero note credit.

Secondary note-offset F1 adds a release-time tolerance of 50 ms or 20% of the note's reference duration, whichever is larger. Instrument-set F1, successful non-abstaining parse rate and exact ABC text agreement are reported separately. The shuffled condition assigns a different clip's audio to every reference. It measures whether the adapter uses audio, though instrument or tempo clues alone can help this comparison.

Sampling uses temperature 0.2, top-p 0.95, top-k 32, batch 16 and at most 224 generated tokens. Results are averaged across the same clips and three generation seeds. The paired interval resamples compositions 10,000 times after averaging the differences across seeds within each composition. The seeds measure decoding variation for a single trained model.

A separate quick regression check runs the base and adapter on 48 deterministic text prompts with greedy decoding. It reports absolute accuracy and paired changes for arithmetic, uppercase transformation and number sorting. It is a limited diagnostic of general text abilities and does not enter the music score.

```sh
python3 band_scribe/public.py regression --out /scratch/band-regression
```

For an independent check of a freshly rebuilt adapter, use the local training receipt.

```sh
python3 band_scribe/retention.py --trained /scratch/band-train/training --out /scratch/retention.json
```

## License and sources

[Google DeepMind's Gemma 4 E4B instruction-tuned model](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) and [Gemma 4 license](https://gemma.ai/resources/apache-2/) govern the base and adapter. The generated data and independent study files use the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE). [Halo](https://github.com/whitecircle/halo/tree/b9da225f323f6deb8153d9db6b7fc401abca8b73) retains its own license.
