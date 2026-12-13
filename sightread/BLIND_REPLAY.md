# ScoreLens on 1,293 scanned systems

This is the larger, supplementary evaluation. The official entry uses the separate [32-work public check](reproduce.sh) on Halo Blackwell. The two evaluations use the same prompt modes, preprocessing and scorer. Their inference engines differ, so decoded notes and metrics may differ too.

## Reproduce all three pairs

Use the submitted Halo checkout on Linux with Python 3.10 or newer, Docker, NVIDIA Container Toolkit and one B200. Allow about 180 GB of free scratch storage for the source data, pinned base and merged BF16 weights, plus Docker image storage. Both public Halo 1.3.1 images must be available from ECR, and the preparation stage needs internet access to Hugging Face. No account credentials or package installation are required.

From the repository root, run

```sh
python3 sightread/replay_blind.py --out scorelens-blind-report.json
```

Add `--gpu 1` to select another Docker GPU index, or `--scratch-parent /fast/scratch` to specify an existing scratch directory. The default is GPU 0 and a new private temporary directory under the current directory. The report filename must be unused. The script deletes its temporary inputs, raw predictions and merged model on normal exit. The report contains aggregate measurements and digests.

For a local source and pin check without Docker, run

```sh
python3 sightread/replay_blind.py --check
```

## Verify the evaluation helpers

Twelve measured files are byte-identical to the files in this checkout, including the scorer, prompt definitions, image preprocessing, decoder, sample lists and stock reproduction script. The thirteenth, [build_dataset.py](build_dataset.py), is a subset of the [original measured file](https://huggingface.co/pranavkarra/sightread-glimmer-30b-lora/resolve/0775fbebd36af4bcdb7d7fd163409c6f98d4c1ac/sightread/build_dataset.py). The older file also contained a retired training-data generator and an inaccurate license label for GrandStaff. They are omitted. The new adapter uses [a separate synthetic-only rebuild](rebuild.py). The retained filename canonicalizer is used only by the original regression tests.

| File | SHA-256 |
| --- | --- |
| Original measured builder | `d46f9676962a1fd6e2b087c8b5c0881eed983c9357ee4185b293fb2081b6d88b` |
| Released helper subset | `a55419b196b7eaba63b769c595c543d37860a74895dda8666681411be82df68f` |

Every retained function, the nested selection function and the exclusion constant match their original source blocks byte for byte. The [manifest](replay_provenance.json) lists their SHA-256 values and original and released line ranges in `dataset_helper_subset.definitions`. The replay validates every block and the whole subset before running. The measured file digest remains in `files`.

To verify the subset directly against the historical source, download the original as text and run

```sh
curl -fL 'https://huggingface.co/pranavkarra/sightread-glimmer-30b-lora/resolve/0775fbebd36af4bcdb7d7fd163409c6f98d4c1ac/sightread/build_dataset.py' -o /tmp/scorelens-measured-builder.py
python3 sightread/replay_blind.py --check --compare-builder /tmp/scorelens-measured-builder.py
```

The comparison parses the archived Python source without executing it. It verifies the measured digest, source bytes of each of the nine retained definitions, and all imported names and their original modules. The old builder is unnecessary for inference.

## What the replay measures

The [provenance manifest](replay_provenance.json) pins the adapter, base model, OLiMPiC data, original source files and ordered evaluation references. The replay uses two stock Halo images.

1. `blackwell-1.3.1` fetches the pinned public [OLiMPiC mirror](https://huggingface.co/datasets/zzsi/olimpic/tree/f267af6c946503e1562fe7ef4110a407038504dc) and verifies the source Parquet digests. It selects [the same 1,293 scanned test systems](blind_1293_ids.json) from 100 scores, loads the original three synthetic train exemplars, and applies the same preprocessing as the public check. It stages the decoded RGB inputs as lossless PNGs for the second container. It also fetches the [pinned base model](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) and verified adapter, then merges the adapter into BF16 weights with PEFT.
2. `vllm-0.32.0-1.3.1` runs offline. In one container on one GPU it runs the base then the tuned model on the exact same systems for each of seeds 42, 43 and 44. Each side starts a fresh process and a new prediction file. [The original decoder](eval_vllm.py) uses greedy generation with a 1,536-token limit. The base gets the preselected three-example image-plus-LMX prompt and the tuned model gets its zero-shot LMX prompt. Both use the user channel. This compares the two transcription pipelines, so the gain includes the prompt difference.
3. [The original scorer](verifier.py) matches each note on pitch, onset and duration. Each run averages F1 across systems. The headline averages those three system-level means. The report also includes token-weighted symbol error rate, empty or capped outputs and paired 95% intervals from 2,000 resamples clustered by score.

These are three fresh evaluations of one training run with seed 42. Greedy outputs can be identical across seeds. The confidence intervals quantify variation across scores, not uncertainty across training runs.

## Split integrity and limits

The original set reserved 200 of 1,493 scans for development and kept the remaining 1,293 system IDs fixed. This rerun reuses those IDs after previous experiments had already evaluated them. It is not a newly unseen benchmark. The `source_file` and `source_sha256` fields in the ID list record the historical source of those IDs. No old prediction file or model output is required, loaded or used for scoring.

The new adapter trained only on 7,500 synthetic OLiMPiC systems, with 160 synthetic validation systems. The held-out scans have no exact training score IDs or matching full LMX strings. Motifs can recur across scores. The report keeps every system in the full measurement and separately reports the pre-existing 1,125-system subset that excludes ten flagged scores, plus a sensitivity check excluding the three scores flagged against this training subset. The [32-work check](reproduce_32_ids.json) uses a different sampling scheme with one system per unflagged work.

Source scans are fetched privately for evaluation. The repository contains the identifiers and provenance needed to reconstruct the inputs. It does not distribute the source scans.
