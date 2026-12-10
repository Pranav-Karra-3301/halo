---
title: Opt-Inkling — Accelerating Inkling-2-Mini LoRA SFT on B200
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: Factorized Triton attention, adaptive 1-GPU GC, paired CUDA Graphs, and SM100 kernels for Inkling-2-Mini LoRA SFT in Halo
---

# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: @Pranav-Karra-3301

Interactive research writeup and benchmark explorer for the White Circle Halo Competition (`opt-inkling` + `modal` partner track, model `thinkingmachines/Inkling-2-Mini`, reference row `inkling2-mini-sft-lora-1gpu`).

- **Verified 3-repeat official result (Wave 6A, commit `023238e9`):** **`3.4802×` (`+248.02%`)** 9-point geometric mean (`3,481.1 → 12,114.9 tokens/s/GPU`), `9/9` fitting points outside noise, all 7 reference equivalence checks passing (`verdict.pass = true`, `head.modified = false`, `kit_modified = false`), peak **`4.565×`** (`16,588.8 tok/s/GPU`) at `1k×16`, `4k×7` peak VRAM `171.5 → 154.2 GiB`, and `32k×1` fitting at `12,285.2 tok/s/GPU` (`153.4 GiB`) where unmodified Halo runs out of memory.
- **Cold zero-cache reproduction (`4096x1`):** `128.94 s` (`2.15 min`, `run.minutes: 2.2`) from empty `HF_HOME`, Triton/Inductor caches, and scratch root (`11,900.0 tok/s/GPU`, `84.5 GiB`) vs warm base `81.71 s` (`3,798.1 tok/s/GPU`), with identical `batch_digests_sha256` (`979e095f...`, archived in `competition/artifacts/opt-inkling/studies/inkling_w6a_cold_measure_receipt.txt`).
- **Step-1 gradient & 1-ULP audits:** no backward bug was found across four independent audits (`studies/inkling_w6a_fp32_gradient_audit.txt`, `studies/inkling_w6a_head_1ulp_control.py`, `studies/inkling_w6a_head_1ulp_control_output.txt`); 3/3 1-BF16-ULP (`0.2%`) L00-attn noise seeds with all 96 fused-router calls active drop head step-1 `grad_norm` back to base on both `4k×7` (`0.4822 → 0.1971..0.2047` vs base `0.1992`) and `2k×12` (`0.4617 → 0.2281..0.2345` vs base `0.2251`).
- **Interactive demo:** open `index.html` (zero external CDN dependencies, zero third-party image assets; `data.js` generated directly from committed repo artifacts under `competition/artifacts/opt-inkling/` via `python3 competition/demo/build_data.py`).
- **Full prose writeup:** see `WRITEUP.md`.
- **Portable Modal runner:** see `competition/modal_bench.py` (Python 3.11.4+ and `modal>=1.3`; Halo host uses 3.12+).
