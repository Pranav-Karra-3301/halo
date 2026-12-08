---
title: Opt-Inkling — Accelerating Inkling-2-Mini LoRA SFT on B200
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: 2.246x faster Inkling-2-Mini LoRA SFT on NVIDIA B200
---

# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: `@Pranav-Karra-3301`

Interactive research writeup and benchmark explorer for the **White Circle Halo Competition** (`opt-inkling` + `modal` partner track, model `thinkingmachines/Inkling-2-Mini`, reference row `inkling2-mini-sft-lora-1gpu`, public fork branch `opt-inkling-wave2`).

- **Verified 3-repeat official result (`opt-inkling-wave2`, pinned byte-identically to measured commit `2caff3b5`):** **`2.2461×` (`+124.61%`)** 9-point geometric mean (`3,519.0 → 7,903.9 tokens/s/GPU`), `9/9` common-fit points outside noise, all `7/7` reference equivalence checks passing (`verdict.pass = true`, `head.modified = false`, `kit_modified = false`), `4k×7` peak VRAM cut `171.5 → 90.3 GiB` (`-47%`), and `32k×1` unlocked at `96.2 GiB` (`6,427.1 tok/s/GPU`) where unmodified Halo runs out of memory.
- **Interactive explorer:** open `index.html` (zero external CDN dependencies; embedded data sourced directly from committed artifacts under `competition/artifacts/opt-inkling/`).
- **Full prose writeup:** see `WRITEUP.md`.
- **Portable Modal runner:** see `competition/modal_bench.py`.
