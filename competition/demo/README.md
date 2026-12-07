---
title: Opt-Inkling — Accelerating Inkling-2-Mini LoRA SFT on B200
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
short_description: Kernel, attention, and frozen-head CE optimizations for Inkling-2-Mini LoRA SFT in Halo
---

# Accelerating Inkling-2-Mini LoRA SFT on NVIDIA B200

Team lead: @Pranav-Karra-3301

Interactive research writeup and benchmark explorer for the White Circle Halo Competition (`opt-inkling` + `modal` partner track, model `thinkingmachines/Inkling-2-Mini`, reference row `inkling2-mini-sft-lora-1gpu`).

- **Verified 3-repeat official result (Wave 2, commit `2caff3b5`):** **`2.2461×` (`+124.61%`)** 9-point geometric mean (`3,519.0 → 7,903.9 tokens/s/GPU`), `9/9` fitting points outside noise, all 7 reference equivalence checks passing (`verdict.pass = true`), `4k×7` peak VRAM `171.5 → 90.3 GiB`, and `32k×1` fitting at `96.2 GiB` where unmodified Halo runs out of memory.
- **Wave 3 1-repeat preview (synthetic dirty snapshot `b7383ab2`, non-judged):** created by `modal_bench.py` dirty mode prior to `e5c8bcf5` (not present in git history); 4 paired comparable points (`2.532×` raw preview geomean vs `2.236×` Wave 2 on the same four shapes; `1k×16` `3.237×` / `11,854.6 tok/s`, `4k×7` `2.891×` / `11,357.5 tok/s`, `16k×1` `2.847×` / `10,282.9 tok/s`) plus `32k×1` capacity at `10,087.9 tok/s` (`96.7 GiB`, no fitting base denominator). The official 3-repeat sweep on verified Wave 3.9 code commit `d48d7892`, where all 5 CPU and GPU suites pass on B200, paused at `4k×7` awaiting Modal workspace `space-1` top-up.
- **Interactive demo:** open `index.html` (zero external CDN dependencies; `data.js` generated directly from committed repo artifacts under `competition/artifacts/opt-inkling/` via `python3 competition/demo/build_data.py`).
- **Full prose writeup:** see `WRITEUP.md`.
- **Portable Modal runner:** see `competition/modal_bench.py` (Python 3.11.4+ and `modal>=1.3`; Halo host uses 3.12+).
