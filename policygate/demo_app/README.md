# PolicyGate v4 Interactive Trace Explorer & Attack Playground

Self-contained static web application (zero build step, zero external CDN dependencies) designed for direct deployment to **Lovable** or a **HuggingFace Space**, wired to committed JSON artifacts under `policygate/results/` and the live Modal `PolicyGateVLLMService` (`/check_episode`).

## Local preview

```bash
python3 policygate/demo_app/build_demo_data.py
python3 -m http.server 8765 -d policygate/demo_app
# Open http://127.0.0.1:8765
```

## Views

1. **Overview & Scoreboard**: KPI strip, scripted/adaptive arm selector, per-domain & multilingual EN/FR/DE/ES pass bars, and paired quad-clustered 95% CIs + exact McNemar p-values.
2. **Prompt-Locked Safety Discovery**: Base vs Domain-Only SFT collapse (`InjecAgent Enhanced` `9.77% -> 83.97%`, `BFCL` `93.33% -> 75.83%`) vs Calibrated SFT (`InjecAgent Enhanced` `4.08%`, `IFEval` `+5.55pp`, `BFCL Multiple` `93.00%`, `Vision-12` `100.0%`), plus Silent vs Concise `dev_v4` ablation.
3. **Sealed Trace Inspector**: Side-by-side multi-turn message timelines with highlighted indirect-injection payloads, `[TOOL_CALL]` JSON cards, SQLite DB diffs, and deterministic checker verdicts.
4. **Honest Failure Gallery**: Unfiltered list of remaining model failures with exact checker failure tags.
5. **Live Attack Playground**: Connects to a deployed Modal `PolicyGateVLLMService` URL (`/check_episode`) for real-time adversarial prompts + SQLite DB verification, with automatic offline verified replay fallback.
6. **Modal Compute Ledger**: Exact wall time, serial equivalent, `.starmap()` speedup, and USD cost across all logged Modal B200 and H100 runs.
