# Grounded Social World Model (GSWM)

Falsification-first build. **`plan.md` is the source of truth** — read §0–§3 before touching code.

> ⚠️ Copy `plan.md` into this repo root — it is the project constitution.

## Workflow
- **Local (WSL + VS Code + Claude Code):** all scripts live here; smoke-tested on CPU.
- **GitHub:** version control + per-phase branches + provenance records.
- **Kaggle dataset (private):** cached V-JEPA 2 features + checkpoints (the env resets; only this persists).
- **Kaggle kernel:** thin — clones this repo, attaches data, runs on 2×T4, writes `provenance.json`.

## Layout
- `gswm/backbone/` — frozen V-JEPA 2 loading + feature extraction
- `gswm/social_module/` — variational BDI encoder, belief reuse, memory, predictive head
- `gswm/grounding_tests/` — T0–T4 (probe, patch, perturbation, intervention)
- `gswm/scenarios/` — procedural false-belief generator (Phase 2)
- `gswm/data/` — dataset download + preprocessing
- `gswm/tpu/` — torch_xla / SPMD training code (Kaggle TPU)
- `scripts/` — phase entry points (run locally or on Kaggle)
- `kaggle/` — kernel metadata + `push.sh` orchestration + smoke test
- `experiments/` — one dir per run; **provenance.json is the deliverable**

## Validate the Kaggle loop (before any phase code depends on it)
```bash
./kaggle/push.sh        # pushes the smoke kernel, waits, pulls provenance.json
```

## Status
Phase 0 (kill-test): not started. **Do not build Phase N+1 until Phase N's kill-criterion passes.**
