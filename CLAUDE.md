# CLAUDE.md — orientation for every session

This file auto-loads at session start. Read it, then orient before acting.

## What this is
The **Grounded Social World Model (GSWM)** — a falsification-first build fusing a frozen V-JEPA 2 backbone
with a Bayesian social-latent module. **`plan.md` is the constitution. `CONVENTIONS.md` is the standing rules.**
Read both if they are not already in context.

## Orient before you act (every session)
1. Read `plan.md` (§0, §2, §3, §5) and `CONVENTIONS.md`.
2. Read the current phase's work order: `briefs/phase<N>.md`.
3. Run `git log --oneline -20` and read the latest `experiments/phase<N>/provenance.json` to see where we are.
Do not start coding until you know which task (T0/T1/T2/…) is next.

## Current focus
**Framework recalibrated — `plan_v2.md` is the framework of record.** Prior Phase 0
(seamless-interaction, emotion target) recorded as FAIL; NOT being revived. Live
kill-test: **Phase 0 (CANDOR)** — second-order-belief discriminator (`you_like_me`
vs first-order-readout null on divergence set). Work order: `briefs/phase0_candor.md`.
**Current task: T0** (access + assembly). Do NOT start T1 until T0 is reported.
*(Update this line at each task/phase boundary.)*

## Rules of engagement (IMPORTANT)
- **Gate rule:** do NOT build the next phase until the current phase's kill-criterion passes. Each phase graduates or dies.
- **One task per session.** Implement only the named task, then **STOP and report.** Do not run ahead.
- **Pre-registered kill-criteria are locked.** Never relax a threshold after seeing a score. Change thresholds only
  *before* a run, with the justification logged.
- **Provenance is canonical:** write `experiments/phase<N>/provenance.json` (committed to git). W&B/HF only mirror it.
  A claim without a committed provenance record does not count.
- **Smoke-test locally on a tiny subset (CPU) before any Kaggle GPU run.**
- **Secrets:** read from the `gswm-secrets` dataset / `~/.gswm-secrets/`. Never commit or print a token value.
- **Reuse the utilities:** `gswm/tracking.py` (W&B + provenance) and `gswm/storage.py` (HF dual-store + shard resume).
  Don't reinvent them.

## Pinned IDs (details in CONVENTIONS.md)
- Branch per phase: `phase-<N>` (currently `phase-0`).
- W&B: entity `ankitpani-esade`, project `gswm`, group = phase, job_type = task.
- HF user `ankitpani`. Features → dataset repo `ankitpani/gswm-seamless-vjepa-feats`. Checkpoints → model repo `ankitpani/gswm-<phase>`.
- Kaggle user `ankitpani`. Kernels are API-pushed; secrets arrive via the private `gswm-secrets` dataset, not the Secrets UI.

## Commands
```bash
pip install -e .                          # importable library
./kaggle/push.sh kaggle/kernels/<kernel>  # push a kernel, poll, pull output
```
