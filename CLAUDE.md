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
**Phase 0 — the kill-test.** T0, T1, T2 DONE. **Verdict: PENDING_ARCHITECT** —
numbers written, do not graduate to Phase 1 until the architect renders the
Phase 0 verdict. T2 probe (L2 LR on V-JEPA features, 5 seeds, group-split on
`conversation_ids.npy`, inner GroupKFold C-selection) hit **bAcc 0.2427 ±
0.2022** vs lowlevel baseline **0.2706 ± 0.1789** — paired Δ = −2.79 pts (CI
half-width 0.2534), shuffled at chance, majority at 0 (its train-majority
class was absent from every test fold). **cond1 False** (probe does not beat
strongest baseline by ≥10 pts with disjoint CIs), **cond2 True** (trivially —
majority is zero), **cond3 True**. Power diagnostic shows the data cannot
resolve a 10-pt gap with these 20 conversations / 5 seeds. Full record →
`experiments/phase0/provenance.json :: tasks.T2_probe`; W&B `c1kz74v4`;
lowlevel baseline on HF at
`features/phase0-t1-vjepa-ext/consolidated/lowlevel_features.npy`.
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
