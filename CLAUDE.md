# CLAUDE.md — orientation for every session

This file auto-loads at session start. Read it, then orient before acting.

## What this is
The **Grounded Social World Model (GSWM)** — a falsification-first build fusing frozen foundation-model
substrates with a Bayesian social-latent module. **`plan_v3.md` is the constitution** (simulation-primary,
public-data-only, interaction-as-spine). `plan.md` §0/§3/§6 (principle, grounding battery, walls) still
govern. `CONVENTIONS.md` = standing rules. plan_v2.md/plan.md are archived context, superseded by v3.

## Roles
A separate architect (Claude chat) writes per-task briefs into `briefs/` and renders all gate verdicts.
Claude Code implements EXACTLY the named brief, one task per session, then STOPS and reports. Never
run ahead, never relax a threshold, never interpret fixture scores.

## Orient before you act (every session)
1. Read plan_v3.md (§0, §2, §5–§8) and CONVENTIONS.md.
2. Read the brief named in your kickoff instruction (briefs/…).
3. `git log --oneline -20`; read the latest `experiments/*/provenance.json`.

## Current focus
**Phase 0 (SIM) — COMPLETE (VERDICT: FAIL).** Probe 1 (A_state ← A-turn embeddings) scored 0.628
[0.615, 0.641] vs low-level baseline 0.685 [0.659, 0.712] — floor condition not met; substrate does
not carry first-order attitude signal. cond2=True (Probe 2 > 0 on divergence set), cond3=True.
Results: `experiments/phase0_sim/`. Architect must render gate verdict and open next brief. 

Phase 0 (SIM): premise SUPPORTED (non-gated, e5-mistral diagnostic); next = dataset regeneration for Phase 1 (new session)

## State (as of v3 adoption)
- CANDOR: DECLINED (institutional gate) — never pursue; data strategy is public-only (plan_v3 §3).
- Built & validated: CANDOR-probe pipeline (loader now swaps to sim data; probe/baselines/divergence/
  verdict-resolver all reusable); synthetic false-belief battery, 1st+2nd order, three-way separation
  proven (`gswm/scenarios/`, stable `predict` interface); Gemini baseline recorded
  (`experiments/phase2_llm_baseline/`: 1st-order ceiling, 2nd-order 0.755 direct / 0.855 CoT,
  structural blind spots in worst-case).
- Prior seamless-interaction Phase 0: permanent FAIL, not revived.

## Rules of engagement (IMPORTANT)
- **Gate rule:** kill-criteria are PRE-REGISTERED and LOCKED; change only BEFORE a run with logged justification.
- **One brief per session; STOP at the brief's report-back list.**
- **Provenance is canonical:** `experiments/<phase>/provenance.json` committed to git; W&B/HF mirror only.
- **Cheap before expensive:** smoke-test (few samples, CPU) before any bulk run; report cost estimates.
- **Cache all API calls** by stable keys; re-runs must not re-spend.
- **Secrets:** `~/.gswm-secrets/` (gemini.txt, wandb.txt, hf.txt). Never print or commit a token.
- **Reuse `gswm/tracking.py` + `gswm/storage.py`; adapt existing pipeline code, don't rewrite.**
- **Git: work on `main` directly (trunk-based).** Do not create feature branches. If a branch is created accidentally, it is Claude Code's responsibility to merge/rebase it back to main before the session ends.
- Trunk-based on `main`. Kaggle GPU only when a brief says so (T4 via machine_shape; sm≥70 guard).

## Pinned IDs
GitHub `ankitpani8` · Kaggle `ankitpani` · HF `ankitpani` · W&B entity `ankitpani-esade`, project `gswm`
(group=phase, job_type=task). Kernels API-pushed; kernel secrets via private dataset `gswm-secrets`.

## Commands
```bash
pip install -e .                          # importable library
./kaggle/push.sh kaggle/kernels/<kernel>  # push a kernel, poll, pull output (GPU phases only)
```
