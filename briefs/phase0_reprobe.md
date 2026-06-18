# Phase 0 — Discriminating Re-Probe Brief
*"Change the question." Obeys plan.md §5. Phase 0 is NOT resolved; this experiment discriminates a
target/method failure from a premise failure. It does NOT reopen the emotion verdict.*

## Where we are (read before acting)
The emotion probe (`tasks.T2_probe`) **FAILED** the locked kill-criterion: V-JEPA balanced-acc 0.243 vs
low-level 0.271 (cond1 False). **That verdict is permanent and recorded.** This brief is a *new, separately
pre-registered* experiment — not a do-over.

Diagnosis — the emotion result carries three confounds; we remove all three:
1. **Target mismatch.** V-JEPA 2 is a motion/physics model at 256-res over a wide dyadic scene; facial
   micro-expression (emotion) is plausibly the one social channel it is structurally worst at. We never
   tested "social signal" — we tested "facial affect."
2. **Pooling destroyed locality.** Global mean over all patch+temporal tokens washes out spatially-localized
   signal (gaze, gesture, face).
3. **Underpowered.** 20 conversations → paired-diff 95% CI half-width 0.25; the instrument cannot resolve a
   10-point gap.

## Part 0 — Document the failure (do FIRST, before any new compute)
1. Write `experiments/phase0/FINDINGS.md`: the emotion probe numbers, the locked FAIL verdict, the
   three-confound diagnosis, and the rationale for a discriminating re-probe — stated explicitly: *this is a
   new pre-registered test; the emotion verdict stands.*
2. Update `README.md` status table: Phase 0 → "Emotion probe: FAILED (recorded). Discriminating re-probe in progress."
3. Leave `tasks.T2_probe.verdict = FAIL` untouched; add `tasks.T2_probe.note` linking to FINDINGS.md + the re-probe.

## Part 1 — Re-extraction (GPU; structure-preserving; more conversations)
Pipeline is proven (T4 pin via `machine_shape` + kaggle-cli v2.2.0, model mount, fail-fast, resume). Re-extract:
- Same frozen `facebook/vjepa2-vitl-fpc64-256`, fp16, mounted, `local_files_only=True`.
- **~80–100 conversations** (not 20) — fixes CI power. Record actual counts.
- **Structure-preserving features (the key change).** Inspect `last_hidden_state` (patch × temporal tokens).
  Design a COMPACT pooling that PRESERVES coarse spatial location + temporal dynamics — e.g. concat of:
  global mean (1024) + global max (1024) + a 2×2 or 3×3 spatial-grid temporal-mean + temporal std.
  **Target < ~8–10K dims/window; do NOT store full token grids (storage).** Propose the exact scheme and
  confirm with the architect before the full run. Document it in `meta.json`.
- Write to a NEW HF consolidated dir (`features/phase0-reprobe-structured/`). **Do not overwrite the emotion
  `features.npy`** — both stay, for provenance. New W&B run (group `phase0`, job_type `reprobe_extract`).
- Cheap GPU diagnostic first (1 window → confirm new pooling shape + finite L2), then the full run. Resume on.

## Part 2 — Pre-register the targets (CPU; from annotations; commit BEFORE any probe)
Three targets, each derived from the npz annotations on the SAME windows. **Pre-register each threshold and
commit it before the probe session opens** — the honesty rule.
- **(P) Positive control — non-social structure V-JEPA must carry but low-level should not.** A posture /
  pose-configuration or coarse gesture class from `smplh:body_pose` / `keypoints`. **If V-JEPA cannot beat
  low-level here, the pipeline/pooling is broken — not the premise.** This is the disambiguator.
- **(S) The real social target — visual attention / gaze.** Where the participant attends (toward-partner vs
  away, or discretized gaze direction) from `gaze_encodings` / `head_encodings`. Social (joint-attention root),
  spatially-localized (tests the pooling fix), plausibly carried by V-JEPA (gaze = visible head/eye structure).
  Confound check: confirm it is not trivially readable from low-level alone.
- **(E) Emotion, re-pooled — documented secondary ONLY.** Re-run emotion on the new structure-preserving
  features to learn whether pooling alone moves it. **The emotion verdict stays FAIL regardless** — purely diagnostic.
- **Pre-registered threshold for (P) and (S):** V-JEPA probe beats the strongest of {majority, low-level} by
  **≥10 pts balanced-acc with non-overlapping 95% CIs across ≥5 seeds**, and shuffled at chance. (Same locked form.)

## Part 3 — Probe + verdict computation (CPU; sklearn; NEW session)
- Group-split on `conversation_ids`, ≥5 seeds, paired test folds, L2 logreg, CV the regularizer within train conversations.
- Per target: V-JEPA probe vs majority vs low-level (recompute on the new windows) vs shuffled control.
- Report balanced-acc + macro-F1 (mean ± 95% CI) + the power diagnostic (CI half-width + paired diff) —
  with ~100 conversations this should now resolve a 10-pt gap.
- Compute each condition; write to `tasks.T2b_social_probe` in provenance + W&B. **STOP — architect renders the verdict.**

## Verdict logic (architect; stated now for transparency)
- **(P) fails** → pipeline/pooling broken → fix it; everything else uninterpretable.
- **(P) passes, (S) passes** → premise SURVIVES; emotion was target-mismatch → Phase 0 graduates on the
  re-probe, with the logged caveat that facial affect specifically is not readable off this backbone.
- **(P) passes, (S) fails (now with adequate power)** → V-JEPA carries non-social structure but not this
  social signal → genuine premise concern → the real STOP/reassess (partial-unfreeze or different backbone).

## Run order (two sessions)
- **Session A:** Part 0 + Part 1 (GPU re-extract) + Part 2 (derive & commit targets + thresholds). STOP.
- **Session B:** Part 3 (probe + compute conditions). STOP for verdict.
