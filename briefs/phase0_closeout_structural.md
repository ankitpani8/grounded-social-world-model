# Phase 0 — Structural Close-Out Probe
*Harvest the valid result from the structured re-extraction and validate the instrument. This is NOT the
social kill-test — it closes the structural sub-experiment and feeds the multimodal redesign. The emotion
social verdict stays FAIL.*

## Why this exists
The structured extraction (1714 windows, 92 conversations, 13,312-dim structure-preserving features) is done
and clean. But single-camera framing means no in-frame relational signal exists, so we cannot derive a true
social target from it. Rather than thrash on a fourth gaze target, run the probe for exactly what this data
CAN validly tell us: (1) is the instrument + pooling sound, (2) does the frozen backbone carry structural
signal, (3) was emotion's failure a *pooling* problem or a *modality* problem.

## Targets (all structural / diagnostic — NOT social)
- **(P) Body-pose configuration — positive control.** Validates the instrument: if the probe cannot beat
  low-level here, the pipeline/pooling is broken — not the premise. **Report low-level's score on (P)
  explicitly**; if low-level alone scores near V-JEPA, (P) is just motion-energy, not a clean structural
  control — flag it.
- **(S) Lateral gaze direction — second structural control (relabeled honestly).** Tests whether V-JEPA
  encodes gaze/head geometry at all. **NOT a social target**; a pass here is not social grounding. (Renamed
  from the earlier mislabeled "social gaze.")
- **(E) Emotion, re-pooled — the key diagnostic.** Does structure-preserving pooling let emotion beat
  low-level now? **If yes** → the original emotion FAIL was a pooling artifact and video carries facial affect
  (record it; the original FAIL verdict still stands as a separate pre-registration). **If no** → affect is
  genuinely hard to read from video → strong evidence the social substrate must be multimodal (audio).

## Probe spec
- Group-split on `conversation_ids` (92 conversations → ~18-conversation test fold), ≥5 seeds, paired test
  folds, L2 logreg, regularizer CV'd within the train conversations.
- Per target: V-JEPA structured probe vs majority vs low-level (recompute on these windows) vs shuffled control.
- Metrics: balanced acc + macro-F1 (mean ± 95% CI) + power diagnostic (CI half-width, paired diff). With 92
  conversations the CIs should finally resolve a 10-pt gap — confirm that they do.
- Write to `tasks.structural_closeout` in provenance + W&B. STOP for architect verdict. Do NOT render a Phase 0
  social verdict from this.

## What the architect reads
- (P) pass → instrument + pooling validated, backbone carries structure (expected). (P) fail → fix the
  instrument before trusting any probe.
- (E) pass → pooling rescued affect; video can carry it. (E) fail → reinforces the multimodal redesign.
- (S) → informational: does V-JEPA encode gaze geometry.
- **None of these graduate Phase 0's social question.** They close the structural arc and set up the real test (brief b).
