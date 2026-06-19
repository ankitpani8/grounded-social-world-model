# Phase 0 — Multimodal Dyadic Social Kill-Test (the real one)
*The corrected Phase 0. Tests the actual thesis: does a frozen MULTIMODAL substrate carry INTERPERSONAL
social signal a linear probe can read above honest baselines? Replaces the single-modal, single-agent probe,
which tested the weakest version of the premise.*

## Why the redesign (three confounds, now understood)
1. **Modality.** Social meaning lives heavily in the voice (prosody, timing, laughter). We fed silent video
   and ignored the audio seamless-interaction ships. Emotion may have failed because we read the wrong modality.
2. **Framing.** Single-camera-per-participant → the partner is never in frame → relational signal (joint
   attention, synchrony) is physically absent from the pixels.
3. **Construct.** Affect and gaze-direction are *intrapersonal* — the least social signals. "Social" collapsed
   into "individual perception."
The fix: a frozen MULTIMODAL substrate (video + audio) over PAIRED DYADIC windows, probed for genuinely
RELATIONAL targets.

## Substrate (frozen, fused)
- **Video:** frozen V-JEPA 2, the validated 13,312-dim structured pooling.
- **Audio (new leg):** a frozen self-supervised speech encoder — recommend **WavLM-Large** or **HuBERT**
  (strong on paralinguistics/prosody), mean-pooled over the window → one audio vector. Confirm it loads in a
  Kaggle kernel (mount like V-JEPA if needed). **Propose the exact model + pooling for review before the full run.**
- **Fusion:** concatenate `[V-JEPA(A), V-JEPA(B), audio]` per dyadic window for the probe. (Language can be a
  third leg later; audio first.)

## Extraction (paired dyadic + audio; ≥80 conversations)
- Re-extract seamless-interaction keeping BOTH participants per conversation, time-aligned, plus the audio
  stream. Cap windows-per-conversation low to buy conversation breadth (the power lesson).
- New HF dir `features/phase0-multimodal-dyadic/`. New W&B run. Resume + T4 `machine_shape` pin + fail-fast (all proven).
- This is the biggest new pipeline in the project: smoke-test the audio path on CPU first; GPU diagnostic
  (1 dyad-window → confirm video+audio shapes + finite L2) before the full run.

## Targets (RELATIONAL — derived from BOTH streams; leakage-controlled)
Pre-register before probing. Candidates ranked; Claude Code inspects the annotation geometry and proposes the
exact derivation for review:
1. **Mutual gaze / joint attention** (preferred — the ToM root): are both participants attending to each other
   in the window? Derived from both gaze streams; requires modeling the dyad.
2. **Interactional synchrony** (fallback): are the two participants' movements/affect temporally coordinated
   (high vs low cross-correlation)? Genuinely relational, not trivially low-level. **Leakage control: derive
   ground-truth synchrony from a DIFFERENT signal (e.g. keypoint cross-correlation) than the probe input
   (V-JEPA features).**
3. **Turn-taking transition** (audio-derived fallback): is this window a speaker transition? Tests the audio
   leg; use transitions, not raw voice-activity, so it isn't trivially solved.
- Confound check for whichever is chosen: not trivially recoverable from the low-level baseline.

## The scientific payload — modality ablation
Run the probe in THREE input conditions on the same target + splits: **video-only**, **audio-only**, **fused**.
This directly answers "can video alone carry social signal, or is audio required?" — the empirical core of the
redesign. Report all three.

## Baselines + locked kill-criterion
- Baselines: majority; low-level (RGB+motion of both participants + low-level audio stats: energy, pitch, ZCR);
  shuffled control.
- **Pre-registered (lock before looking):** the **fused** probe beats the strongest baseline by **≥10 pts
  balanced-acc with non-overlapping 95% CIs across ≥5 seeds**, ≥80 conversations for power, shuffled at chance.
- **Verdict logic:**
  - Fused passes → the social premise SURVIVES on a multimodal substrate → Phase 0 **GRADUATES** (ablation
    shows where the signal lives).
  - Fused fails (with adequate power + the instrument validated by brief a) → genuine premise concern → the
    real STOP/reassess (partial-unfreeze, or the frozen-substrate bet doesn't hold for social signal).
- Provenance: `tasks.multimodal_social_probe`. STOP for architect verdict.

## Stop points for architect review
1. Audio encoder choice + pooling (before extraction).
2. The relational target derivation + leakage control (before probing).
3. Pre-registered thresholds committed before the probe session.
