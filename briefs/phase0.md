# Phase 0 Brief — The Kill-Test
*Work order for Claude Code. Obeys plan.md §5 (Phase 0). Build nothing beyond Phase 0 until this passes.*

## The question
Can a **frozen V-JEPA 2** representation + a **linear probe** read a mental-state-relevant
social signal off a clip, **meaningfully above honest baselines**?

- **PASS** → backbone retains social signal → the social latent has somewhere to attach → **GRADUATE** to Phase 1.
- **FAIL** → backbone discarded the social signal → **STOP and reassess** (different / partially-unfrozen backbone, or the premise is wrong).

This is the project's own falsification test (plan.md §0, §5). Either outcome costs days, which is the point.

## Dataset (pinned)
**`facebook/seamless-interaction`** (HuggingFace Hub) — dyadic human social-interaction video with
dense per-frame affect annotations (`movement:emotion_scores`, `emotion_valence`, `emotion_arousal`,
`expression`, FAU, gaze, keypoints). Loadable **directly in a Kaggle kernel**:
`load_dataset("webdataset", data_files=<resolve URLs>, streaming=True)` — no scraping, no copyright-hosting.

**Why affect, not intent (deliberate — log it):** MovieGraphs has the intent labels but ships *no video*
(annotations + tracks only), so it cannot feed V-JEPA without sourcing 51 copyrighted films. Emotion is a
genuine hidden mental state and the most accessible high-quality social signal, so reading it off the frozen
backbone is a **conservative** instantiation of the kill question. Intent/motivation returns in Phase 1 on
MovieGraphs **features** (embeddings from legally-obtained video — not pixels, per plan.md §4).

**Fallback (only if seamless-interaction is inaccessible):** Social-IQ 2.0 (provided YouTube download scripts),
with a derived discrete target.

## Probe target
Clip-level **discrete emotion** label from the per-frame annotations:
- Primary: argmax of `emotion_scores` aggregated over the clip → categorical class.
- Alt: discretized `emotion_valence` (neg / neu / pos) if categories are too sparse.
- Pick whichever gives workable class balance. **Report the chosen target + class distribution.**

## Tasks (in order — smoke-test each on 2–3 clips / CPU before any Kaggle run)

**T0 · Access check (first gate).** In a Kaggle kernel: accept HF terms if gated, set `HF_TOKEN` as a Kaggle
secret, stream 1 sample, assert `mp4` bytes + emotion keys present in the `npz`. If inaccessible → switch to
the fallback dataset and note it. Deliverable: a log confirming access + one decoded sample's keys.

**T1 · Feature extraction (GPU — the only expensive step).**
- Load frozen `facebook/vjepa2-vitl-fpc64-256` via `AutoModel` (`device_map="auto"`, fp16, `model.eval()`, `torch.no_grad()`).
- Sample frames with the matching `AutoVideoProcessor`. For each of **N ≈ 1000–1500** clips (balanced across classes),
  run the encoder and **mean-pool the last hidden state over patch + temporal tokens** → one fixed-length vector per clip.
  Document the exact pooling.
- Save `features.npy` + `labels.npy` + `group_ids.npy` (interaction/session id, for leakage-safe splits) + `meta.json`
  to a **private Kaggle dataset** `gswm-seamless-vjepa-feats`. **The backbone never runs again after this.**

**T2 · Probe + honest baselines (CPU; sklearn; runs locally on the cached features).**
- **Split by group** — no clip from the same interaction in both train and test. train / val / test.
- **Probe:** L2 logistic regression on frozen features → emotion class.
- **Baselines (all reported):**
  - (a) **Majority class.**
  - (b) **Low-level / physical control:** same probe on a non-social feature of the same clips
        (e.g., mean RGB + temporal RGB-difference stats — "appearance/motion only"). This is plan.md's
        "physical-action-only" baseline: controls for "maybe *any* video feature predicts the label."
  - (c) **Shuffled-label control:** V-JEPA features with permuted labels — must collapse to chance
        (sanity that the pipeline doesn't leak).
- **Metrics:** balanced accuracy + macro-F1 (classes imbalanced), over **≥5 seeds**, mean ± 95% CI on the grouped held-out test.

## Kill-criterion (PRE-REGISTERED — lock before looking at results)
**GRADUATE** iff *all* hold on the grouped held-out test:
1. V-JEPA probe balanced-accuracy beats the **strongest** of baselines (a)/(b) by **≥ 10 points**,
   with **non-overlapping 95% CIs** across ≥5 seeds.
2. V-JEPA probe balanced-accuracy ≥ **1.5 × majority-class** balanced-accuracy.
3. Shuffled-label control sits at chance.

Otherwise **FAIL → STOP and reassess** (plan.md §5: different/partially-unfrozen backbone, or premise wrong).

*These thresholds are the pre-registration. If they need changing, change them BEFORE the probe run and log the
justification — never after seeing the score.*

## Provenance (the deliverable — plan.md §0)
Write `experiments/phase0/provenance.json`: dataset id + revision, probe target + class distribution, N clips,
model id, pooling spec, split method (grouped), seeds, probe type, **baseline scores**,
**probe score (balanced acc + macro-F1 + CI)**, **delta over strongest baseline**, the pre-registered thresholds,
and the **PASS / FAIL verdict**. A claim without this record does not count.

## Run mechanics
- Branch: `phase-0`.
- Local: smoke-test extraction + probe on 2–3 clips (CPU) for correctness; run the **probe locally** on the cached features (sklearn — seconds).
- Kaggle: the **extraction kernel only** (GPU). P100 or T4×2 both fit ViT-L; no need to pin T4×2 for Phase 0.
- **STOP at the kill-criterion and report the provenance. Do not start Phase 1.**
