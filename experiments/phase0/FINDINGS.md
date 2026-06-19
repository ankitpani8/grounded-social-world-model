# Phase 0 Findings — Emotion Probe FAIL & Discriminating Re-Probe

## Status
Emotion probe (tasks.T2_probe): **FAILED — verdict PERMANENT. Do not reopen.**
Discriminating re-probe (tasks.T2b_social_probe): **IN PROGRESS (Session A)**

---

## 1. Emotion probe results (T2_probe)

| Model | Balanced-Acc (mean ± 95% CI) | Macro-F1 |
|---|---|---|
| V-JEPA probe | 0.2427 ± 0.2022 | 0.102 ± 0.099 |
| Low-level baseline | 0.2706 ± 0.1789 | 0.133 ± 0.148 |
| Majority-class | 0.000 ± 0.000 | — |
| Shuffled (chance) | 0.0955 ± 0.1085 | — |

Paired Δ (V-JEPA − low-level): −2.79 pts (CI half-width 0.2534).  
Chance level: 0.125 (8-class uniform).

**Kill-criterion conditions:**
- cond1 (probe beats strongest baseline by ≥10 pts with disjoint CIs): **FALSE** — Δ = −2.79 pts, CIs fully overlapping
- cond2 (probe ≥ 1.5× majority): TRUE (trivially, majority=0)
- cond3 (shuffled at chance): TRUE

`all_conditions_true = False` → **FAIL**

Full per-seed record: `experiments/phase0/provenance.json :: tasks.T2_probe`  
W&B run: `c1kz74v4` (ankitpani-esade/gswm)  
Data: `ankitpani/gswm-seamless-vjepa-feats/features/phase0-t1-vjepa-ext/consolidated/`

---

## 2. Why the kill-criterion failed — three confounds

The emotion probe failure is informative, not conclusive. It is consistent with three
separable confounds; removing all three is the agenda for the discriminating re-probe.

### Confound 1 — Target mismatch
V-JEPA 2 is a whole-body motion model trained at 256-res over a wide dyadic scene.
Facial micro-expressions (the ground-truth for `movement:emotion_scores`) are
high-spatial-frequency, face-localised signals. V-JEPA's patch size (16×16) and
global temporal prediction objective give it essentially no incentive to encode
fine-grained facial dynamics. We tested "social signal" in general but operationalised
it as the specific sub-signal V-JEPA is structurally worst at. **Target mismatch.**

### Confound 2 — Pooling destroyed locality
The T1 extraction pooled `last_hidden_state` by a global mean over all 8,192
spatial-temporal tokens → a single 1,024-dim vector. This averaging washes out
any spatially-localised signal: gaze direction, hand/arm gesture, and posture are
all localised in specific regions of the token grid. A V-JEPA embedding that *does*
encode gaze as a localised pattern in the upper-left spatial tokens cannot survive
uniform averaging against background tokens. **Pooling destroyed locality.**

### Confound 3 — Underpowered instrument
20 distinct conversations → 5-seed GroupShuffleSplit → 95% CI half-width ≈ 0.20
(marginal) and ≈ 0.25 (paired Δ). At this resolution the instrument **cannot
distinguish** a true 10-pt effect from zero: the CI half-width is 2.5× the
threshold. The power diagnostic is embedded in provenance under `T2_probe.power_diagnostic`.
We cannot say the premise is wrong; we can only say the instrument is too weak.
**Underpowered.**

---

## 3. Discriminating re-probe (tasks.T2b_social_probe)

This experiment is NOT a do-over of the emotion probe. It removes all three confounds
and asks a discriminating question: does V-JEPA carry *any* social structure that a
linear probe can read?

**This is a new, separately pre-registered experiment.**  
**The emotion verdict (FAIL) stands regardless of the re-probe outcome.**

### Changes from T1/T2

| Dimension | T1/T2 (emotion) | Reprobe |
|---|---|---|
| N conversations | 20 | ~80–100 |
| Pooling | Global mean → 1024 dims | Structure-preserving compact → ~7K dims |
| Primary target | Emotion (facial affect) | Gaze/visual attention (S); Pose/gesture (P) |
| Positive control | None | Body pose / gesture class (P) |
| Diagnostic target | — | Emotion re-pooled (E) — verdict stays FAIL |

### Pre-registered thresholds (locked before any probe run)
Same locked form as T2_probe:
> V-JEPA probe beats the strongest of {majority, low-level} by **≥10 pts balanced-acc
> with non-overlapping 95% CIs across ≥5 seeds**, and shuffled control at chance.

Registered in: `experiments/phase0/provenance.json :: tasks.T2b_social_probe.pre_registration`

### Verdict logic (architect; stated for transparency)
- (P) fails → pipeline/pooling broken → fix before any conclusion
- (P) passes, (S) passes → premise SURVIVES; emotion was target-mismatch → Phase 0 graduates
- (P) passes, (S) fails → genuine premise concern → STOP/reassess backbone

### Artefact links
- Reprobe features: `ankitpani/gswm-seamless-vjepa-feats/features/phase0-reprobe-structured/`
- Provenance (this file is linked from): `experiments/phase0/provenance.json :: tasks.T2b_social_probe`
- Brief: `briefs/phase0_reprobe.md`
