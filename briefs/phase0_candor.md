# Phase 0 (CANDOR) Brief — The Recalibrated Kill-Test
*Work order for Claude Code. Obeys plan_v2.md (recalibrated framework) and plan.md §0/§3/§5 (principle,
grounding battery, phased discipline). Build nothing beyond this kill-test until it passes.*

## The question
Does the **bound multimodal substrate** carry a **second-order belief signal — distinct from first-order
affect — above honest baselines**? I.e., can a probe on frozen features recover what one speaker *believes
the other thinks of them* (`you_like_me`), beyond merely reading the other's actual affect (`i_like_you`)?

- **PASS** → the substrate carries theory-of-mind signal → the explicit belief system has somewhere to attach
  → **GRADUATE** to Phase 1 (trained two-system module + T3/T4 probing/patching).
- **FAIL (floor only)** → substrate carries affect but not belief → the resonance system has signal, the
  explicit system does not → **publishable finding; reassess where belief enters.**
- **FAIL (no floor)** → the multimodal premise itself is in question → **STOP and reassess.**

This is the recalibrated framework's own falsification test (plan.md §0). Either outcome costs days. That is the point.

## Why second-order is the discriminator (read once)
A model with **no** ToM variable can only read affect off a person and report it; asked for B's
`you_like_me`, it predicts its first-order affect readout. A model **with** a belief variable tracks B's
*actual* second-order report **including where B is wrong about A**. CANDOR gives ground truth on both, so the
divergence set — conversations where `|A.i_like_you − B.you_like_me|` is large (B misread A) — is where the
two hypotheses separate. **The kill-test lives on the divergence set.** Nothing in the original Phase 0
(emotion labels, no second-order counterpart) could test this.

## Dataset (pinned)
**CANDOR** (Reece et al. 2023). Access:
- **ConvoKit (Cornell)** — transcripts + per-speaker pre/post surveys (small, CPU, immediate). The labels live here.
- **HuggingFace `Heriot-WattUniversity/CANDOR-corpus`** — full synced/aligned media (~1TB) for video/audio
  feature extraction. **Stream + shard; never hold the terabyte.** Subset N conversations for statistical power.
- `0speakers.csv` — speaker→conversation map, for leakage-safe speaker splits.

## Targets (confirm scale + distribution in T0; pick regression vs discretized for balance — report the choice)
Per conversation with speakers A, B (survey values are per-speaker):
- **First-order (reality):** `i_like_you` (primary), `i_am_funny`, `i_am_polite`.
- **Second-order (belief):** `you_like_me` (primary), `you_are_funny`, `you_are_polite`.
- **Mind-reading error (derived):** `|partner.i_like_you − speaker.you_like_me|` → defines the **divergence set**.

## Honest baselines (ALL reported; (c) is the one that matters)
- **(a) Majority / mean** — constant predictor.
- **(b) Low-level control** — probe on non-social features (mean RGB + temporal-diff stats; prosodic energy
  only). Controls for "any feature predicts it."
- **(c) First-order-readout null (the no-ToM baseline)** — predict B's `you_like_me` from the model's
  first-order readout (A's actual `i_like_you` / B's own affect). **The multimodal probe must beat THIS on the
  divergence set, or there is no theory-of-mind signal — only affect relabeled.**
- **(d) Shuffled-label control** — must collapse to chance (pipeline-leakage sanity).

## Tasks (cheap → expensive; smoke-test each on 2–3 conversations / CPU first)

**T0 · Access + assembly (first gate).** Pull ConvoKit transcripts + surveys. Confirm survey fields present;
build the conversation table (A/B, their first/second-order values, aligned transcript). Report target
distributions; decide regression vs discretized. Confirm HF media access for later stages. CPU, near-free.

**T1 · Language-only probe (cheapest; the central modality — R2).** Transcripts → frozen sentence embeddings
(per-speaker, aggregated over the conversation) → L2 probe on first- AND second-order targets, with all
baselines, **speaker-grouped split** (no speaker in train and test; use `0speakers.csv`). **EARLY-EXIT
CHECKPOINT:** if language already beats the first-order-readout null (c) on the divergence set → the substrate
carries ToM signal; the core question is answered for the cheapest modality. Continue to test whether A/V *add*.

**T2 · Audio (add paralinguistic).** Frozen speech encoder (prosody/timing) on synced audio → features →
probe. Does audio improve over language?

**T3 · Video (most expensive — GPU, the only one that needs Kaggle).** Load frozen **V-JEPA 2.1**; for N
balanced conversations, **detect+crop faces/hands (foveation)**, run the encoder, **keep dense features
(structure-preserving pool — NO global mean-pool; Phase 0's mistake)** → per-clip vectors. Stream+shard the
HF media; save features to a private dataset. Probe; does video add?

**T4 · Combined multimodal probe + verdict.** Concatenate available modalities (the phase rule: *probe* with
concatenation, *use* with cross-attention later) → probe first/second-order → render the second-order
discriminator on the divergence set.

## Kill-criterion (PRE-REGISTERED — lock before looking at results)
On the **speaker-grouped held-out test**, over **≥5 seeds**, mean ± 95% CI:
1. **Floor:** substrate recovers **first-order** social state above the strongest of (a)/(b) with
   **non-overlapping CIs**.
2. **The test:** substrate recovers **second-order** belief above the **first-order-readout null (c)** on the
   **divergence set**, non-overlapping CIs.
3. Shuffled-label (d) sits at chance.

**GRADUATE** iff 1 ∧ 2 ∧ 3. **Floor-only** (1 ∧ 3, ¬2) → affect-not-belief finding; reassess. **No floor** →
multimodal premise in question. *Thresholds are the pre-registration; change only before the run, with logged
justification — never after seeing a score.*

## Provenance (the deliverable — plan.md §0)
`experiments/phase0_candor/provenance.json`: CANDOR revision; targets + distributions; N conversations + N
speakers; split method (speaker-grouped); model ids (V-JEPA 2.1, audio encoder, LM); pooling/foveation specs;
per-modality probe scores + CIs; **all four baselines incl. the first-order-readout null**; the **second-order
divergence-set result**; pre-registered thresholds; **PASS / FLOOR-ONLY / FAIL verdict**. A claim without this
record does not count.

## Run mechanics
- Trunk-based on `main`. Reuse `gswm/tracking.py` (W&B + provenance) and `gswm/storage.py` (HF dual-store + shard-resume).
- Local/CPU: T0, T1, T2, and the probe for all stages (sklearn — seconds). **The language probe may settle the
  verdict before any GPU run.**
- Kaggle (GPU): **T3 video extraction only** (V-JEPA 2.1, force T4 via `machine_shape`, sm≥70 guard, shard-resume, subset N).
- **STOP at the kill-criterion and report the provenance. Do not start Phase 1.**
