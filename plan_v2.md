# GSWM — Recalibrated Framework (v2)

*Supersedes plan.md §1 (thesis) and §2 (architecture). **Preserves** plan.md §0 (the one principle),
§3 (the grounding battery), §5 (phased discipline), and §6 (the walls) — they still govern. **Pending**
(the next major steps, deliberately NOT decided here): §4 data strategy and the evaluation methodology,
both of which the recalibration reframes. Once those are set, this consolidates into a clean plan.md v2.0
and v0.1 is archived.*

---

## 0. Why we recalibrated
Phase 0 exposed that single-modal, single-agent video tests the *weakest* version of the social premise:
we read intrapersonal affect off isolated faces and asked a motion model to recover it. So we returned to
first principles — **a real social world model should mirror how a healthy human acquires social cognition**
— and pressure-tested that mental model against five literatures (Bayesian inverse planning; shared
intentionality; the language–ToM link; embodied simulation; active inference). The Bayesian-BDI spine
**survived**; three recalibrations were forced. The falsification-first discipline is untouched. What
changed is the *target architecture* and *what we feed it*.

## 1. The recalibrated thesis
Human social cognition is approximately **Bayesian inverse planning over a belief–desire–intention latent**
(Baker/Saxe/Tenenbaum) — but the model of *how that latent is built* was wrong in three ways, and right in
one underrated way:

- It is **acquired through interaction, not passive observation** (Tomasello: false belief is understood
  through communicative perspective-comparison, not solo imagining; joint attention is maturational).
- It is **scaffolded by language** — the syntax of "X thinks that Y" is causally implicated in representing
  belief at all (de Villiers; deaf children of hearing parents show delayed ToM).
- It runs **two systems**: a slow, explicit, language-scaffolded inverse-planning system *and* a fast,
  embodied/affective **resonance** system that reuses one's own sensorimotor substrate (Gallese:
  understanding "before and below theory of mind").
- Individual differences are **priors *and* precision** — how much weight goes to top-down prior vs
  bottom-up evidence — set by temperament and sculpted by experience (active inference; "fear vs
  exhilaration at the unknown" = intolerance of uncertainty vs epistemic drive).

The bet is unchanged in spirit: **freeze the expensive perceptual substrate, train a small social module.**
What changes is that the substrate is **multimodal** and the module is **two-system**.

## 2. The three recalibrations (LOCKED)
- **R1 — Acquisition is interactive, not observational.** A purely passive observer may hit the ceiling
  Tomasello identifies. Where embodied interaction is impossible (a disembodied AI), **language is the
  stand-in**: text is where humans externalize the very perspective-comparisons interaction provides.
- **R2 — Language is the central scaffold, not a late add-on.** Belief representation rides on
  mental-state syntax. Language moves from "one grounding cue" to the spine of the social latent.
- **R3 — Two systems, not one.** Add a fast embodied/affective resonance layer beside the explicit
  inverse-planning encoder. plan.md's "belief reuses the backbone" is already a simulation move — **extend
  the reuse from world-state to affect and action.**
- **Sharpening — per-agent precision, not just prior.** The person-model carries a precision parameter
  (uncertainty-weighting), not only a mean disposition. The two-timescale memory now varies *precision*
  per person, not just prior concentration.

## 3. The recalibrated architecture
**Substrate (frozen, multimodal):**
- **Video** — V-JEPA 2 (physical/perceptual structure).
- **Audio** — a frozen speech/paralinguistic encoder (prosody, timing — much of affect lives here).
- **Language** — the central modality: mental-state attributions, perspective-comparisons, the belief scaffold.

**Social module (trained, two-system):**
1. **Explicit system** — variational BDI encoder; infers `m_i = (belief, desire, intention)` by amortized
   inverse planning. Belief = world-from-i's-vantage (reuse the backbone).
2. **Implicit system** — fast simulation/resonance: reuse own substrate to register others' affect and
   action directly, *below* deliberative inference. Feeds and is cross-checked against the explicit system.
3. **Person model** — two-timescale memory carrying a person-specific **prior AND precision** (stranger =
   diffuse prior, low precision, fast update; known = concentrated prior, high precision, slow update).
4. **Game-theoretic head** — best-response planning over inferred minds (unchanged).

**The central seam (unchanged, now wider):** the substrate is discriminative-predictive; Bayesian inference
needs generative structure; the bridge is amortized variational inference; the failure mode is **posterior
collapse** — and now collapse can hide in *either* system or in any modality. The grounding battery must
catch it in all of them.

**"Even better than human":** match the mechanism, then exceed the capacity — the AI can hold *explicit,
calibrated, per-person uncertainty* and resist egocentric bias in ways humans cannot.

## 4. What carries forward unchanged
- **§0 the one principle** — falsify "no theory of mind"; never claim the positive. The provenance is the science.
- **§3 the grounding battery (T0–T4)** — still the validation instrument. (Adaptation needed: probe/patch
  must now target the explicit belief latent *and* the resonance layer, across modalities — see §5.)
- **§5 phased discipline** — gate per phase; die cheap when the premise is wrong.
- **§6 the walls** — all still apply: grounding asymmetry, "a patch proves causal-in-the-model not meaning,"
  posterior collapse, the deception ceiling, "the right answer is often a distribution."

## 5. Pending — the next major steps (do NOT pre-decide here)
- **DATA (next).** R2 reframes the hunt: the richest *free* social signal is probably **language-grounded
  multimodal interaction**, not silent video. We will research and ground one (or a combination of) datasets
  that give the AI the most social information we can supply — visual + audio + language, ideally with
  interaction/dialogue. This is its own major step.
- **EVALUATION (after data).** The grounding battery must adapt to a two-system, multimodal, language-
  scaffolded latent. Probing and patching now have more surfaces; the kill-criteria must be re-derived.
- **PHASING.** plan.md §5's phase sequence will be re-ordered once data + eval are set.

## 6. The line we hold
The recalibration makes the model *more faithful to how minds actually work* — which gives the latent more
to attach to. But it also **raises the bar**: grounding a two-system, multimodal, language-scaffolded latent
is harder than grounding one global vector, and the battery must detect collapse in all of it. We still do
not claim genuine theory of mind. We document what survives. That is still the entire point.
