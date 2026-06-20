# GSWM — Recalibrated Framework (v2)

*Supersedes plan.md §1 (thesis) and §2 (architecture). **Preserves** plan.md §0 (the one principle),
§3 (the grounding battery), §5 (phased discipline), and §6 (the walls). **Pending** (the next major step,
NOT decided here): §4 data strategy and the evaluation methodology. Once those are set, this consolidates
into a clean plan.md v2.0 and v0.1 is archived.*

---

## 0. Why we recalibrated
Phase 0 exposed that single-modal, single-agent video tests the *weakest* version of the social premise.
We returned to first principles — **a real social world model should mirror how a healthy human acquires
social cognition** — and pressure-tested that against five literatures (Bayesian inverse planning; shared
intentionality; the language–ToM link; embodied simulation; active inference) plus the neuroscience of
memory and multisensory binding. The Bayesian-BDI spine **survived**; three recalibrations were forced and
two architectural commitments (memory, binding) were added. The falsification-first discipline is untouched.

## 1. The recalibrated thesis
Human social cognition is approximately **Bayesian inverse planning over a belief–desire–intention latent**
(Baker/Saxe/Tenenbaum) — but *how that latent is built and stored* needed correction:
- It is **acquired through interaction, not passive observation** (Tomasello).
- It is **scaffolded by language** — mental-state syntax ("X thinks that Y") is causally implicated in
  representing belief at all (de Villiers; deaf children of hearing parents show delayed ToM).
- It runs **two systems**: slow explicit inverse-planning, *and* fast embodied/affective **resonance**
  (Gallese: understanding "before and below theory of mind").
- Individual differences are **priors *and* precision** (active inference; "fear vs exhilaration at the
  unknown" = intolerance of uncertainty vs epistemic drive).
- Its per-person state lives **outside the weights, in tiered retrievable memory** (Complementary Learning
  Systems), and its modalities are **bound, not concatenated** (multisensory integration).

The bet, unchanged in spirit: **freeze the expensive perceptual substrate, train a small social module.**
What changed: the substrate is **multimodal and bound**, the module is **two-system**, and memory is **external**.

## 2. The recalibrations (LOCKED)
- **R1 — Acquisition is interactive, not observational.** Where embodied interaction is impossible,
  **language is the stand-in** (text externalizes the perspective-comparisons interaction provides).
- **R2 — Language is the central scaffold, not a late add-on.** Belief representation rides on mental-state syntax.
- **R3 — Two systems.** Fast embodied/affective resonance beside the explicit encoder. Extend "belief reuses
  the backbone" from world-state to **affect and action**.
- **Sharpening — per-agent precision, not just prior.**

## 3. The recalibrated architecture
**(1) Substrate (frozen, multimodal):** Video (**V-JEPA 2.1** — its dense predictive loss + deep
self-supervision yield spatially-precise dense features, the capability Phase 0 lacked; keep the **dense
features**, do not global-pool, and **foveate extraction on faces/hands** — the cortical-magnification move:
spend the fixed token budget where social signal lives), Audio (a frozen speech/paralinguistic encoder —
prosody/timing), Language (the central modality — mental-state attribution and the belief scaffold).

**(2) Binding (LOCKED — not concatenation):** modalities are fused by **cross-attention**, so a sigh (audio)
can bind to a slumped posture (video) and contradict "I'm fine" (language). Requirements and rules:
- **Temporal alignment is a prerequisite** — streams must be time-synced for binding to mean anything.
- **Structured, not all-to-all** — attention as learned selective routing; guard against modality imbalance
  (a dominant modality monopolizing). The brain is modular (dense within, sparse between).
- **Domain-structured positional encoding** (lesson from Brain-JEPA's functional gradient positioning): the
  "positions" carry meaning — agent identity, social role, spatial-relational position, time-in-interaction —
  not raw token order.
- **Phase rule:** *probe* with concatenation (honest minimal test of "is the signal present"); *use* with
  cross-attention (the trained module).

**(3) Social module (trained, two-system):**
- *Explicit* — variational BDI encoder; amortized inverse planning; belief = world-from-i's-vantage (reuse the backbone).
- *Implicit* — fast simulation/resonance: reuse own substrate to register others' affect and action below
  deliberation; cross-checked against the explicit system.

**(4) Memory (LOCKED — three tiers, Complementary Learning Systems):**
- *Weights* = generic social cognition ("how minds work"); slow, shared, distributed (neocortex-like).
- *Per-person semantic store* = each person's **prior AND precision** (disposition, trust); external,
  identity-keyed, Bayesian-updated.
- *Episodic store* = salient specific events (lies, betrayals, kindnesses); sparse, pattern-separated
  (hippocampus-like); **write-time gated** (record the salient, not everything); retrieved by recency +
  relevance + salience; **consolidated** into the semantic prior over repeated episodes.
- Two-timescale dynamics: stranger = diffuse prior, low precision, fast update; known = concentrated prior,
  high precision, slow update.
- **Partially defuses the deception wall (§6):** inverse planning can't catch a skilled liar in the moment,
  but memory carries "this agent deceives," downweighting the rationality assumption for them — as humans do.

**(5) Game-theoretic head:** best-response planning over inferred minds.

**Central seam (unchanged, now wider):** discriminative-predictive substrate ↔ generative Bayesian inference,
bridged by amortized variational inference; failure mode = **posterior collapse**, which can now hide in
either system, any modality, or the memory read. The grounding battery must catch it in all of them.

**"Even better than human":** match the mechanism, then exceed the capacity — hold *explicit, calibrated,
per-person uncertainty* and resist egocentric bias in ways humans cannot.

## 4. What carries forward unchanged
§0 the one principle; §3 the grounding battery T0–T4 (adaptation needed — probe/patch now target the explicit
latent, the resonance layer, and the memory read, across modalities); §5 phased discipline; §6 the walls.

## 5. Data, curriculum, and evaluation
**DATA — DECIDED: CANDOR-first, combination sequenced by phase.** CANDOR (1,656 naturalistic dyadic
video-chat conversations, pre-synced/aligned, 7M words) satisfies the four hard constraints best — (1)
multimodal V+A+L, (2) temporally aligned, (3) language-rich — and uniquely carries **post-conversation
self-reports** including **paired first-order (`i_like_you`) and second-order (`you_like_me`) beliefs**: a
rare theory-of-mind ground truth, not just observer-annotated affect. Constraint (4) **identity-trackability**
is the weak axis (mostly strangers; ~200 recurring via `0speakers.csv`); **relaxed for early phases**, with a
TV corpus (MELD/Friends) folded in later for the person-prior and deception-rich content. Substrate per §3:
V-JEPA 2.1 on video, frozen paralinguistic encoder on audio, language encoder on transcript.

**KNOWLEDGE CURRICULUM (roadmap — gated).** Knowledge is layered as a developmental curriculum, ordered by
dependency, **each layer gated** (it must improve the grounded probe or it is cut — no kitchen-sink):
language + world knowledge (frozen LM scaffold) → expression/affect perception → dyadic interaction dynamics
(CANDOR) → explicit social reasoning / ToM (Social-IQ, procedural false-belief) → intent/motivation
(MovieGraphs) → rich narrative social cognition (film/TV: deception, plots, person-priors).

**FILM AS EVALUATION (roadmap).** Movies are copyright-locked at the pixel (features/annotations only —
MovieGraphs intent labels; MovieNet; MovieGraph-ToM). Acted content makes mental states *legible* — ideal for
a clean eval, wrong for training. **Reserve curated film (MovieGraphs intent, MovieGraph-ToM) as a held-out
ToM evaluation battery, not training data.**

**PENDING — EVALUATION/ANALYSIS + PHASING.** The grounding battery (T0–T4) must be re-derived against CANDOR's
first/second-order targets, with a new pre-registered kill-criterion. Phasing re-sequences once that is set.

## 6. The line we hold
The recalibration makes the model more faithful to how minds actually work — more for the latent to attach to —
but it raises the bar: grounding a two-system, multimodal, bound, memory-backed latent is harder than grounding
one global vector, and the battery must detect collapse in all of it. We still do not claim genuine theory of
mind. We document what survives. That is still the entire point.
