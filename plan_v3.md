# GSWM — Framework v3 (Simulation-Primary)

*Supersedes plan_v2.md in full and plan.md §1–§2, §4–§5. **Preserves** plan.md §0 (the one principle),
§3 (the grounding battery T0–T4), and §6 (the walls) — they still govern. v3 exists because (a) CANDOR
access was declined (institutional-affiliation gate), forcing the data strategy fully public; (b) that
forcing revealed the better architecture: simulation-primary, interaction-as-spine; (c) four strategic
additions entered, each gated. plan_v2.md is archived, not deleted — its research grounding (R1–R3,
memory, binding) carries forward unchanged.*

---

## 0. Why v3 (and the strategic frame, now explicit)
**The position:** a solo module on frozen backbones cannot compete with frontier labs on general
capability. The only coherent posture is to **own the component scaling has not bought.** Scaling bought
physics (V-JEPA), language (LLMs), code. It has **not** bought: grounded theory-of-mind with **causal
handles** (T4-patchable belief variables), **calibrated person-priors**, or **safety-legible intent
representations**. GSWM builds exactly those, with the falsification provenance as the asset, and the
pre-registered mechanistic battery as the moat. The field's own frontier confirms the wedge: ARC-AGI-3
(the only unsaturated general-agency benchmark; humans 100%, frontier AI <1%) shows the gap is
**learning-through-interaction** — precisely GSWM's spine.

**Why simulation-primary:** CANDOR's loss inverted into an upgrade. Observational data (even with
self-reports) is passive (violates R1) and its ground truth is noisy and sealed. Simulated interaction
gives **assigned** ground truth — we set the hidden mental states, so we know exactly what the module
must infer — and a **closed loop**: act, get a reaction, be right or wrong. Assigned > self-reported >
observer-annotated. The cost is realism; therefore: **develop in simulation, validate sim-to-real on
public observational data.** The Sotopia line (Sotopia / Sotopia-π / Sotopia-ToM) and ToMA prove the
approach is live and public.

## 1. Thesis (carried from v2, sharpened)
Human social cognition ≈ Bayesian inverse planning over a belief–desire–intention latent, acquired
**through interaction** (R1), **scaffolded by language** (R2), running **two systems** (R3: slow explicit
inverse-planning + fast embodied resonance), with individual differences as **priors AND precision**
(active inference), per-person state in **tiered external memory** (CLS), modalities **bound by
cross-attention**, and — new in v3 — **interaction as the epistemic backbone**: observation yields
correlation; only acting on a mind (or a world) and seeing what returns tests a model of its hidden
causes. Interaction is epistemic action in the space of minds.

## 2. Architecture (v2 core + v3 additions, all gated)
**Substrate (frozen):** V-JEPA 2.1 video (dense features, foveated on faces/hands), frozen
paralinguistic audio encoder, frozen LLM as the language scaffold — the LLM *is* the public-data
social-text substrate (the OpenAI point: what ChatGPT learned about minds from public text is already
in the frozen scaffold; we ground it, make it explicit, and close the loop — we do not relearn it).

**Binding:** structured cross-attention (probe with concatenation, use with cross-attention);
domain-structured positional encoding (agent identity, role, spatial relation, interaction-time).
**[V3-B] Binding-as-integration-architecture (HYPOTHESIS, gated, late-phase):** the bet that the same
binding seam that grounds V-JEPA↔BDI also grounds *other* frozen backbones (LLM reasoner, audio, code)
into the same social latent — the social module as the **shared workspace between foundation models**
(GWT-shaped). Enters as an experiment, never an assumption. *Kill-criterion:* the unchanged binding
mechanism grounds a second, different frozen backbone above baseline and passes T3/T4 there. Pass →
the integration architecture (backbone-proof IP). Fail → backbone-specific; learned cheap.

**Social module (two-system):** explicit variational BDI encoder (amortized inverse planning; belief =
world-from-i's-vantage, backbone reuse) with language-as-inner-workspace + functional metacognition;
implicit resonance layer with minimal interoceptive state; per-agent prior+precision.

**Memory:** three-tier CLS (weights / per-person semantic prior+precision / write-gated episodic),
narrative abstraction as episodic→arc consolidation, deception-as-prior partial defusal.

**Action & planning:** game-theoretic best-response head over inferred minds.
**[V3-L] Language as action (gated, Phase 4–5):** the action space includes **speech acts**:
`future = f(state, {m_i}, my_action ∪ my_utterance)`, where an utterance's predicted consequence is a
**belief-update in m_i**. This is the piece neither world models nor LLMs have: a causal model of what
saying X does to a mind. Simulation provides the training signal (say X → the agent's reaction reveals
the update). *Kill-criterion:* utterance-actions improve social-goal achievement over a physical-only
head, AND the predicted utterance→belief-update is T4-patchable (overwrite the update → the planned
utterance changes). No causal handle, no pass.

**[V3-E] Unifying objective — expected free energy (framing, gated where it bites):** planning =
inference over physical AND social latents under one EFE objective; curiosity = its epistemic term;
the self-model = **agent-0 in the same recursive machinery** (non-egoic, §7). This is the claim that
the architecture is agentic by construction, not by wrapper — adopted as the organizing objective, NOT
as a free pass: *gated check (Phase 4):* self-as-agent-0 under shared EFE improves calibration and
planning vs. a separate self-head. Elegance that doesn't pay gets cut.

**[V3-T] Human–machine interaction telemetry (gated, Phase 4–5):** clicks, keystrokes, cursor
trajectories, hesitations as a **thin but real** mental-state modality (task-intent, uncertainty,
confusion — mouse-tracking literature), and — the deeper half — **closed-loop feedback on the AGI's own
actions**: the human's micro-behavior after the system acts is ground truth on whether the social action
landed. A signal only a deployed interactive system has; no corpus provides it. *Kill-criterion:*
telemetry improves intent/uncertainty inference over its absence; telemetry-feedback improves in-loop
social-goal achievement.

**Central seam (unchanged):** discriminative substrate ↔ generative Bayesian module, bridged by
amortized VI; posterior collapse is the standing risk, now in any modality, either system, the memory
read, or the utterance→belief-update head. The battery watches all of it.

## 3. Data — the public-only layered curriculum (CANDOR out; nothing licensed)
Layered like human development; **every layer public**; each layer gated (improves the grounded probe
or is cut):
1. **Language/world scaffold** — frozen open-weights LLM (not trained; used).
2. **Observational multimodal** — Social-IQ (~1,250 YouTube clips, aligned V+A+T, ~7,500 social-inference
   QA); YouTube podcasts/interviews at scale for pretraining the binding.
3. **Explicit social reasoning text** — Social IQa, Social Chemistry, NormBank; Reddit judgment/view-change
   corpora (stated intent + community verdicts + belief updates as free supervision).
4. **Interactive simulation (PRIMARY ENGINE)** — Sotopia-family environments: LLM-driven agents with
   **assigned** hidden goals/beliefs/personas; information asymmetry (Sotopia-ToM) gives second-order
   structure by construction. Divergence sets are *constructed*, not hoped for.
5. **Synthetic ToM spine** — our validated first/second-order false-belief battery (contamination-free,
   three-way separation proven; ToMi-family but ours).
6. **Narrative** — Project Gutenberg fiction (dense second-order mental-state language).
7. **Film eval (held out)** — MovieGraph-ToM (65.6K hierarchical social-reasoning questions over 30 films);
   never trained on.
**Sim-to-real rule:** anything learned in (4) must transfer measurably to (2)/(7) or the sim is
overfitting to LLM-agent quirks — a standing validation gate at every phase from 3 on.

## 4. Interaction — the spine (three rungs, entering in order)
1. **Proto-interaction (Phase 1–2):** turn-level prediction-and-correction on recorded public dialogue —
   predict the next turn *from the inferred mental state*, the real turn is the feedback. Weak (the
   partner isn't reactive) but real supervision, pure public data.
2. **Closed-loop simulation (Phase 3–5, the engine):** the module interacts with LLM agents carrying
   assigned hidden states; inferring them is required for success; ground truth is known because we set it.
3. **Tool-augmented epistemic action (Phase 4–5):** curiosity wired to real channels — clarifying
   questions, web lookup — the agent acts to resolve its own social uncertainty. Each channel enters
   individually, gated, under the §7 permissions model.
ARC-AGI-3 is noted as a future external validation of the interaction machinery (curiosity +
world-model + exploration), not a current target.

## 5. Phase roadmap (gates unchanged in spirit; kill-criteria pre-registered per phase)
- **Phase 0 (REDERIVED) — the public kill-test:** see §6. Substrate must carry second-order belief signal
  on *simulated* interaction with *assigned* ground truth, above honest baselines including the
  first-order-readout null. Instrument: adapt the existing CANDOR probe pipeline (loader swaps; probe,
  baselines, divergence logic, verdict resolver carry over).
- **Phase 1 — two-system latent + T3/T4 wired:** + interoception, inner-workspace, metacognition
  (calibration-gated). Proto-interaction supervision enters.
- **Phase 2 — false-belief gates (T1/T2):** synthetic battery (BUILT & validated; Gemini-baselined:
  1st-order ceiling, 2nd-order 0.755/0.855 with structural blind spots — the frontier reference bar).
- **Phase 3 — person-prior + tiered memory + narrative abstraction:** closed-loop simulation becomes the
  primary training environment; sim-to-real gate activates (Social-IQ transfer).
- **Phase 4 — recursion + game-theoretic head:** + curiosity activated; + [V3-L] language-as-action;
  + [V3-E] agent-0 check; + [V3-T] telemetry modality. MovieGraph-ToM held-out eval.
- **Phase 5 — social self-play:** GSWM agents/LLM agents in open social games; curiosity drives
  exploration; safety eval for manipulative drift; + [V3-T] human-in-the-loop feedback.
- **Phase 6 (NEW, the strategic bet) — [V3-B] the integration-architecture test:** bind a second frozen
  backbone through the unchanged seam; T3/T4 on the new pairing. Pass → GSWM is the shared-workspace
  architecture. Fail → module stays backbone-specific; documented.
- **North star:** a foundation model for minds — reached by owning grounding, causal handles, legible
  intent, and the instrument that certifies them.

## 6. Phase 0, re-derived (the immediate next step — brief to follow)
**Question:** does the frozen substrate carry a **second-order belief signal with assigned ground truth**,
distinct from first-order state, above honest baselines? **Design:** generate N simulated dyadic
interactions (LLM agents, Sotopia-style) with assigned hidden states and **constructed information
asymmetry** (agent B's belief about A's state is *made* wrong in a controlled subset — the divergence
set by construction); extract frozen features (language first — cheapest and R2-central; audio/video
later); probe for (i) A's assigned state [first-order floor] and (ii) B's belief about A's state
[second-order], with the **first-order-readout null** as the baseline-to-beat on the divergence set;
speaker/agent-grouped splits; the existing verdict resolver (GRADUATE / FLOOR-ONLY / FAIL) unchanged.
**What improves on the CANDOR version:** ground truth is assigned (not self-reported), divergence is
constructed (not hoped for), scale is unlimited, cost is API-only, and nothing is gated behind anyone's
approval. **Honest caveat, pre-registered:** the "minds" probed are LLM-simulated; passing licenses
claims about *simulated* interlocutors, pending the sim-to-real gate (§3) on Social-IQ / MovieGraph-ToM.

## 7. Ethical boundary (extended — LOCKED)
Unchanged core: **functional metacognition without an egoic self** — no self-preservation drive, no
persistence-as-goal, no emotional self-regard, nothing aiming at phenomenal selfhood or suffering
(Metzinger-informed; agent-0 in [V3-E] is explicitly non-egoic: a modeling coordinate, not an interest-bearer).
**New — the legibility constraint:** any emergent agent-to-agent communication must remain
**decodable/probeable** (a translation head or probe must recover its content); a protocol that goes
opaque is cut, whatever its performance. GSWM's entire position is legible intent; an invented private
language would rebuild the black box we exist to oppose. Interpretable emergent communication is itself
a research contribution.
**New — the permissions model:** open-ended action channels ("interact with anything") enter one at a
time, each gated, each behind an explicit permission layer; unconstrained simultaneous access is the
opposite of dying cheap. Agentic capability grows only as fast as its safety casing.

## 8. The walls (plan.md §6 carried + v3 additions)
All prior walls stand (grounding asymmetry; patch ≠ meaning; posterior collapse; deception inverts
rationality; answers are distributions; data constraints). **New:** (7) **Sim-to-real is now the central
external-validity risk** — LLM-simulated minds are models of humans, not humans; every simulation result
carries the caveat until the transfer gate passes. (8) **Legibility under optimization pressure** —
emergent protocols drift opaque by default; the constraint must be enforced, not assumed. (9) **The
frontier reference bar is licensed, not owned** — Gemini baselines characterize the battery, not GSWM;
never conflate.

## 9. The line we hold
Falsify the negative; never claim the positive. Every capability enters through a pre-registered gate or
not at all. The provenance is the science; the battery is the moat; the interaction loop is the spine;
the boundary is the design. Die cheap, document what survives.
