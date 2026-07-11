# Grounded Social World Model — A Falsification-First Build Plan

*Version 0.1 · June 2026 · Single-context planning document*

> **How to read this doc.** It is written to be the *only* context for an independent project. It captures the thesis, the architecture, the validation philosophy, the data strategy, the phased plan with kill-criteria, and the known walls. If you are Claude Code reading this fresh: do not skip to building. Read §1–§3 first (the *why* and the *what*), then execute §5 strictly in order, enforcing the kill-criterion at the end of each phase as a hard gate. **Do not build Phase N+1 until Phase N's kill-criterion passes.**

---

## 0. The one principle

You can **falsify "no theory of mind"** but you can **never prove "genuine theory of mind."** A model that predicts others' behavior well might carry a real, manipulable representation of their mental states — or it might be sophisticated pattern-matching with no such representation at all, and *you cannot tell the difference from behavior alone.* Therefore everything here is built falsification-first: the validation instrument is built *alongside* the model, not after it, and the documented record of what survived the instrument **is the deliverable**. The science is the provenance.

This is the same discipline used in quantitative finance to separate real signal from backtest overfitting (instrument every trial, deflate, kill ruthlessly). Here we instrument every *claim that the model understands intent*.

---

## 1. Thesis — the why

**The gap.** The flagship world models of 2025–2026 (Meta's V-JEPA 2, DeepMind's Genie 3) model *physics* — how objects move. They have no model of *other minds*. But the world embodied AI must operate in (homes, roads, workplaces) is saturated with *other agents* whose behavior is driven by hidden mental states — intentions, beliefs, goals — that are invisible in pixels and that adapt strategically to the agent itself. A pedestrian's next step is not a physics problem; it is a recursive theory-of-mind problem (they predict your car while you predict them). No amount of pixel/representation prediction recovers a hidden intention. This is the genuinely under-served frontier: a small theory-of-mind research community works on it, but the billion-dollar world-model bets do not integrate it.

**The bet.** Fuse a **frozen physical world model** (V-JEPA 2) with a **Bayesian social-latent module** that infers each agent's belief/desire/intention, and hold that latent to a strict standard: it must be *real* (functional and manipulable), not decorative.

**Why this is buildable by one person.** You do **not** train a world model from scratch. Meta already paid the expensive bill — V-JEPA 2 was pretrained on ~1 million hours of video. You **freeze** that backbone and train only a small module on top. The module needs *grounding* data (language describing intent), not physics data — and that grounding data exists publicly (audio descriptions, motivation-annotated movie clips). The expensive part is done; the cheap-but-rich part is what you supply.

**The human-cognition premise (the design north star).** Humans behave approximately like bounded-Bayesian agents: we hold priors over others' intentions and update them as evidence (especially language) arrives. We hold *generic* priors for strangers (updated quickly through interaction) and *concentrated, person-specific* priors for people we know (updated slowly). The architecture is designed to mirror this.

---

## 2. Architecture — the what

A two-stage design. **Backbone frozen, module trained.**

### 2.1 Backbone (frozen, never trained)
- **V-JEPA 2** — physical/perceptual representations. Provides the "what is physically happening" substrate. Obtain Meta's released weights (verify current license/access as a Phase 0 prerequisite). It is deliberately *non-generative* — it predicts abstract representations, not pixels. **Remember this; it creates the central seam (see §2.4).**

### 2.2 Social module (trained on top)
For each agent *i* in the scene:

1. **Variational mental-state encoder** → posterior over `m_i = (belief, desire, intention)`. Use the **Belief–Desire–Intention (BDI)** hierarchy as an inductive bias: beliefs inform desires, which inform intentions.

2. **Belief reuses the backbone (the elegant move).** An agent's *belief* is just a world-state representation *from that agent's vantage point*. So model agent *i*'s belief by running the **same** V-JEPA representation, filtered through what *i* has actually observed. This is what makes recursion tractable: the "model of the other agent" reuses your own world-model parameters (weight-sharing, self-similar, fidelity decaying with depth).

3. **Two-timescale memory (stranger vs. known person).**
   - **Person-level latent** — persistent, identity-keyed, the *prior* over an individual's stable dispositions. (This is the "character net" idea from Rabinowitz's ToMnet.)
   - **Episode-level latent** — transient, the agent's *current* belief/intention, inferred by updating *from* the person-level prior given present behavior.
   - The **variance of the person-prior is "how well you know them"**: stranger → diffuse prior, high uncertainty, fast updating; known person → concentrated prior, dominates, slow updating (and naturally reproduces the human bias of being slow to revise out-of-character behavior).

4. **Approximate Bayesian belief updating.** A learned recurrent posterior-update module — **amortized variational inference**. We do not compute exact posteriors; we train a network to approximate them. This is simultaneously more tractable *and* more human-like (bounded Bayes).

5. **Multimodal grounding.** Physical latents + **language**. Language is the only scalable label for intent (text annotates *why* people act). Grounding is multimodal by necessity.

6. **Game-theoretic predictive head.** `future = f(physical_state, {m_i}, my_action)`. Planning = best-response rollouts: my action → their inferred-goal-driven response → my counter. This is where the agent reasons about *the consequence of its own action on minds that model it back* — the social analog of "your trade moves the market."

### 2.3 What this buys (tie to the original vision)
This extends "an agent understanding the consequences of its actions" from **physical** consequences (if I do X, physics → Y) to **social/strategic** consequences (if I do X, the *minds* respond with Z). That is the consequence-class that actually matters among humans — threats, promises, deceptions, concessions all work *entirely* through their effect on another mind. The recursive structure captures the reflexive case: understanding the consequence of *acting on a prediction*.

### 2.4 The central seam (watch this constantly)
V-JEPA is **discriminative-predictive** (it does not model a distribution over observations). Bayesian inference needs **generative-probabilistic** structure (likelihood, prior, posterior). The bridge is **amortized variational inference** (the VAE move). The associated failure mode is **posterior collapse**: the predictive head learns to forecast behavior while *ignoring* the social latent, so the latent becomes vestigial. **A model that predicts behavior well while its belief variable does no work is precisely the "no real theory of mind" failure.** The grounding battery (§3) is therefore not downstream validation — it is the **training-time instrument** that detects and prevents collapse. Probe-ability and patch-ability of the belief latent become auxiliary objectives / stopping criteria.

---

## 3. The grounding battery — the validation (build it alongside the model)

The claim to kill: *"M has a functional, manipulable representation of others' mental states."* The null to reject: *"M predicts behavior via surface correlates + commonsense heuristics, with no belief variable."* The literature (Ullman 2023; "Clever Hans or Neural Theory of Mind?"; SCALPEL) shows behavioral tests alone **cannot** separate these — failing a perturbation could mean "no belief variable" *or* "has the belief but lacks a commonsense bridge." That ambiguity is *why* you must go inside the model.

Escalating tiers:

| Tier | Test | What it establishes | Limit |
|---|---|---|---|
| **T0** | Behavioral accuracy on in-distribution scenarios | Nothing — pattern-matching passes it | Necessary, worthless as proof |
| **T1** | Divergence under perturbation: procedurally-generated false-belief scenarios (belief ≠ world), surface features randomized, logic held; **balance belief=truth vs belief≠truth**; report **worst-case + degradation slope**, not average | Falsifies shallow/surface models | Confounded — can't confirm grounding |
| **T2** | Counterfactual mental-state intervention: hold physical history fixed, intervene *only* on the belief ("rewind — now the agent did NOT see the move"); correct update direction ⟹ a belief variable exists | Stronger behavioral evidence (varies the unobservable, freezes the observable) | Still inferred from outputs |
| **T3** | **Probing**: linear probe decodes the belief latent from internal activations; controls — probe must *fail* on a model that lacks the variable, must *generalize* to held-out scenarios | The belief is *explicitly represented* | Failing is weak evidence (could be distributed/nonlinear) |
| **T4** | **Causal patching** (gold standard): overwrite the belief activations with those from a counterfactual scenario (agent believes B not A); the behavioral prediction must *flip accordingly* | The variable is *used*, not just present | Proves causal *in the model*, not that it *means* a belief |

**Verdict logic (the kill-rule).** Label "grounded" only if M (1) survives T1 surface perturbation on novel scenarios (worst-case), (2) responds correctly to T2 interventions, (3) carries a T3-probeable belief variable with passing controls, **and** (4) is T4-patchable. Each survivor ships a **provenance record**: tiers passed, scenario count, probe accuracy, patch effect size. The provenance is the asset.

---

## 4. Data strategy

The labeling bottleneck is the real constraint, not architecture. The audio-description insight largely addresses it.

| Source | What it gives | Scale | Access reality |
|---|---|---|---|
| **MAD** (Movie Audio Descriptions) | Language grounding — professional audio descriptions for visually-impaired audiences; **behavioral correlates** ("he clenches his fist") | ~1,200 hrs, ~384K grounded sentences, 650 movies | Annotations + extracted features public (GitHub: Soldelli/MAD); **raw movie video is copyright** — source films separately or use YouTube-based sets |
| **MovieGraphs** | **Intent labels** — graph annotations with "reasons that give motivations for actions," + face tracks + timestamps | 7,637 clips | Downloadable (moviegraphs.cs.toronto.edu); same movie-copyright caveat |
| **Social-IQ / Social-IQ 2.0** | Social-reasoning QA | ~1,250 videos | **YouTube-sourced** — more accessible pixels |

**Key reframe — why the scale gap is survivable.** MAD's ~1,200 hrs vs V-JEPA 2's ~1M hrs looks fatal, but it is **not**, because the backbone is frozen. You only train the *module*, which needs grounding data, not physics data. ~1,200 hrs of intent-rich audio description + a few thousand motivation-annotated clips is a plausible fine-tuning budget for a module on top of a frozen backbone.

**Complementarity.** Audio description = **behavior** (accessibility guidelines tell narrators to describe what is *visible*). MovieGraphs = **inferred reason**. Use both: AD for grounded behavioral correlates, MovieGraphs for the motivation/intent supervision.

**Honest constraints.** Copyright (features not pixels for movies); audio descriptions lack character consistency across a film (relevant to the person-prior — they don't reliably track *who is who*); priors go stale (people change); cross-encounter re-identification is its own hard problem.

---

## 5. Phased execution plan — each phase graduates or dies

> Enforce every kill-criterion as a hard gate. The point of falsification-first is to **die cheap** when the premise is wrong.

### Phase 0 — The kill-test (days, not weeks). **THE most important phase.**
**Question:** Can a *frozen* V-JEPA 2 representation + a *linear probe* even *read* MovieGraphs motivation/intent labels off a clip?

- **Build:** obtain & verify V-JEPA 2 weights → download MovieGraphs → extract frozen V-JEPA 2 features for clips → train a **linear** probe to predict the annotated reason/intent → set up honest baselines (majority class, text-only, physical-action-only).
- **Kill-criterion:** if a linear/shallow probe recovers intent **meaningfully above the strongest baseline** → the backbone retains social signal → **GRADUATE.** If not → the backbone discarded the social signal → either the fusion needs a different/partially-unfrozen backbone, or the premise is wrong → **STOP and reassess.** Either outcome cost you days.
- **Do not build anything else until Phase 0 passes.** This is the project's own falsification test.

### Phase 1 — Minimal social latent + the grounding instrument (the core loop)
- **Build:** the variational social-latent module (single-agent, episode-level only — **no recursion, no person-prior yet**) on top of the frozen backbone, trained on AD/MovieGraphs language grounding. Build **T3 (probing) + T4 (patching) from day one** as the training-time monitor.
- **Kill-criterion:** the belief latent is **probeable AND patchable** (passes T3+T4) on held-out scenarios, **and** adding it improves behavioral prediction over backbone-only. If the latent collapses (T4 fails — patching doesn't move predictions), iterate the anti-collapse objective; if it cannot be made to pass, the §2.4 seam is the blocker → reassess the bridge design.

### Phase 2 — False-belief reasoning (the T1/T2 behavioral gates)
- **Build:** a **procedural false-belief scenario generator** (gridworld or simple simulated agents — synthetic, surface-randomizable, contamination-free). Add T1 (perturbation) + T2 (counterfactual intervention).
- **Kill-criterion:** survives **surface perturbation (worst-case, not average)** and responds correctly to mental-state interventions. This is where most theory-of-mind systems die (Ullman). If it dies, you have *measured exactly how shallow it is* — itself a result.

### Phase 3 — The two-timescale person-prior (stranger vs. cousin)
- **Build:** persistent, identity-keyed **person-level latent** (character net) above the episode latent; connect to a memory store.
- **Test:** does a *concentrated* prior (after many encounters with a simulated agent) update **more slowly** than a *diffuse* one (stranger)? Does it reproduce the "slow to revise out-of-character behavior" signature?
- **Outcome:** the cousin-vs-stranger capability. (Re-identification can be assumed/given in simulation here; real-world ID is out of scope.)

### Phase 4 — Recursion + game-theoretic head (the frontier; only if 0–3 pass)
- **Build:** bounded-depth recursive nesting (level 2–3, weight-shared, fidelity-decaying) + best-response planning head.
- **Capability:** reasoning about the consequence of *my predicted action* on minds that model me back.
- **Honest expectation:** this is the genuine research frontier; expect partial results. **Deception is the known ceiling** — see §6.

---

## 6. The walls — carry these forward, do not forget them

1. **Grounding asymmetry.** Passing T3/T4 is *strong* evidence; *failing* is *weak* (the belief could be distributed/nonlinear and still functional). Respect the asymmetry in every claim.
2. **A successful patch proves the variable is causal *in the model*, not that it *means* a belief.** You have shown an internal handle drives behavior-prediction the way a belief would — strong, but symbol grounding stays philosophically open.
3. **Posterior collapse is the central engineering risk.** The grounding battery is the only defense; wire it into training, not just evaluation.
4. **Deception inverts the rationality assumption.** Inverse planning assumes agents are approximately goal-rational; the highest-stakes cases (the calm deceiver, the panicking innocent) *invert* the behavioral signal, so the model is most wrong exactly when it matters most. Worse, **you cannot build clean ground-truth labels for deception, because you cannot observe true intent either** — the test inherits the unobservability of the thing it tests. Test false-belief rigorously (correct answer is defined); do not pretend to test rich adversarial intent rigorously.
5. **"The right answer" is often a distribution.** For false-belief there is a correct prediction; for genuine intent the correct future is a *distribution* over intents, so you are testing **calibration**, not correctness.
6. **Data:** copyright (features not pixels for movies), scale (mitigated by frozen backbone), staleness, re-identification.
7. **The meta-principle, one last time:** falsify the negative, never prove the positive. Document what survives. The provenance is the science.

§6, appended — Construct pivot for the second-order target (logged decision). The second-order belief target has been pivoted from belief-about-attitude (warm/cold, the original SIM axis) to belief-about-deceptive-intention (suspicion). This is a deliberate change of what "second-order belief" denotes in the project, driven by data reality: no open corpus carries a native, non-degenerate, first-person second-order attitude belief (CANDOR walled; generation produces style artifacts). Deception games expose a real, held, behaviorally-revealed second-order belief — the vote — scorable against ground-truth role. Track A (Diplomacy sender_label) tests first-order deception readability; Track B (Mafia bystander suspicion) tests second-order belief-about-intention. Belief remains scored as a probability/distribution (plan §6 wall #5), now over suspicion rather than attitude. The attitude axis is not abandoned in principle, but is out of scope until a real attitude-belief corpus becomes available.

---

## 7. Repo / tooling scaffolding (Claude Code · VS Code · GitHub)

### Suggested structure
```
grounded-social-world-model/
├── README.md                  # short; points to plan.md as source of truth
├── plan.md                    # this document
├── backbone/                  # frozen V-JEPA 2 loading + feature extraction
├── social_module/             # variational BDI encoder, belief reuse, memory, predictive head
├── grounding_tests/           # T0–T4: probing, patching, perturbation, intervention
├── scenarios/                 # procedural false-belief generator (Phase 2)
├── data/                      # download + preprocessing scripts (MAD, MovieGraphs, Social-IQ)
├── experiments/               # one dir per run; config + results + provenance record
├── notebooks/                 # EDA, probe analysis, patch-effect visualizations
└── pyproject.toml / requirements.txt
```

### Environment
- Python + PyTorch. GPU strongly preferred for feature extraction and module training (laptop + cloud is fine; the heavy backbone is frozen, so compute is modest relative to training a world model).
- Obtain V-JEPA 2 weights (HuggingFace / Meta release — **verify license & access in Phase 0**).
- Data download scripts for MAD (GitHub: Soldelli/MAD — features + annotations), MovieGraphs (Toronto), Social-IQ.

### Driving Claude Code
- Feed it this `plan.md`. Instruct it to **implement Phase 0 first** and to **stop and report at the kill-criterion** rather than proceeding.
- Enforce the per-phase kill-criteria as explicit gates in the conversation.
- **Provenance discipline (mirror the finance instrument):** log *every* experiment — config, seed, data version, metrics, and for any grounding claim the probe accuracy + patch effect size. Use a tracker (e.g., Weights & Biases) or a structured `experiments/<run>/provenance.json`. A claim without a provenance record does not count.

---

## 8. North star

The first world model whose model of *other minds* is real enough to **survive its own falsification test**. Not a better physics predictor — a grounded social one. Every claim that "it understands intent" backed by a probe-and-patch provenance record, because at this frontier the documented falsification *is* the science.

Start with Phase 0. If a frozen backbone already encodes something a linear probe can read as intent, the social latent has somewhere to attach, and the project has a spine. If it does not, you will know in a weekend — which is the whole point.
