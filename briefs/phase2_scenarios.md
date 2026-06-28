# Phase 2 Brief — Procedural False-Belief Scenario Generator + T1/T2 Harness
*Work order for Claude Code. Obeys plan.md §3 (grounding battery T1/T2), §5 (Phase 2), and plan_v2.md §6.
This is INFRASTRUCTURE (the test apparatus), built while Phase 0 is pending. It makes NO claim about GSWM's
theory of mind — it builds the instrument that will later test it. No external data; fully synthetic.*

## Why now
It needs zero external data, it is robust to any Phase 0 outcome (belief-testing apparatus is needed
regardless), and the scenario engine (agents holding divergent beliefs in a small world) is the seed of the
Phase 5 self-play sandbox. Building the instrument before the model is the §3 discipline, not phase-skipping.

## What it is
A generator of synthetic false-belief scenarios with **known ground truth**, **surface-randomizable** but
**logic-invariant**, plus the **T1 (perturbation)** and **T2 (counterfactual intervention)** harnesses that
consume it. First-order false belief only for now; architecture extensible to second-order.

## The belief model (must match the architecture)
For each agent, **belief = true world-state filtered by what that agent has observed.** An agent that misses
an event retains a stale (false) belief. This is exactly plan_v2.md §3's belief definition, so the generator
is self-consistent with the model it will later test. Ground truth (true state + each agent's belief) is
**held by the generator**; any model-under-test must *infer* belief from the narration, never be handed it.

## Components
1. **Symbolic scenario engine.** World state = agents, objects, containers/locations. Event types:
   put(object, container), move(object, src, dst), leave(agent), return(agent), observe/witness flags.
   The engine tracks, per agent, the subset of events they witnessed → derives each agent's belief state.
   Canonical seed: Sally-Anne (put → Sally leaves → Anne moves → Sally returns → Sally's belief is stale).
2. **Scenario templates** parameterizing the structure: object-transfer with/without witness;
   unexpected-contents variant. Keep templates declarative so new ones are easy to add.
3. **Surface randomization.** Randomize agent names, object identities, container types, locations, and
   phrasing templates from a seed, while holding the belief logic fixed. The SAME logical scenario must be
   re-renderable under N different surface seeds — this is the T1 perturbation axis.
4. **Balance control.** Generate balanced sets of **belief = truth** vs **belief ≠ truth** (false belief),
   so a model cannot win by always predicting the true world-state. Report the realized balance.
5. **Dual rendering.** Each scenario emits (a) a structured event log + ground-truth state/beliefs, and
   (b) a short **natural-language narration** (feeds the language modality, R2). No video/audio rendering.
6. **Questions + labels.** Per scenario, generate questions with known answers: location ("where will X
   look for the object?"), belief ("where does X think it is?"), action prediction. Label = the correct
   answer derived from the agent's belief state (NOT the world state, for false-belief cases).

## Harnesses (consume the generator)
- **Model-under-test interface:** a clean callable `predict(scenario) -> answer`. Ship two reference
  implementations for validation: `OracleToM` (uses ground-truth belief → always correct) and `NoToMBaseline`
  (always predicts the true world-state → must FAIL false-belief cases).
- **T1 (perturbation):** evaluate a model across **surface-randomized variants of the same logical
  scenarios**; report **worst-case accuracy + degradation slope** as surface noise increases (per §3 T1),
  not just the mean. Balanced belief=truth vs belief≠truth, reported separately.
- **T2 (counterfactual intervention):** generate **minimal pairs** that differ *only* in the belief-relevant
  event (agent witnessed the move vs did not), physical history otherwise identical; check the model's
  prediction **flips correctly** between them. This is "vary the unobservable, freeze the observable."

## Validation (the instrument must discriminate — this is the deliverable's point)
Unit + integration tests:
1. Engine correctness: Sally-Anne returns belief=basket (stale), world=box (true).
2. Surface-invariance: the same logical scenario under ≥5 surface seeds yields the **same correct answer**.
3. Balance: belief=truth vs belief≠truth sets are correctly constructed and counted.
4. **Discrimination:** on the belief≠truth set, `OracleToM` PASSES and `NoToMBaseline` FAILS — proving the
   harness separates ToM from non-ToM. T2 minimal pairs: Oracle flips correctly, NoToM does not.
If validation 4 does not separate the two reference models, the instrument is broken — fix before anything else.

## Scope guardrails
- **First-order false belief only** this pass; keep the engine extensible to second-order (X's belief about
  Y's belief) but do not build it yet.
- This is **infrastructure**, not a modeling result. No GSWM module is trained or evaluated here. No claim
  about theory of mind is made or recorded.
- **No external data.** Everything is generated. Contamination-free by construction.
- Reuse repo utilities where sensible; do not reinvent tracking/storage.

## Deliverables
- `gswm/scenarios/` — the generator (engine, templates, surface randomization, narration, labels).
- `gswm/grounding_tests/t1_perturbation.py`, `gswm/grounding_tests/t2_intervention.py` — the harnesses +
  the `predict` interface + the two reference models.
- `tests/` — the validation suite above.
- A short `gswm/scenarios/README.md`: scenario types, a sample rendered scenario (structured + narration +
  labels), and how to add a template. No provenance.json (no experiment is run; this is apparatus).

## Report back, then stop
(1) engine correctness test green Y/N; (2) surface-invariance holds across seeds Y/N; (3) belief=truth vs
belief≠truth balance realized + counts; (4) **discrimination: Oracle passes & NoToM fails on false-belief**
Y/N (T1 and T2); (5) one sample scenario (structured + narration + labels) pasted in the report; (6) anything
that felt under-specified. One task — do this, STOP, report.
