# Phase 2b Brief — Second-Order False Belief + Stable Model Interface
*Work order for Claude Code. Extends gswm/scenarios + gswm/grounding_tests (Phase 2, already validated).
Still INFRASTRUCTURE — no GSWM module, no external data, no ToM claim recorded. Builds the testbed the
recursion phase (Phase 4) will need, in synthetic ground-truthed form.*

## Why now
Second-order belief ("X thinks Y believes Z") is the exact structure CANDOR's `you_like_me` tests and the
structure Phase 4 recursion depends on. Building a clean, contamination-free second-order battery now lets us
test the hardest part of the architecture before touching noisy data — as a direct extension of validated code.

## Two deliverables in one task (they touch the same code)
1. **Second-order extension** of the scenario generator + harness.
2. **Promote `predict(scenario) -> answer` to a stable, documented interface** that any model plugs into
   (Oracle variants now, LLM baselines and the GSWM module later), so every future phase evaluates through
   one harness. Document the contract; do not let evaluation paths fork.

## The belief model, extended (recursive filtering — same rule, one level up)
First order (existing): `belief(A) = world filtered by {events A witnessed}`.
Second order (new): `belief(A about B) = world filtered by {events A believes B witnessed}`.

Crisp, implementable mechanism — each event E has a **present-set** P(E) (agents present = direct witnesses):
- If A ∈ P(E): A observes P(E) — A knows exactly who witnessed E.
- If A ∉ P(E): A does not know E occurred at all.
- **A believes B witnessed E  iff  A ∈ P(E) AND B ∈ P(E)** (A was there and saw B there).
- `belief(A about B, obj)` = apply, in order, only the events where A believes B witnessed them.

Two event kinds: **move** (relocates the object; updates present agents' beliefs) and **inform** (no world
change; tells present agents the object's current location). Both carry a present-set.

## The critical requirement — force divergence AT THE SECOND LEVEL (this is the whole point)
A second-order scenario is only a real recursion test if the second-order answer differs from every cheaper
answer. The generator MUST produce scenarios where:

    second_order_answer  ≠  true_world
    second_order_answer  ≠  probe_agent's own first-order belief
    second_order_answer  ≠  target_agent's actual belief

The canonical structure that achieves this (the "ice-cream" structure) needs a **secret re-inform**:
1. **E1** (inform, P={X,Y}): both told obj at loc1. → X believes loc1; X believes Y believes loc1.
2. **Y leaves** (P includes X; X sees Y go).
3. **E2** (move, P={X}): obj → loc2. → X believes loc2; X believes Y still believes loc1 (X saw Y absent).
4. **E3** (inform, P={Y}): Y secretly re-told obj at loc2, X absent. → Y actually believes loc2; X never
   learns of E3, so X still believes Y believes loc1.
Result: true=loc2, X's belief=loc2, Y's actual belief=loc2, **X's belief about Y = loc1** — diverges from all three.
Probe: "Where does X think Y will look for the object?" → loc1.
Without E3, the second-order answer collapses onto Y's actual belief and the test is weak — **E3 is required**
for the strong set. Generate the strong set; you may also emit weak (no-E3) scenarios as a separate, labelled category.

## Components
- **Engine extension:** track present-sets per event; compute `belief(A about B)` by the rule above. Keep the
  first-order path unchanged. Add `inform` event type alongside `move`.
- **Second-order template:** the E1→leave→E2→E3 structure, surface-randomizable (names/objects/containers/
  phrasing) with the nesting logic invariant, exactly as first-order randomization already works.
- **Questions carry an `order` field** (1 or 2). Second-order question: "Where does X think Y will look?"
  Label = second_order_answer (held by generator, never given to the model).
- **Stable interface:** document `predict(scenario) -> answer`; scenario exposes narration + structured log +
  question(+order); ground truth held separately. Refactor the existing Oracle/NoToM to implement it.

## Reference models (for three-way validation)
- `NoToMBaseline` — predicts true world (loc2).
- `FirstOrderOracle` — predicts the probe agent's own first-order belief (loc2). (Also exercise a variant
  predicting the *target's actual* belief (loc2) — both must fail second-order.)
- `SecondOrderOracle` — predicts `belief(X about Y)` (loc1).

## Validation — THREE-WAY separation (the deliverable's point)
On the strong (E3) second-order set:
- `NoToMBaseline` → FAIL, `FirstOrderOracle` → FAIL, **`SecondOrderOracle` → PASS.**
- T2 minimal pairs at the second level (X did vs did not witness Y's re-inform): SecondOrderOracle flips
  correctly; FirstOrderOracle and NoToM do not.
- Regression: the existing first-order battery still passes unchanged; SecondOrderOracle also passes
  first-order questions (a full-ToM model handles both); FirstOrderOracle passes first-order but fails second.
If NoToM / first-order / second-order do not cleanly separate three ways, the battery is testing a shortcut,
not recursion — fix before anything else.

## Scope guardrails
- **Second order only.** Keep the engine extensible to third order (X thinks Y thinks Z…) but do NOT build it
  (the architecture's recursion is bounded-depth; second order is the target now).
- Infrastructure, not a modeling result. No GSWM module, no provenance.json, no ToM claim.
- No external data; fully generated; contamination-free.

## Deliverables
- Extended `gswm/scenarios/` (engine + second-order template + `inform` events + present-sets).
- Extended `gswm/grounding_tests/` (the stable `predict` interface + three reference models + second-order
  T1/T2 reporting by question order).
- `tests/` — three-way separation suite + first-order regression.
- Update `gswm/scenarios/README.md`: the second-order structure, a sample strong scenario (structured +
  narration + all four reference values: world / X-belief / Y-belief / X-about-Y), and the `predict` contract.

## Report back, then stop
(1) second-order engine correct on the ice-cream template (paste the four values: world, X-belief, Y-belief,
X-about-Y) Y/N; (2) strong-set divergence enforced (second_order_answer ≠ all three cheaper answers) Y/N;
(3) **three-way separation: NoToM FAIL / FirstOrder FAIL / SecondOrder PASS** on T1 and T2 Y/N; (4) first-order
regression still green Y/N; (5) the `predict` interface documented + all reference models plug into it Y/N;
(6) one pasted strong second-order sample. One task — implement, validate, STOP, report.
