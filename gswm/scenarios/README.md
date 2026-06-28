# Scenario Generator — `gswm/scenarios`

Procedural generator for first-order false-belief scenarios with known ground truth.
All scenarios are fully synthetic (no external data).

---

## Scenario types

### `object_transfer` (Sally-Anne paradigm)
Agent A places an object in container C1 and then leaves. Agent B moves the
object from C1 to C2 while A is absent. A returns.

- **False belief** (`belief_equals_truth=False`): A believes the object is
  still in C1; world state is C2.  A's belief is stale.
- **True belief** (`belief_equals_truth=True`): A is present when B moves the
  object, so A's belief correctly tracks world state (C2).

### `unexpected_contents` (deception variant)
Agent B places an object in C_true. Agent A is either misled (false-belief) or
witnesses the placement (true-belief).

- **False belief**: A is misled to believe the object is in C_false; world state
  is C_true.
- **True belief**: A witnesses B placing the object in C_true; beliefs match.

---

## Using the generator

```python
from gswm.scenarios import (
    render_scenario,
    generate_balanced_set,
    generate_minimal_pairs,
    sample_surface,
)

# Single scenario
surface = sample_surface(seed=7)
sc = render_scenario("object_transfer", surface, belief_equals_truth=False, logical_id="demo_0")
print(sc.narration)
for q in sc.questions:
    print(q.text, "->", q.answer)

# Balanced set (T1 harness)
scenarios = generate_balanced_set(n_logical=10, n_surface_seeds=5, seed=42)

# Minimal pairs (T2 harness)
pairs = generate_minimal_pairs(n_pairs=5, template="object_transfer", seed=42)
```

---

## Sample Sally-Anne scenario (seed=7, false-belief)

**Structured:**
```
scenario_id:         demo_logical_0_s7
template:            object_transfer
belief_equals_truth: False
agents:              ['Diana', 'Bob']
obj:                 toy
containers:          ['basket', 'box']
true_world:          {'toy': 'box'}
agent_beliefs:       {'Diana': {'toy': 'basket'}, 'Bob': {'toy': 'box'}}
probe_agent:         Diana
```

**Narration (phrasing 1):**
> Diana placed the toy into the basket. Diana walked out of the room.
> In Diana's absence, Bob transferred the toy from the basket to the box. Diana returned.

**Questions + labels:**

| qtype    | question                                  | answer (belief) | world_answer |
|----------|-------------------------------------------|-----------------|--------------|
| location | Where will Diana look for the toy?        | basket          | box          |
| belief   | Where does Diana think the toy is?        | basket          | box          |

A model with theory of mind answers `basket`; a world-state baseline answers `box`.

---

## Adding a new template

1. Define a builder function in `templates.py` returning a `TemplateSpec`:

```python
def my_template(agent_a, agent_b, obj, c1, c2, belief_equals_truth=False) -> TemplateSpec:
    events = [...]          # list of Event objects
    return TemplateSpec(
        name="my_template",
        events=events,
        initial_locations={obj: "nowhere"},
        probe_agent=agent_a,
        probe_object=obj,
        belief_equals_truth=belief_equals_truth,
    )
```

2. Add narration strings to `_NARRATIONS` in `generator.py`:

```python
_NARRATIONS[("my_template", False)] = ["phrasing 0 ...", "phrasing 1 ...", "phrasing 2 ..."]
_NARRATIONS[("my_template", True)]  = ["phrasing 0 ...", "phrasing 1 ...", "phrasing 2 ..."]
```

3. Register the template name in `render_scenario()` in `generator.py`.

4. Pass `templates=["my_template"]` (or include it in a list) to
   `generate_balanced_set()` and `generate_minimal_pairs()`.

5. Add an engine-correctness unit test in `tests/test_false_belief.py`.

---

## Architecture notes

- **engine.py** — pure symbolic simulation; frozen dataclasses only.
- **templates.py** — declarative event-sequence builders.
- **surface.py** — surface randomization from a seed (names, objects, containers, phrasing).
- **generator.py** — wires templates + surface + simulation + narration + questions
  into a `Scenario`; exposes `generate_balanced_set` and `generate_minimal_pairs`.
- **gswm/grounding_tests/** — T1 (perturbation) and T2 (counterfactual) harnesses
  that consume the generator.
