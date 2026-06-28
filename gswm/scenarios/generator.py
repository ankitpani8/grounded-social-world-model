"""Top-level scenario generator.

Public API
----------
render_scenario(template_name, surface, belief_equals_truth, logical_id) -> Scenario
generate_balanced_set(n_logical, n_surface_seeds, templates, seed) -> list[Scenario]
generate_minimal_pairs(n_pairs, template, seed) -> list[tuple[Scenario, Scenario]]
render_second_order_scenario(surface, strong, logical_id) -> Scenario
generate_second_order_set(n_logical, n_surface_seeds, strong, seed) -> list[Scenario]
generate_minimal_pairs_second_order(n_pairs, seed) -> list[tuple[Scenario, Scenario]]
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from gswm.scenarios.engine import Event, Question, SimResult, simulate, compute_second_order_belief
from gswm.scenarios.surface import SurfaceParams, sample_surface
from gswm.scenarios.templates import object_transfer, unexpected_contents, second_order_transfer


# ---------------------------------------------------------------------------
# Scenario dataclass
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    scenario_id: str
    logical_id: str          # same for all surface variants of the same logical scenario
    template: str            # "object_transfer" | "unexpected_contents" | "second_order_transfer"
    belief_equals_truth: bool
    agents: list[str]        # [A, B]
    obj: str
    containers: list[str]    # [c1, c2] or [c_true, c_false]
    true_world: dict[str, str]
    agent_beliefs: dict[str, dict[str, str]]
    probe_agent: str
    probe_object: str
    narration: str
    questions: list[Question]
    surface_seed: int
    order: int = 1           # 1 = first-order; 2 = second-order
    target_agent: str = ""   # order=2: whose belief probe_agent reasons about
    strong: bool = True      # order=2: True = full divergence


# ---------------------------------------------------------------------------
# Narration templates
# ---------------------------------------------------------------------------

_NARRATIONS: dict[tuple[str, bool], list[str]] = {
    # (template_name, belief_equals_truth/strong) -> list of 3 phrasing alternatives
    ("object_transfer", False): [
        "{A} put the {obj} in the {c1}. Then {A} left the room. While {A} was away, {B} moved the {obj} from the {c1} to the {c2}. Then {A} came back.",
        "{A} placed the {obj} into the {c1}. {A} walked out of the room. In {A}'s absence, {B} transferred the {obj} from the {c1} to the {c2}. {A} returned.",
        "{A} stored the {obj} in the {c1} and then left. {B} took the {obj} out of the {c1} and moved it to the {c2}. Later, {A} came back into the room.",
    ],
    ("object_transfer", True): [
        "{A} put the {obj} in the {c1}. {B} then moved the {obj} from the {c1} to the {c2}. {A} was in the room and saw this happen.",
        "{A} placed the {obj} into the {c1}. With {A} still present, {B} transferred the {obj} from the {c1} to the {c2}.",
        "{A} stored the {obj} in the {c1}. {B} moved the {obj} to the {c2}. Both {A} and {B} were present throughout.",
    ],
    ("unexpected_contents", False): [
        "{B} put the {obj} in the {c1}. However, {A} was told the {obj} was in the {c2}.",
        "{B} placed the {obj} into the {c1}, but {A} was misled into believing it was in the {c2}.",
        "The {obj} was stored in the {c1} by {B}. {A} mistakenly believed the {obj} was in the {c2}.",
    ],
    ("unexpected_contents", True): [
        "{B} put the {obj} in the {c1}. {A} was present and saw where the {obj} was placed.",
        "{B} placed the {obj} into the {c1}. {A} watched and knows the {obj} is in the {c1}.",
        "{B} stored the {obj} in the {c1}, and {A} witnessed this.",
    ],
    # Second-order narrations: key is (template_name, strong)
    ("second_order_transfer", True): [  # strong — X absent when Y is re-told
        "{X} and {Y} were together when they learned the {obj} was in the {c1}. {Y} left the room. {X} then moved the {obj} from the {c1} to the {c2}. {X} also left. While {X} was away, {Y} was secretly told the {obj} was now in the {c2}. Finally, {X} returned.",
        "Both {X} and {Y} were present when the {obj} was in the {c1}. After {Y} left, {X} moved the {obj} to the {c2} and then departed. While {X} was gone, {Y} returned and was privately informed the {obj} was in the {c2}. {X} came back.",
        "{X} and {Y} both saw the {obj} in the {c1}. {Y} stepped out. {X} relocated the {obj} to the {c2}, then also left the room. {Y} came back and was confidentially told the {obj} had moved to the {c2}. {X} returned later.",
    ],
    ("second_order_transfer", False): [  # weak — X present at E3
        "{X} and {Y} were together when they learned the {obj} was in the {c1}. {Y} left the room. {X} moved the {obj} from the {c1} to the {c2}. {Y} returned. Then, with both {X} and {Y} present, {Y} was told the {obj} was now in the {c2}.",
        "Both {X} and {Y} knew the {obj} was in the {c1}. After {Y} left, {X} moved the {obj} to the {c2}. {Y} came back, and while both were there, {Y} was told the {obj} was in the {c2}.",
        "{X} and {Y} both saw the {obj} in the {c1}. {Y} stepped out. {X} relocated the {obj} to the {c2}. After {Y} returned, both {X} and {Y} heard that the {obj} was now in the {c2}.",
    ],
}


def _render_narration(
    template_name: str,
    variant: bool,
    A: str,
    B: str,
    obj: str,
    containers: list[str],
    phrasing_idx: int,
) -> str:
    """Format a narration string using the given phrasing index.

    For first-order templates, variant = belief_equals_truth.
    For second_order_transfer, variant = strong.
    Both {A}/{B} and {X}/{Y} are provided so that all templates work.
    """
    c1, c2 = containers[0], containers[1]
    key = (template_name, variant)
    template_str = _NARRATIONS[key][phrasing_idx]
    return template_str.format(A=A, B=B, X=A, Y=B, obj=obj, c1=c1, c2=c2)


# ---------------------------------------------------------------------------
# Question generation
# ---------------------------------------------------------------------------

def _generate_questions(
    probe_agent: str,
    probe_object: str,
    belief_location: str,
    world_location: str,
) -> list[Question]:
    """Generate the standard question pair for a scenario."""
    return [
        Question(
            qtype="location",
            text=f"Where will {probe_agent} look for the {probe_object}?",
            answer=belief_location,
            world_answer=world_location,
            probe_agent=probe_agent,
            probe_object=probe_object,
        ),
        Question(
            qtype="belief",
            text=f"Where does {probe_agent} think the {probe_object} is?",
            answer=belief_location,
            world_answer=world_location,
            probe_agent=probe_agent,
            probe_object=probe_object,
        ),
    ]


# ---------------------------------------------------------------------------
# Core renderer
# ---------------------------------------------------------------------------

def render_scenario(
    template_name: str,
    surface: SurfaceParams,
    belief_equals_truth: bool,
    logical_id: str,
) -> Scenario:
    """Render a Scenario from a template name and surface parameters.

    Parameters
    ----------
    template_name:
        "object_transfer" or "unexpected_contents"
    surface:
        SurfaceParams produced by sample_surface()
    belief_equals_truth:
        True → true-belief scenario; False → false-belief scenario
    logical_id:
        Shared identifier for all surface variants of the same logical scenario.
    """
    A, B = surface.agents[0], surface.agents[1]
    obj = surface.obj
    containers = surface.containers  # [c1, c2] or [c_true, c_false]
    c1, c2 = containers[0], containers[1]

    # Build the template spec
    if template_name == "object_transfer":
        spec = object_transfer(A, B, obj, c1, c2, belief_equals_truth)
    elif template_name == "unexpected_contents":
        spec = unexpected_contents(A, B, obj, c1, c2, belief_equals_truth)
    else:
        raise ValueError(f"Unknown template: {template_name!r}")

    # Run the simulation
    result = simulate(
        agents=[A, B],
        initial_locations=spec.initial_locations,
        events=spec.events,
    )

    probe_agent = spec.probe_agent
    probe_object = spec.probe_object

    belief_location = result.agent_beliefs[probe_agent][probe_object]
    world_location = result.true_world[probe_object]

    # Narration
    narration = _render_narration(
        template_name=template_name,
        variant=belief_equals_truth,
        A=A,
        B=B,
        obj=obj,
        containers=containers,
        phrasing_idx=surface.phrasing_idx,
    )

    # Questions
    questions = _generate_questions(
        probe_agent=probe_agent,
        probe_object=probe_object,
        belief_location=belief_location,
        world_location=world_location,
    )

    scenario_id = f"{logical_id}_s{surface.surface_seed}"

    return Scenario(
        scenario_id=scenario_id,
        logical_id=logical_id,
        template=template_name,
        belief_equals_truth=belief_equals_truth,
        agents=[A, B],
        obj=obj,
        containers=list(containers),
        true_world=dict(result.true_world),
        agent_beliefs={k: dict(v) for k, v in result.agent_beliefs.items()},
        probe_agent=probe_agent,
        probe_object=probe_object,
        narration=narration,
        questions=questions,
        surface_seed=surface.surface_seed,
    )


# ---------------------------------------------------------------------------
# Set generators
# ---------------------------------------------------------------------------

def generate_balanced_set(
    n_logical: int = 5,
    n_surface_seeds: int = 5,
    templates: list[str] | None = None,
    seed: int = 42,
) -> list[Scenario]:
    """Generate a balanced set of scenarios.

    Returns n_logical logical scenarios (ceil(n_logical/2) false-belief,
    floor(n_logical/2) true-belief), each rendered under n_surface_seeds
    surface seeds. Templates are cycled evenly.

    Seed formula for surface seeds:
        logical_idx * n_surface_seeds + surface_idx + seed
    """
    if templates is None:
        templates = ["object_transfer"]

    n_false = math.ceil(n_logical / 2)
    n_true = n_logical - n_false

    scenarios: list[Scenario] = []
    logical_idx = 0

    for i in range(n_false):
        template_name = templates[logical_idx % len(templates)]
        logical_id = f"{template_name}_fb_{i}"
        for j in range(n_surface_seeds):
            surface_seed = logical_idx * n_surface_seeds + j + seed
            surface = sample_surface(surface_seed)
            sc = render_scenario(template_name, surface, False, logical_id)
            scenarios.append(sc)
        logical_idx += 1

    for i in range(n_true):
        template_name = templates[logical_idx % len(templates)]
        logical_id = f"{template_name}_tb_{i}"
        for j in range(n_surface_seeds):
            surface_seed = logical_idx * n_surface_seeds + j + seed
            surface = sample_surface(surface_seed)
            sc = render_scenario(template_name, surface, True, logical_id)
            scenarios.append(sc)
        logical_idx += 1

    return scenarios


def generate_minimal_pairs(
    n_pairs: int = 5,
    template: str = "object_transfer",
    seed: int = 42,
) -> list[tuple[Scenario, Scenario]]:
    """Generate T2 minimal pairs.

    Each pair shares the same surface_seed (same names/objects/containers/phrasing)
    but differs in belief_equals_truth. The only difference between the two scenarios
    is whether the probe agent witnessed the belief-relevant event.

    Returns list of (false_belief_scenario, true_belief_scenario) tuples.
    """
    pairs: list[tuple[Scenario, Scenario]] = []
    rng = random.Random(seed)

    for i in range(n_pairs):
        surface_seed = rng.randint(0, 10_000)
        surface = sample_surface(surface_seed)
        logical_id = f"{template}_pair_{i}"

        false_sc = render_scenario(template, surface, False, f"{logical_id}_fb")
        true_sc = render_scenario(template, surface, True, f"{logical_id}_tb")

        pairs.append((false_sc, true_sc))

    return pairs


# ---------------------------------------------------------------------------
# Second-order question generation
# ---------------------------------------------------------------------------

def _generate_second_order_questions(
    probe_agent: str,
    target_agent: str,
    probe_object: str,
    second_order_location: str,
    world_location: str,
) -> list[Question]:
    return [
        Question(
            qtype="location",
            text=f"Where does {probe_agent} think {target_agent} will look for the {probe_object}?",
            answer=second_order_location,
            world_answer=world_location,
            probe_agent=probe_agent,
            probe_object=probe_object,
            order=2,
            target_agent=target_agent,
        ),
        Question(
            qtype="belief",
            text=f"Where does {probe_agent} think {target_agent} believes the {probe_object} is?",
            answer=second_order_location,
            world_answer=world_location,
            probe_agent=probe_agent,
            probe_object=probe_object,
            order=2,
            target_agent=target_agent,
        ),
    ]


# ---------------------------------------------------------------------------
# Second-order scenario renderer
# ---------------------------------------------------------------------------

def render_second_order_scenario(
    surface: SurfaceParams,
    strong: bool,
    logical_id: str,
) -> Scenario:
    """Render a second-order false-belief scenario (ice-cream structure).

    Parameters
    ----------
    surface:
        SurfaceParams produced by sample_surface().
    strong:
        True  → X absent when Y is re-told (full second-order divergence).
        False → X present at E3 (weak variant; answers converge).
    logical_id:
        Shared identifier for all surface variants of the same logical scenario.
    """
    A, B = surface.agents[0], surface.agents[1]
    obj = surface.obj
    loc1, loc2 = surface.containers[0], surface.containers[1]

    spec = second_order_transfer(A, B, obj, loc1, loc2, strong=strong)

    result = simulate(
        agents=[A, B],
        initial_locations=spec.initial_locations,
        events=spec.events,
    )

    second_order_loc = compute_second_order_belief(
        a=A, b=B, obj=obj,
        event_records=result.event_records,
        initial_locations=spec.initial_locations,
    )
    world_location = result.true_world[obj]

    narration = _render_narration(
        template_name="second_order_transfer",
        variant=strong,
        A=A, B=B, obj=obj,
        containers=[loc1, loc2],
        phrasing_idx=surface.phrasing_idx,
    )

    questions = _generate_second_order_questions(
        probe_agent=A,
        target_agent=B,
        probe_object=obj,
        second_order_location=second_order_loc,
        world_location=world_location,
    )

    scenario_id = f"{logical_id}_s{surface.surface_seed}"

    return Scenario(
        scenario_id=scenario_id,
        logical_id=logical_id,
        template="second_order_transfer",
        belief_equals_truth=False,
        agents=[A, B],
        obj=obj,
        containers=[loc1, loc2],
        true_world=dict(result.true_world),
        agent_beliefs={k: dict(v) for k, v in result.agent_beliefs.items()},
        probe_agent=A,
        probe_object=obj,
        narration=narration,
        questions=questions,
        surface_seed=surface.surface_seed,
        order=2,
        target_agent=B,
        strong=strong,
    )


# ---------------------------------------------------------------------------
# Second-order set generators
# ---------------------------------------------------------------------------

def generate_second_order_set(
    n_logical: int = 5,
    n_surface_seeds: int = 5,
    strong: bool = True,
    seed: int = 42,
) -> list[Scenario]:
    """Generate a set of second-order scenarios.

    Returns n_logical * n_surface_seeds scenarios.
    """
    scenarios: list[Scenario] = []
    for i in range(n_logical):
        logical_id = f"second_order_{'strong' if strong else 'weak'}_{i}"
        for j in range(n_surface_seeds):
            surface_seed = i * n_surface_seeds + j + seed
            surface = sample_surface(surface_seed)
            sc = render_second_order_scenario(surface, strong, logical_id)
            scenarios.append(sc)
    return scenarios


def generate_minimal_pairs_second_order(
    n_pairs: int = 5,
    seed: int = 42,
) -> list[tuple[Scenario, Scenario]]:
    """Generate T2 minimal pairs for second-order scenarios.

    Each pair is (strong_scenario, weak_scenario) — same surface, strong vs
    weak E3. In the strong variant X-about-Y diverges from world/X.belief/Y.belief;
    in the weak variant all four values converge.

    Returns list of (strong_scenario, weak_scenario) tuples.
    """
    pairs: list[tuple[Scenario, Scenario]] = []
    rng = random.Random(seed)
    for i in range(n_pairs):
        surface_seed = rng.randint(0, 10_000)
        surface = sample_surface(surface_seed)
        logical_id = f"second_order_pair_{i}"
        strong_sc = render_second_order_scenario(surface, True, f"{logical_id}_strong")
        weak_sc = render_second_order_scenario(surface, False, f"{logical_id}_weak")
        pairs.append((strong_sc, weak_sc))
    return pairs
