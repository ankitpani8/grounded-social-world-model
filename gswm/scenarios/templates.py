"""Scenario template builders.

Each builder returns a TemplateSpec that declaratively encodes the event
sequence and probe configuration for a canonical false-belief paradigm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gswm.scenarios.engine import Event


@dataclass
class TemplateSpec:
    name: str
    events: list[Event]
    initial_locations: dict[str, str]
    probe_agent: str
    probe_object: str
    belief_equals_truth: bool
    # Second-order fields (unused for first-order templates)
    order: int = 1          # 1 = first-order; 2 = second-order
    target_agent: str = ""  # order=2: whose belief probe_agent reasons about
    strong: bool = True     # order=2: True = full divergence (E3 present)


def object_transfer(
    agent_a: str,
    agent_b: str,
    obj: str,
    c1: str,
    c2: str,
    belief_equals_truth: bool = False,
) -> TemplateSpec:
    """Classic Sally-Anne / object-transfer template.

    False belief (canonical):
        agent_a puts obj in c1 → agent_a leaves → agent_b moves obj c1→c2 →
        agent_a returns.
        Result: agent_a believes obj in c1; world: obj in c2.

    True belief:
        agent_a puts obj in c1 → agent_b moves obj c1→c2 (agent_a present).
        Result: both see the move; agent_a believes obj in c2; world: obj in c2.
    """
    if not belief_equals_truth:
        events = [
            Event(kind="put",    agent=agent_a, obj=obj, container=c1),
            Event(kind="leave",  agent=agent_a),
            Event(kind="move",   obj=obj, src=c1, dst=c2),
            Event(kind="return", agent=agent_a),
        ]
    else:
        events = [
            Event(kind="put",  agent=agent_a, obj=obj, container=c1),
            Event(kind="move", obj=obj, src=c1, dst=c2),
        ]

    return TemplateSpec(
        name="object_transfer",
        events=events,
        initial_locations={obj: "nowhere"},
        probe_agent=agent_a,
        probe_object=obj,
        belief_equals_truth=belief_equals_truth,
    )


def unexpected_contents(
    agent_a: str,
    agent_b: str,
    obj: str,
    c_true: str,
    c_false: str,
    belief_equals_truth: bool = False,
) -> TemplateSpec:
    """Unexpected-contents / deception template.

    False belief (deception):
        agent_b puts obj in c_true → agent_a is misled to believe obj in c_false.
        Result: agent_a believes obj in c_false; world: obj in c_true.

    True belief:
        agent_b puts obj in c_true (agent_a present, witnesses it).
        Result: agent_a believes obj in c_true; world: obj in c_true.
    """
    if not belief_equals_truth:
        events = [
            Event(kind="put",     agent=agent_b, obj=obj, container=c_true),
            Event(kind="mislead", agent=agent_a, obj=obj, container=c_false),
        ]
    else:
        events = [
            Event(kind="put", agent=agent_b, obj=obj, container=c_true),
        ]

    return TemplateSpec(
        name="unexpected_contents",
        events=events,
        initial_locations={obj: "nowhere"},
        probe_agent=agent_a,
        probe_object=obj,
        belief_equals_truth=belief_equals_truth,
    )


def second_order_transfer(
    agent_x: str,
    agent_y: str,
    obj: str,
    loc1: str,
    loc2: str,
    strong: bool = True,
) -> TemplateSpec:
    """Second-order false-belief template ("ice-cream" structure).

    Probe: "Where does X think Y will look for the obj?"

    Strong (strong=True, E3 present — full divergence):
        E1: put({X,Y}, obj, loc1)   — both learn obj is at loc1
        Y leaves
        E2: move({X}, obj→loc2)     — only X sees the move; X believes loc2
        X leaves
        Y returns (X still absent)
        E3: inform({Y}, obj, loc2)  — Y secretly re-told; X never learns of E3
        X returns

        Result:  world=loc2  X.belief=loc2  Y.belief=loc2  X-about-Y=loc1
        All four values differ: second_order_answer (loc1) ≠ world, ≠ X.belief, ≠ Y.belief.

    Weak (strong=False, X witnesses E3):
        Same structure but X returns before E3, so P(E3)={X,Y}.

        Result:  world=loc2  X.belief=loc2  Y.belief=loc2  X-about-Y=loc2
        All four converge — weak test only.
    """
    if strong:
        events = [
            Event(kind="put",    agent=agent_x, obj=obj, container=loc1),
            Event(kind="leave",  agent=agent_y),
            Event(kind="move",   obj=obj, src=loc1, dst=loc2),
            Event(kind="leave",  agent=agent_x),
            Event(kind="return", agent=agent_y),
            Event(kind="inform", obj=obj, container=loc2),   # E3: P={Y} only
            Event(kind="return", agent=agent_x),
        ]
    else:
        # X returns before E3 → X witnesses Y's re-inform
        events = [
            Event(kind="put",    agent=agent_x, obj=obj, container=loc1),
            Event(kind="leave",  agent=agent_y),
            Event(kind="move",   obj=obj, src=loc1, dst=loc2),
            Event(kind="leave",  agent=agent_x),
            Event(kind="return", agent=agent_y),
            Event(kind="return", agent=agent_x),             # X back before E3
            Event(kind="inform", obj=obj, container=loc2),   # E3: P={X,Y}
        ]

    return TemplateSpec(
        name="second_order_transfer",
        events=events,
        initial_locations={obj: "nowhere"},
        probe_agent=agent_x,
        probe_object=obj,
        belief_equals_truth=False,  # second_order_answer ≠ world in both variants
        order=2,
        target_agent=agent_y,
        strong=strong,
    )
