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
        initial_locations={obj: "nowhere"},  # placed by first event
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
        initial_locations={obj: "nowhere"},  # placed by first event
        probe_agent=agent_a,
        probe_object=obj,
        belief_equals_truth=belief_equals_truth,
    )
