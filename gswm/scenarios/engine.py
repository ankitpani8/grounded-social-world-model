"""Symbolic world engine for false-belief scenarios.

All dataclasses are frozen (immutable). The simulate() function tracks
world state and per-agent beliefs as agents witness (or miss) events.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    kind: str      # "put" | "move" | "leave" | "return" | "mislead" | "reveal"
    agent: str = ""
    obj: str = ""
    src: str = ""
    dst: str = ""
    container: str = ""


@dataclass(frozen=True)
class Question:
    qtype: str        # "location" | "belief" | "world"
    text: str
    answer: str       # correct answer derived from probe_agent's belief
    world_answer: str # true world-state answer (may equal answer for true-belief cases)
    probe_agent: str
    probe_object: str


@dataclass
class SimResult:
    true_world: dict[str, str]                    # obj -> location (ground truth)
    agent_beliefs: dict[str, dict[str, str]]      # agent -> {obj -> believed location}
    agent_presence: dict[str, bool]
    event_log: list[Event]


def simulate(
    agents: list[str],
    initial_locations: dict[str, str],
    events: list[Event],
) -> SimResult:
    """Run a sequence of events and produce a SimResult.

    Parameters
    ----------
    agents:
        All agents participating in the scenario.
    initial_locations:
        Mapping from object name to initial location/container.
    events:
        Ordered list of Event instances to process.

    Returns
    -------
    SimResult with final world state, per-agent beliefs, presence flags, and log.
    """
    # Initialise world and beliefs
    true_world: dict[str, str] = dict(initial_locations)

    # All agents start present and know the initial locations
    presence: dict[str, bool] = {a: True for a in agents}
    beliefs: dict[str, dict[str, str]] = {
        a: dict(initial_locations) for a in agents
    }

    log: list[Event] = []

    for event in events:
        log.append(event)

        if event.kind == "leave":
            presence[event.agent] = False

        elif event.kind == "return":
            presence[event.agent] = True

        elif event.kind == "put":
            # World update
            true_world[event.obj] = event.container
            # Update beliefs of all present agents
            for agent, present in presence.items():
                if present:
                    beliefs[agent][event.obj] = event.container

        elif event.kind == "move":
            # World update
            true_world[event.obj] = event.dst
            # Update beliefs of all present agents
            for agent, present in presence.items():
                if present:
                    beliefs[agent][event.obj] = event.dst

        elif event.kind == "mislead":
            # Override a specific agent's belief without changing world
            beliefs[event.agent][event.obj] = event.container

        elif event.kind == "reveal":
            # Sync a specific agent's belief to the true world state
            beliefs[event.agent][event.obj] = true_world[event.obj]

        else:
            raise ValueError(f"Unknown event kind: {event.kind!r}")

    return SimResult(
        true_world=true_world,
        agent_beliefs=beliefs,
        agent_presence=presence,
        event_log=log,
    )
