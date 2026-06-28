"""Symbolic world engine for false-belief scenarios.

All dataclasses are frozen (immutable). simulate() tracks world state and
per-agent beliefs as agents witness (or miss) events, recording the
present-set for each event.

Present-set rule
----------------
For each event E, P(E) = the set of agents who were present when E fired:
  - "leave":  P includes the leaving agent (they are seen departing); after,
              the agent becomes absent.
  - "return": P = currently-present agents ∪ {returning agent}; after,
              the agent is present.
  - all others: P = currently-present agents at the moment E fires.

Second-order belief
-------------------
belief(A about B, obj) = apply, in order, only the events where
  A ∈ P(E) AND B ∈ P(E).
A was present at E, so A knows P(E); B ∈ P(E) means A saw B there.
Use compute_second_order_belief() for this calculation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    kind: str      # "put"|"move"|"leave"|"return"|"inform"|"mislead"|"reveal"
    agent: str = ""      # for leave / return / put / mislead / reveal
    obj: str = ""        # for put / move / inform / mislead / reveal
    src: str = ""        # for move (informational; engine uses dst)
    dst: str = ""        # for move
    container: str = ""  # for put / inform / mislead (the location communicated or set)


@dataclass
class EventRecord:
    """An event paired with its computed present-set."""
    event: Event
    present_set: frozenset[str]


@dataclass(frozen=True)
class Question:
    qtype: str        # "location" | "belief" | "world"
    text: str
    answer: str       # correct answer derived from the relevant belief state
    world_answer: str # true world-state answer
    probe_agent: str  # whose perspective is being questioned
    probe_object: str # the object being asked about
    order: int = 1    # 1 = first-order; 2 = second-order
    target_agent: str = ""  # order=2 only: whose belief probe_agent is reasoning about


@dataclass
class SimResult:
    true_world: dict[str, str]                    # obj -> true location
    agent_beliefs: dict[str, dict[str, str]]      # agent -> {obj -> believed location}
    agent_presence: dict[str, bool]               # final presence flags
    event_log: list[Event]                        # raw event sequence
    event_records: list[EventRecord]              # events annotated with present-sets


def simulate(
    agents: list[str],
    initial_locations: dict[str, str],
    events: list[Event],
) -> SimResult:
    """Run a sequence of events and return the final SimResult.

    All agents start present. The present-set for each event is computed
    from the running presence state before applying the event's effects.
    """
    true_world: dict[str, str] = dict(initial_locations)
    presence: dict[str, bool] = {a: True for a in agents}
    beliefs: dict[str, dict[str, str]] = {a: dict(initial_locations) for a in agents}
    records: list[EventRecord] = []

    for event in events:
        if event.kind == "leave":
            # The leaving agent is still visible at the moment they depart.
            present_set = frozenset(a for a, p in presence.items() if p)
            presence[event.agent] = False

        elif event.kind == "return":
            # The returning agent is visible on arrival.
            present_set = frozenset(a for a, p in presence.items() if p) | {event.agent}
            presence[event.agent] = True

        else:
            present_set = frozenset(a for a, p in presence.items() if p)

            if event.kind == "put":
                true_world[event.obj] = event.container
                for a in agents:
                    if presence[a]:
                        beliefs[a][event.obj] = event.container

            elif event.kind == "move":
                true_world[event.obj] = event.dst
                for a in agents:
                    if presence[a]:
                        beliefs[a][event.obj] = event.dst

            elif event.kind == "inform":
                # No world-state change; updates beliefs of present agents only.
                for a in agents:
                    if presence[a]:
                        beliefs[a][event.obj] = event.container

            elif event.kind == "mislead":
                beliefs[event.agent][event.obj] = event.container

            elif event.kind == "reveal":
                beliefs[event.agent][event.obj] = true_world[event.obj]

            else:
                raise ValueError(f"Unknown event kind: {event.kind!r}")

        records.append(EventRecord(event=event, present_set=present_set))

    return SimResult(
        true_world=true_world,
        agent_beliefs=beliefs,
        agent_presence=presence,
        event_log=list(events),
        event_records=records,
    )


def compute_second_order_belief(
    a: str,
    b: str,
    obj: str,
    event_records: list[EventRecord],
    initial_locations: dict[str, str],
) -> str:
    """Return belief(A about B's belief of obj's location).

    Applies, in order, only events where A ∈ P(E) AND B ∈ P(E) —
    the events A believes B witnessed.  leave/return events satisfy the
    membership test when both are in P but carry no location update, so
    they leave the result unchanged.
    """
    location = initial_locations.get(obj, "nowhere")
    for rec in event_records:
        if a not in rec.present_set or b not in rec.present_set:
            continue
        ev = rec.event
        if ev.kind in ("put", "inform") and ev.obj == obj:
            location = ev.container
        elif ev.kind == "move" and ev.obj == obj:
            location = ev.dst
    return location
