"""Surface randomization for scenario names, objects, containers, and phrasing.

Given a surface_seed, sample_surface() returns a SurfaceParams with agent
names, object, containers, and a phrasing index — all deterministically
derived from the seed so scenarios are reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

NAME_POOL = [
    "Sally", "Anne", "Bob", "Alice", "Charlie", "Diana",
    "Eve", "Frank", "Grace", "Henry", "Iris", "Jake",
]

OBJECT_POOL = [
    "marble", "coin", "ball", "book", "apple", "key",
    "toy", "ring", "pen", "stone",
]

CONTAINER_POOL = [
    "basket", "box", "bag", "cupboard", "drawer", "shelf",
    "bucket", "jar", "chest", "bin",
]


@dataclass
class SurfaceParams:
    agents: list[str]      # [name_A, name_B]
    obj: str
    containers: list[str]  # [c1, c2] or [c_true, c_false]
    phrasing_idx: int      # surface_seed % 3
    surface_seed: int


def sample_surface(surface_seed: int) -> SurfaceParams:
    """Deterministically sample surface parameters from an integer seed."""
    rng = random.Random(surface_seed)
    agents = rng.sample(NAME_POOL, 2)
    obj = rng.choice(OBJECT_POOL)
    containers = rng.sample(CONTAINER_POOL, 2)
    phrasing_idx = surface_seed % 3
    return SurfaceParams(
        agents=agents,
        obj=obj,
        containers=containers,
        phrasing_idx=phrasing_idx,
        surface_seed=surface_seed,
    )
