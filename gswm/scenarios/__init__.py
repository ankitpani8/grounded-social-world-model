"""Procedural false-belief scenario generator (Phase 2)."""

from gswm.scenarios.engine import Event, Question, SimResult, simulate
from gswm.scenarios.surface import (
    NAME_POOL,
    OBJECT_POOL,
    CONTAINER_POOL,
    SurfaceParams,
    sample_surface,
)
from gswm.scenarios.templates import TemplateSpec, object_transfer, unexpected_contents
from gswm.scenarios.generator import (
    Scenario,
    render_scenario,
    generate_balanced_set,
    generate_minimal_pairs,
)

__all__ = [
    # engine
    "Event",
    "Question",
    "SimResult",
    "simulate",
    # surface
    "NAME_POOL",
    "OBJECT_POOL",
    "CONTAINER_POOL",
    "SurfaceParams",
    "sample_surface",
    # templates
    "TemplateSpec",
    "object_transfer",
    "unexpected_contents",
    # generator
    "Scenario",
    "render_scenario",
    "generate_balanced_set",
    "generate_minimal_pairs",
]
