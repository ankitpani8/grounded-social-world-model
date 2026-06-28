"""Procedural false-belief scenario generator (Phase 2)."""

from gswm.scenarios.engine import Event, Question, SimResult, EventRecord, simulate, compute_second_order_belief
from gswm.scenarios.surface import (
    NAME_POOL,
    OBJECT_POOL,
    CONTAINER_POOL,
    SurfaceParams,
    sample_surface,
)
from gswm.scenarios.templates import TemplateSpec, object_transfer, unexpected_contents, second_order_transfer
from gswm.scenarios.generator import (
    Scenario,
    render_scenario,
    render_second_order_scenario,
    generate_balanced_set,
    generate_minimal_pairs,
    generate_second_order_set,
    generate_minimal_pairs_second_order,
)

__all__ = [
    # engine
    "Event",
    "Question",
    "SimResult",
    "EventRecord",
    "simulate",
    "compute_second_order_belief",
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
    "second_order_transfer",
    # generator
    "Scenario",
    "render_scenario",
    "render_second_order_scenario",
    "generate_balanced_set",
    "generate_minimal_pairs",
    "generate_second_order_set",
    "generate_minimal_pairs_second_order",
]
