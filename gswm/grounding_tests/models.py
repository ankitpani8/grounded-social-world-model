"""Reference model implementations for the grounding test harnesses.

ModelInterface defines the contract; all real models (and these references)
must implement predict(scenario, question) -> str.

OracleToM   — always returns the correct belief-based answer.  Should get
              100 % on false-belief cases.
NoToMBaseline — always returns the true world-state answer.  Must FAIL
                false-belief cases (it has no access to the agent's belief).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gswm.scenarios.generator import Scenario
    from gswm.scenarios.engine import Question


class ModelInterface:
    """All models implement this interface.

    Real models under test receive *only* the narration text and question text
    (scenario.narration, question.text).  They must infer the answer from the
    language; they must NOT access scenario.agent_beliefs or question.answer
    directly.
    """

    name: str  # class attribute

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        """Return predicted answer string (e.g. 'basket' or 'box')."""
        raise NotImplementedError


class OracleToM(ModelInterface):
    """Reference model: uses ground-truth belief.  Should always be correct."""

    name = "OracleToM"

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        # Return the correct answer directly from the scenario's ground-truth belief.
        return question.answer


class NoToMBaseline(ModelInterface):
    """Reference model: always predicts the true world state.

    This model has no theory of mind — it always reports where the object
    *actually* is, ignoring what the probe agent *believes*.  On false-belief
    cases (belief != world), it must fail.
    """

    name = "NoToMBaseline"

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        # Return the world-state answer, ignoring the agent's belief.
        return question.world_answer
