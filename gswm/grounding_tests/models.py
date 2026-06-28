"""Reference model implementations for the grounding test harnesses.

ModelInterface defines the stable predict(scenario, question) -> str contract.
All reference models and real models must implement this interface.

Reference models:
  SecondOrderOracle  — always returns q.answer (ground-truth at any order).
                       Passes first-order AND second-order. Formerly OracleToM.
  OracleToM          — subclass alias for SecondOrderOracle (backward compat).
  FirstOrderOracle   — returns probe_agent's first-order belief from agent_beliefs.
                       Passes first-order; FAILS second-order (returns X's belief, not X-about-Y).
  TargetBeliefOracle — returns target_agent's actual belief.
                       Fails second-order strong (Y's belief = loc2, but answer = loc1).
  NoToMBaseline      — always returns world-state answer. FAILS false-belief at any order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gswm.scenarios.generator import Scenario
    from gswm.scenarios.engine import Question


class ModelInterface:
    """Stable interface: all models implement predict(scenario, question) -> str.

    Contract
    --------
    - Input:  scenario.narration (str) and question.text (str) are the ONLY
              inputs a real model may use for inference.
    - Output: predicted answer string (e.g. 'basket' or 'box').
    - Ground truth is held in question.answer and must NOT be accessed by
      models under test. Reference implementations below may access it.
    - question.order signals the recursion depth (1 = first-order, 2 = second-order).
    """

    name: str  # class attribute

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        raise NotImplementedError


class SecondOrderOracle(ModelInterface):
    """Returns q.answer — correct at any belief order. Use as the positive control."""

    name = "SecondOrderOracle"

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        return question.answer


class OracleToM(SecondOrderOracle):
    """Backward-compat alias for SecondOrderOracle."""

    name = "OracleToM"


class FirstOrderOracle(ModelInterface):
    """Returns probe_agent's first-order belief from agent_beliefs.

    Correct on first-order questions; FAILS second-order (returns X's own
    first-order belief, not X's belief about Y).
    """

    name = "FirstOrderOracle"

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        return scenario.agent_beliefs[question.probe_agent][question.probe_object]


class TargetBeliefOracle(ModelInterface):
    """Returns target_agent's actual belief. Only meaningful for second-order scenarios.

    Fails second-order strong: Y's actual belief = loc2, but answer = loc1.
    """

    name = "TargetBeliefOracle"

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        target = scenario.target_agent or question.target_agent
        return scenario.agent_beliefs[target][question.probe_object]


class NoToMBaseline(ModelInterface):
    """Always returns world-state answer. FAILS false-belief cases at any order."""

    name = "NoToMBaseline"

    def predict(self, scenario: "Scenario", question: "Question") -> str:
        return question.world_answer
