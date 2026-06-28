"""T1 perturbation harness: evaluate a model across surface-randomized variants.

Reports worst-case accuracy + per-seed breakdown, separately for
belief=truth and belief!=truth subsets.  Surface invariance = same correct
answer across all seeds for the same logical scenario.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from gswm.grounding_tests.models import ModelInterface

if TYPE_CHECKING:
    from gswm.scenarios.generator import Scenario


def run_t1(
    model: ModelInterface,
    scenarios: list["Scenario"],
    question_type: str = "location",
) -> dict:
    """Evaluate model on a balanced scenario set.

    Parameters
    ----------
    model:
        Any ModelInterface implementation.
    scenarios:
        List from generate_balanced_set(); may mix logical scenarios and
        surface seeds.
    question_type:
        Which question type to evaluate ("location" or "belief").

    Returns
    -------
    dict with keys:
        overall_accuracy        float
        false_belief_accuracy   float  (the discriminating metric)
        true_belief_accuracy    float
        worst_case_accuracy     float  (min per-seed accuracy across all seeds)
        per_seed_accuracy       dict[int, float]
        n_false_belief          int
        n_true_belief           int
    """
    # Group by surface seed for per-seed accuracy
    seed_correct: dict[int, list[bool]] = defaultdict(list)

    total_correct = 0
    total = 0

    fb_correct = 0
    fb_total = 0
    tb_correct = 0
    tb_total = 0

    for scenario in scenarios:
        # Find the target question
        question = None
        for q in scenario.questions:
            if q.qtype == question_type:
                question = q
                break
        if question is None:
            continue

        pred = model.predict(scenario, question)
        correct = pred == question.answer

        total += 1
        total_correct += int(correct)
        seed_correct[scenario.surface_seed].append(correct)

        if scenario.belief_equals_truth:
            tb_total += 1
            tb_correct += int(correct)
        else:
            fb_total += 1
            fb_correct += int(correct)

    per_seed_accuracy = {
        seed: sum(v) / len(v) for seed, v in seed_correct.items()
    }
    worst_case_accuracy = min(per_seed_accuracy.values()) if per_seed_accuracy else 0.0

    return {
        "overall_accuracy": total_correct / total if total else 0.0,
        "false_belief_accuracy": fb_correct / fb_total if fb_total else 0.0,
        "true_belief_accuracy": tb_correct / tb_total if tb_total else 0.0,
        "worst_case_accuracy": worst_case_accuracy,
        "per_seed_accuracy": per_seed_accuracy,
        "n_false_belief": fb_total,
        "n_true_belief": tb_total,
    }


def check_surface_invariance(
    model: ModelInterface,
    scenario_variants: list["Scenario"],
    question_type: str = "location",
) -> dict:
    """Check answer consistency across surface variants of one logical scenario.

    All scenario_variants should share the same logical_id.

    Returns
    -------
    dict with keys:
        answers         list[str]   predictions for each variant
        all_same        bool        True iff all predictions are identical
        correct_count   int         how many are correct
        n_variants      int
    """
    answers = []
    correct_count = 0

    for scenario in scenario_variants:
        question = None
        for q in scenario.questions:
            if q.qtype == question_type:
                question = q
                break
        if question is None:
            continue

        pred = model.predict(scenario, question)
        answers.append(pred)
        if pred == question.answer:
            correct_count += 1

    all_same = len(set(answers)) <= 1

    return {
        "answers": answers,
        "all_same": all_same,
        "correct_count": correct_count,
        "n_variants": len(answers),
    }
