"""T2 counterfactual intervention harness: minimal pairs.

Vary ONLY the belief-relevant event (witnessed vs not), hold physical
history identical.  Check: does the model's prediction flip correctly
between pair members?
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gswm.grounding_tests.models import ModelInterface, SecondOrderOracle

if TYPE_CHECKING:
    from gswm.scenarios.generator import Scenario


def run_t2(
    model: ModelInterface,
    pairs: list[tuple["Scenario", "Scenario"]],
    question_type: str = "location",
    oracle_model: ModelInterface | None = None,
) -> dict:
    """Evaluate model on T2 minimal pairs.

    For each pair (false_belief_scenario, true_belief_scenario):
        - Get model predictions for both members.
        - A "correct flip" means the model flipped its answer AND both
          individual predictions are correct.
        - A "no flip" means the same prediction for both members.
        - A "wrong flip" means the prediction changed but at least one is wrong.

    Parameters
    ----------
    model:
        Any ModelInterface implementation.
    pairs:
        List of (false_belief_scenario, true_belief_scenario) from
        generate_minimal_pairs(), or (strong_scenario, weak_scenario) from
        generate_minimal_pairs_second_order().
    question_type:
        Which question type to evaluate ("location" or "belief").
    oracle_model:
        Optional oracle to use for the oracle_separates check.  Defaults to
        SecondOrderOracle() when None.

    Returns
    -------
    dict with keys:
        n_pairs             int
        n_correct_flips     int   flipped AND both correct
        n_no_flip           int   same prediction for both members
        n_wrong_flip        int   flipped but at least one wrong
        flip_rate           float n_correct_flips / n_pairs
        oracle_separates    bool  True iff OracleToM gets flip_rate == 1.0
    """
    n_correct_flips = 0
    n_no_flip = 0
    n_wrong_flip = 0

    for fb_scenario, tb_scenario in pairs:
        # Get the target question for each member
        fb_q = None
        tb_q = None
        for q in fb_scenario.questions:
            if q.qtype == question_type:
                fb_q = q
                break
        for q in tb_scenario.questions:
            if q.qtype == question_type:
                tb_q = q
                break
        if fb_q is None or tb_q is None:
            continue

        fb_pred = model.predict(fb_scenario, fb_q)
        tb_pred = model.predict(tb_scenario, tb_q)

        flipped = fb_pred != tb_pred
        fb_correct = fb_pred == fb_q.answer
        tb_correct = tb_pred == tb_q.answer

        if flipped and fb_correct and tb_correct:
            n_correct_flips += 1
        elif not flipped:
            n_no_flip += 1
        else:
            # Flipped but at least one prediction is wrong
            n_wrong_flip += 1

    n_pairs = len(pairs)
    flip_rate = n_correct_flips / n_pairs if n_pairs else 0.0

    # Check oracle separation
    oracle = oracle_model if oracle_model is not None else SecondOrderOracle()
    oracle_correct_flips = 0
    for fb_scenario, tb_scenario in pairs:
        fb_q = None
        tb_q = None
        for q in fb_scenario.questions:
            if q.qtype == question_type:
                fb_q = q
                break
        for q in tb_scenario.questions:
            if q.qtype == question_type:
                tb_q = q
                break
        if fb_q is None or tb_q is None:
            continue

        fb_pred = oracle.predict(fb_scenario, fb_q)
        tb_pred = oracle.predict(tb_scenario, tb_q)
        flipped = fb_pred != tb_pred
        fb_correct = fb_pred == fb_q.answer
        tb_correct = tb_pred == tb_q.answer
        if flipped and fb_correct and tb_correct:
            oracle_correct_flips += 1

    oracle_flip_rate = oracle_correct_flips / n_pairs if n_pairs else 0.0
    oracle_separates = oracle_flip_rate == 1.0

    return {
        "n_pairs": n_pairs,
        "n_correct_flips": n_correct_flips,
        "n_no_flip": n_no_flip,
        "n_wrong_flip": n_wrong_flip,
        "flip_rate": flip_rate,
        "oracle_separates": oracle_separates,
    }
