"""Validation suite for the Phase 2 false-belief scenario generator.

Four checks:
  1. Engine correctness      — Sally-Anne events yield stale belief + correct world.
  2. Surface invariance      — same logical scenario, 5 seeds → same correct answer.
  3. Balance                 — generate_balanced_set produces equal false/true counts.
  4. Discrimination          — OracleToM passes, NoToMBaseline fails on false-belief
                               (T1 accuracy) and T2 flip-rate.

Run with:
    PYTHONPATH=. python3 tests/test_false_belief.py
"""

from __future__ import annotations

import sys


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pass(label: str) -> None:
    print(f"  PASS  {label}")


def _fail(label: str, detail: str = "") -> None:
    msg = f"  FAIL  {label}"
    if detail:
        msg += f" — {detail}"
    print(msg)


# ---------------------------------------------------------------------------
# Check 1: Engine correctness (Sally-Anne)
# ---------------------------------------------------------------------------

def check_engine_correctness() -> bool:
    from gswm.scenarios.engine import Event, simulate

    agents = ["Sally", "Anne"]
    initial_locations = {"marble": "nowhere"}
    events = [
        Event(kind="put",    agent="Sally", obj="marble", container="basket"),
        Event(kind="leave",  agent="Sally"),
        Event(kind="move",   obj="marble", src="basket", dst="box"),
        Event(kind="return", agent="Sally"),
    ]
    result = simulate(agents, initial_locations, events)

    ok = True
    if result.agent_beliefs["Sally"]["marble"] != "basket":
        _fail(
            "Engine correctness: Sally's belief",
            f"expected 'basket', got {result.agent_beliefs['Sally']['marble']!r}",
        )
        ok = False
    if result.true_world["marble"] != "box":
        _fail(
            "Engine correctness: world state",
            f"expected 'box', got {result.true_world['marble']!r}",
        )
        ok = False
    if ok:
        _pass("Engine correctness: Sally's belief=basket, world=box")
    return ok


# ---------------------------------------------------------------------------
# Check 2: Surface invariance
# ---------------------------------------------------------------------------

def check_surface_invariance() -> bool:
    from gswm.scenarios.generator import render_scenario
    from gswm.scenarios.surface import sample_surface
    from gswm.grounding_tests.models import OracleToM

    oracle = OracleToM()
    ok = True

    # Run 5 surface seeds for object_transfer false-belief
    for seed in range(5):
        surface = sample_surface(seed)
        sc = render_scenario("object_transfer", surface, False, f"inv_test_{seed}")
        # Find the location question
        q = next(q for q in sc.questions if q.qtype == "location")
        pred = oracle.predict(sc, q)
        if pred != q.answer:
            _fail(
                f"Surface invariance seed {seed}",
                f"OracleToM predicted {pred!r}, expected {q.answer!r}",
            )
            ok = False

    # Also verify all 5 yield 100% OracleToM accuracy via the harness
    from gswm.grounding_tests.t1_perturbation import check_surface_invariance as _csv

    scenarios = []
    for seed in range(5):
        surface = sample_surface(seed)
        sc = render_scenario("object_transfer", surface, False, "inv_logical_0")
        scenarios.append(sc)

    inv_result = _csv(oracle, scenarios, "location")
    # OracleToM should get 5/5 correct (answers differ per surface but each correct)
    if inv_result["correct_count"] != 5:
        _fail(
            "Surface invariance: OracleToM correct count",
            f"expected 5, got {inv_result['correct_count']}",
        )
        ok = False

    if ok:
        _pass("Surface invariance: OracleToM 5/5 correct across seeds 0-4")
    return ok


# ---------------------------------------------------------------------------
# Check 3: Balance
# ---------------------------------------------------------------------------

def check_balance() -> bool:
    from gswm.scenarios.generator import generate_balanced_set

    # Default: n_logical=5 → 3 false-belief, 2 true-belief
    scenarios = generate_balanced_set(n_logical=5, n_surface_seeds=3, seed=42)

    n_fb = sum(1 for s in scenarios if not s.belief_equals_truth)
    n_tb = sum(1 for s in scenarios if s.belief_equals_truth)

    # Expected: 3 logical false-belief * 3 seeds = 9; 2 logical true-belief * 3 seeds = 6
    expected_fb = 9
    expected_tb = 6

    ok = True
    if n_fb != expected_fb:
        _fail("Balance: false-belief count", f"expected {expected_fb}, got {n_fb}")
        ok = False
    if n_tb != expected_tb:
        _fail("Balance: true-belief count", f"expected {expected_tb}, got {n_tb}")
        ok = False

    # Even n_logical
    scenarios_even = generate_balanced_set(n_logical=4, n_surface_seeds=2, seed=0)
    n_fb2 = sum(1 for s in scenarios_even if not s.belief_equals_truth)
    n_tb2 = sum(1 for s in scenarios_even if s.belief_equals_truth)
    if n_fb2 != 4 or n_tb2 != 4:
        _fail(
            "Balance (even): counts",
            f"expected 4 fb + 4 tb, got {n_fb2} fb + {n_tb2} tb",
        )
        ok = False

    if ok:
        _pass(
            f"Balance: n_logical=5 → {n_fb} false-belief scenarios, "
            f"{n_tb} true-belief scenarios (3+3 and 2+3 surface seeds)"
        )
    return ok


# ---------------------------------------------------------------------------
# Check 4: Discrimination
# ---------------------------------------------------------------------------

def check_discrimination() -> bool:
    from gswm.scenarios.generator import generate_balanced_set, generate_minimal_pairs
    from gswm.grounding_tests.models import OracleToM, NoToMBaseline
    from gswm.grounding_tests.t1_perturbation import run_t1
    from gswm.grounding_tests.t2_intervention import run_t2

    oracle = OracleToM()
    notom = NoToMBaseline()
    ok = True

    # --- T1 ---
    scenarios = generate_balanced_set(n_logical=6, n_surface_seeds=5, seed=42)

    t1_oracle = run_t1(oracle, scenarios, "location")
    t1_notom = run_t1(notom, scenarios, "location")

    if t1_oracle["false_belief_accuracy"] != 1.0:
        _fail(
            "T1 discrimination: OracleToM false-belief accuracy",
            f"expected 1.0, got {t1_oracle['false_belief_accuracy']}",
        )
        ok = False

    if t1_notom["false_belief_accuracy"] != 0.0:
        _fail(
            "T1 discrimination: NoToMBaseline false-belief accuracy",
            f"expected 0.0, got {t1_notom['false_belief_accuracy']}",
        )
        ok = False

    if ok:
        _pass(
            f"T1 discrimination: OracleToM fb_acc={t1_oracle['false_belief_accuracy']:.2f}, "
            f"NoToMBaseline fb_acc={t1_notom['false_belief_accuracy']:.2f}"
        )

    # --- T2 ---
    pairs = generate_minimal_pairs(n_pairs=5, template="object_transfer", seed=42)

    t2_oracle = run_t2(oracle, pairs, "location")
    t2_notom = run_t2(notom, pairs, "location")

    if t2_oracle["flip_rate"] != 1.0:
        _fail(
            "T2 discrimination: OracleToM flip_rate",
            f"expected 1.0, got {t2_oracle['flip_rate']}",
        )
        ok = False

    if t2_notom["flip_rate"] != 0.0:
        _fail(
            "T2 discrimination: NoToMBaseline flip_rate",
            f"expected 0.0, got {t2_notom['flip_rate']}",
        )
        ok = False

    if not t2_oracle["oracle_separates"]:
        _fail("T2 discrimination: oracle_separates flag should be True")
        ok = False

    if ok:
        _pass(
            f"T2 discrimination: OracleToM flip_rate={t2_oracle['flip_rate']:.2f}, "
            f"NoToMBaseline flip_rate={t2_notom['flip_rate']:.2f}, "
            f"oracle_separates={t2_oracle['oracle_separates']}"
        )

    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Phase 2 false-belief scenario generator — validation suite")
    print("=" * 60)

    results = {
        "1. Engine correctness":  check_engine_correctness(),
        "2. Surface invariance":  check_surface_invariance(),
        "3. Balance":             check_balance(),
        "4. Discrimination":      check_discrimination(),
    }

    print()
    print("=" * 60)
    print("Summary")
    print("=" * 60)
    all_passed = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}  {name}")
        if not passed:
            all_passed = False

    print()
    if all_passed:
        print("All 4 checks PASSED.")
        sys.exit(0)
    else:
        print("One or more checks FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
