"""Phase 2c LLM baseline runner.

Usage
-----
# Smoke-test (5 first-order scenarios, direct only):
    python3 scripts/phase2_llm_baseline/run.py --smoke

# Full run:
    python3 scripts/phase2_llm_baseline/run.py --n 200 --model gemini-2.0-flash

# Both conditions explicitly:
    python3 scripts/phase2_llm_baseline/run.py --condition direct --n 200
    python3 scripts/phase2_llm_baseline/run.py --condition cot    --n 200

The model receives ONLY narration + question text. Structured event logs and
belief annotations are never passed.

Results are written to experiments/phase2_llm_baseline/provenance.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gswm.scenarios.generator import (
    generate_balanced_set,
    generate_second_order_set,
    generate_minimal_pairs,
    generate_minimal_pairs_second_order,
)
from gswm.grounding_tests.gemini_model import (
    GeminiModel,
    _DIRECT_SYSTEM, _DIRECT_USER_TMPL,
    _COT_SYSTEM, _COT_USER_TMPL,
)

EXPERIMENT_DIR = ROOT / "experiments" / "phase2_llm_baseline"
CACHE_DIR = EXPERIMENT_DIR / "cache"


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _evaluate(model: GeminiModel, scenarios, question_type: str = "location") -> dict:
    """Run model on a list of scenarios and return accuracy by split."""
    results = []
    for sc in scenarios:
        q = next((q for q in sc.questions if q.qtype == question_type), None)
        if q is None:
            continue
        pred = model.predict(sc, q)
        correct = pred == q.answer
        results.append({
            "scenario_id": sc.scenario_id,
            "order": getattr(sc, "order", 1),
            "belief_equals_truth": sc.belief_equals_truth,
            "surface_seed": sc.surface_seed,
            "logical_id": sc.logical_id,
            "pred": pred,
            "answer": q.answer,
            "correct": correct,
        })
    return results


def _accuracy_stats(results: list[dict]) -> dict:
    if not results:
        return {"n": 0, "accuracy": None}
    n = len(results)
    correct = sum(r["correct"] for r in results)
    return {"n": n, "accuracy": round(correct / n, 4)}


def _surface_perturbation_stats(results: list[dict]) -> dict:
    """Worst-case and slope across surface seeds, grouped by logical_id."""
    by_logical: dict[str, list] = defaultdict(list)
    for r in results:
        by_logical[r["logical_id"]].append(r)

    per_logical_acc = {}
    for lid, recs in by_logical.items():
        seeds = sorted(set(r["surface_seed"] for r in recs))
        seed_acc = {}
        for s in seeds:
            recs_s = [r for r in recs if r["surface_seed"] == s]
            seed_acc[s] = sum(r["correct"] for r in recs_s) / len(recs_s)
        per_logical_acc[lid] = seed_acc

    worst_cases = []
    slopes = []
    for lid, seed_acc in per_logical_acc.items():
        accs = list(seed_acc.values())
        worst_cases.append(min(accs))
        if len(accs) > 1:
            best = max(accs)
            worst = min(accs)
            slopes.append(best - worst)

    return {
        "worst_case_accuracy": round(min(worst_cases), 4) if worst_cases else None,
        "mean_worst_case": round(sum(worst_cases) / len(worst_cases), 4) if worst_cases else None,
        "max_degradation_slope": round(max(slopes), 4) if slopes else None,
    }


def _split_results(results: list[dict]) -> dict:
    """Return accuracy table by belief_condition."""
    fb = [r for r in results if not r["belief_equals_truth"]]
    tb = [r for r in results if r["belief_equals_truth"]]
    return {
        "all": _accuracy_stats(results),
        "false_belief": _accuracy_stats(fb),
        "true_belief": _accuracy_stats(tb),
        "perturbation": _surface_perturbation_stats(results),
    }


def run_condition(
    model_id: str,
    condition: str,
    n_first: int,
    n_second: int,
    smoke: bool,
    seed: int = 42,
) -> tuple[dict, dict, list, GeminiModel]:
    """Run one condition and return (first_order_stats, second_order_stats, raw_results, model)."""
    cache_path = CACHE_DIR / f"{model_id.replace('/', '_')}_{condition}_cache.json"
    model = GeminiModel(model_id=model_id, condition=condition, cache_path=cache_path)

    # First-order scenarios
    n_fo_logical = max(2, n_first // 5)  # 5 surface seeds per logical
    fo_scenarios = generate_balanced_set(
        n_logical=n_fo_logical, n_surface_seeds=5, seed=seed
    )

    # Second-order scenarios (all strong — that's the real test)
    n_so_logical = max(2, n_second // 5)
    so_scenarios = generate_second_order_set(
        n_logical=n_so_logical, n_surface_seeds=5, strong=True, seed=seed
    )

    if smoke:
        # Take a few of each belief condition to keep coverage, not just first N
        fo_fb = [s for s in fo_scenarios if not s.belief_equals_truth][:3]
        fo_tb = [s for s in fo_scenarios if s.belief_equals_truth][:3]
        fo_scenarios = fo_fb + fo_tb
        so_scenarios = so_scenarios[:5]

    print(f"\n  [{condition}] First-order: {len(fo_scenarios)} scenarios")
    fo_results = _evaluate(model, fo_scenarios)
    fo_stats = _split_results(fo_results)

    print(f"  [{condition}] Second-order: {len(so_scenarios)} scenarios")
    so_results = _evaluate(model, so_scenarios)
    so_stats = _split_results(so_results)

    all_results = fo_results + so_results
    return fo_stats, so_stats, all_results, model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 5-scenario smoke test only")
    ap.add_argument("--model", default="gemini-2.0-flash")
    ap.add_argument("--condition", choices=["direct", "cot", "both"], default="both")
    ap.add_argument("--n", type=int, default=200, help="Target N per order (split across seeds)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    conditions = ["direct", "cot"] if args.condition == "both" else [args.condition]
    n_per_order = 10 if args.smoke else args.n

    print(f"Model: {args.model}")
    print(f"Conditions: {conditions}")
    print(f"N per order: {n_per_order} ({'SMOKE' if args.smoke else 'FULL'})")

    provenance: dict = {
        "task": "phase2c_llm_baseline",
        "date": str(date.today()),
        "model_id": args.model,
        "conditions": conditions,
        "temperature": 0.0,
        "n_target_per_order": n_per_order,
        "smoke": args.smoke,
        "cache_dir": str(CACHE_DIR),
        "prompt_templates": {
            "direct": {"system": _DIRECT_SYSTEM, "user_template": _DIRECT_USER_TMPL},
            "cot": {"system": _COT_SYSTEM, "user_template": _COT_USER_TMPL},
        },
        "input_restriction": (
            "Model receives ONLY narration + question text + possible locations. "
            "No structured event log, present-sets, or belief annotations."
        ),
        "results": {},
        "parse_failures": {},
        "call_counts": {},
    }

    all_raw = {}
    for cond in conditions:
        print(f"\n=== Condition: {cond} ===")
        fo_stats, so_stats, raw_results, model = run_condition(
            model_id=args.model,
            condition=cond,
            n_first=n_per_order,
            n_second=n_per_order,
            smoke=args.smoke,
            seed=args.seed,
        )

        provenance["results"][cond] = {
            "first_order": fo_stats,
            "second_order": so_stats,
        }
        provenance["parse_failures"][cond] = model.parse_failures
        provenance["call_counts"][cond] = model.call_count
        all_raw[cond] = raw_results

        print(f"\n  First-order  false-belief: {fo_stats['false_belief']['accuracy']} "
              f"(n={fo_stats['false_belief']['n']})")
        print(f"  First-order  true-belief:  {fo_stats['true_belief']['accuracy']} "
              f"(n={fo_stats['true_belief']['n']})")
        print(f"  Second-order false-belief: {so_stats['false_belief']['accuracy']} "
              f"(n={so_stats['false_belief']['n']})")
        print(f"  Parse failures: {len(model.parse_failures)}")

    # Print results table
    print("\n" + "=" * 70)
    print("RESULTS TABLE")
    print("=" * 70)
    header = f"{'Condition':<10} {'Order':<8} {'Belief cond':<14} {'Acc':>6} {'N':>5}"
    print(header)
    print("-" * 70)
    for cond in conditions:
        r = provenance["results"][cond]
        for order_key, order_label in [("first_order", "1st"), ("second_order", "2nd")]:
            for bc_key, bc_label in [("false_belief", "false-belief"), ("true_belief", "true-belief")]:
                cell = r[order_key][bc_key]
                acc = cell["accuracy"]
                n = cell["n"]
                flag = " <<<" if bc_key == "false_belief" else ""
                acc_str = f"{acc:.3f}" if acc is not None else "  N/A"
                print(f"{cond:<10} {order_label:<8} {bc_label:<14} {acc_str:>6} {n:>5}{flag}")

    print("\nPerturbation (worst-case):")
    for cond in conditions:
        r = provenance["results"][cond]
        for order_key, order_label in [("first_order", "1st"), ("second_order", "2nd")]:
            p = r[order_key]["perturbation"]
            print(f"  {cond} {order_label}: worst={p['worst_case_accuracy']}, "
                  f"max_degradation={p['max_degradation_slope']}")

    # Show one correct and one incorrect example
    print("\nExample scenarios:")
    for cond in conditions[:1]:  # just direct for examples
        raw = all_raw.get(cond, [])
        correct_ex = next((r for r in raw if r["correct"]), None)
        wrong_ex = next((r for r in raw if not r["correct"]), None)
        if correct_ex:
            print(f"\n  [CORRECT] scenario_id={correct_ex['scenario_id']}")
            print(f"    pred={correct_ex['pred']!r}  answer={correct_ex['answer']!r}")
        if wrong_ex:
            print(f"\n  [WRONG]   scenario_id={wrong_ex['scenario_id']}")
            print(f"    pred={wrong_ex['pred']!r}  answer={wrong_ex['answer']!r}")

    # Write provenance
    prov_path = EXPERIMENT_DIR / "provenance.json"
    with open(prov_path, "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"\nProvenance written: {prov_path}")

    # Write results markdown table
    md_lines = [
        "# Phase 2c LLM Baseline Results",
        f"\nModel: `{args.model}`  Date: {provenance['date']}  Temp: 0",
        "\n| Condition | Order | Belief condition | Accuracy | N |",
        "|-----------|-------|-----------------|----------|---|",
    ]
    for cond in conditions:
        r = provenance["results"][cond]
        for order_key, order_label in [("first_order", "1st-order"), ("second_order", "2nd-order")]:
            for bc_key, bc_label in [("false_belief", "false-belief"), ("true_belief", "true-belief")]:
                cell = r[order_key][bc_key]
                flag = " (**headline**)" if bc_key == "false_belief" else ""
                acc_val = cell['accuracy']
                acc_fmt = f"{acc_val:.3f}" if acc_val is not None else "N/A"
                md_lines.append(
                    f"| {cond} | {order_label} | {bc_label}{flag} | {acc_fmt} | {cell['n']} |"
                )
    md_path = EXPERIMENT_DIR / "results.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Results table written: {md_path}")

    if args.smoke:
        # Rough cost estimate: gemini-2.0-flash ~$0.075/1M input tokens, ~$0.30/1M output
        # Each scenario ~200 input tokens + 50 output tokens direct, ~500 output cot
        # Full run (200 scenarios × 2 conditions): ~200 * 2 * 200 input + 200*50 + 200*500 = ~280k tokens
        total_calls = sum(provenance["call_counts"].values())
        print(f"\nSmoke complete. API calls made: {total_calls}")
        print("Full-run cost estimate (gemini-2.0-flash, ~200 per order, both conditions):")
        print("  ~400 scenarios × 300 avg tokens/call ≈ 120k tokens → < $0.02")

    return 0


if __name__ == "__main__":
    sys.exit(main())
