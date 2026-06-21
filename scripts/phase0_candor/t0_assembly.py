"""T0 · Access + assembly (Phase 0 CANDOR kill-test).

Loads the CANDOR corpus (real or synthetic fixture), builds the assembly
table, reports target distributions, and decides regression vs discretized.
Writes the experiments/phase0_candor/provenance.json scaffold — score /
verdict fields are left null for T1–T4 to populate.

Run (real data, after BetterUp download + ConvoKit conversion):
    PYTHONPATH=. python scripts/phase0_candor/t0_assembly.py \\
        --corpus-path /path/to/candor_convokit \\
        --speakers-csv /path/to/0speakers.csv

Run (synthetic fixture — pipeline smoke-test, no real data needed):
    PYTHONPATH=. python scripts/phase0_candor/t0_assembly.py --fixture
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gswm.data.candor_loader import (
    DEMO_FIELDS,
    FIRST_ORDER_FIELDS,
    SECOND_ORDER_FIELDS,
    SURVEY_FIELDS,
    assembly_columns,
    build_speaker_groups,
    load_corpus,
    load_speakers_csv,
)
from gswm.tracking import write_provenance

PHASE = "phase0_candor"
TASK  = "T0_assembly"

# Pre-registered kill-criterion (from briefs/phase0_candor.md) — LOCKED
KILL_CRITERION = {
    "condition_1_floor": (
        "Substrate recovers first-order social state above strongest of "
        "baselines (a)/(b) with non-overlapping 95% CIs."
    ),
    "condition_2_test": (
        "Substrate recovers second-order belief above first-order-readout "
        "null (c) on the divergence set, non-overlapping 95% CIs."
    ),
    "condition_3_shuffled": "Shuffled-label (d) sits at chance.",
    "graduate_iff": "cond1 AND cond2 AND cond3",
    "floor_only_iff": "cond1 AND cond3, NOT cond2 → affect-not-belief finding",
    "fail_iff": "NOT cond1 → multimodal premise in question",
    "note": (
        "Thresholds are the pre-registration. "
        "Change only BEFORE a run with logged justification — never after seeing scores."
    ),
}


# ── Distribution helpers ──────────────────────────────────────────────────────

def _distribution_report(df: pd.DataFrame) -> dict:
    """Per-target distribution stats (survey + divergence columns)."""
    try:
        from scipy.stats import skew as scipy_skew  # type: ignore[import]
        def _skew(vals): return float(scipy_skew(vals))
    except ImportError:
        def _skew(_): return float("nan")

    report: dict = {}
    targets = (
        [f"{p}_{f}" for p in ("A", "B") for f in SURVEY_FIELDS]
        + ["divergence_A", "divergence_B", "max_divergence"]
    )
    for col in targets:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        if s.empty:
            report[col] = {"n": 0, "missing": int(df[col].isna().sum())}
            continue
        report[col] = {
            "n":       int(s.count()),
            "missing": int(df[col].isna().sum()),
            "min":     float(s.min()),
            "max":     float(s.max()),
            "mean":    float(s.mean()),
            "std":     float(s.std()),
            "median":  float(s.median()),
            "skewness": _skew(s.values),
            "n_unique": int(s.nunique()),
            "value_counts": {
                str(k): int(v)
                for k, v in s.value_counts().sort_index().items()
            },
        }
    return report


def _decide_one(col: str, s: pd.Series) -> dict:
    """Regression vs 3-class discretized for one target column.

    Rule: use discretized (equal-frequency 3-bin qcut) if all three bins are
    populated AND the smallest bin holds ≥ 15% of samples.  Otherwise use
    regression — the distribution is too skewed for balanced classification.
    """
    s = s.dropna()
    if s.empty:
        return {"choice": "regression", "reason": "no data — default regression"}

    try:
        labels, bins = pd.qcut(s, q=3, labels=[0, 1, 2], retbins=True, duplicates="drop")
        counts = labels.value_counts()
        n = len(s)
        if len(counts) < 3:
            return {
                "choice": "regression",
                "reason": f"qcut produced only {len(counts)} distinct bins",
                "bin_thresholds": [float(b) for b in bins],
            }
        min_frac = float(counts.min() / n)
        choice = "discretized" if min_frac >= 0.15 else "regression"
        return {
            "choice": choice,
            "reason": (
                f"3-class qcut: min_bin_fraction={min_frac:.3f} "
                + ("≥0.15 → discretized" if choice == "discretized"
                   else "<0.15 → too skewed, use regression")
            ),
            "bin_thresholds": [float(b) for b in bins],
            "bin_counts": {str(k): int(v) for k, v in counts.sort_index().items()},
            "min_bin_fraction": min_frac,
        }
    except Exception as e:
        return {"choice": "regression", "reason": f"qcut failed ({e}) — default regression"}


def regression_or_discretized(df: pd.DataFrame) -> dict:
    """Decide for each second-order target (the probe targets)."""
    decisions: dict = {}
    for prefix in ("A", "B"):
        for field in SECOND_ORDER_FIELDS:
            col = f"{prefix}_{field}"
            decisions[col] = _decide_one(col, df.get(col, pd.Series(dtype=float)))
    return decisions


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-path", type=Path, default=None,
                    help="Path to ConvoKit CANDOR corpus directory (real data)")
    ap.add_argument("--speakers-csv", type=Path, default=None,
                    help="Path to 0speakers.csv")
    ap.add_argument("--fixture", action="store_true",
                    help="Use synthetic fixture instead of real data")
    ap.add_argument("--output-parquet", type=Path,
                    default=PROJECT_ROOT / "experiments" / PHASE / "assembly.parquet",
                    help="Where to save the assembly table")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    # ── Load corpus ───────────────────────────────────────────────────────────
    if args.fixture:
        print("[T0] Using synthetic fixture — scores will be meaningless by design")
        from tests.fixtures.candor_synthetic import make_synthetic_corpus  # type: ignore
        corpus, speakers_csv_df = make_synthetic_corpus()
        assembly_df = load_corpus(corpus)
    else:
        if args.corpus_path is None:
            print("[T0] FATAL: --corpus-path required (or use --fixture)", file=sys.stderr)
            return 2
        print(f"[T0] Loading corpus from {args.corpus_path} …")
        assembly_df = load_corpus(args.corpus_path)

    # ── Speaker map ───────────────────────────────────────────────────────────
    if args.fixture:
        from tests.fixtures.candor_synthetic import make_synthetic_corpus as _mk  # type: ignore
        _, speakers_df = _mk()
    elif args.speakers_csv:
        speakers_df = load_speakers_csv(args.speakers_csv)
        print(f"[T0] Loaded 0speakers.csv: {len(speakers_df)} rows")
    else:
        speakers_df = None
        print("[T0] No --speakers-csv; speaker groups derived from corpus graph only")

    # ── Summary ───────────────────────────────────────────────────────────────
    n_convos   = len(assembly_df)
    sp_ids_all = (
        set(assembly_df["speaker_A_id"].tolist())
        | set(assembly_df["speaker_B_id"].tolist())
    )
    n_speakers = len(sp_ids_all)
    print(f"[T0] Assembly: {n_convos} conversations, {n_speakers} unique speakers")
    print(f"[T0] Columns ({len(assembly_df.columns)}): {list(assembly_df.columns)}")

    # ── Confirm survey fields ─────────────────────────────────────────────────
    missing = [f for f in SURVEY_FIELDS if f"A_{f}" not in assembly_df.columns]
    if missing:
        print(f"[T0] WARNING: missing survey fields: {missing}", file=sys.stderr)
    else:
        print(f"[T0] Survey fields confirmed: {SURVEY_FIELDS}")

    # ── Distributions ─────────────────────────────────────────────────────────
    dist = _distribution_report(assembly_df)
    print("\n[T0] Target distributions:")
    for col, stats in dist.items():
        if "mean" in stats:
            print(f"  {col:30s}  n={stats['n']}  "
                  f"mean={stats['mean']:.2f}  std={stats['std']:.2f}  "
                  f"skew={stats['skewness']:.2f}  n_unique={stats['n_unique']}")
        else:
            print(f"  {col:30s}  n={stats.get('n', 0)}  MISSING DATA")

    # ── Regression vs discretized decision ────────────────────────────────────
    decisions = regression_or_discretized(assembly_df)
    print("\n[T0] Regression-vs-discretized decisions (second-order targets):")
    for col, d in decisions.items():
        print(f"  {col:30s}  → {d['choice']}  ({d['reason']})")

    # ── Speaker groups (leakage-safe split graph) ─────────────────────────────
    speaker_groups = build_speaker_groups(assembly_df)
    n_groups = len(set(speaker_groups.values()))
    print(f"\n[T0] Speaker connected-component groups: "
          f"{n_groups} groups across {n_convos} conversations")

    # Verify no speaker leakage claim: every conversation's speakers share a group
    for _, row in assembly_df.iterrows():
        cid = str(row["convo_id"])
        assert cid in speaker_groups, f"convo_id {cid} not in speaker_groups"

    # ── Component size distribution ───────────────────────────────────────────
    group_sizes   = Counter(speaker_groups.values())
    largest_size  = max(group_sizes.values()) if group_sizes else 0
    n_singletons  = sum(1 for sz in group_sizes.values() if sz == 1)
    largest_frac  = largest_size / n_convos if n_convos > 0 else 0.0
    print(f"[T0] Component sizes: {dict(sorted(group_sizes.items()))}  "
          f"(largest={largest_size}, singletons={n_singletons})")
    if largest_frac > 0.20:
        print(f"[T0] WARNING: largest component holds {largest_frac:.1%} of conversations "
              f"— imbalanced split risk")

    # ── Per-perspective divergence distribution (threshold guidance for T1) ───
    # Pooled divergence_A + divergence_B gives the per-perspective base for
    # choosing the divergence-set threshold.  Report here; threshold is set
    # by the user on data structure before any T1 run (--div-threshold-abs or
    # --div-threshold-quantile).
    div_series: list[float] = []
    if "divergence_A" in assembly_df.columns:
        div_series.extend(assembly_df["divergence_A"].dropna().tolist())
    if "divergence_B" in assembly_df.columns:
        div_series.extend(assembly_df["divergence_B"].dropna().tolist())
    div_pool = pd.Series(div_series, dtype=float)

    if not div_pool.empty:
        div_quantiles = {
            str(q): float(div_pool.quantile(q))
            for q in [0.25, 0.33, 0.50, 0.67, 0.75, 0.90]
        }
        div_abs_counts = {
            f">={thresh}": int((div_pool >= thresh).sum())
            for thresh in [1, 2, 3]
        }
        print(f"[T0] Per-perspective divergence (n={len(div_pool)}):")
        print("     quantiles: " + "  ".join(
            f"q{int(float(k)*100)}={v:.2f}" for k, v in div_quantiles.items()
        ))
        print("     abs counts: " + "  ".join(
            f"{k}:{v}" for k, v in div_abs_counts.items()
        ))
    else:
        div_quantiles  = {}
        div_abs_counts = {}
        print("[T0] No divergence data available")

    # ── Save assembly table ───────────────────────────────────────────────────
    args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
    assembly_df.to_parquet(args.output_parquet, index=False)
    print(f"\n[T0] Assembly table → {args.output_parquet}")

    # ── Provenance scaffold ───────────────────────────────────────────────────
    # NOTE: score / verdict fields are None — T1–T4 fill them in.
    prov = {
        "task":   TASK,
        "phase":  PHASE,
        "status": "DONE",
        "corpus_source": "fixture" if args.fixture else str(args.corpus_path),
        "n_conversations":   n_convos,
        "n_unique_speakers": n_speakers,
        "n_speaker_groups":  n_groups,
        "survey_fields_confirmed": SURVEY_FIELDS,
        "assembly_columns": assembly_columns(),
        "target_distributions": dist,
        "regression_or_discretized": decisions,
        "divergence_set": {
            "definition": "|partner.i_like_you − speaker.you_like_me|",
            "membership": (
                "per-perspective: row A uses divergence_A, row B uses divergence_B"
            ),
            "threshold_note": (
                "Threshold NOT set here — choose from the distribution below before "
                "running T1.  Pass as --div-threshold-abs (absolute Likert gap, e.g. 2) "
                "or --div-threshold-quantile (e.g. 0.50) to t1_language_probe.py.  "
                "Log choice + justification in provenance before any probe run."
            ),
            "pooled_per_perspective_n": int(len(div_pool)),
            "quantiles":   div_quantiles,
            "abs_counts":  div_abs_counts,
        },
        "split_method": {
            "type":   "speaker-grouped (Union-Find connected components)",
            "groups": n_groups,
            "largest_component_size":     largest_size,
            "largest_component_fraction": round(largest_frac, 4),
            "n_singleton_groups":         n_singletons,
            "note":   "No speaker appears in both train and test.",
        },
        "kill_criterion": KILL_CRITERION,
        # Empty score/verdict fields — filled by T1–T4
        "T1_language_probe":  None,
        "T2_audio_probe":     None,
        "T3_video_probe":     None,
        "T4_multimodal_probe": None,
        "verdict":            None,
    }

    write_provenance(PHASE, prov, task=TASK)
    print(f"[T0] Provenance scaffold → experiments/{PHASE}/provenance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
