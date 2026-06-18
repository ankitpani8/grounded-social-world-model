"""T2 · probe + honest baselines + verdict computation (Phase 0 kill-test).

Implements the pre-registered protocol locked in briefs/phase0.md and
elaborated in the architect's T2 directive:

  - Group-split on ``conversation_ids`` (NOT ``group_ids``); ≥5 seeds,
    each a different ``GroupShuffleSplit`` of the 20 conversations into
    ~16 train / 4 test.
  - Pick the L2 strength via ``GroupKFold`` CV within the training
    conversations — no fixed val fold burns scarce conversations.
  - All four models evaluated on the *same* test fold per seed (paired):
        (probe)   L2 logistic regression on V-JEPA features
        (a)       majority class
        (b)       L2 logistic regression on low-level (RGB + motion) features
        (c)       L2 logistic regression on V-JEPA features with train labels
                  permuted — must collapse to chance
  - Metrics: balanced accuracy + macro-F1.  Across seeds: mean ± 95 % CI
    (Student-t, df = n-1).  Plus the 95 % CI half-width for the probe and
    strongest baseline, and the per-seed paired diff (probe − strongest
    baseline on the same test fold) with mean + 95 % CI — a measurement-
    power diagnostic, NOT a substitute for the pre-registered test.

Computes the three kill-criterion conditions' truth values but does NOT
render the GRADUATE/FAIL verdict.  The architect renders Phase 0.

Run:
    PYTHONPATH=. python scripts/t2_probe.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from gswm.storage import FEATURE_REPO_ID
from gswm.tracking import init_run, write_provenance

# ── Pinned protocol (kill-criterion is locked — do not edit after seeing scores)
EXPERIMENT = "phase0-t1-vjepa-ext"
CONSOLIDATED_PREFIX = f"features/{EXPERIMENT}/consolidated"
DEFAULT_LOCAL_ROOT = Path("_cache") / "hf"

N_SEEDS = 5
TEST_CONVERSATIONS = 4              # 20 conversations → 4 test / ~16 train
INNER_CV_SPLITS = 4                 # GroupKFold over the ~16 train conversations
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
LR_MAX_ITER = 5000
LR_KW = dict(
    penalty="l2",
    solver="lbfgs",
    max_iter=LR_MAX_ITER,
    class_weight="balanced",        # train folds can be class-skewed by chance
)

KILL = {
    "delta_threshold": 10.0,        # probe must beat strongest of (a)/(b) by ≥10 pts
    "majority_multiplier": 1.5,     # probe ≥ 1.5× majority-class balanced acc
    "shuffled_chance_tolerance": 0.05,  # |shuffled mean − 1/n_classes| ≤ 0.05
}


# ── Stats helpers ────────────────────────────────────────────────────────────

def _t_critical_95(df: int) -> float:
    """Two-sided 95 % t critical value.  Use scipy if available, else fall
    back to a hard-coded table that covers the df values we care about."""
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except Exception:
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
        if df in table:
            return table[df]
        # Conservative fallback: 1.96 only for df very large
        return 1.96


def _mean_ci(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean())
    if n < 2:
        return {"mean": mean, "ci_half_width": float("nan"),
                "ci_lo": mean, "ci_hi": mean, "n": n, "std": 0.0,
                "values": values}
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n)
    tcrit = _t_critical_95(n - 1)
    half = tcrit * se
    return {"mean": mean, "ci_half_width": float(half),
            "ci_lo": float(mean - half), "ci_hi": float(mean + half),
            "n": n, "std": std, "values": values}


def _non_overlapping(a: dict[str, float], b: dict[str, float]) -> bool:
    """True iff the two marginal 95 % CIs do not overlap."""
    return (a["ci_lo"] > b["ci_hi"]) or (b["ci_lo"] > a["ci_hi"])


# ── Probe / baseline cores ───────────────────────────────────────────────────

def _select_C_inner_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    C_grid: list[float],
    seed: int,
) -> tuple[float, dict[str, Any]]:
    """GroupKFold CV inside the training conversations to pick L2 C by mean
    balanced accuracy.  Returns the chosen C plus the score grid for audit.

    StandardScaler is fit per inner-train fold so leakage is bounded.
    """
    n_groups = int(len(set(groups_train.tolist())))
    n_splits = min(INNER_CV_SPLITS, n_groups)
    gkf = GroupKFold(n_splits=n_splits)
    scores_per_C: dict[float, list[float]] = {c: [] for c in C_grid}
    for tr_i, va_i in gkf.split(X_train, y_train, groups=groups_train):
        scaler = StandardScaler().fit(X_train[tr_i])
        Xtr = scaler.transform(X_train[tr_i])
        Xva = scaler.transform(X_train[va_i])
        for C in C_grid:
            clf = LogisticRegression(C=C, random_state=seed, **LR_KW)
            clf.fit(Xtr, y_train[tr_i])
            y_hat = clf.predict(Xva)
            scores_per_C[C].append(
                float(balanced_accuracy_score(y_train[va_i], y_hat))
            )
    mean_per_C = {C: float(np.mean(s)) for C, s in scores_per_C.items()}
    best_C = max(mean_per_C, key=mean_per_C.get)
    return best_C, {
        "C_grid": C_grid,
        "mean_balanced_acc_per_C": mean_per_C,
        "n_inner_splits": n_splits,
    }


def _fit_predict_logreg(
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, C: float, seed: int,
) -> np.ndarray:
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(C=C, random_state=seed, **LR_KW)
    clf.fit(scaler.transform(X_train), y_train)
    return clf.predict(scaler.transform(X_test))


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    return (
        float(balanced_accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


# ── Per-seed evaluation ──────────────────────────────────────────────────────

def _per_seed_eval(
    seed: int,
    features_vjepa: np.ndarray,
    features_low: np.ndarray,
    labels: np.ndarray,
    convs: np.ndarray,
    n_classes: int,
) -> dict[str, Any]:
    gss = GroupShuffleSplit(
        n_splits=1, test_size=TEST_CONVERSATIONS, random_state=seed,
    )
    train_idx, test_idx = next(gss.split(features_vjepa, labels, groups=convs))
    y_train = labels[train_idx]
    y_test = labels[test_idx]
    convs_train = convs[train_idx]
    convs_test = convs[test_idx]
    train_convs = sorted(set(convs_train.tolist()))
    test_convs = sorted(set(convs_test.tolist()))

    # (probe) V-JEPA
    Cv, audit_v = _select_C_inner_cv(
        features_vjepa[train_idx], y_train, convs_train, C_GRID, seed,
    )
    y_hat_v = _fit_predict_logreg(
        features_vjepa[train_idx], y_train,
        features_vjepa[test_idx], Cv, seed,
    )
    bacc_v, f1_v = _scores(y_test, y_hat_v)

    # (a) Majority class
    classes, counts = np.unique(y_train, return_counts=True)
    majority_class = int(classes[int(np.argmax(counts))])
    y_hat_m = np.full(y_test.shape, majority_class, dtype=y_test.dtype)
    bacc_m, f1_m = _scores(y_test, y_hat_m)

    # (b) Low-level baseline
    Cl, audit_l = _select_C_inner_cv(
        features_low[train_idx], y_train, convs_train, C_GRID, seed,
    )
    y_hat_l = _fit_predict_logreg(
        features_low[train_idx], y_train,
        features_low[test_idx], Cl, seed,
    )
    bacc_l, f1_l = _scores(y_test, y_hat_l)

    # (c) Shuffled-label control — permute labels within train only.
    rng = np.random.default_rng(seed)
    y_train_perm = rng.permutation(y_train)
    Cs, audit_s = _select_C_inner_cv(
        features_vjepa[train_idx], y_train_perm, convs_train, C_GRID, seed,
    )
    y_hat_s = _fit_predict_logreg(
        features_vjepa[train_idx], y_train_perm,
        features_vjepa[test_idx], Cs, seed,
    )
    bacc_s, f1_s = _scores(y_test, y_hat_s)

    # Strongest of (a)/(b) on this fold — define by balanced accuracy, the
    # metric the kill-criterion is written against.
    strongest_baseline_name = "lowlevel" if bacc_l >= bacc_m else "majority"
    strongest_baseline_bacc = max(bacc_l, bacc_m)

    return {
        "seed": seed,
        "train_convs": train_convs,
        "test_convs": test_convs,
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "majority_class_in_train": majority_class,
        "test_class_counts": {
            int(c): int((y_test == c).sum()) for c in range(n_classes)
        },
        "vjepa": {
            "balanced_acc": bacc_v, "macro_f1": f1_v,
            "C_selected": Cv, "inner_cv": audit_v,
        },
        "majority": {"balanced_acc": bacc_m, "macro_f1": f1_m},
        "lowlevel": {
            "balanced_acc": bacc_l, "macro_f1": f1_l,
            "C_selected": Cl, "inner_cv": audit_l,
        },
        "shuffled": {
            "balanced_acc": bacc_s, "macro_f1": f1_s,
            "C_selected": Cs, "inner_cv": audit_s,
        },
        "strongest_baseline_name": strongest_baseline_name,
        "strongest_baseline_balanced_acc": strongest_baseline_bacc,
        "paired_diff_vjepa_minus_strongest": bacc_v - strongest_baseline_bacc,
    }


# ── Data loading ─────────────────────────────────────────────────────────────

def _read_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip() or None
    p = Path.home() / ".gswm-secrets" / "hf.txt"
    if p.exists():
        return p.read_text().strip() or None
    return None


def _download_artifacts(local_root: Path, hf_token: str) -> Path:
    local_root.mkdir(parents=True, exist_ok=True)
    for name in (
        "features.npy", "labels.npy", "group_ids.npy",
        "conversation_ids.npy", "window_starts.npy", "meta.json",
        "lowlevel_features.npy", "lowlevel_meta.json",
    ):
        hf_hub_download(
            repo_id=FEATURE_REPO_ID,
            filename=f"{CONSOLIDATED_PREFIX}/{name}",
            repo_type="dataset",
            token=hf_token,
            local_dir=str(local_root),
        )
    return local_root / CONSOLIDATED_PREFIX


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-root", type=Path, default=DEFAULT_LOCAL_ROOT)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument(
        "--no-wandb", action="store_true",
        help="Skip W&B init (still writes provenance to disk).",
    )
    args = ap.parse_args()

    hf_token = _read_hf_token()
    if hf_token is None:
        print("[t2] FATAL: no HF token", file=sys.stderr)
        return 2

    print(f"[t2] downloading consolidated cache + lowlevel features …")
    cache_dir = _download_artifacts(args.local_root, hf_token)

    features = np.load(cache_dir / "features.npy")
    labels = np.load(cache_dir / "labels.npy")
    convs = np.load(cache_dir / "conversation_ids.npy")
    lowlevel = np.load(cache_dir / "lowlevel_features.npy")
    meta = json.loads((cache_dir / "meta.json").read_text())
    lowlevel_meta = json.loads((cache_dir / "lowlevel_meta.json").read_text())
    n_classes = int(meta["n_classes"])
    n_conversations = int(meta["n_distinct_conversations"])

    if features.shape[0] != lowlevel.shape[0] or features.shape[0] != labels.shape[0]:
        raise RuntimeError(
            f"shape mismatch: features {features.shape} "
            f"lowlevel {lowlevel.shape} labels {labels.shape}"
        )
    if int(convs.shape[0]) != int(features.shape[0]):
        raise RuntimeError("conversation_ids length mismatch")

    chance = 1.0 / n_classes
    print(f"[t2] N={features.shape[0]} windows  "
          f"D_vjepa={features.shape[1]}  D_lowlevel={lowlevel.shape[1]}  "
          f"n_classes={n_classes}  chance={chance:.3f}  "
          f"n_conversations={n_conversations}")

    # W&B
    run = None
    if not args.no_wandb:
        run = init_run(
            "phase0", "T2",
            config={
                "experiment": EXPERIMENT,
                "n_seeds": args.n_seeds,
                "test_conversations": TEST_CONVERSATIONS,
                "inner_cv_splits": INNER_CV_SPLITS,
                "C_grid": C_GRID,
                "max_iter": LR_MAX_ITER,
                "class_weight": "balanced",
                "n_classes": n_classes,
                "kill_thresholds": KILL,
            },
            seed=0,
        )

    # Per-seed evaluation
    per_seed: list[dict[str, Any]] = []
    for seed in range(args.n_seeds):
        rec = _per_seed_eval(
            seed, features, lowlevel, labels, convs, n_classes,
        )
        per_seed.append(rec)
        print(
            f"[t2] seed={seed}  "
            f"vjepa  bAcc={rec['vjepa']['balanced_acc']:.4f} F1={rec['vjepa']['macro_f1']:.4f} C={rec['vjepa']['C_selected']}\n"
            f"           majority bAcc={rec['majority']['balanced_acc']:.4f} F1={rec['majority']['macro_f1']:.4f}\n"
            f"           lowlevel bAcc={rec['lowlevel']['balanced_acc']:.4f} F1={rec['lowlevel']['macro_f1']:.4f} C={rec['lowlevel']['C_selected']}\n"
            f"           shuffled bAcc={rec['shuffled']['balanced_acc']:.4f} F1={rec['shuffled']['macro_f1']:.4f} C={rec['shuffled']['C_selected']}\n"
            f"           strongest={rec['strongest_baseline_name']} bAcc={rec['strongest_baseline_balanced_acc']:.4f}  "
            f"Δ(probe−strongest)={rec['paired_diff_vjepa_minus_strongest']:+.4f}"
        )
        if run is not None:
            run.log({f"seed{seed}/{k}_balanced_acc": rec[k]["balanced_acc"]
                     for k in ("vjepa", "majority", "lowlevel", "shuffled")})
            run.log({f"seed{seed}/{k}_macro_f1": rec[k]["macro_f1"]
                     for k in ("vjepa", "majority", "lowlevel", "shuffled")})
            run.log({f"seed{seed}/paired_diff": rec["paired_diff_vjepa_minus_strongest"]})

    # Aggregate
    def collect(metric: str, model: str) -> list[float]:
        return [float(s[model][metric]) for s in per_seed]

    agg: dict[str, dict[str, Any]] = {}
    for model in ("vjepa", "majority", "lowlevel", "shuffled"):
        agg[model] = {
            "balanced_acc": _mean_ci(collect("balanced_acc", model)),
            "macro_f1": _mean_ci(collect("macro_f1", model)),
        }

    paired_diffs = [float(s["paired_diff_vjepa_minus_strongest"]) for s in per_seed]
    paired_diff_stat = _mean_ci(paired_diffs)

    # "strongest of (a)/(b)" in the locked kill-criterion → the baseline with
    # higher mean balanced accuracy across seeds (single comparator so the
    # CI-overlap test is well-defined).  Also report the per-seed vote.
    per_seed_strongest_counts = {"majority": 0, "lowlevel": 0}
    for s in per_seed:
        per_seed_strongest_counts[s["strongest_baseline_name"]] += 1
    means_per_baseline = {
        "majority": agg["majority"]["balanced_acc"]["mean"],
        "lowlevel": agg["lowlevel"]["balanced_acc"]["mean"],
    }
    dominant_strongest = max(means_per_baseline, key=means_per_baseline.get)
    strongest_balanced_acc_stat = agg[dominant_strongest]["balanced_acc"]
    probe_balanced_acc_stat = agg["vjepa"]["balanced_acc"]

    # ── Kill-criterion truth values (DO NOT RENDER VERDICT) ─────────────────
    delta_pts = 100.0 * (probe_balanced_acc_stat["mean"]
                         - strongest_balanced_acc_stat["mean"])
    cond1_delta_ok = delta_pts >= KILL["delta_threshold"]
    cond1_cis_disjoint = _non_overlapping(
        probe_balanced_acc_stat, strongest_balanced_acc_stat,
    )
    cond1 = bool(cond1_delta_ok and cond1_cis_disjoint)

    majority_mean = agg["majority"]["balanced_acc"]["mean"]
    # The locked criterion is probe ≥ 1.5 × majority.  If the chosen majority
    # class never appears in the test fold, majority bAcc is 0 and the test
    # is trivially satisfied — flag this in the record so the architect can
    # weigh it; do NOT gate cond2 on majority>0.
    cond2 = bool(
        probe_balanced_acc_stat["mean"]
        >= KILL["majority_multiplier"] * majority_mean
    )

    shuffled_mean = agg["shuffled"]["balanced_acc"]["mean"]
    shuffled_ci = agg["shuffled"]["balanced_acc"]
    cond3_within_tol = abs(shuffled_mean - chance) <= KILL["shuffled_chance_tolerance"]
    cond3_ci_overlaps_chance = (shuffled_ci["ci_lo"] <= chance <= shuffled_ci["ci_hi"])
    cond3 = bool(cond3_within_tol and cond3_ci_overlaps_chance)

    truth = {
        "cond1_probe_beats_strongest_by_10pts_with_disjoint_CIs": {
            "value": cond1,
            "delta_pts": float(delta_pts),
            "delta_threshold_pts": KILL["delta_threshold"],
            "delta_ok": bool(cond1_delta_ok),
            "cis_disjoint": bool(cond1_cis_disjoint),
            "probe_ci": probe_balanced_acc_stat,
            "strongest_baseline_selection_rule": (
                "argmax(mean balanced_accuracy across seeds) over {majority, lowlevel}"
            ),
            "strongest_baseline_used": dominant_strongest,
            "strongest_baseline_means": means_per_baseline,
            "strongest_ci": strongest_balanced_acc_stat,
            "per_seed_strongest_baseline_choice": per_seed_strongest_counts,
        },
        "cond2_probe_ge_1p5x_majority": {
            "value": cond2,
            "probe_mean": probe_balanced_acc_stat["mean"],
            "majority_mean": majority_mean,
            "threshold": KILL["majority_multiplier"] * majority_mean,
            "note_trivially_satisfied_if_majority_zero": bool(majority_mean == 0.0),
        },
        "cond3_shuffled_at_chance": {
            "value": cond3,
            "shuffled_mean": shuffled_mean,
            "shuffled_ci": shuffled_ci,
            "chance": chance,
            "tolerance": KILL["shuffled_chance_tolerance"],
            "within_tolerance": bool(cond3_within_tol),
            "ci_overlaps_chance": bool(cond3_ci_overlaps_chance),
        },
        "all_conditions_true": bool(cond1 and cond2 and cond3),
    }

    # ── Power diagnostic (mentioned-as-diagnostic, not part of kill rule) ──
    power_diagnostic = {
        "purpose": (
            "Whether the data could resolve a 10-point gap. "
            "Does NOT replace the pre-registered marginal-CI test in cond1."
        ),
        "probe_balanced_acc_ci_half_width": probe_balanced_acc_stat["ci_half_width"],
        "strongest_baseline_used": dominant_strongest,
        "strongest_baseline_balanced_acc_ci_half_width":
            strongest_balanced_acc_stat["ci_half_width"],
        "paired_diff_vjepa_minus_strongest_balanced_acc": paired_diff_stat,
        "paired_diff_per_seed": paired_diffs,
    }

    # ── Provenance record ───────────────────────────────────────────────────
    t2_record = {
        "task": "T2_probe",
        "phase": "phase0",
        "status": "DONE",
        "verdict": "PENDING_ARCHITECT",  # we compute conditions, not the verdict
        "experiment": EXPERIMENT,
        "feature_repo": FEATURE_REPO_ID,
        "feature_artifacts": [
            f"{CONSOLIDATED_PREFIX}/features.npy",
            f"{CONSOLIDATED_PREFIX}/labels.npy",
            f"{CONSOLIDATED_PREFIX}/group_ids.npy",
            f"{CONSOLIDATED_PREFIX}/conversation_ids.npy",
            f"{CONSOLIDATED_PREFIX}/window_starts.npy",
            f"{CONSOLIDATED_PREFIX}/meta.json",
            f"{CONSOLIDATED_PREFIX}/lowlevel_features.npy",
            f"{CONSOLIDATED_PREFIX}/lowlevel_meta.json",
        ],
        "n_windows": int(features.shape[0]),
        "n_classes": n_classes,
        "n_conversations": n_conversations,
        "vjepa_feature_dim": int(features.shape[1]),
        "lowlevel_feature_dim": int(lowlevel.shape[1]),
        "chance_balanced_acc": chance,
        "class_distribution": [int((labels == c).sum()) for c in range(n_classes)],
        "protocol": {
            "split": (
                "GroupShuffleSplit on conversation_ids "
                "(NOT group_ids — dyadic-leakage-safe)"
            ),
            "n_seeds": args.n_seeds,
            "test_conversations": TEST_CONVERSATIONS,
            "train_conversations": n_conversations - TEST_CONVERSATIONS,
            "inner_cv": (
                f"GroupKFold(n_splits={INNER_CV_SPLITS}) over the train "
                f"conversations; pick L2 C maximising mean balanced acc"
            ),
            "C_grid": C_GRID,
            "probe": "L2 LogisticRegression(class_weight='balanced') on V-JEPA features",
            "baseline_a": "majority class (per-seed, from train)",
            "baseline_b": "L2 LogisticRegression(class_weight='balanced') on lowlevel features",
            "baseline_c": "L2 LogisticRegression on V-JEPA features with train labels permuted",
            "paired": "all four models evaluated on the same test fold per seed",
            "scaler": "StandardScaler fit per (train fold | inner-train fold)",
            "metric_primary": "balanced_accuracy",
            "metric_secondary": "macro_f1",
            "ci_method": "Student-t, df = n_seeds - 1",
        },
        "kill_criterion_thresholds": KILL,
        "kill_criterion_conditions": truth,
        "power_diagnostic": power_diagnostic,
        "aggregate": agg,
        "per_seed": per_seed,
        "lowlevel_meta_summary": {
            "feature_dim": lowlevel_meta["feature_dim"],
            "feature_spec": lowlevel_meta["feature_spec"],
            "shards_streamed": lowlevel_meta["shards_streamed"],
            "sessions_matched": lowlevel_meta["sessions_matched"],
        },
        "env": {
            "git_sha": _git_sha(),
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "utc": datetime.datetime.utcnow().isoformat(),
    }

    write_provenance("phase0", t2_record, task="T2_probe")
    print("[t2] wrote provenance under experiments/phase0/provenance.json :: tasks.T2_probe")

    if run is not None:
        # Mirror the headline numbers + truth values to W&B summary.
        run.summary.update({
            "vjepa_balanced_acc_mean": probe_balanced_acc_stat["mean"],
            "vjepa_balanced_acc_ci_half": probe_balanced_acc_stat["ci_half_width"],
            "lowlevel_balanced_acc_mean": agg["lowlevel"]["balanced_acc"]["mean"],
            "majority_balanced_acc_mean": agg["majority"]["balanced_acc"]["mean"],
            "shuffled_balanced_acc_mean": agg["shuffled"]["balanced_acc"]["mean"],
            "strongest_baseline_used": dominant_strongest,
            "delta_pts_probe_minus_strongest": float(delta_pts),
            "paired_diff_mean": paired_diff_stat["mean"],
            "paired_diff_ci_half": paired_diff_stat["ci_half_width"],
            "cond1": cond1,
            "cond2": cond2,
            "cond3": cond3,
            "all_conditions_true": bool(cond1 and cond2 and cond3),
            "verdict": "PENDING_ARCHITECT",
        })
        run.finish()

    # ── Console summary (numbers only — no verdict) ─────────────────────────
    print()
    print("=" * 80)
    print(f"T2 results across {args.n_seeds} seeds  (mean ± 95 % CI half-width)")
    print("-" * 80)
    for model in ("vjepa", "majority", "lowlevel", "shuffled"):
        bacc = agg[model]["balanced_acc"]
        f1 = agg[model]["macro_f1"]
        print(f"  {model:9s}  bAcc = {bacc['mean']:.4f} ± {bacc['ci_half_width']:.4f}   "
              f"macro-F1 = {f1['mean']:.4f} ± {f1['ci_half_width']:.4f}")
    print("-" * 80)
    print(f"  strongest baseline (means across seeds): {means_per_baseline}  "
          f"→ {dominant_strongest}")
    print(f"  strongest baseline (per-seed paired choice): {per_seed_strongest_counts}")
    print(f"  Δ probe − {dominant_strongest} (means)  = {delta_pts:+.2f} pts")
    print(f"  paired Δ (probe − strongest, per seed): "
          f"mean = {paired_diff_stat['mean']:+.4f}  "
          f"95 % CI half-width = {paired_diff_stat['ci_half_width']:.4f}")
    print("-" * 80)
    print("kill-criterion conditions (computed; verdict deferred to architect):")
    print(f"  cond1  Δ ≥ 10 pts AND non-overlapping CIs  : {cond1}")
    print(f"          delta_pts          = {delta_pts:+.2f}")
    print(f"          probe CI           = [{probe_balanced_acc_stat['ci_lo']:.4f}, "
          f"{probe_balanced_acc_stat['ci_hi']:.4f}]")
    print(f"          strongest CI       = [{strongest_balanced_acc_stat['ci_lo']:.4f}, "
          f"{strongest_balanced_acc_stat['ci_hi']:.4f}]  ({dominant_strongest})")
    print(f"  cond2  probe ≥ 1.5× majority               : {cond2}")
    print(f"          probe mean         = {probe_balanced_acc_stat['mean']:.4f}")
    print(f"          1.5× majority      = {KILL['majority_multiplier'] * majority_mean:.4f}")
    print(f"  cond3  shuffled at chance                  : {cond3}")
    print(f"          shuffled mean      = {shuffled_mean:.4f} "
          f"(CI [{shuffled_ci['ci_lo']:.4f}, {shuffled_ci['ci_hi']:.4f}])")
    print(f"          chance             = {chance:.4f}")
    print("=" * 80)
    print("STOP — verdict deferred to architect.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
