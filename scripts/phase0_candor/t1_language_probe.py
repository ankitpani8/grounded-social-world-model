"""T1 · Language-only probe (Phase 0 CANDOR kill-test).

Transcripts → frozen sentence embeddings (per-speaker, mean-pooled) →
L2 probe on first- AND second-order targets, with ALL FOUR BASELINES,
speaker-grouped split (Union-Find on speaker graph), ≥5 seeds, 95% CIs.
Evaluates the second-order discriminator on the divergence set.

Probe dataset structure (one row per speaker-perspective):
  focus_speaker's you_like_me  ← second-order TARGET (primary probe target)
  partner's i_like_you         ← ground truth first-order (for baseline c)
  divergence                   ← |partner.i_like_you − focus.you_like_me|
  group                        ← speaker connected-component (split key)
  X = [emb_A ‖ emb_B]          ← language probe features
  X_lowlevel = [word_cnt_A, word_cnt_B, n_turns, avg_len]  ← baseline b
  X_firstorder = [partner_i_like_you]                       ← baseline c

Four baselines (all reported; c is the discriminating one):
  (a) Majority class (or mean for regression) — constant predictor
  (b) Low-level control: probe on non-social features
  (c) First-order-readout null: predict you_like_me from partner's i_like_you
      — the NO-ToM baseline. Must be beaten on the divergence set.
  (d) Shuffled-label control — must collapse to chance

Verdict: NOT rendered here.  Conditions computed; architect renders verdict.

Run (real data):
    PYTHONPATH=. python scripts/phase0_candor/t1_language_probe.py \\
        --assembly experiments/phase0_candor/assembly.parquet

Run (fixture smoke-test):
    PYTHONPATH=. python scripts/phase0_candor/t1_language_probe.py --fixture
"""
from __future__ import annotations

import argparse
import datetime
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gswm.data.candor_loader import (
    FIRST_ORDER_FIELDS,
    SECOND_ORDER_FIELDS,
    SURVEY_FIELDS,
    build_speaker_groups,
    load_corpus,
)
from gswm.tracking import write_provenance

PHASE = "phase0_candor"
TASK  = "T1_language_probe"

# ── Protocol constants (speaker-grouped, ≥5 seeds) ───────────────────────────
N_SEEDS          = 5
TEST_SIZE        = 0.20          # fraction of speaker-groups → test
INNER_CV_SPLITS  = 4             # GroupKFold for inner C selection
C_GRID           = [0.01, 0.1, 1.0, 10.0, 100.0]
LR_MAX_ITER      = 2000
DEFAULT_EMB_MODEL = "all-MiniLM-L6-v2"  # ~22 MB, CPU-fast


# ── Statistical helpers ───────────────────────────────────────────────────────

def _t_crit_95(df: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except Exception:
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
                 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
        return table.get(df, 1.96)


def _ci(values: list[float]) -> dict[str, Any]:
    arr = np.array(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean())
    if n < 2:
        return {"mean": mean, "ci_half": float("nan"),
                "ci_lo": mean, "ci_hi": mean, "n": n, "values": values}
    std  = float(arr.std(ddof=1))
    half = _t_crit_95(n - 1) * std / math.sqrt(n)
    return {"mean": mean, "ci_half": float(half),
            "ci_lo": float(mean - half), "ci_hi": float(mean + half),
            "n": n, "std": std, "values": values}


def _non_overlapping(a: dict, b: dict) -> bool:
    return (a["ci_lo"] > b["ci_hi"]) or (b["ci_lo"] > a["ci_hi"])


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    """Encode texts with sentence_transformers or fall back to random vectors.

    Pass model_name='__random__' for fixture tests that should not download
    a model.  Dimension is fixed at 384 to match all-MiniLM-L6-v2.
    """
    if model_name == "__random__":
        rng = np.random.default_rng(0)
        return rng.standard_normal((len(texts), 384)).astype(np.float32)

    from sentence_transformers import SentenceTransformer  # type: ignore[import]
    model = SentenceTransformer(model_name)
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


# ── Probe dataset construction ────────────────────────────────────────────────

def _word_count(text: str) -> int:
    return len(text.split()) if text else 0


def build_probe_dataset(
    assembly_df: pd.DataFrame,
    emb_A: np.ndarray,     # shape (N_convos, D)
    emb_B: np.ndarray,     # shape (N_convos, D)
    speaker_groups: dict[str, int],
    discretize: bool,
    div_threshold: float,
) -> dict[str, Any]:
    """Build the (X, y, groups, divergence, meta) probe dataset.

    Expands each conversation into TWO speaker-perspective rows:
      row 0: focus=speaker_A, target=A.you_like_me, partner_fo=B.i_like_you
      row 1: focus=speaker_B, target=B.you_like_me, partner_fo=A.i_like_you

    Returns a dict with all arrays needed for the probe and baselines.
    """
    n = len(assembly_df)
    X_lang      = np.concatenate([emb_A, emb_B], axis=1)  # (N, 2D)

    targets_raw:     list[float | None] = []
    partner_fo_raw:  list[float | None] = []
    divergence_vals: list[float]        = []
    groups:          list[int]          = []
    convo_ids:       list[str]          = []

    # Low-level features per conversation-perspective
    ll_rows: list[list[float]] = []

    # X_lang is per-conversation → duplicate each row for two perspectives
    X_lang_long: list[np.ndarray] = []

    for i, row in assembly_df.iterrows():
        cid = str(row["convo_id"])
        g   = speaker_groups.get(cid, i)

        # per-conversation low-level features
        wc_A  = _word_count(str(row.get("A_transcript") or ""))
        wc_B  = _word_count(str(row.get("B_transcript") or ""))
        n_t_A = str(row.get("A_transcript") or "").count(".")
        n_t_B = str(row.get("B_transcript") or "").count(".")
        avg_l = (wc_A + wc_B) / max(n_t_A + n_t_B, 1)

        for perspective, (tgt_col, fo_col, div_col) in [
            ("A", ("A_you_like_me", "B_i_like_you", "divergence_A")),
            ("B", ("B_you_like_me", "A_i_like_you", "divergence_B")),
        ]:
            tgt = row.get(tgt_col)
            fo  = row.get(fo_col)
            div = row.get(div_col)

            targets_raw.append(float(tgt) if tgt is not None else None)
            partner_fo_raw.append(float(fo) if fo is not None else None)
            divergence_vals.append(float(div) if div is not None else 0.0)
            groups.append(g)
            convo_ids.append(cid)
            ll_rows.append([float(wc_A), float(wc_B), float(n_t_A + n_t_B), avg_l])
            conv_idx = list(assembly_df.index).index(i)
            X_lang_long.append(X_lang[conv_idx])

    X_lang_arr = np.stack(X_lang_long, axis=0)                 # (2N, 2D)
    X_lowlevel = np.array(ll_rows, dtype=np.float32)            # (2N, 4)
    groups_arr = np.array(groups, dtype=np.int64)

    # Handle missing targets
    target_arr = np.array(
        [t if t is not None else float("nan") for t in targets_raw],
        dtype=np.float64,
    )
    fo_arr = np.array(
        [f if f is not None else float("nan") for f in partner_fo_raw],
        dtype=np.float64,
    )
    div_arr = np.array(divergence_vals, dtype=np.float64)

    # Mask rows where target or first-order is missing
    valid_mask = np.isfinite(target_arr) & np.isfinite(fo_arr)

    # Discretize if needed
    if discretize:
        valid_targets = target_arr[valid_mask]
        valid_fo      = fo_arr[valid_mask]
        # Fit qcut bins on all valid targets
        labels_t, bins_t = pd.qcut(
            valid_targets, q=3, labels=[0, 1, 2], retbins=True, duplicates="drop"
        )
        labels_fo, bins_fo = pd.qcut(
            valid_fo, q=3, labels=[0, 1, 2], retbins=True, duplicates="drop"
        )
        y_full  = np.full(len(target_arr), -1, dtype=np.int64)
        fo_full = np.full(len(fo_arr),     -1, dtype=np.int64)
        y_full[valid_mask]  = np.array(labels_t, dtype=np.int64)
        fo_full[valid_mask] = np.array(labels_fo, dtype=np.int64)
        y_valid_mask  = (y_full >= 0)
        fo_valid_mask = (fo_full >= 0)
        combined_mask = y_valid_mask & fo_valid_mask
        metric = "balanced_accuracy"
    else:
        y_full        = target_arr
        fo_full       = fo_arr
        combined_mask = valid_mask
        metric = "r2"

    divergence_set_mask = (div_arr >= div_threshold) & combined_mask

    return {
        "X_lang":       X_lang_arr,
        "X_lowlevel":   X_lowlevel,
        "y":            y_full,
        "fo":           fo_full,
        "groups":       groups_arr,
        "divergence":   div_arr,
        "convo_ids":    convo_ids,
        "valid_mask":   combined_mask,
        "div_set_mask": divergence_set_mask,
        "n_div_set":    int(divergence_set_mask.sum()),
        "metric":       metric,
        "discretize":   discretize,
    }


# ── Probe core ────────────────────────────────────────────────────────────────

def _select_C(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
               seed: int, discretize: bool) -> tuple[float, dict]:
    n_groups = len(np.unique(g_tr))
    n_splits = max(2, min(INNER_CV_SPLITS, n_groups))
    if n_splits < 2 or len(X_tr) < 4:
        return C_GRID[len(C_GRID) // 2], {"note": "too few samples for inner CV"}

    gkf = GroupKFold(n_splits=n_splits)
    scores: dict[float, list[float]] = {c: [] for c in C_GRID}
    for tr_i, va_i in gkf.split(X_tr, y_tr, groups=g_tr):
        scaler = StandardScaler().fit(X_tr[tr_i])
        Xtr = scaler.transform(X_tr[tr_i])
        Xva = scaler.transform(X_tr[va_i])
        for C in C_GRID:
            if discretize:
                clf = LogisticRegression(
                    C=C, solver="lbfgs", max_iter=LR_MAX_ITER,
                    class_weight="balanced", random_state=seed,
                )
                try:
                    clf.fit(Xtr, y_tr[tr_i])
                    sc = balanced_accuracy_score(y_tr[va_i], clf.predict(Xva))
                except Exception:
                    sc = 0.0
            else:
                reg = Ridge(alpha=1.0 / max(C, 1e-6))
                reg.fit(Xtr, y_tr[tr_i])
                sc = float(r2_score(y_tr[va_i], reg.predict(Xva)))
            scores[C].append(sc)
    means = {C: float(np.mean(s)) for C, s in scores.items()}
    best_C = max(means, key=means.get)
    return best_C, {"C_grid": C_GRID, "mean_score_per_C": means, "n_inner_splits": n_splits}


def _fit_predict(X_tr: np.ndarray, y_tr: np.ndarray,
                 X_te: np.ndarray, C: float, seed: int,
                 discretize: bool) -> np.ndarray:
    scaler = StandardScaler().fit(X_tr)
    Xtr = scaler.transform(X_tr)
    Xte = scaler.transform(X_te)
    if discretize:
        clf = LogisticRegression(
            C=C, solver="lbfgs", max_iter=LR_MAX_ITER,
            class_weight="balanced", random_state=seed,
        )
        clf.fit(Xtr, y_tr)
        return clf.predict(Xte)
    else:
        reg = Ridge(alpha=1.0 / max(C, 1e-6))
        reg.fit(Xtr, y_tr)
        return reg.predict(Xte)


def _score(y_true: np.ndarray, y_pred: np.ndarray, discretize: bool) -> dict[str, float]:
    if len(y_true) == 0:
        return {"primary": float("nan"), "note": "empty set"}
    if discretize:
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
    else:
        return {
            "r2":  float(r2_score(y_true, y_pred)),
            "mse": float(np.mean((y_true - y_pred) ** 2)),
        }


def _primary_metric(score_dict: dict, discretize: bool) -> float:
    return score_dict.get("balanced_accuracy" if discretize else "r2", float("nan"))


# ── Per-seed evaluation ───────────────────────────────────────────────────────

def _per_seed_eval(
    seed: int,
    data: dict[str, Any],
) -> dict[str, Any]:
    mask    = data["valid_mask"]
    X_lang  = data["X_lang"][mask]
    X_ll    = data["X_lowlevel"][mask]
    y       = data["y"][mask]
    fo      = data["fo"][mask]       # partner first-order (baseline c feature)
    groups  = data["groups"][mask]
    div     = data["divergence"][mask]
    div_set = data["div_set_mask"][mask]
    disc    = data["discretize"]

    if len(X_lang) < 4:
        return {"seed": seed, "error": "too few valid samples"}

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    try:
        tr_idx, te_idx = next(gss.split(X_lang, y, groups=groups))
    except ValueError as e:
        return {"seed": seed, "error": f"split failed: {e}"}

    X_tr, X_te   = X_lang[tr_idx],  X_lang[te_idx]
    Xll_tr, Xll_te = X_ll[tr_idx], X_ll[te_idx]
    y_tr, y_te   = y[tr_idx],      y[te_idx]
    fo_tr, fo_te = fo[tr_idx],     fo[te_idx]
    g_tr         = groups[tr_idx]
    div_te       = div[te_idx]
    div_set_te   = div_set[te_idx]

    n_div = int(div_set_te.sum())

    # ── (probe) language ──────────────────────────────────────────────────────
    C_probe, audit_probe = _select_C(X_tr, y_tr, g_tr, seed, disc)
    y_hat_probe          = _fit_predict(X_tr, y_tr, X_te, C_probe, seed, disc)
    probe_full    = _score(y_te, y_hat_probe, disc)
    probe_div     = _score(y_te[div_set_te], y_hat_probe[div_set_te], disc) \
                    if n_div > 0 else {"note": "no divergence-set samples in test fold"}

    # ── (a) majority / mean ───────────────────────────────────────────────────
    if disc:
        classes, counts = np.unique(y_tr, return_counts=True)
        maj = int(classes[np.argmax(counts)])
        y_hat_a = np.full(y_te.shape, maj, dtype=y_te.dtype)
    else:
        mean_tr = float(y_tr.mean())
        y_hat_a = np.full(y_te.shape, mean_tr)
    a_full = _score(y_te, y_hat_a, disc)
    a_div  = _score(y_te[div_set_te], y_hat_a[div_set_te], disc) if n_div > 0 else {}

    # ── (b) low-level control ─────────────────────────────────────────────────
    C_b, audit_b = _select_C(Xll_tr, y_tr, g_tr, seed, disc)
    y_hat_b      = _fit_predict(Xll_tr, y_tr, Xll_te, C_b, seed, disc)
    b_full  = _score(y_te, y_hat_b, disc)
    b_div   = _score(y_te[div_set_te], y_hat_b[div_set_te], disc) if n_div > 0 else {}

    # ── (c) first-order-readout null ─────────────────────────────────────────
    # Feature: partner's i_like_you (the no-ToM oracle)
    X_fo_tr = fo_tr.reshape(-1, 1)
    X_fo_te = fo_te.reshape(-1, 1)
    C_c, audit_c = _select_C(X_fo_tr, y_tr, g_tr, seed, disc)
    y_hat_c      = _fit_predict(X_fo_tr, y_tr, X_fo_te, C_c, seed, disc)
    c_full  = _score(y_te, y_hat_c, disc)
    c_div   = _score(y_te[div_set_te], y_hat_c[div_set_te], disc) if n_div > 0 else {}

    # ── (d) shuffled-label control ────────────────────────────────────────────
    rng_d     = np.random.default_rng(seed)
    y_tr_perm = rng_d.permutation(y_tr)
    C_d, audit_d = _select_C(X_tr, y_tr_perm, g_tr, seed, disc)
    y_hat_d      = _fit_predict(X_tr, y_tr_perm, X_te, C_d, seed, disc)
    d_full  = _score(y_te, y_hat_d, disc)
    d_div   = _score(y_te[div_set_te], y_hat_d[div_set_te], disc) if n_div > 0 else {}

    # Leakage check: speakers in train and test must not overlap
    g_tr_set = set(groups[tr_idx].tolist())
    g_te_set = set(groups[te_idx].tolist())
    speaker_leakage = bool(g_tr_set & g_te_set)

    return {
        "seed": seed,
        "n_train": int(len(tr_idx)),
        "n_test":  int(len(te_idx)),
        "n_groups_train": int(len(np.unique(groups[tr_idx]))),
        "n_groups_test":  int(len(np.unique(groups[te_idx]))),
        "n_div_set_in_test": n_div,
        "speaker_leakage_detected": speaker_leakage,
        "probe":   {"full": probe_full, "divergence_set": probe_div,
                    "C": C_probe, "inner_cv": audit_probe},
        "baseline_a_majority":    {"full": a_full, "divergence_set": a_div},
        "baseline_b_lowlevel":    {"full": b_full, "divergence_set": b_div,
                                   "C": C_b, "inner_cv": audit_b},
        "baseline_c_firstorder":  {"full": c_full, "divergence_set": c_div,
                                   "C": C_c, "inner_cv": audit_c},
        "baseline_d_shuffled":    {"full": d_full, "divergence_set": d_div,
                                   "C": C_d, "inner_cv": audit_d},
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assembly", type=Path,
                    default=PROJECT_ROOT / "experiments" / PHASE / "assembly.parquet",
                    help="Assembly table from T0")
    ap.add_argument("--fixture", action="store_true",
                    help="Build assembly from synthetic fixture instead of parquet")
    ap.add_argument("--embed-model", default=DEFAULT_EMB_MODEL,
                    help=f"Sentence-transformers model (default: {DEFAULT_EMB_MODEL}); "
                         "pass '__random__' for fixture smoke-test without download")
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--target", default="you_like_me",
                    choices=["you_like_me", "you_are_funny", "you_are_polite"],
                    help="Primary second-order target to probe")
    ap.add_argument("--div-threshold-abs", type=float, default=None,
                    help="Absolute Likert-gap threshold for divergence-set membership "
                         "(e.g. 2 → |diff|≥2).  Mutually exclusive with "
                         "--div-threshold-quantile.")
    ap.add_argument("--div-threshold-quantile", type=float, default=None,
                    help="Quantile of the pooled per-perspective divergence distribution "
                         "(e.g. 0.50 → median).  Mutually exclusive with "
                         "--div-threshold-abs.")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    # ── Threshold preflight (before expensive embedding) ─────────────────────
    if (not args.fixture
            and args.div_threshold_abs is None
            and args.div_threshold_quantile is None):
        print(
            "[T1] FATAL: on a real run, --div-threshold-abs or "
            "--div-threshold-quantile is required.  Inspect the T0 "
            "distribution report, choose an explicit threshold, and log "
            "the justification in provenance before running T1.",
            file=sys.stderr,
        )
        return 2

    # ── Load assembly ─────────────────────────────────────────────────────────
    if args.fixture:
        print("[T1] Using synthetic fixture")
        from tests.fixtures.candor_synthetic import make_synthetic_corpus  # type: ignore
        corpus, _ = make_synthetic_corpus()
        assembly_df = load_corpus(corpus)
    else:
        if not args.assembly.exists():
            print(f"[T1] FATAL: assembly parquet not found at {args.assembly}. "
                  "Run t0_assembly.py first.", file=sys.stderr)
            return 2
        assembly_df = pd.read_parquet(args.assembly)

    print(f"[T1] Assembly: {len(assembly_df)} conversations")

    # ── Decide discretize vs regression using primary target ──────────────────
    primary_col = f"A_{args.target}"
    s = assembly_df[primary_col].dropna() if primary_col in assembly_df.columns else pd.Series()
    if not s.empty:
        try:
            labels, _ = pd.qcut(s, q=3, labels=[0, 1, 2], retbins=True, duplicates="drop")
            min_frac  = float(labels.value_counts().min() / len(s))
            discretize = (len(labels.unique()) == 3 and min_frac >= 0.15)
        except Exception:
            discretize = False
    else:
        discretize = False
    print(f"[T1] Target={args.target}  discretize={discretize}")

    # ── Embed transcripts ─────────────────────────────────────────────────────
    print(f"[T1] Embedding transcripts with {args.embed_model} …")
    A_texts = assembly_df["A_transcript"].fillna("").tolist()
    B_texts = assembly_df["B_transcript"].fillna("").tolist()
    emb_A = embed_texts(A_texts, args.embed_model)
    emb_B = embed_texts(B_texts, args.embed_model)
    print(f"[T1] Embeddings: A={emb_A.shape}  B={emb_B.shape}")

    # ── Speaker groups ────────────────────────────────────────────────────────
    speaker_groups = build_speaker_groups(assembly_df)
    n_groups = len(set(speaker_groups.values()))
    print(f"[T1] Speaker groups: {n_groups}")

    # ── Divergence threshold (pooled per-perspective) ────────────────────────
    # Membership uses divergence_A for A-rows and divergence_B for B-rows;
    # threshold must come from the same per-perspective pool, not max_divergence
    # (which is systematically higher and sets an inflated bar).
    div_pool_vals: list[float] = []
    if "divergence_A" in assembly_df.columns:
        div_pool_vals.extend(assembly_df["divergence_A"].dropna().tolist())
    if "divergence_B" in assembly_df.columns:
        div_pool_vals.extend(assembly_df["divergence_B"].dropna().tolist())
    div_pool_arr = np.array(div_pool_vals, dtype=np.float64)

    if args.div_threshold_abs is not None and args.div_threshold_quantile is not None:
        print("[T1] FATAL: --div-threshold-abs and --div-threshold-quantile are "
              "mutually exclusive", file=sys.stderr)
        return 2

    if args.div_threshold_abs is not None:
        div_threshold        = float(args.div_threshold_abs)
        div_threshold_method = f"absolute:{div_threshold}"
    elif args.div_threshold_quantile is not None:
        if len(div_pool_arr) == 0:
            print("[T1] FATAL: no divergence data — cannot apply quantile threshold",
                  file=sys.stderr)
            return 2
        div_threshold        = float(np.quantile(div_pool_arr, args.div_threshold_quantile))
        div_threshold_method = (
            f"quantile:{args.div_threshold_quantile}→{div_threshold:.3f}"
        )
    else:
        # Fixture only: median fallback — scores are meaningless by design.
        # Real runs hard-error at preflight (above) before reaching this branch.
        div_threshold = float(np.quantile(div_pool_arr, 0.50)) if len(div_pool_arr) > 0 else 0.0
        div_threshold_method = f"median_fallback:{div_threshold:.3f}"
        print(
            f"[T1] WARNING: no --div-threshold-abs/--div-threshold-quantile specified. "
            f"Using median of pooled per-perspective divergence ({div_threshold:.3f}) "
            "as fallback (fixture run — scores are meaningless by design)."
        )
    print(f"[T1] Divergence threshold: {div_threshold:.3f}  method={div_threshold_method}")

    # ── Build probe dataset ───────────────────────────────────────────────────
    data = build_probe_dataset(
        assembly_df, emb_A, emb_B, speaker_groups, discretize, div_threshold,
    )
    n_valid  = int(data["valid_mask"].sum())
    n_div    = data["n_div_set"]
    print(f"[T1] Probe instances: {2 * len(assembly_df)} total, "
          f"{n_valid} valid, {n_div} in divergence set")

    if n_valid < 4:
        print("[T1] FATAL: fewer than 4 valid probe instances — cannot run probe",
              file=sys.stderr)
        return 2

    # ── Per-seed evaluation ───────────────────────────────────────────────────
    per_seed: list[dict] = []
    for seed in range(args.n_seeds):
        rec = _per_seed_eval(seed, data)
        per_seed.append(rec)
        if "error" in rec:
            print(f"[T1] seed={seed}  ERROR: {rec['error']}")
            continue
        probe_prim = _primary_metric(rec["probe"]["full"], discretize)
        c_prim     = _primary_metric(rec["baseline_c_firstorder"]["full"], discretize)
        probe_div_prim = _primary_metric(rec["probe"]["divergence_set"], discretize) \
                         if rec["n_div_set_in_test"] > 0 else float("nan")
        c_div_prim = _primary_metric(rec["baseline_c_firstorder"]["divergence_set"], discretize) \
                     if rec["n_div_set_in_test"] > 0 else float("nan")
        leak = "LEAKAGE" if rec["speaker_leakage_detected"] else "ok"
        print(
            f"[T1] seed={seed}  "
            f"probe={probe_prim:.3f}  c_null={c_prim:.3f}  "
            f"probe_div={probe_div_prim:.3f}  c_null_div={c_div_prim:.3f}  "
            f"div_n={rec['n_div_set_in_test']}  split={leak}"
        )

    # Leakage assertion across all seeds
    any_leakage = any(s.get("speaker_leakage_detected", False) for s in per_seed)
    assert not any_leakage, "BUG: speaker leakage detected in grouped split"

    # ── Aggregate across seeds ────────────────────────────────────────────────
    def _collect(model: str, scope: str, key: str) -> list[float]:
        return [
            _primary_metric(s[model][scope], discretize)
            for s in per_seed
            if "error" not in s and s.get(f"n_div_set_in_test", 1) > 0
        ]

    def _collect_full(model: str, key: str) -> list[float]:
        return [
            _primary_metric(s[model]["full"], discretize)
            for s in per_seed if "error" not in s
        ]

    agg_full: dict[str, dict] = {
        model: _ci(_collect_full(model, "primary"))
        for model in (
            "probe",
            "baseline_a_majority",
            "baseline_b_lowlevel",
            "baseline_c_firstorder",
            "baseline_d_shuffled",
        )
    }

    div_seeds_ok = [s for s in per_seed
                    if "error" not in s and s.get("n_div_set_in_test", 0) > 0]
    agg_div: dict[str, dict] = {}
    if div_seeds_ok:
        for model in ("probe", "baseline_c_firstorder"):
            vals = [
                _primary_metric(s[model]["divergence_set"], discretize)
                for s in div_seeds_ok
            ]
            agg_div[model] = _ci(vals)

    # ── Kill-criterion conditions (computed; no verdict rendered) ─────────────
    metric_label = "balanced_accuracy" if discretize else "r2"

    strongest_ab = max(
        agg_full.get("baseline_a_majority", {"mean": float("-inf")}),
        agg_full.get("baseline_b_lowlevel",  {"mean": float("-inf")}),
        key=lambda d: d["mean"],
    )
    probe_ci = agg_full.get("probe", {})
    cond1    = bool(_non_overlapping(probe_ci, strongest_ab)) if probe_ci and strongest_ab else False

    cond2 = False
    if agg_div:
        probe_div_ci = agg_div.get("probe", {})
        c_div_ci     = agg_div.get("baseline_c_firstorder", {})
        cond2 = bool(_non_overlapping(probe_div_ci, c_div_ci)) \
                if probe_div_ci and c_div_ci else False

    d_ci   = agg_full.get("baseline_d_shuffled", {})
    cond3  = bool(d_ci.get("ci_hi", 1.0) < 0.6) if discretize else \
             bool(d_ci.get("ci_hi", 1.0) < 0.1)

    # ── Verdict resolver ──────────────────────────────────────────────────────
    if args.fixture:
        verdict = "INDETERMINATE — fixture"
        verdict_note = "Random data; scores are meaningless by design — no real verdict."
    elif cond1 and cond2 and cond3:
        verdict = "GRADUATE"
        verdict_note = "All three kill-criterion conditions met."
    elif cond1 and cond3 and not cond2:
        verdict = "FLOOR-ONLY"
        verdict_note = (
            "Floor and sanity pass; second-order signal absent on divergence set. "
            "Affect-not-belief finding — reassess where belief enters."
        )
    elif not cond1:
        verdict = "FAIL"
        verdict_note = "Floor condition failed — multimodal premise in question."
    else:
        verdict = "INDETERMINATE"
        verdict_note = "Sanity check (d) failed — possible pipeline leakage; do not interpret."

    # ── Console summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"T1 · Language probe  ({args.n_seeds} seeds, target={args.target})")
    print(f"     metric={metric_label}  discretize={discretize}")
    print("-" * 80)
    print("FULL TEST SET:")
    for label, key in [
        ("  probe      ", "probe"),
        ("  (a) major  ", "baseline_a_majority"),
        ("  (b) lowlvl ", "baseline_b_lowlevel"),
        ("  (c) 1st-ord", "baseline_c_firstorder"),
        ("  (d) shuffld", "baseline_d_shuffled"),
    ]:
        ci = agg_full.get(key, {})
        if ci:
            print(f"{label}  {metric_label}={ci.get('mean', float('nan')):.4f} "
                  f"± {ci.get('ci_half', float('nan')):.4f}  "
                  f"[{ci.get('ci_lo', float('nan')):.4f}, "
                  f"{ci.get('ci_hi', float('nan')):.4f}]")
    print("-" * 80)
    print("DIVERGENCE SET:")
    for label, key in [
        ("  probe      ", "probe"),
        ("  (c) 1st-ord", "baseline_c_firstorder"),
    ]:
        ci = agg_div.get(key, {})
        if ci:
            print(f"{label}  {metric_label}={ci.get('mean', float('nan')):.4f} "
                  f"± {ci.get('ci_half', float('nan')):.4f}")
        else:
            print(f"{label}  (no divergence-set folds with data)")
    print("-" * 80)
    print("Kill-criterion conditions:")
    print(f"  cond1 (floor: probe > strongest of a/b, non-overlapping CIs): {cond1}")
    print(f"  cond2 (test:  probe > c on divergence set, non-overlapping CIs): {cond2}")
    print(f"  cond3 (shuffled at chance): {cond3}")
    print("-" * 80)
    print(f"VERDICT: {verdict}")
    if args.fixture:
        print("(fixture run — verdict is always INDETERMINATE; scores are meaningless by design)")

    # ── Provenance update ─────────────────────────────────────────────────────
    prov = {
        "task":        TASK,
        "phase":       PHASE,
        "status":      "DONE",
        "embed_model": args.embed_model,
        "target":      args.target,
        "n_seeds":     args.n_seeds,
        "metric":      metric_label,
        "discretize":  discretize,
        "n_conversations":  len(assembly_df),
        "n_probe_instances": n_valid,
        "n_divergence_set":      n_div,
        "div_threshold":         div_threshold,
        "div_threshold_method":  div_threshold_method,
        "n_speaker_groups":      n_groups,
        "split": {
            "type":      "GroupShuffleSplit on speaker connected-component groups",
            "test_size": TEST_SIZE,
            "n_seeds":   args.n_seeds,
        },
        "aggregate_full":       agg_full,
        "aggregate_divergence": agg_div,
        "baseline_c_note": (
            "Baseline (c) is reality-privileged: its sole feature is the partner's "
            "actual i_like_you (ground-truth first-order belief).  Beating it on the "
            "divergence set — conversations where the partner's self-report and the "
            "speaker's you_like_me estimate diverge — is conservative evidence of "
            "belief-specific (ToM) signal in the probe beyond mere affective reflection."
        ),
        "kill_criterion_conditions": {
            "cond1_probe_beats_strongest_ab_non_overlapping": cond1,
            "cond2_probe_beats_c_on_divergence_non_overlapping": cond2,
            "cond3_shuffled_at_chance": cond3,
        },
        "verdict": verdict,
        "verdict_note": verdict_note,
        "per_seed":    per_seed,
        "env": {
            "python":   sys.version,
            "platform": platform.platform(),
            "numpy":    np.__version__,
        },
        "utc": datetime.datetime.utcnow().isoformat(),
    }

    write_provenance(PHASE, prov, task=TASK)
    print(f"\n[T1] Provenance updated → experiments/{PHASE}/provenance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
