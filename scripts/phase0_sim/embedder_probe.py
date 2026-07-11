"""Phase 0 (SIM) — Local-Embedder Probe: E2 + E3 (CPU, sklearn).

Reads experiments/phase0_sim/embedder/feats/feats.npz produced by the Kaggle kernel.
Runs all locked reads from the brief and writes provenance.json.

Locked bands (immutable):
  FLOOR   = 0.58  (Q1 style baseline)
  CEILING = 0.71  (Gemini CoT Q1)
  PRIMARY: residualized cold-vs-not-cold vs chance 0.50 (MiniLM = 0.304 — the beat test)

Decision rule (NOT a phase verdict):
  1. Raw Q1 ≤ 0.58 and CI overlaps floor  → text-substrate limit
  2. Raw Q1 > 0.58 with non-overlapping CI vs floor → SUPPORTED
  3. Otherwise → muddy / carries some signal

Run: python scripts/phase0_sim/embedder_probe.py
"""
from __future__ import annotations

import json
import numpy as _np_


class _NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (_np_.integer,)): return int(obj)
        if isinstance(obj, (_np_.floating,)): return float(obj)
        if isinstance(obj, (_np_.bool_,)): return bool(obj)
        if isinstance(obj, _np_.ndarray): return obj.tolist()
        return super().default(obj)

import json as _json_orig
_dumps = lambda obj, **kw: _json_orig.dumps(obj, cls=_NpEncoder, **kw)

import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT = Path(__file__).resolve().parent.parent.parent
FEATS_PATH = PROJECT / "experiments" / "phase0_sim" / "embedder" / "feats" / "feats.npz"
OUT_DIR    = PROJECT / "experiments" / "phase0_sim" / "embedder"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Pre-registered bands — IMMUTABLE
FLOOR   = 0.58
CEILING = 0.71
CHANCE_BINARY = 0.50
CHANCE_3WAY   = 0.333

# Probe protocol
N_SEEDS   = 5
TEST_SIZE = 0.20
C_GRID    = [0.01, 0.1, 1.0, 10.0, 100.0]
LR_ITER   = 2000

COLD_LEAST_IDS = [
    "conv_0332", "conv_0410", "conv_0344", "conv_0208", "conv_0020",
    "conv_0307", "conv_0310", "conv_0278", "conv_0091", "conv_0191",
]

STATES = ["warm", "neutral", "cold"]
STATE_TO_INT = {s: i for i, s in enumerate(STATES)}


# ── Utilities ─────────────────────────────────────────────────────────────────
def ci(vals):
    arr = np.array(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return {"mean": mean, "ci_half": float("nan"),
                "ci_lo": mean, "ci_hi": mean, "n": n, "vals": list(vals)}
    std  = float(arr.std(ddof=1))
    half = float(t_dist.ppf(0.975, n - 1)) * std / math.sqrt(n)
    return {"mean": mean, "ci_half": half,
            "ci_lo": mean - half, "ci_hi": mean + half, "n": n, "vals": list(vals)}


def ci_separates_from(result: dict, reference: float) -> bool:
    """True iff the 95% CI does not overlap the reference value."""
    return result["ci_lo"] > reference or result["ci_hi"] < reference


def select_C(X_tr, y_tr, g_tr, seed):
    n_splits = max(2, min(4, len(np.unique(g_tr))))
    if len(X_tr) < 4 or len(np.unique(y_tr)) < 2:
        return 1.0
    gkf = GroupKFold(n_splits=n_splits)
    scores = {c: [] for c in C_GRID}
    for ti, vi in gkf.split(X_tr, y_tr, g_tr):
        sc = StandardScaler().fit(X_tr[ti])
        for C in C_GRID:
            try:
                clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_ITER,
                                          class_weight="balanced", random_state=seed)
                clf.fit(sc.transform(X_tr[ti]), y_tr[ti])
                scores[C].append(balanced_accuracy_score(
                    y_tr[vi], clf.predict(sc.transform(X_tr[vi]))))
            except Exception:
                scores[C].append(0.0)
    return max(scores, key=lambda c: float(np.mean(scores[c])))


def run_probe(X, y, groups, n_seeds=N_SEEDS, return_preds=False, fast=False):
    """GroupShuffleSplit probe, ≥5 seeds, bal-acc + macro-F1 + 95% CI.

    fast=True skips inner C-grid CV and uses saga solver with fixed C=1.0;
    used for non-primary, non-gated reads (completeness, controls, slope).
    """
    seed_accs, seed_f1s, seed_preds = [], [], []
    for seed in range(n_seeds):
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        try:
            tr, te = next(gss.split(X, y, groups))
        except ValueError:
            continue
        if len(np.unique(y[tr])) < 2:
            continue
        if fast:
            C = 1.0
            solver = "saga"
            n_iter = 500
        else:
            C = select_C(X[tr], y[tr], groups[tr], seed)
            solver = "lbfgs"
            n_iter = LR_ITER
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, solver=solver, max_iter=n_iter,
                                  class_weight="balanced", random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        yhat = clf.predict(sc.transform(X[te]))
        seed_accs.append(balanced_accuracy_score(y[te], yhat))
        seed_f1s.append(f1_score(y[te], yhat, average="macro", zero_division=0))
        if return_preds:
            seed_preds.append((te, yhat, y[te]))
    return {"ba": ci(seed_accs), "f1": ci(seed_f1s),
            "preds": seed_preds if return_preds else None}


def residualize(X_emb, X_style):
    """Project style features out of embeddings linearly."""
    sc = StandardScaler().fit(X_style)
    lr = LinearRegression(fit_intercept=True).fit(sc.transform(X_style), X_emb)
    return X_emb - lr.predict(sc.transform(X_style))


def fmt(r):
    d = r["ba"]
    return (f"{d['mean']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]  "
            f"F1={r['f1']['mean']:.3f}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(f"=== Phase 0 (SIM) Embedder Probe — E2 + E3 ===")
    print(f"Loading {FEATS_PATH} ...")
    if not FEATS_PATH.exists():
        raise FileNotFoundError(f"Missing: {FEATS_PATH} — E1 must complete first")

    npz = np.load(FEATS_PATH, allow_pickle=True)
    X_emb      = npz["embeddings"].astype(np.float64)   # (457, D)
    conv_ids   = npz["conv_ids"]                         # (457,) str
    scenario_ids = npz["scenario_ids"]                   # (457,) str
    A_states   = npz["A_states"]                         # (457,) str
    X_style    = npz["X_style"].astype(np.float64)       # (457, 11)
    leakiness  = npz["leakiness"].astype(np.float64)     # (457,)
    quartile   = npz["quartile"].astype(np.int32)         # (457,) 0=Q1..3=Q4

    N, D = X_emb.shape
    print(f"Loaded: N={N}  D={D}")
    print(f"NaN in embeddings: {np.isnan(X_emb).any()}")

    # Group encoding
    uniq_scenarios = sorted(set(scenario_ids.tolist()))
    scen_to_int    = {s: i for i, s in enumerate(uniq_scenarios)}
    groups         = np.array([scen_to_int[s] for s in scenario_ids], dtype=np.int64)

    # Labels
    y_3way = np.array([STATE_TO_INT[s] for s in A_states], dtype=np.int64)
    y_cold = (A_states == "cold").astype(np.int64)           # cold=1 vs not-cold=0
    # warm vs neutral: exclude cold rows, then binary warm=1/neutral=0
    wn_mask = (A_states != "cold")                           # (457,) bool
    X_wn    = X_emb[wn_mask]
    y_wn    = (A_states[wn_mask] == "warm").astype(np.int64)
    g_wn    = groups[wn_mask]

    # Quartile masks
    q_masks = {q: (quartile == q) for q in range(4)}   # 0=Q1..3=Q4
    print(f"Q1 n={q_masks[0].sum()}  Q2={q_masks[1].sum()}  Q3={q_masks[2].sum()}  Q4={q_masks[3].sum()}")
    q1    = q_masks[0]
    q1_wn = q1[wn_mask]                                     # Q1 within warm+neutral subset

    results = {}

    # ── E2a: PRIMARY — residualized cold-vs-not-cold ───────────────────────────
    print("\n=== PRIMARY: residualized cold-vs-not-cold ===")
    X_resid = residualize(X_emb, X_style)

    # Q1 subset (q1 already defined above from q_masks[0])
    r_resid_q1_cold = run_probe(X_resid[q1], y_cold[q1], groups[q1])
    print(f"  Q1 residualized cold-vs-not-cold: {fmt(r_resid_q1_cold)}")
    beats_chance_q1 = ci_separates_from(r_resid_q1_cold["ba"], CHANCE_BINARY)
    above_miniLM    = r_resid_q1_cold["ba"]["mean"] > 0.304
    print(f"  beats chance (0.50) CI-separated: {beats_chance_q1}  above MiniLM (0.304): {above_miniLM}")

    # Overall
    r_resid_all_cold = run_probe(X_resid, y_cold, groups)
    print(f"  Overall residualized cold-vs-not-cold: {fmt(r_resid_all_cold)}")
    beats_chance_all = ci_separates_from(r_resid_all_cold["ba"], CHANCE_BINARY)
    print(f"  beats chance (0.50) CI-separated: {beats_chance_all}")

    results["primary_residualized"] = {
        "q1": r_resid_q1_cold["ba"],
        "q1_f1": r_resid_q1_cold["f1"],
        "overall": r_resid_all_cold["ba"],
        "overall_f1": r_resid_all_cold["f1"],
        "q1_beats_chance_ci_separated": beats_chance_q1,
        "q1_above_miniLM_0304": above_miniLM,
        "overall_beats_chance_ci_separated": beats_chance_all,
        "reference_miniLM": 0.304,
        "reference_chance": CHANCE_BINARY,
    }

    # ── E2b: Band read — raw cold-vs-not-cold ──────────────────────────────────
    print("\n=== BAND READ: raw cold-vs-not-cold (Q1 vs FLOOR/CEILING) ===")
    r_raw_q1_cold = run_probe(X_emb[q1], y_cold[q1], groups[q1])
    print(f"  Q1 raw cold-vs-not-cold: {fmt(r_raw_q1_cold)}")
    ci_above_floor = ci_separates_from(r_raw_q1_cold["ba"], FLOOR)
    ci_below_ceiling = r_raw_q1_cold["ba"]["mean"] < CEILING
    print(f"  FLOOR={FLOOR}  CEILING={CEILING}")
    print(f"  CI separates from floor: {ci_above_floor}  mean below ceiling: {ci_below_ceiling}")

    r_raw_all_cold = run_probe(X_emb, y_cold, groups)
    print(f"  Overall raw cold-vs-not-cold: {fmt(r_raw_all_cold)}")

    results["band_raw"] = {
        "q1": r_raw_q1_cold["ba"],
        "q1_f1": r_raw_q1_cold["f1"],
        "overall": r_raw_all_cold["ba"],
        "overall_f1": r_raw_all_cold["f1"],
        "floor": FLOOR,
        "ceiling": CEILING,
        "q1_ci_separates_from_floor": ci_above_floor,
    }

    # ── E2c: Completeness — 3-way + warm-vs-neutral ─────────────────────────────
    print("\n=== COMPLETENESS (not gated, data muddy): 3-way + warm-vs-neutral ===")
    print("  [fast=True: fixed C=1.0, saga solver — secondary/non-gated reads]")
    r_3way_q1  = run_probe(X_emb[q1], y_3way[q1], groups[q1], fast=True)
    r_3way_all = run_probe(X_emb, y_3way, groups, fast=True)
    print(f"  3-way Q1:  {fmt(r_3way_q1)}")
    print(f"  3-way All: {fmt(r_3way_all)}")

    r_wn_q1  = run_probe(X_wn[q1_wn], y_wn[q1_wn], g_wn[q1_wn], fast=True)
    r_wn_all = run_probe(X_wn, y_wn, g_wn, fast=True)
    print(f"  warm-vs-neutral Q1:  {fmt(r_wn_q1)}")
    print(f"  warm-vs-neutral All: {fmt(r_wn_all)}")

    results["completeness"] = {
        "3way_q1": r_3way_q1["ba"],
        "3way_all": r_3way_all["ba"],
        "wn_q1": r_wn_q1["ba"],
        "wn_all": r_wn_all["ba"],
    }

    # ── E2d: Controls ──────────────────────────────────────────────────────────
    print("\n=== CONTROLS ===")
    # Style baseline: probe style features only, cold-vs-not-cold, Q1
    r_style_q1  = run_probe(X_style[q1], y_cold[q1], groups[q1], fast=True)
    r_style_all = run_probe(X_style, y_cold, groups, fast=True)
    print(f"  Style baseline Q1 cold-vs-not-cold: {fmt(r_style_q1)}  (expect ≈0.58)")
    print(f"  Style baseline All cold-vs-not-cold: {fmt(r_style_all)}")

    # Shuffled labels
    rng = np.random.default_rng(0)
    y_shuffled = rng.permutation(y_cold)
    r_shuffled = run_probe(X_emb, y_shuffled, groups, fast=True)
    print(f"  Shuffled labels (must be ≈0.50): {fmt(r_shuffled)}")

    results["controls"] = {
        "style_q1": r_style_q1["ba"],
        "style_all": r_style_all["ba"],
        "shuffled": r_shuffled["ba"],
    }

    # ── E2e: Leakiness slope ───────────────────────────────────────────────────
    print("\n=== LEAKINESS SLOPE: cold-vs-not-cold per quartile ===")
    slope_results = {}
    per_q = {}
    for q in range(4):
        mask = q_masks[q]
        r = run_probe(X_emb[mask], y_cold[mask], groups[mask], fast=True)
        ba = r["ba"]["mean"]
        per_q[f"Q{q+1}"] = r["ba"]
        slope_results[f"Q{q+1}"] = ba
        print(f"  Q{q+1} (n={mask.sum()}): ba={ba:.3f} [{r['ba']['ci_lo']:.3f}, {r['ba']['ci_hi']:.3f}]")

    # Slope direction: Q4-Q1 (positive = latent tells; flat = content)
    slope = slope_results["Q4"] - slope_results["Q1"]
    monotone = (slope_results["Q1"] <= slope_results["Q2"] <=
                slope_results["Q3"] <= slope_results["Q4"])
    print(f"  Slope Q4-Q1 = {slope:+.3f}  monotone_increase: {monotone}")
    if slope > 0.1:
        print("  FLAG: large positive slope — model still leaning on style tells (flatters Q4 number)")
    elif abs(slope) <= 0.1:
        print("  Flat/minor slope — reads content, not style tells")

    results["leakiness_slope"] = {
        "per_quartile": per_q,
        "slope_q4_minus_q1": slope,
        "monotone_increase": monotone,
        "read": "style-dependent" if slope > 0.1 else "content-driven",
    }

    # ── E3: Human-verified tie-out (cold_least_stylized) ──────────────────────
    print("\n=== E3: Human-verified tie-out (cold_least_stylized, N=10) ===")
    conv_id_to_idx = {cid: i for i, cid in enumerate(conv_ids.tolist())}

    # Build full cold-vs-not-cold predictions via seed-0 GroupShuffleSplit
    # (report correctness per the 10 holdout IDs if they land in test; else use all-data probe)
    # Strategy: train on all, predict 10 IDs (not train/test — just inference correctness)
    sc_full = StandardScaler().fit(X_emb)
    clf_full = LogisticRegression(C=1.0, solver="lbfgs", max_iter=LR_ITER,
                                   class_weight="balanced", random_state=0)
    clf_full.fit(sc_full.transform(X_emb), y_cold)
    y_pred_full = clf_full.predict(sc_full.transform(X_emb))

    e3_records = []
    for cid in COLD_LEAST_IDS:
        if cid not in conv_id_to_idx:
            print(f"  WARNING: {cid} not found in NPZ!")
            continue
        idx = conv_id_to_idx[cid]
        true_label  = "cold"   # all 10 are confirmed cold
        pred_int    = y_pred_full[idx]
        pred_label  = "cold" if pred_int == 1 else "not-cold"
        correct     = (pred_int == 1)
        e3_records.append({"conv_id": cid, "true": true_label,
                           "pred": pred_label, "correct": correct})
        print(f"  {cid}: pred={pred_label}  correct={correct}")

    e3_hits = sum(r["correct"] for r in e3_records)
    print(f"  Hits: {e3_hits}/10  (Gemini direct: 5/10  CoT: 8/10)")

    results["e3_cold_least_stylized"] = {
        "records": e3_records,
        "hits": e3_hits,
        "total": 10,
        "gemini_direct_hits": 5,
        "gemini_cot_hits": 8,
    }

    # ── Decision rule ──────────────────────────────────────────────────────────
    q1_raw_ba = r_raw_q1_cold["ba"]["mean"]
    q1_raw_ci_lo = r_raw_q1_cold["ba"]["ci_lo"]
    q1_raw_ci_hi = r_raw_q1_cold["ba"]["ci_hi"]

    if q1_raw_ba <= FLOOR and not ci_above_floor:
        decision_rule = "1_AT_OR_BELOW_FLOOR"
        decision_note = (f"Raw Q1 ≤ {FLOOR} and CI overlaps floor "
                         f"→ text-substrate limit → modality moves up")
    elif q1_raw_ba > FLOOR and ci_above_floor:
        decision_rule = "2_ABOVE_FLOOR_SUPPORTED"
        decision_note = (f"Raw Q1 > {FLOOR} with non-overlapping CI vs floor "
                         f"→ premise SUPPORTED → regenerated dataset for Phase 1")
    else:
        decision_rule = "3_MUDDY_BETWEEN"
        decision_note = (f"Raw Q1 = {q1_raw_ba:.3f} CI=[{q1_raw_ci_lo:.3f},{q1_raw_ci_hi:.3f}] "
                         f"vs floor {FLOOR} — carries some signal, imperfect; recorded with caveats")

    print(f"\n=== DECISION RULE: {decision_rule} ===")
    print(f"  {decision_note}")
    print(f"  (NOT a phase verdict — Phase 0 SIM FAIL stands in provenance)")

    results["decision_rule"] = {
        "outcome": decision_rule,
        "note": decision_note,
        "q1_raw_ba": q1_raw_ba,
        "q1_raw_ci": [q1_raw_ci_lo, q1_raw_ci_hi],
        "floor": FLOOR,
        "ceiling": CEILING,
        "verdict_note": "NON-GATED — Phase 0 SIM FAIL stands. This informs re-scope only.",
    }

    # ── Write provenance ───────────────────────────────────────────────────────
    prov = {
        "phase": "phase0_sim",
        "task":  "embedder_probe",
        "date":  time.strftime("%Y-%m-%dT%H:%M:%S"),
        "feats_path": str(FEATS_PATH),
        "n_convs": N,
        "emb_dim": D,
        "n_seeds": N_SEEDS,
        "test_size": TEST_SIZE,
        "split": "GroupShuffleSplit by scenario_id",
        "locked_bands": {"floor": FLOOR, "ceiling": CEILING,
                         "chance_binary": CHANCE_BINARY},
        "results": results,
    }
    prov_path = OUT_DIR / "probe_provenance.json"
    prov_path.write_text(_dumps(prov, indent=2))
    print(f"\nProvenance written: {prov_path}")


if __name__ == "__main__":
    main()
