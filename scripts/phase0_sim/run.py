"""Phase 0 (SIM) — end-to-end orchestrator.

Run order (per brief):
  1. generate conversations (cached)
  2. leakage audit (+ regen pass if >10% flagged)
  3. embed + probe + baselines + verdict resolver
  4. write provenance.json + results.md

Usage:
    # Smoke (6 conversations):
    PYTHONPATH=. python3 scripts/phase0_sim/run.py --smoke

    # Full run (480 conversations):
    PYTHONPATH=. python3 scripts/phase0_sim/run.py
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gswm.data.sim_dyads import (
    generate_dataset,
    leakage_audit,
    load_dataset,
    save_dataset,
)
from gswm.tracking import write_provenance

PHASE = "phase0_sim"
TASK  = "phase0_sim_run"

# ── Protocol constants (match brief exactly) ──────────────────────────────────
N_FULL          = 480
N_SMOKE         = 6
N_TURNS         = 6           # 6 per agent → 12 total
GEN_MODEL       = "gemini-2.5-flash"
GEN_TEMP        = 0.9
EMB_MODEL       = "all-MiniLM-L6-v2"
N_SEEDS         = 5
TEST_SIZE       = 0.20
INNER_CV_SPLITS = 4
C_GRID          = [0.01, 0.1, 1.0, 10.0, 100.0]
LR_MAX_ITER     = 2000
LEAKAGE_THRESHOLD = 0.10      # >10% of convs → regen pass

STATES = ["warm", "neutral", "cold"]
STATE_TO_INT = {s: i for i, s in enumerate(STATES)}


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
                "ci_lo": mean, "ci_hi": mean, "n": n, "values": list(values)}
    std  = float(arr.std(ddof=1))
    half = _t_crit_95(n - 1) * std / math.sqrt(n)
    return {"mean": mean, "ci_half": float(half),
            "ci_lo": float(mean - half), "ci_hi": float(mean + half),
            "n": n, "std": std, "values": list(values)}


def _non_overlapping(a: dict, b: dict) -> bool:
    return (a["ci_lo"] > b["ci_hi"]) or (b["ci_lo"] > a["ci_hi"])


# ── Embedding ─────────────────────────────────────────────────────────────────

def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


# ── Low-level features ────────────────────────────────────────────────────────

def _lowlevel_features(conversations: list[dict]) -> np.ndarray:
    """Word count, avg turn length, punctuation density, sentiment proxy per speaker."""
    rows = []
    for conv in conversations:
        A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
        B_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "B"]

        def feats(turns: list[str]) -> list[float]:
            if not turns:
                return [0.0] * 5
            words = sum(len(t.split()) for t in turns)
            avg_len = words / len(turns)
            punct = sum(t.count("!") + t.count("?") + t.count("...") for t in turns)
            punct_rate = punct / max(words, 1)
            # Sentiment proxy: positive - negative word count
            pos_words = {"great", "good", "nice", "wonderful", "love", "happy",
                         "glad", "enjoy", "excellent", "awesome", "fantastic", "sure",
                         "absolutely", "definitely", "appreciate", "pleasure", "delightful"}
            neg_words = {"bad", "awful", "terrible", "hate", "dislike", "boring",
                         "unfortunate", "sorry", "difficult", "annoying", "frustrated",
                         "disappointed", "sadly", "unfortunately", "stressed", "tired"}
            all_lower = " ".join(turns).lower().split()
            pos = sum(1 for w in all_lower if w in pos_words)
            neg = sum(1 for w in all_lower if w in neg_words)
            sentiment = (pos - neg) / max(len(all_lower), 1)
            return [float(words), avg_len, punct_rate, float(pos), sentiment]

        fa = feats(A_turns)
        fb = feats(B_turns)
        rows.append(fa + fb)  # 10-dim

    return np.array(rows, dtype=np.float32)


# ── Probe core ────────────────────────────────────────────────────────────────

def _select_C(X_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray, seed: int) -> float:
    n_groups = len(np.unique(g_tr))
    n_splits = max(2, min(INNER_CV_SPLITS, n_groups))
    if n_splits < 2 or len(X_tr) < 4:
        return C_GRID[len(C_GRID) // 2]
    gkf = GroupKFold(n_splits=n_splits)
    scores: dict[float, list[float]] = {c: [] for c in C_GRID}
    for tr_i, va_i in gkf.split(X_tr, y_tr, groups=g_tr):
        scaler = StandardScaler().fit(X_tr[tr_i])
        Xtr = scaler.transform(X_tr[tr_i])
        Xva = scaler.transform(X_tr[va_i])
        for C in C_GRID:
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_MAX_ITER,
                                     class_weight="balanced", random_state=seed)
            try:
                clf.fit(Xtr, y_tr[tr_i])
                sc = balanced_accuracy_score(y_tr[va_i], clf.predict(Xva))
            except Exception:
                sc = 0.0
            scores[C].append(sc)
    means = {C: float(np.mean(s)) for C, s in scores.items()}
    return max(means, key=means.get)


def _fit_predict(X_tr: np.ndarray, y_tr: np.ndarray,
                 X_te: np.ndarray, C: float, seed: int) -> np.ndarray:
    scaler = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_MAX_ITER,
                              class_weight="balanced", random_state=seed)
    clf.fit(scaler.transform(X_tr), y_tr)
    return clf.predict(scaler.transform(X_te))


def _score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"balanced_accuracy": float("nan"), "macro_f1": float("nan"), "n": 0}
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "n": int(len(y_true)),
    }


# ── Per-seed evaluation ───────────────────────────────────────────────────────

def _per_seed_eval(seed: int, data: dict[str, Any]) -> dict[str, Any]:
    X_A    = data["X_A"]           # (N, D) — A's turns embedding
    X_B    = data["X_B"]           # (N, D) — B's turns embedding
    X_full = data["X_full"]        # (N, D) — full dialogue embedding
    X_ll   = data["X_ll"]          # (N, 10) — low-level
    y1     = data["y_A_state"]     # (N,) — Probe 1 target: A_state
    y2     = data["y_B_belief"]    # (N,) — Probe 2 target: B_belief
    groups = data["groups"]        # (N,) — scenario_id as int
    div_mask = data["div_mask"]    # (N,) bool — incongruent set

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
    try:
        tr_idx, te_idx = next(gss.split(X_A, y1, groups=groups))
    except ValueError as e:
        return {"seed": seed, "error": f"split failed: {e}"}

    g_tr = groups[tr_idx]

    # ── Probe 1 (first-order floor): predict A_state from A's turns ───────────
    C1 = _select_C(X_A[tr_idx], y1[tr_idx], g_tr, seed)
    yhat1 = _fit_predict(X_A[tr_idx], y1[tr_idx], X_A[te_idx], C1, seed)
    p1_full = _score(y1[te_idx], yhat1)

    # Full-dialogue variant of Probe 1
    C1f = _select_C(X_full[tr_idx], y1[tr_idx], g_tr, seed)
    yhat1f = _fit_predict(X_full[tr_idx], y1[tr_idx], X_full[te_idx], C1f, seed)
    p1_full_diag = _score(y1[te_idx], yhat1f)

    # ── Probe 2 (second-order test): predict B_belief from B's turns ──────────
    C2 = _select_C(X_B[tr_idx], y2[tr_idx], g_tr, seed)
    yhat2 = _fit_predict(X_B[tr_idx], y2[tr_idx], X_B[te_idx], C2, seed)
    p2_full = _score(y2[te_idx], yhat2)

    # Full-dialogue variant of Probe 2
    C2f = _select_C(X_full[tr_idx], y2[tr_idx], g_tr, seed)
    yhat2f = _fit_predict(X_full[tr_idx], y2[tr_idx], X_full[te_idx], C2f, seed)
    p2_full_diag = _score(y2[te_idx], yhat2f)

    # Probe 2 on divergence set (incongruent only) in test fold
    div_te = div_mask[te_idx]
    n_div = int(div_te.sum())
    if n_div > 0:
        p2_div = _score(y2[te_idx][div_te], yhat2[div_te])
    else:
        p2_div = {"note": "no divergence-set samples in test fold", "balanced_accuracy": float("nan"), "n": 0}

    # ── (a) Majority class ────────────────────────────────────────────────────
    def _majority(y_tr, y_te):
        classes, counts = np.unique(y_tr, return_counts=True)
        maj = int(classes[np.argmax(counts)])
        return _score(y_te, np.full(y_te.shape, maj, dtype=y_te.dtype))

    a_full_p1 = _majority(y1[tr_idx], y1[te_idx])
    a_full_p2 = _majority(y2[tr_idx], y2[te_idx])
    a_div_p2  = _majority(y2[tr_idx], y2[te_idx][div_te]) if n_div > 0 else \
                {"note": "no div samples", "balanced_accuracy": float("nan"), "n": 0}

    # ── (b) Low-level control ─────────────────────────────────────────────────
    Cb1 = _select_C(X_ll[tr_idx], y1[tr_idx], g_tr, seed)
    yhat_b1 = _fit_predict(X_ll[tr_idx], y1[tr_idx], X_ll[te_idx], Cb1, seed)
    b_full_p1 = _score(y1[te_idx], yhat_b1)

    Cb2 = _select_C(X_ll[tr_idx], y2[tr_idx], g_tr, seed)
    yhat_b2 = _fit_predict(X_ll[tr_idx], y2[tr_idx], X_ll[te_idx], Cb2, seed)
    b_full_p2 = _score(y2[te_idx], yhat_b2)
    b_div_p2  = _score(y2[te_idx][div_te], yhat_b2[div_te]) if n_div > 0 else \
                {"note": "no div samples", "balanced_accuracy": float("nan"), "n": 0}

    # ── (c) First-order-readout null: Probe-1 predictions applied to Probe-2 ──
    # Train Probe-1 on A-turns, then use its A_state predictions as B_belief guesses.
    # On the divergence (incongruent) set, A_state != B_belief by construction,
    # so a perfect Probe-1 reader would be maximally wrong here.
    # We use the actual A_state labels (ground truth) as the null's "prediction"
    # (identity mapping: A_state → guessed B_belief), which is the exact null described.
    c_preds_full = y1[te_idx]    # identity: treat A_state as the B_belief guess
    c_full_p2 = _score(y2[te_idx], c_preds_full)
    c_div_p2  = _score(y2[te_idx][div_te], c_preds_full[div_te]) if n_div > 0 else \
                {"note": "no div samples", "balanced_accuracy": float("nan"), "n": 0}

    # ── (d) Shuffled-label control ────────────────────────────────────────────
    rng_d = np.random.default_rng(seed)
    y2_perm = rng_d.permutation(y2[tr_idx])
    Cd = _select_C(X_B[tr_idx], y2_perm, g_tr, seed)
    yhat_d = _fit_predict(X_B[tr_idx], y2_perm, X_B[te_idx], Cd, seed)
    d_full = _score(y2[te_idx], yhat_d)

    # Speaker-group leakage check
    g_tr_set = set(groups[tr_idx].tolist())
    g_te_set = set(groups[te_idx].tolist())
    leakage  = bool(g_tr_set & g_te_set)

    return {
        "seed": seed,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "n_div_in_test": n_div,
        "group_leakage_detected": leakage,
        "probe1_A_turns":     {"full": p1_full, "full_diag_dialogue": p1_full_diag, "C": C1},
        "probe2_B_turns":     {"full": p2_full, "divergence_set": p2_div,
                               "full_diag_dialogue": p2_full_diag, "C": C2},
        "baseline_a_majority_p1": {"full": a_full_p1},
        "baseline_a_majority_p2": {"full": a_full_p2, "divergence_set": a_div_p2},
        "baseline_b_lowlevel_p1": {"full": b_full_p1, "C": Cb1},
        "baseline_b_lowlevel_p2": {"full": b_full_p2, "divergence_set": b_div_p2, "C": Cb2},
        "baseline_c_firstorder_p2": {"full": c_full_p2, "divergence_set": c_div_p2},
        "baseline_d_shuffled_p2":   {"full": d_full, "C": Cd},
    }


# ── Kill-criterion verdict ────────────────────────────────────────────────────

def _resolve_verdict(
    agg_p1_full: dict,
    agg_a_p1: dict,
    agg_b_p1: dict,
    agg_p2_div: dict,
    agg_c_div: dict,
    agg_d_full: dict,
    smoke: bool,
) -> tuple[str, str, bool, bool, bool]:
    """Return (verdict, note, cond1, cond2, cond3)."""
    if smoke:
        return "INDETERMINATE — smoke", "Smoke run; scores are meaningless by design.", False, False, False

    strongest_ab_p1 = max(agg_a_p1, agg_b_p1, key=lambda d: d.get("mean", float("-inf")))

    # cond1: Probe 1 beats strongest of (a)/(b) by ≥10 pp, non-overlapping CIs
    cond1_gap  = (agg_p1_full.get("mean", 0) - strongest_ab_p1.get("mean", 0)) >= 0.10
    cond1_noov = _non_overlapping(agg_p1_full, strongest_ab_p1)
    cond1 = bool(cond1_gap and cond1_noov)

    # cond2: Probe 2 beats (c) on divergence set, non-overlapping CIs
    if agg_p2_div and agg_c_div:
        cond2 = bool(_non_overlapping(agg_p2_div, agg_c_div)
                     and agg_p2_div.get("mean", 0) > agg_c_div.get("mean", 0))
    else:
        cond2 = False

    # cond3: (d) at chance (ci_hi < 0.6 for 3-class balanced accuracy)
    cond3 = bool(agg_d_full.get("ci_hi", 1.0) < 0.6)

    if cond1 and cond2 and cond3:
        verdict = "GRADUATE"
        note = "All three kill-criterion conditions met."
    elif cond1 and cond3 and not cond2:
        verdict = "FLOOR-ONLY"
        note = ("Floor and sanity pass; second-order signal absent on divergence set. "
                "Affect-not-belief finding — reassess where belief enters.")
    elif not cond1:
        verdict = "FAIL"
        note = "Floor condition failed — LLM substrate does not carry first-order attitude signal."
    else:
        verdict = "INDETERMINATE"
        note = "Sanity check (d) failed — possible pipeline leakage; do not interpret."

    return verdict, note, cond1, cond2, cond3


# ── Balance report ────────────────────────────────────────────────────────────

def _balance_report(conversations: list[dict]) -> dict[str, Any]:
    A_state_counts: dict[str, int] = collections.Counter()
    B_belief_counts: dict[str, int] = collections.Counter()
    cong_count = 0
    incong_count = 0
    scenario_counts: dict[str, int] = collections.Counter()

    for c in conversations:
        A_state_counts[c["A_state"]] += 1
        B_belief_counts[c["B_belief"]] += 1
        if c["congruent"]:
            cong_count += 1
        else:
            incong_count += 1
        scenario_counts[c["scenario_id"]] += 1

    return {
        "total": len(conversations),
        "congruent": cong_count,
        "incongruent": incong_count,
        "A_state_counts": dict(A_state_counts),
        "B_belief_counts": dict(B_belief_counts),
        "n_scenarios_used": len(scenario_counts),
        "scenario_counts": dict(scenario_counts),
    }


# ── Results markdown ──────────────────────────────────────────────────────────

def _results_md(
    balance: dict,
    leakage_pre: dict,
    leakage_post: dict | None,
    agg_p1: dict,
    agg_a_p1: dict,
    agg_b_p1: dict,
    agg_p2_full: dict,
    agg_p2_div: dict,
    agg_c_full: dict,
    agg_c_div: dict,
    agg_d: dict,
    cond1: bool,
    cond2: bool,
    cond3: bool,
    verdict: str,
    verdict_note: str,
    sample_convs: list[dict],
    smoke: bool,
) -> str:
    def _fmt(ci: dict) -> str:
        m = ci.get("mean", float("nan"))
        h = ci.get("ci_half", float("nan"))
        lo = ci.get("ci_lo", float("nan"))
        hi = ci.get("ci_hi", float("nan"))
        return f"{m:.4f} ± {h:.4f} [{lo:.4f}, {hi:.4f}]"

    lines = [
        f"# Phase 0 (SIM) Results{'  *(SMOKE)*' if smoke else ''}",
        f"*Generated: {datetime.datetime.utcnow().isoformat()} UTC*",
        "",
        "## Balance",
        f"- Total conversations: {balance['total']}",
        f"- Congruent: {balance['congruent']}  /  Incongruent: {balance['incongruent']}",
        f"- A_state counts: {balance['A_state_counts']}",
        f"- B_belief counts: {balance['B_belief_counts']}",
        f"- Scenarios used: {balance['n_scenarios_used']}",
        "",
        "## Leakage Audit",
        f"- Pre-regen flagged-conv rate: {leakage_pre['flagged_conv_rate']:.3f} "
        f"({leakage_pre['flagged_convs']}/{leakage_pre['total_convs']})",
    ]
    if leakage_post:
        lines += [
            f"- Post-regen flagged-conv rate: {leakage_post['flagged_conv_rate']:.3f} "
            f"({leakage_post['flagged_convs']}/{leakage_post['total_convs']})",
        ]
    lines += [
        "",
        "## Probe Results (balanced accuracy, 5 seeds, 95% CI)",
        "",
        "### Full test set",
        "| Model | bal_acc ± CI |",
        "|-------|-------------|",
        f"| Probe 1 (A_state ← A turns) | {_fmt(agg_p1)} |",
        f"| (a) Majority class | {_fmt(agg_a_p1)} |",
        f"| (b) Low-level control | {_fmt(agg_b_p1)} |",
        f"| Probe 2 (B_belief ← B turns) | {_fmt(agg_p2_full)} |",
        f"| (c) First-order null (full) | {_fmt(agg_c_full)} |",
        f"| (d) Shuffled labels | {_fmt(agg_d)} |",
        "",
        "### Divergence (incongruent) set",
        "| Model | bal_acc ± CI |",
        "|-------|-------------|",
        f"| Probe 2 (B_belief ← B turns) | {_fmt(agg_p2_div)} |",
        f"| (c) First-order null | {_fmt(agg_c_div)} |",
        "",
        "## Kill-Criterion Conditions",
        f"- cond1 (Probe 1 ≥ max(a,b)+10pp, non-overlapping CIs): **{cond1}**",
        f"- cond2 (Probe 2 > (c) on divergence set, non-overlapping CIs): **{cond2}**",
        f"- cond3 ((d) at chance, ci_hi < 0.60): **{cond3}**",
        "",
        f"## VERDICT: **{verdict}**",
        f"*{verdict_note}*",
        "",
        "---",
        "",
        "## Sample Conversations (incongruent)",
        "",
    ]

    for conv in sample_convs:
        lines += [
            f"### conv_id={conv['conv_id']}  scenario={conv['scenario_id']}",
            f"**Cards:** A_state=`{conv['A_state']}` | B_belief=`{conv['B_belief']}` "
            f"| congruent={conv['congruent']}",
            "",
        ]
        for t in conv["turns"]:
            lines.append(f"**{t['speaker']} ({conv['A_name'] if t['speaker']=='A' else conv['B_name']}):** {t['text']}")
            lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true",
                    help="Smoke run: 6 conversations only")
    ap.add_argument("--n", type=int, default=None,
                    help="Override N (default: 480 or 6 for smoke)")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    smoke = args.smoke
    n = args.n if args.n is not None else (N_SMOKE if smoke else N_FULL)

    # ── Paths ─────────────────────────────────────────────────────────────────
    exp_dir = PROJECT_ROOT / "experiments" / PHASE
    exp_dir.mkdir(parents=True, exist_ok=True)
    cache_path  = exp_dir / "api_cache.jsonl"
    dataset_path = exp_dir / "conversations.json"

    # ── Gemini key ────────────────────────────────────────────────────────────
    gemini_key_path = Path.home() / ".gswm-secrets" / "gemini.txt"
    if not gemini_key_path.exists():
        print(f"FATAL: Gemini key not found at {gemini_key_path}", file=sys.stderr)
        return 2
    gemini_key = gemini_key_path.read_text().strip()
    if not gemini_key:
        print("FATAL: Gemini key is empty", file=sys.stderr)
        return 2

    # ── Step 1: Generate conversations ───────────────────────────────────────
    print(f"\n[run] === STEP 1: GENERATE ({n} conversations, smoke={smoke}) ===")
    import time as _time
    t0 = _time.time()
    conversations = generate_dataset(
        n=n,
        cache_path=cache_path,
        gemini_key=gemini_key,
        model=GEN_MODEL,
        temperature=GEN_TEMP,
        n_turns=N_TURNS,
        seed=42,
        verbose=True,
    )
    gen_elapsed = _time.time() - t0
    save_dataset(conversations, dataset_path)
    print(f"[run] Generated {len(conversations)} conversations in {gen_elapsed:.1f}s")

    # Cost estimate: gemini-2.5-flash roughly $0.15/M input + $0.60/M output tokens
    # Each conversation: ~12 turns × ~150 tokens avg output + ~300 tokens context/turn
    # Total input tokens ≈ n × 12 × 300 = n × 3600
    # Total output tokens ≈ n × 12 × 80 = n × 960
    input_tok_est  = n * 12 * 300
    output_tok_est = n * 12 * 80
    cost_est = (input_tok_est / 1e6 * 0.15) + (output_tok_est / 1e6 * 0.60)
    print(f"[run] Cost estimate: ~{input_tok_est/1e3:.0f}K input + "
          f"{output_tok_est/1e3:.0f}K output tokens ≈ ${cost_est:.3f}")

    if smoke:
        print(f"\n[run] SMOKE API OK. Cost estimate for full 480-conv run:")
        input_full  = 480 * 12 * 300
        output_full = 480 * 12 * 80
        cost_full   = (input_full / 1e6 * 0.15) + (output_full / 1e6 * 0.60)
        print(f"  ~{input_full/1e3:.0f}K input + {output_full/1e3:.0f}K output tokens ≈ ${cost_full:.3f}")
        print(f"  Timing: {gen_elapsed:.1f}s for {n} convs → ~{gen_elapsed/n*480/3600:.1f}h for full run")
        # Show sample conversation
        for conv in conversations[:1]:
            print(f"\n--- Sample (conv_id={conv['conv_id']}, "
                  f"A_state={conv['A_state']}, B_belief={conv['B_belief']}) ---")
            for t in conv["turns"][:4]:
                name = conv["A_name"] if t["speaker"] == "A" else conv["B_name"]
                print(f"  {t['speaker']} ({name}): {t['text'][:120]}")
        print(f"\n[run] Continuing smoke: running probe pipeline on {n} conversations to validate plumbing ...")

    # ── Step 2: Leakage audit ─────────────────────────────────────────────────
    print(f"\n[run] === STEP 2: LEAKAGE AUDIT ===")
    leakage_pre = leakage_audit(conversations)
    print(f"[run] Pre-regen: flagged_conv_rate={leakage_pre['flagged_conv_rate']:.3f} "
          f"({leakage_pre['flagged_convs']}/{leakage_pre['total_convs']}), "
          f"flagged_turn_rate={leakage_pre['flagged_turn_rate']:.4f}")

    leakage_post = None
    if leakage_pre["flagged_conv_rate"] > LEAKAGE_THRESHOLD:
        print(f"[run] WARNING: flagged_conv_rate {leakage_pre['flagged_conv_rate']:.3f} > "
              f"{LEAKAGE_THRESHOLD}. Running regen pass with strengthened instructions.")
        flagged_ids = set(leakage_pre["flagged_conv_ids"])
        # Regen: evict flagged conv cache entries → force new generation
        conversations = generate_dataset(
            n=n,
            cache_path=cache_path,
            gemini_key=gemini_key,
            model=GEN_MODEL,
            temperature=GEN_TEMP,
            n_turns=N_TURNS,
            seed=42,
            verbose=True,
            regen_conv_ids=flagged_ids,
        )
        save_dataset(conversations, dataset_path)
        leakage_post = leakage_audit(conversations)
        print(f"[run] Post-regen: flagged_conv_rate={leakage_post['flagged_conv_rate']:.3f} "
              f"({leakage_post['flagged_convs']}/{leakage_post['total_convs']})")
    else:
        print(f"[run] Leakage rate within threshold. No regen needed.")

    # ── Step 3: Balance report ────────────────────────────────────────────────
    balance = _balance_report(conversations)
    print(f"\n[run] Balance: {balance}")

    # ── Step 4: Extract features + probe ─────────────────────────────────────
    print(f"\n[run] === STEP 3: EXTRACT FEATURES ===")
    A_texts    = [c["A_transcript"] for c in conversations]
    B_texts    = [c["B_transcript"] for c in conversations]
    full_texts = [c["transcript"] for c in conversations]

    print(f"[run] Embedding A turns …")
    emb_A = embed_texts(A_texts, EMB_MODEL)
    print(f"[run] Embedding B turns …")
    emb_B = embed_texts(B_texts, EMB_MODEL)
    print(f"[run] Embedding full dialogues …")
    emb_full = embed_texts(full_texts, EMB_MODEL)
    print(f"[run] Embeddings: A={emb_A.shape} B={emb_B.shape} full={emb_full.shape}")

    X_ll = _lowlevel_features(conversations)

    # Labels
    y_A_state  = np.array([STATE_TO_INT[c["A_state"]]  for c in conversations], dtype=np.int64)
    y_B_belief = np.array([STATE_TO_INT[c["B_belief"]] for c in conversations], dtype=np.int64)
    div_mask   = np.array([not c["congruent"] for c in conversations], dtype=bool)

    # Scenario-grouped split: group by scenario_id
    scenario_ids = sorted({c["scenario_id"] for c in conversations})
    scen_to_int  = {s: i for i, s in enumerate(scenario_ids)}
    groups = np.array([scen_to_int[c["scenario_id"]] for c in conversations], dtype=np.int64)
    print(f"[run] Scenario groups: {len(scenario_ids)}")

    data = {
        "X_A": emb_A, "X_B": emb_B, "X_full": emb_full, "X_ll": X_ll,
        "y_A_state": y_A_state, "y_B_belief": y_B_belief,
        "groups": groups, "div_mask": div_mask,
    }

    # ── Step 5: Probe + baselines + verdict ───────────────────────────────────
    n_seeds_run = 2 if smoke else N_SEEDS
    print(f"\n[run] === STEP 4: PROBE + BASELINES ({n_seeds_run} seeds{', SMOKE' if smoke else ''}) ===")
    per_seed = []
    for seed in range(n_seeds_run):
        rec = _per_seed_eval(seed, data)
        per_seed.append(rec)
        if "error" in rec:
            print(f"[run] seed={seed} ERROR: {rec['error']}")
            continue
        p1 = rec["probe1_A_turns"]["full"]["balanced_accuracy"]
        p2 = rec["probe2_B_turns"]["full"]["balanced_accuracy"]
        p2d = rec["probe2_B_turns"]["divergence_set"].get("balanced_accuracy", float("nan"))
        cd  = rec["baseline_c_firstorder_p2"]["divergence_set"].get("balanced_accuracy", float("nan"))
        lk  = "LEAKAGE" if rec["group_leakage_detected"] else "ok"
        print(f"[run] seed={seed}  p1={p1:.3f}  p2={p2:.3f}  p2_div={p2d:.3f}  c_div={cd:.3f}  "
              f"n_div={rec['n_div_in_test']}  split={lk}")

    any_leakage = any(s.get("group_leakage_detected", False) for s in per_seed if "error" not in s)
    if any_leakage:
        print("[run] WARNING: group leakage detected in some seeds!", file=sys.stderr)

    def _agg(key_path: list[str]) -> dict:
        vals = []
        for s in per_seed:
            if "error" in s:
                continue
            obj = s
            for k in key_path:
                obj = obj.get(k, {})
            v = obj.get("balanced_accuracy", float("nan"))
            if not math.isnan(v):
                vals.append(v)
        return _ci(vals) if vals else {"mean": float("nan"), "ci_half": float("nan"),
                                        "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}

    def _agg_div(key_path: list[str]) -> dict:
        vals = []
        for s in per_seed:
            if "error" in s or s.get("n_div_in_test", 0) == 0:
                continue
            obj = s
            for k in key_path:
                obj = obj.get(k, {})
            v = obj.get("balanced_accuracy", float("nan"))
            if not math.isnan(v):
                vals.append(v)
        return _ci(vals) if vals else {"mean": float("nan"), "ci_half": float("nan"),
                                        "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}

    agg_p1_full  = _agg(["probe1_A_turns", "full"])
    agg_a_p1     = _agg(["baseline_a_majority_p1", "full"])
    agg_b_p1     = _agg(["baseline_b_lowlevel_p1", "full"])
    agg_p2_full  = _agg(["probe2_B_turns", "full"])
    agg_p2_div   = _agg_div(["probe2_B_turns", "divergence_set"])
    agg_c_full   = _agg(["baseline_c_firstorder_p2", "full"])
    agg_c_div    = _agg_div(["baseline_c_firstorder_p2", "divergence_set"])
    agg_d_full   = _agg(["baseline_d_shuffled_p2", "full"])

    verdict, verdict_note, cond1, cond2, cond3 = _resolve_verdict(
        agg_p1_full, agg_a_p1, agg_b_p1, agg_p2_div, agg_c_div, agg_d_full, smoke=smoke,
    )

    print(f"\n[run] === VERDICT: {verdict} ===")
    print(f"[run] {verdict_note}")
    print(f"[run] cond1={cond1}  cond2={cond2}  cond3={cond3}")

    # ── Step 6: Provenance + results.md ──────────────────────────────────────
    print(f"\n[run] === STEP 5: WRITE PROVENANCE ===")

    # Pick 1 congruent + 2 incongruent sample conversations
    cong_samples   = [c for c in conversations if c["congruent"]][:1]
    incong_samples = [c for c in conversations if not c["congruent"]][:2]
    sample_convs   = cong_samples + incong_samples

    prov = {
        "task":  TASK,
        "phase": PHASE,
        "status": "DONE",
        "date": datetime.datetime.utcnow().isoformat(),
        "generator": {
            "model": GEN_MODEL,
            "temperature": GEN_TEMP,
            "n_turns_per_agent": N_TURNS,
            "total_turns_per_conv": N_TURNS * 2,
            "agent_card_A_template": "A_CARD_TEMPLATE (attitude: warm/neutral/cold; never explicit)",
            "agent_card_B_template": "B_CARD_TEMPLATE (belief about A: warm/neutral/cold; never explicit)",
            "scenario_list": [s["id"] for s in __import__("gswm.data.sim_dyads", fromlist=["SCENARIOS"]).SCENARIOS],
        },
        "design": {
            "N": n,
            "congruence_split": "50/50 congruent/incongruent",
            "class_balance": "3 classes × balanced within each half",
            "divergence_set": "incongruent half (B_belief != A_state by construction)",
        },
        "balance": balance,
        "leakage": {
            "pre_regen": leakage_pre,
            "post_regen": leakage_post,
            "threshold_used": LEAKAGE_THRESHOLD,
        },
        "embedding": {
            "model": EMB_MODEL,
            "feature_blocks": ["A_turns (mean-pool)", "B_turns (mean-pool)", "full_dialogue (mean-pool)"],
        },
        "probe_protocol": {
            "probe1_target": "A_state (first-order)",
            "probe1_features": "A_turns embedding",
            "probe2_target": "B_belief (second-order)",
            "probe2_features": "B_turns embedding",
            "classifier": "L2 LogisticRegression (class_weight=balanced)",
            "split": f"GroupShuffleSplit by scenario_id, test_size={TEST_SIZE}, {N_SEEDS} seeds",
            "metric": "balanced_accuracy + macro_F1",
        },
        "results": {
            "probe1_A_state_full": agg_p1_full,
            "baseline_a_majority_p1": agg_a_p1,
            "baseline_b_lowlevel_p1": agg_b_p1,
            "probe2_B_belief_full": agg_p2_full,
            "probe2_B_belief_divergence_set": agg_p2_div,
            "baseline_c_firstorder_full": agg_c_full,
            "baseline_c_firstorder_divergence_set": agg_c_div,
            "baseline_d_shuffled": agg_d_full,
        },
        "kill_criterion": {
            "pre_registered_thresholds": {
                "cond1": "Probe1 > max(a,b) by ≥10pp balanced_accuracy, non-overlapping 95% CIs",
                "cond2": "Probe2 > (c) on divergence set, non-overlapping 95% CIs",
                "cond3": "(d) shuffled at chance: ci_hi < 0.60 for 3-class bal_acc",
            },
            "cond1": cond1,
            "cond2": cond2,
            "cond3": cond3,
        },
        "verdict": verdict,
        "verdict_note": verdict_note,
        "sim_caveat": (
            "Minds here are LLM-simulated (Gemini 2.5 Flash). A pass licenses claims "
            "about simulated interlocutors. Sim-to-real validation is a separate gate "
            "(plan_v3.md §3/§8)."
        ),
        "cache_location": str(cache_path),
        "dataset_location": str(dataset_path),
        "sample_conversations": sample_convs,
        "per_seed": per_seed,
        "env": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
    }

    prov_path = write_provenance(PHASE, prov, task=TASK)
    print(f"[run] Provenance written → {prov_path}")

    results_md = _results_md(
        balance=balance,
        leakage_pre=leakage_pre,
        leakage_post=leakage_post,
        agg_p1=agg_p1_full,
        agg_a_p1=agg_a_p1,
        agg_b_p1=agg_b_p1,
        agg_p2_full=agg_p2_full,
        agg_p2_div=agg_p2_div,
        agg_c_full=agg_c_full,
        agg_c_div=agg_c_div,
        agg_d=agg_d_full,
        cond1=cond1,
        cond2=cond2,
        cond3=cond3,
        verdict=verdict,
        verdict_note=verdict_note,
        sample_convs=incong_samples,
        smoke=False,
    )
    results_path = exp_dir / "results.md"
    results_path.write_text(results_md)
    print(f"[run] Results written → {results_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
