"""Phase 0 (SIM) — Style-Leak Autopsy Diagnostic

Implements D1–D6 per the architect's diagnostic brief.
No API calls. No regeneration. Reads from experiments/phase0_sim/conversations.json.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONV_PATH  = PROJECT_ROOT / "experiments" / "phase0_sim" / "conversations.json"
DIAG_DIR   = PROJECT_ROOT / "experiments" / "phase0_sim" / "diagnostic"
READ_DIR   = DIAG_DIR / "reading"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
READ_DIR.mkdir(parents=True, exist_ok=True)

N_SEEDS   = 5
TEST_SIZE = 0.20
C_GRID    = [0.01, 0.1, 1.0, 10.0, 100.0]
LR_ITER   = 2000
N_PERM    = 2000   # permutations for p-values

# ── Vocabulary (must mirror run.py exactly) ────────────────────────────────────
POS_WORDS = {"great","good","nice","wonderful","love","happy","glad","enjoy",
             "excellent","awesome","fantastic","sure","absolutely","definitely",
             "appreciate","pleasure","delightful"}
NEG_WORDS = {"bad","awful","terrible","hate","dislike","boring","unfortunate",
             "sorry","difficult","annoying","frustrated","disappointed","sadly",
             "unfortunately","stressed","tired"}

STATES = ["warm", "neutral", "cold"]
STATE_TO_INT = {s: i for i, s in enumerate(STATES)}

# ─────────────────────────────────────────────────────────────────────────────
# D1 — Style features for A-turns only
# ─────────────────────────────────────────────────────────────────────────────

FEAT_COLS = [
    "A_words",         # total word count across A turns
    "A_avg_len",       # mean words per A turn
    "A_exclaim",       # ! count (raw)
    "A_question",      # ? count (raw)
    "A_ellipsis",      # ... count (raw)
    "A_period",        # . count (raw, excluding ellipsis)
    "A_punct_rate",    # (!+?+...) / max(words,1)  ← same as run.py baseline (b)
    "A_pos_ratio",     # positive words / total words
    "A_neg_ratio",     # negative words / total words
    "A_sentiment",     # (pos - neg) / total words  ← same as run.py sentiment
    "A_ttr",           # type-token ratio (unique / total words)
]

# For the ablation: "structural" = length/count/punctuation features
STRUCTURAL = ["A_words","A_avg_len","A_exclaim","A_question","A_ellipsis",
               "A_period","A_punct_rate"]
CONTENT_ONLY = ["A_pos_ratio","A_neg_ratio","A_sentiment","A_ttr"]


def compute_style_features(convs: list[dict]) -> pd.DataFrame:
    rows = []
    for conv in convs:
        A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]

        all_text = " ".join(A_turns)
        tokens = all_text.split()
        words = len(tokens)
        n_turns = len(A_turns)
        avg_len = words / max(n_turns, 1)

        exclaim  = sum(t.count("!") for t in A_turns)
        question = sum(t.count("?") for t in A_turns)
        ellipsis = sum(t.count("...") for t in A_turns)
        # Periods excluding ellipsis: replace ... before counting .
        stripped = [re.sub(r"\.{2,}", "", t) for t in A_turns]
        period   = sum(t.count(".") for t in stripped)
        punct_rate = (exclaim + question + ellipsis) / max(words, 1)  # run.py definition

        lower_tokens = [w.lower().strip(".,!?\"'") for w in tokens]
        pos = sum(1 for w in lower_tokens if w in POS_WORDS)
        neg = sum(1 for w in lower_tokens if w in NEG_WORDS)
        pos_ratio  = pos / max(words, 1)
        neg_ratio  = neg / max(words, 1)
        sentiment  = (pos - neg) / max(words, 1)

        unique_words = len(set(lower_tokens))
        ttr = unique_words / max(words, 1)

        rows.append({
            "conv_id":   conv["conv_id"],
            "scenario":  conv["scenario_id"],
            "A_state":   conv["A_state"],
            "B_belief":  conv["B_belief"],
            "congruent": conv["congruent"],
            # features
            "A_words":      float(words),
            "A_avg_len":    float(avg_len),
            "A_exclaim":    float(exclaim),
            "A_question":   float(question),
            "A_ellipsis":   float(ellipsis),
            "A_period":     float(period),
            "A_punct_rate": float(punct_rate),
            "A_pos_ratio":  float(pos_ratio),
            "A_neg_ratio":  float(neg_ratio),
            "A_sentiment":  float(sentiment),
            "A_ttr":        float(ttr),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Probe utilities (GroupShuffleSplit, balanced accuracy)
# ─────────────────────────────────────────────────────────────────────────────

def t_crit95(n: int) -> float:
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except Exception:
        return 1.96


def ci_dict(vals: list[float]) -> dict:
    arr = np.array(vals)
    n = len(arr)
    mean = float(arr.mean())
    if n < 2:
        return {"mean": mean, "ci_half": float("nan"),
                "ci_lo": mean, "ci_hi": mean, "n": n}
    std  = float(arr.std(ddof=1))
    half = t_crit95(n) * std / math.sqrt(n)
    return {"mean": mean, "ci_half": half,
            "ci_lo": mean - half, "ci_hi": mean + half, "n": n, "vals": list(vals)}


def _select_C(X_tr, y_tr, g_tr, seed):
    n_groups = len(np.unique(g_tr))
    n_splits = max(2, min(4, n_groups))
    if n_splits < 2 or len(X_tr) < 4:
        return 1.0
    gkf = GroupKFold(n_splits=n_splits)
    scores = {c: [] for c in C_GRID}
    for ti, vi in gkf.split(X_tr, y_tr, g_tr):
        sc = StandardScaler().fit(X_tr[ti])
        Xtr = sc.transform(X_tr[ti])
        Xva = sc.transform(X_tr[vi])
        for C in C_GRID:
            clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_ITER,
                                     class_weight="balanced", random_state=seed)
            try:
                clf.fit(Xtr, y_tr[ti])
                scores[C].append(balanced_accuracy_score(y_tr[vi], clf.predict(Xva)))
            except Exception:
                scores[C].append(0.0)
    return max(scores, key=lambda c: float(np.mean(scores[c])))


def run_probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
              n_seeds: int = N_SEEDS, label: str = "") -> dict:
    seed_scores, seed_preds = [], []
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE)
    for seed in range(n_seeds):
        gss.random_state = seed
        try:
            tr, te = next(gss.split(X, y, groups))
        except ValueError:
            continue
        C = _select_C(X[tr], y[tr], groups[tr], seed)
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_ITER,
                                  class_weight="balanced", random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        yhat = clf.predict(sc.transform(X[te]))
        seed_scores.append(balanced_accuracy_score(y[te], yhat))
        seed_preds.append((te, yhat))   # store for D5
    if label:
        m = np.mean(seed_scores)
        print(f"  {label}: {m:.4f} ({seed_scores})")
    return {"ci": ci_dict(seed_scores), "seed_preds": seed_preds}


# ─────────────────────────────────────────────────────────────────────────────
# D2 — Effect-size computation
# ─────────────────────────────────────────────────────────────────────────────

def eta_squared(groups_vals: list[np.ndarray]) -> float:
    """One-way eta-squared (SS_between / SS_total)."""
    all_vals = np.concatenate(groups_vals)
    grand_mean = all_vals.mean()
    SS_total   = np.sum((all_vals - grand_mean) ** 2)
    SS_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups_vals)
    if SS_total < 1e-12:
        return 0.0
    return float(SS_between / SS_total)


def kw_stat(groups_vals: list[np.ndarray]) -> float:
    from scipy.stats import kruskal
    try:
        h, _ = kruskal(*groups_vals)
        return float(h)
    except Exception:
        return 0.0


def permutation_p(feature_vals: np.ndarray, labels: np.ndarray, observed_h: float,
                   n_perm: int = N_PERM, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    count = 0
    unique_labels = np.unique(labels)
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        groups_perm = [feature_vals[perm == lab] for lab in unique_labels]
        groups_perm = [g for g in groups_perm if len(g) > 0]
        h = kw_stat(groups_perm)
        if h >= observed_h:
            count += 1
    return float(count / n_perm)


def effect_size_table(df: pd.DataFrame, feats: list[str], label_col: str) -> pd.DataFrame:
    from scipy.stats import kruskal
    rows = []
    labels = df[label_col].values
    unique_labels = sorted(df[label_col].unique())
    for feat in feats:
        vals = df[feat].values
        groups = [vals[labels == lab] for lab in unique_labels]
        eta2  = eta_squared(groups)
        h_obs = kw_stat(groups)
        p_perm = permutation_p(vals, labels, h_obs)
        group_means = {lab: float(vals[labels == lab].mean()) for lab in unique_labels}
        group_meds  = {lab: float(np.median(vals[labels == lab])) for lab in unique_labels}
        rows.append({
            "feature":  feat,
            "eta2":     eta2,
            "KW_H":     h_obs,
            "p_perm":   p_perm,
            **{f"mean_{lab}": group_means[lab] for lab in unique_labels},
            **{f"med_{lab}":  group_meds[lab]  for lab in unique_labels},
        })
    return pd.DataFrame(rows).sort_values("eta2", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# D4 — Linear residualization
# ─────────────────────────────────────────────────────────────────────────────

def residualize(X_emb: np.ndarray, X_style: np.ndarray) -> np.ndarray:
    """Project out style from embeddings via OLS: residuals = X_emb - X_style @ B."""
    sc = StandardScaler().fit(X_style)
    Xs = sc.transform(X_style)
    lr = LinearRegression(fit_intercept=True)
    lr.fit(Xs, X_emb)
    return X_emb - lr.predict(Xs)


# ─────────────────────────────────────────────────────────────────────────────
# D5 — Human-readable conversation files
# ─────────────────────────────────────────────────────────────────────────────

def conv_to_text(conv: dict, df_row: pd.Series | None = None) -> str:
    header = (f"conv_id={conv['conv_id']} | scenario={conv['scenario_id']} | "
              f"A_state={conv['A_state']} | B_belief={conv['B_belief']} | "
              f"congruent={conv['congruent']}")
    if df_row is not None:
        header += (f"\n  [style] words={df_row.A_words:.0f} avg_len={df_row.A_avg_len:.1f} "
                   f"exclaim={df_row.A_exclaim:.0f} question={df_row.A_question:.0f} "
                   f"punct_rate={df_row.A_punct_rate:.3f} "
                   f"pos_ratio={df_row.A_pos_ratio:.3f} neg_ratio={df_row.A_neg_ratio:.3f} "
                   f"ttr={df_row.A_ttr:.3f}")
    lines = [header, "-" * 80]
    for t in conv["turns"]:
        name = conv["A_name"] if t["speaker"] == "A" else conv["B_name"]
        lines.append(f"[{t['speaker']} — {name}]: {t['text']}")
    return "\n".join(lines)


def write_reading_file(path: Path, header: str, convs_with_rows: list[tuple]) -> list[str]:
    """Write a reading file. Returns list of conv_ids written."""
    lines = [header, "=" * 80, ""]
    ids = []
    for conv, row in convs_with_rows:
        lines.append(conv_to_text(conv, row))
        lines.append("\n" + "=" * 80 + "\n")
        ids.append(conv["conv_id"])
    path.write_text("\n".join(lines))
    return ids


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n=== Phase 0 (SIM) Style-Leak Diagnostic ===\n")

    # ── Precondition 0 ────────────────────────────────────────────────────────
    assert CONV_PATH.exists(), f"STOP: conversations.json not found at {CONV_PATH}"
    with open(CONV_PATH) as f:
        convs = json.load(f)
    required = {"conv_id", "scenario_id", "A_state", "B_belief", "congruent", "turns"}
    for i, c in enumerate(convs):
        missing = required - c.keys()
        assert not missing, f"Conv {i} missing fields: {missing}"
    print(f"[P0] Raw conversations: {CONV_PATH}")
    print(f"[P0] Count: {len(convs)}")
    print(f"[P0] All 6 required fields present in all conversations. ✓\n")

    # ── D1 — Style features ───────────────────────────────────────────────────
    print("[D1] Computing style features for A-turns …")
    df = compute_style_features(convs)
    df.to_csv(DIAG_DIR / "style_features.csv", index=False)
    print(f"[D1] Saved style_features.csv  shape={df.shape}")
    print(f"[D1] Feature columns: {FEAT_COLS}\n")

    # Build arrays for probes
    X_all  = df[FEAT_COLS].values.astype(np.float64)
    y      = df["A_state"].map(STATE_TO_INT).values.astype(np.int64)

    scenario_ids = sorted(df["scenario"].unique())
    scen_to_int  = {s: i for i, s in enumerate(scenario_ids)}
    groups = df["scenario"].map(scen_to_int).values.astype(np.int64)

    conv_id_to_conv = {c["conv_id"]: c for c in convs}

    # ── D2 — Effect sizes ─────────────────────────────────────────────────────
    print("[D2] Computing effect sizes (η², KW H, permutation p) …")
    eff = effect_size_table(df, FEAT_COLS, "A_state")
    print("\n[D2] Effect sizes ranked by η² (3-class A_state):")
    print(eff[["feature","eta2","KW_H","p_perm",
               "mean_warm","mean_neutral","mean_cold"]].to_string(index=False, float_format="{:.4f}".format))

    # ── D2 — Style probe (full features) ─────────────────────────────────────
    print("\n[D2] Probe: predict A_state from FULL style features (should ≈ 0.685) …")
    full_res = run_probe(X_all, y, groups, label="full-style probe")

    # ── D2 — Ablation: content-only features ─────────────────────────────────
    X_content = df[CONTENT_ONLY].values.astype(np.float64)
    print("[D2] Probe: predict A_state from CONTENT-ONLY features (pos/neg/TTR) …")
    content_res = run_probe(X_content, y, groups, label="content-only probe")

    full_m    = full_res["ci"]["mean"]
    content_m = content_res["ci"]["mean"]
    full_ci   = full_res["ci"]
    content_ci = content_res["ci"]

    if full_m - content_m > 0.05:
        ablation_interp = (
            "Style-probe accuracy DROPS ≥5pp when length/punctuation removed → "
            "leak dominated by cheap structural tells (over-acted length/punctuation). "
            "STRONG support for H (data artifact)."
        )
    elif full_m - content_m > 0.02:
        ablation_interp = (
            f"Moderate drop ({full_m-content_m:.3f}) removing structural features → "
            "partial structural leak, some residual content signal. MODERATE support for H."
        )
    else:
        ablation_interp = (
            f"Minimal drop ({full_m-content_m:.3f}) removing structural features → "
            "coldness leaks through word choice, not just length/punctuation. "
            "WEAK support for H (signal may be genuine, not over-dramatized)."
        )
    print(f"\n[D2] Ablation interpretation: {ablation_interp}\n")

    # ── D3 — Cold vs warm binary ──────────────────────────────────────────────
    print("[D3] Cold-vs-warm binary analysis …")
    df_cw = df[df["A_state"].isin(["cold","warm"])].copy()
    eff_cw = effect_size_table(df_cw, FEAT_COLS, "A_state")
    top5_cw = eff_cw.head(5)[["feature","eta2","mean_cold","mean_warm"]].copy()
    print("\n[D3] Top-5 features separating cold vs warm (η² ranked):")
    print(top5_cw.to_string(index=False, float_format="{:.4f}".format))

    # Binary effect sizes full table
    print("\n[D3] Full feature ranking (cold vs warm):")
    print(eff_cw[["feature","eta2","KW_H","p_perm",
                   "mean_warm","mean_cold"]].to_string(index=False, float_format="{:.4f}".format))

    # ── D4 — Embedding probe with/without residualization ─────────────────────
    print("\n[D4] Computing MiniLM embeddings of A-turns …")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    A_texts = [c["A_transcript"] for c in convs]
    X_emb = model.encode(A_texts, convert_to_numpy=True, show_progress_bar=True).astype(np.float64)
    print(f"[D4] Embeddings shape: {X_emb.shape}")

    print("[D4] Probe: predict A_state from raw A-turn embeddings …")
    emb_res = run_probe(X_emb, y, groups, label="embedding probe (raw)")

    print("[D4] Residualizing style from embeddings …")
    X_emb_resid = residualize(X_emb, X_all)
    print("[D4] Probe: predict A_state from style-residualized embeddings …")
    resid_res = run_probe(X_emb_resid, y, groups, label="embedding probe (resid)")

    emb_m    = emb_res["ci"]["mean"]
    resid_m  = resid_res["ci"]["mean"]

    if resid_m > emb_m - 0.03:
        d4_interp = (
            "Embedding probe SURVIVES residualization (drop < 3pp). "
            "Substrate carries content-level attitude signal beyond style. "
            "The gate's probe setup (not the substrate) was the limiting factor."
        )
    elif resid_m > 0.40:
        d4_interp = (
            f"Embedding probe drops {emb_m-resid_m:.3f} after residualization but remains above chance. "
            "Substrate carries partial content signal; style was boosting the probe score."
        )
    else:
        d4_interp = (
            f"Embedding probe COLLAPSES to near-chance after residualization "
            f"({resid_m:.3f}). MiniLM's contribution was mostly re-encoding surface style. "
            "Substrate genuinely adds little content-level signal for first-order state."
        )
    print(f"\n[D4] Interpretation: {d4_interp}\n")

    # ── D5 — Reading files ────────────────────────────────────────────────────
    print("[D5] Writing curated reading files …")
    df_cold = df[df["A_state"] == "cold"].copy()
    df_warm = df[df["A_state"] == "warm"].copy()

    # Stylization score: first PC of structural features (or sum of z-scores)
    X_struct = df[STRUCTURAL].values
    scaler_s = StandardScaler().fit(X_struct)
    struct_z = scaler_s.transform(X_struct).sum(axis=1)
    df["struct_score"] = struct_z

    cold_idx   = df[df["A_state"] == "cold"].index
    warm_idx   = df[df["A_state"] == "warm"].index

    # D5.1 cold most stylized
    cold_most = df.loc[cold_idx].nlargest(10, "struct_score")
    items1 = [(conv_id_to_conv[row["conv_id"]], row)
              for _, row in cold_most.iterrows()]
    ids1 = write_reading_file(
        READ_DIR / "cold_most_stylized.md",
        ("cold_most_stylized.md — D5.1\n"
         "10 A_state=cold conversations with the MOST extreme structural style-tells\n"
         "(highest summed z-score on word-count, avg-length, punctuation features).\n"
         "These are the suspected over-acted conversations. Read against cold_least_stylized."),
        items1,
    )

    # D5.2 cold least stylized
    cold_least = df.loc[cold_idx].nsmallest(10, "struct_score")
    items2 = [(conv_id_to_conv[row["conv_id"]], row) for _, row in cold_least.iterrows()]
    ids2 = write_reading_file(
        READ_DIR / "cold_least_stylized.md",
        ("cold_least_stylized.md — D5.2\n"
         "10 A_state=cold conversations with the LEAST structural style-tells.\n"
         "Subtle coldness (if any). Compare with cold_most_stylized to see if\n"
         "emotional content survives when theatrics are absent."),
        items2,
    )

    # D5.3 warm most stylized
    warm_most = df.loc[warm_idx].nlargest(10, "struct_score")
    items3 = [(conv_id_to_conv[row["conv_id"]], row) for _, row in warm_most.iterrows()]
    ids3 = write_reading_file(
        READ_DIR / "warm_most_stylized.md",
        ("warm_most_stylized.md — D5.3\n"
         "10 A_state=warm conversations with the MOST structural style-tells.\n"
         "Cold-vs-warm contrast: compare with cold_most_stylized to see the warm pole."),
        items3,
    )

    # D5.4 divergence_readable: incongruent conversations spanning mismatch cells
    df_inc = df[~df["congruent"]].copy()
    inc_convs = [conv_id_to_conv[cid] for cid in df_inc["conv_id"]]
    # Try to get at least one per (A_state, B_belief) mismatch cell
    cells_seen = set()
    selected_div = []
    for _, row in df_inc.iterrows():
        cell = (row["A_state"], row["B_belief"])
        if cell not in cells_seen:
            cells_seen.add(cell)
            selected_div.append((conv_id_to_conv[row["conv_id"]], row))
        if len(selected_div) >= 10:
            break
    # Fill to 10 from remaining
    div_ids_used = {c["conv_id"] for c, _ in selected_div}
    for _, row in df_inc.iterrows():
        if row["conv_id"] not in div_ids_used:
            selected_div.append((conv_id_to_conv[row["conv_id"]], row))
            div_ids_used.add(row["conv_id"])
        if len(selected_div) >= 10:
            break

    ids4 = write_reading_file(
        READ_DIR / "divergence_readable.md",
        ("divergence_readable.md — D5.4\n"
         "10 incongruent (congruent=False) conversations spanning A_state × B_belief mismatch cells.\n"
         "Purpose: check whether B's belief is expressed in B's turns (cond2 diagnostic).\n"
         "At least one from each realized mismatch cell."),
        selected_div[:10],
    )

    # D5.5 probe_disagreements: conversations where embedding probe and style probe disagree
    # Run one seed (seed=0) to get per-conv predictions from both probes
    print("[D5] Computing per-conv probe predictions for disagreement file …")
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=0)
    tr0, te0 = next(gss.split(X_emb, y, groups))
    g_tr0 = groups[tr0]

    C_emb  = _select_C(X_emb[tr0], y[tr0], g_tr0, 0)
    sc_emb = StandardScaler().fit(X_emb[tr0])
    clf_emb = LogisticRegression(C=C_emb, solver="lbfgs", max_iter=LR_ITER,
                                  class_weight="balanced", random_state=0)
    clf_emb.fit(sc_emb.transform(X_emb[tr0]), y[tr0])
    yhat_emb = clf_emb.predict(sc_emb.transform(X_emb[te0]))

    C_sty  = _select_C(X_all[tr0], y[tr0], g_tr0, 0)
    sc_sty = StandardScaler().fit(X_all[tr0])
    clf_sty = LogisticRegression(C=C_sty, solver="lbfgs", max_iter=LR_ITER,
                                  class_weight="balanced", random_state=0)
    clf_sty.fit(sc_sty.transform(X_all[tr0]), y[tr0])
    yhat_sty = clf_sty.predict(sc_sty.transform(X_all[te0]))

    y_true_te = y[te0]
    INT_TO_STATE = {v: k for k, v in STATE_TO_INT.items()}

    disagree_idx = np.where(yhat_emb != yhat_sty)[0]
    # Pick 10 cases where at least one probe is right (more informative)
    informative = []
    for di in disagree_idx:
        emb_right = (yhat_emb[di] == y_true_te[di])
        sty_right = (yhat_sty[di] == y_true_te[di])
        if emb_right or sty_right:
            informative.append((di, emb_right, sty_right))
    # Pad with non-informative if needed
    if len(informative) < 10:
        for di in disagree_idx:
            if not any(d[0] == di for d in informative):
                informative.append((di, False, False))
            if len(informative) >= 10:
                break

    items5 = []
    for (di, emb_right, sty_right) in informative[:10]:
        global_idx = te0[di]
        cid = df.iloc[global_idx]["conv_id"]
        conv = conv_id_to_conv[cid]
        row = df.iloc[global_idx].copy()
        row["emb_pred"]  = INT_TO_STATE[yhat_emb[di]]
        row["sty_pred"]  = INT_TO_STATE[yhat_sty[di]]
        row["emb_right"] = emb_right
        row["sty_right"] = sty_right
        items5.append((conv, row))

    def conv_to_text_disagree(conv, row):
        base = conv_to_text(conv, row)
        extra = (f"\n  [disagreement] true={conv['A_state']} "
                 f"emb_pred={row['emb_pred']}(✓={row['emb_right']}) "
                 f"style_pred={row['sty_pred']}(✓={row['sty_right']})")
        return base.split("\n")[0] + extra + "\n" + "\n".join(base.split("\n")[1:])

    path5 = READ_DIR / "probe_disagreements.md"
    lines5 = [("probe_disagreements.md — D5.5\n"
               "10 conversations where the MiniLM A_state probe and style-feature probe DISAGREE.\n"
               "These are maximally informative: they show where meaning and style come apart.\n"
               "emb_pred = MiniLM probe prediction, sty_pred = style-feature probe prediction."),
              "=" * 80, ""]
    ids5 = []
    for conv, row in items5:
        lines5.append(conv_to_text_disagree(conv, row))
        lines5.append("\n" + "=" * 80 + "\n")
        ids5.append(conv["conv_id"])
    path5.write_text("\n".join(lines5))

    print(f"[D5] Written reading files:")
    print(f"     cold_most_stylized.md:  {ids1}")
    print(f"     cold_least_stylized.md: {ids2}")
    print(f"     warm_most_stylized.md:  {ids3}")
    print(f"     divergence_readable.md: {ids4}")
    print(f"     probe_disagreements.md: {ids5}")

    # ── D6 — Figure ───────────────────────────────────────────────────────────
    print("\n[D6] Creating style-leak violin plot …")
    top2 = eff_cw["feature"].iloc[:2].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    state_order = ["cold", "neutral", "warm"]
    colors = {"cold": "#4393c3", "neutral": "#d1e5f0", "warm": "#d6604d"}
    labels_map = {"cold": "cold", "neutral": "neutral", "warm": "warm"}

    for ax, feat in zip(axes, top2):
        data_by_state = [df[df["A_state"] == s][feat].values for s in state_order]
        parts = ax.violinplot(data_by_state, positions=[0, 1, 2],
                               showmedians=True, showextrema=False)
        for pc, s in zip(parts["bodies"], state_order):
            pc.set_facecolor(colors[s])
            pc.set_alpha(0.75)
        parts["cmedians"].set_color("black")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([labels_map[s] for s in state_order], fontsize=12)
        eta2_val = eff[eff["feature"] == feat]["eta2"].values
        eta2_str = f"η²={eta2_val[0]:.3f}" if len(eta2_val) else ""
        ax.set_title(f"{feat}\n({eta2_str})", fontsize=12)
        ax.set_ylabel(feat, fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Phase 0 (SIM) Style-Leak: Top-2 Features by A_state\n"
                 "(Style-leak diagnostic — FAIL autopsy)", fontsize=13, y=1.02)
    plt.tight_layout()
    fig_path = DIAG_DIR / "style_leak.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[D6] Saved figure → {fig_path}\n")

    # ── Summary Report ────────────────────────────────────────────────────────
    print("=" * 70)
    print("DIAGNOSTIC SUMMARY (7-item report data)")
    print("=" * 70)

    print("\n1. PRECONDITION 0:")
    print(f"   Path:  {CONV_PATH}")
    print(f"   Count: {len(convs)}")
    print(f"   Fields: conv_id ✓  scenario_id ✓  A_state ✓  B_belief ✓  congruent ✓  turns ✓")

    print("\n2. D2 HEADLINE — Style probe accuracy:")
    print(f"   Full-style probe:    {full_m:.4f}  CI=[{full_ci['ci_lo']:.4f}, {full_ci['ci_hi']:.4f}]")
    print(f"   Content-only probe:  {content_m:.4f}  CI=[{content_ci['ci_lo']:.4f}, {content_ci['ci_hi']:.4f}]")
    print(f"   Drop on ablation:    {full_m-content_m:+.4f}")
    print(f"   Interpretation:  {ablation_interp}")

    print("\n3. D2/D3 EFFECT SIZE RANKING (3-class A_state, η²):")
    print(eff[["feature","eta2","KW_H","p_perm"]].to_string(index=False, float_format="{:.4f}".format))

    print("\n4. D4 — Embedding probe before/after residualization:")
    print(f"   Raw embedding probe:   {emb_m:.4f}")
    print(f"   Residualized probe:    {resid_m:.4f}")
    print(f"   Drop:                  {emb_m-resid_m:+.4f}")
    print(f"   Interpretation:  {d4_interp}")

    print("\n5. D3 TABLE — Top-5 features: cold vs warm (η²):")
    print(top5_cw.to_string(index=False, float_format="{:.4f}".format))

    print("\n6. D5 READING FILES:")
    print(f"   cold_most_stylized.md   → {READ_DIR / 'cold_most_stylized.md'}")
    print(f"   cold_least_stylized.md  → {READ_DIR / 'cold_least_stylized.md'}")
    print(f"   warm_most_stylized.md   → {READ_DIR / 'warm_most_stylized.md'}")
    print(f"   divergence_readable.md  → {READ_DIR / 'divergence_readable.md'}")
    print(f"   probe_disagreements.md  → {READ_DIR / 'probe_disagreements.md'}")

    # Determine overall hypothesis verdict
    drop = full_m - content_m
    resid_drop = emb_m - resid_m
    top_feat = eff.iloc[0]["feature"]
    top_eta2 = eff.iloc[0]["eta2"]

    if drop > 0.05 and resid_drop > 0.05:
        overall = "DATA-ARTIFACT (high confidence): structural style tells dominate both probes."
    elif drop > 0.03 or resid_drop > 0.05:
        overall = "DATA-ARTIFACT (moderate confidence): structural style partly explains the FAIL."
    else:
        overall = "SUBSTRATE-LIMIT (likely): style leaks minimally; embedding adds little above style."

    print("\n7. UNDER-SPECIFIED / SURPRISES:")
    print(f"   Top style feature: {top_feat} (η²={top_eta2:.4f})")
    print(f"   Overall diagnosis: {overall}")

    print("\n=== Diagnostic complete. ===\n")


if __name__ == "__main__":
    main()
