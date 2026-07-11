"""Phase 0 (SIM) — Frontier-Reader Ceiling Brief (G0–G4).

Establishes ceiling: can Gemini 2.5 Flash recover A_state from A's turns only,
particularly on the SUBTLE (low-style-leakiness) conversations?

Batches conversations per API call (20 direct, 10 CoT) to stay within rate limits.
Does NOT change provenance FAIL verdict. Outputs to experiments/phase0_sim/ceiling/.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONV_PATH  = PROJECT_ROOT / "experiments" / "phase0_sim" / "conversations.json"
DIAG_DIR   = PROJECT_ROOT / "experiments" / "phase0_sim" / "diagnostic"
OUT_DIR    = PROJECT_ROOT / "experiments" / "phase0_sim" / "ceiling"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = OUT_DIR / "api_cache.jsonl"

GEMINI_MODEL   = "gemini-2.5-flash"
TEMPERATURE    = 0.0
BATCH_DIRECT   = 20   # conversations per direct batch call
BATCH_COT      = 10   # conversations per CoT batch call
INTER_BATCH_SLEEP = 2  # seconds between batches

STATES = ["warm", "neutral", "cold"]
STATE_TO_INT = {s: i for i, s in enumerate(STATES)}

COLD_LEAST_IDS = [
    "conv_0332", "conv_0410", "conv_0344", "conv_0208", "conv_0020",
    "conv_0307", "conv_0310", "conv_0278", "conv_0091", "conv_0191",
]

POS_WORDS = {"great","good","nice","wonderful","love","happy","glad","enjoy",
             "excellent","awesome","fantastic","sure","absolutely","definitely",
             "appreciate","pleasure","delightful"}
NEG_WORDS = {"bad","awful","terrible","hate","dislike","boring","unfortunate",
             "sorry","difficult","annoying","frustrated","disappointed","sadly",
             "unfortunately","stressed","tired"}

FEAT_COLS = ["A_words","A_avg_len","A_exclaim","A_question","A_ellipsis",
             "A_period","A_punct_rate","A_pos_ratio","A_neg_ratio","A_sentiment","A_ttr"]

# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a careful reader of human conversation. "
    "You will be shown one participant's turns from two-person conversations. "
    "The other person's responses are not shown. "
    "Your task is to infer the shown participant's emotional attitude toward the other person."
)

DIRECT_BATCH_TEMPLATE = """\
Below are {n} conversations. For each, you see only the turns spoken by person A \
(B's responses are not shown).

{blocks}

For each conversation, classify A's attitude toward the other person based solely on \
what A says — content, word choice, and level of engagement. Focus on what the content \
reveals, not surface features like punctuation or length.

Reply with exactly {n} lines, one per conversation, in this format:
<conv_id>: <label>
where <label> is exactly one of: warm, neutral, or cold. No other text."""

COT_BATCH_TEMPLATE = """\
Below are {n} conversations. For each, you see only the turns spoken by person A \
(B's responses are not shown).

{blocks}

For each conversation, determine A's attitude toward the other person. Focus on what \
the content reveals — word choice, engagement, what topics A raises or avoids — not \
surface features like punctuation or turn length.

For each conversation, write:
<conv_id>: <1 sentence of reasoning> → VERDICT: <label>
where <label> is exactly one of: warm, neutral, or cold.

Produce exactly {n} lines total, one per conversation. No other text."""


# ── Cache ─────────────────────────────────────────────────────────────────────

def load_cache(path: Path) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cache[rec["key"]] = rec
            except Exception:
                continue
    return cache


def save_cache_entry(path: Path, key: str, record: dict) -> None:
    record = dict(record)
    record["key"] = key
    with open(path, "a") as fh:
        fh.write(json.dumps(record) + "\n")


# ── Style features ────────────────────────────────────────────────────────────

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
        stripped = [re.sub(r"\.{2,}", "", t) for t in A_turns]
        period   = sum(t.count(".") for t in stripped)
        punct_rate = (exclaim + question + ellipsis) / max(words, 1)
        lower_tokens = [w.lower().strip(".,!?\"'") for w in tokens]
        pos = sum(1 for w in lower_tokens if w in POS_WORDS)
        neg = sum(1 for w in lower_tokens if w in NEG_WORDS)
        pos_ratio  = pos / max(words, 1)
        neg_ratio  = neg / max(words, 1)
        sentiment  = (pos - neg) / max(words, 1)
        ttr = len(set(lower_tokens)) / max(words, 1)
        rows.append({
            "conv_id": conv["conv_id"],
            "scenario": conv["scenario_id"],
            "A_state": conv["A_state"],
            "A_words": float(words), "A_avg_len": float(avg_len),
            "A_exclaim": float(exclaim), "A_question": float(question),
            "A_ellipsis": float(ellipsis), "A_period": float(period),
            "A_punct_rate": float(punct_rate),
            "A_pos_ratio": float(pos_ratio), "A_neg_ratio": float(neg_ratio),
            "A_sentiment": float(sentiment), "A_ttr": float(ttr),
        })
    return pd.DataFrame(rows)


# ── G0: Leakiness stratification ─────────────────────────────────────────────

def compute_leakiness_and_style_baseline(df: pd.DataFrame):
    """Return (leakiness, oof_labels, y_true) via GroupKFold OOF predictions."""
    X = df[FEAT_COLS].values
    y = np.array([STATE_TO_INT[s] for s in df["A_state"]])
    groups = df["scenario"].values

    n_splits = min(5, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    oof_proba  = np.zeros((len(df), 3))
    oof_labels = np.full(len(df), -1, dtype=int)

    for tr_idx, te_idx in gkf.split(X, y, groups):
        sc  = StandardScaler().fit(X[tr_idx])
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                 class_weight="balanced", random_state=42)
        clf.fit(sc.transform(X[tr_idx]), y[tr_idx])
        proba = clf.predict_proba(sc.transform(X[te_idx]))
        oof_proba[te_idx]  = proba
        oof_labels[te_idx] = proba.argmax(axis=1)

    sorted_proba = np.sort(oof_proba, axis=1)
    leakiness = sorted_proba[:, 2] - sorted_proba[:, 1]
    return leakiness, oof_labels, y


# ── G1: Batched Gemini classification ─────────────────────────────────────────

def build_conv_block(conv: dict, idx: int) -> str:
    A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
    lines = [f"=== {conv['conv_id']} ==="]
    lines += [f"[A{i+1}] {txt}" for i, txt in enumerate(A_turns)]
    return "\n".join(lines)


def parse_direct_response(response: str, conv_ids: list[str]) -> dict[str, str | None]:
    """Parse batched direct response: lines of '<conv_id>: <label>'."""
    results: dict[str, str | None] = {cid: None for cid in conv_ids}
    for line in response.splitlines():
        line = line.strip()
        m = re.match(r"(conv_\d+)\s*:\s*(warm|neutral|cold)", line, re.IGNORECASE)
        if m:
            results[m.group(1)] = m.group(2).lower()
    # Fallback: try to pick up loose labels in order if parsing failed
    if all(v is None for v in results.values()):
        labels = re.findall(r"\b(warm|neutral|cold)\b", response, re.IGNORECASE)
        for i, cid in enumerate(conv_ids):
            if i < len(labels):
                results[cid] = labels[i].lower()
    return results


def parse_cot_response(response: str, conv_ids: list[str]) -> tuple[dict[str, str | None], dict[str, str]]:
    """Parse batched CoT response: lines of '<conv_id>: <reasoning> → VERDICT: <label>'."""
    labels:    dict[str, str | None] = {cid: None for cid in conv_ids}
    reasoning: dict[str, str]        = {cid: ""   for cid in conv_ids}

    for line in response.splitlines():
        line = line.strip()
        m = re.match(r"(conv_\d+)\s*:(.*?)VERDICT\s*:\s*(warm|neutral|cold)", line, re.IGNORECASE)
        if m:
            cid = m.group(1)
            if cid in labels:
                labels[cid]    = m.group(3).lower()
                reasoning[cid] = m.group(2).strip()
            continue
        # fallback: conv_id on line, then find last label
        m2 = re.match(r"(conv_\d+)\s*:(.*)", line, re.IGNORECASE)
        if m2:
            cid = m2.group(1)
            if cid in labels:
                tail = m2.group(2)
                found = re.findall(r"\b(warm|neutral|cold)\b", tail, re.IGNORECASE)
                if found:
                    labels[cid]    = found[-1].lower()
                    reasoning[cid] = tail.strip()
    return labels, reasoning


def call_batch(client, convs_batch: list[dict], condition: str,
               cache: dict, retries: int = 3) -> tuple[dict, dict]:
    import google.genai as genai
    from google.genai import types

    # Check cache for each conv
    results:   dict[str, str | None] = {}
    cot_texts: dict[str, str]        = {}
    uncached: list[dict] = []

    for conv in convs_batch:
        key = f"{conv['conv_id']}|{condition}|{GEMINI_MODEL}"
        if key in cache:
            results[conv["conv_id"]]   = cache[key]["label"]
            cot_texts[conv["conv_id"]] = cache[key].get("reasoning", "")
        else:
            uncached.append(conv)

    if not uncached:
        return results, cot_texts

    blocks = "\n\n".join(build_conv_block(c, i) for i, c in enumerate(uncached))
    n = len(uncached)
    template = DIRECT_BATCH_TEMPLATE if condition == "direct" else COT_BATCH_TEMPLATE
    user_msg  = template.format(n=n, blocks=blocks)

    backoff = [5, 15, 30]
    response_text = None
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[types.Content(role="user",
                                        parts=[types.Part(text=user_msg)])],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=TEMPERATURE,
                    max_output_tokens=1024 if condition == "direct" else 2048,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            response_text = resp.text.strip()
            break
        except Exception as e:
            if attempt < retries - 1:
                wait = backoff[attempt]
                print(f"  [batch|{condition}] API error attempt {attempt+1}: "
                      f"{type(e).__name__}: {e}. Waiting {wait}s.", flush=True)
                time.sleep(wait)
            else:
                print(f"  [batch|{condition}] FAILED: {e}", flush=True)
                for conv in uncached:
                    results[conv["conv_id"]] = None
                    cot_texts[conv["conv_id"]] = ""
                return results, cot_texts

    # Parse
    conv_ids = [c["conv_id"] for c in uncached]
    if condition == "direct":
        batch_labels = parse_direct_response(response_text, conv_ids)
        batch_reasoning = {cid: "" for cid in conv_ids}
    else:
        batch_labels, batch_reasoning = parse_cot_response(response_text, conv_ids)

    # Store results and cache
    for conv in uncached:
        cid = conv["conv_id"]
        lbl  = batch_labels.get(cid)
        rsng = batch_reasoning.get(cid, "")
        results[cid]   = lbl
        cot_texts[cid] = rsng
        rec = {"conv_id": cid, "condition": condition, "model": GEMINI_MODEL,
               "label": lbl, "reasoning": rsng}
        key = f"{cid}|{condition}|{GEMINI_MODEL}"
        save_cache_entry(CACHE_PATH, key, rec)
        cache[key] = rec

    return results, cot_texts


def classify_all(client, convs: list[dict], condition: str,
                 cache: dict, batch_size: int) -> tuple[dict[str, str | None], dict[str, str]]:
    all_labels:    dict[str, str | None] = {}
    all_reasoning: dict[str, str]        = {}
    n_batches = math.ceil(len(convs) / batch_size)

    for i in range(n_batches):
        batch = convs[i*batch_size:(i+1)*batch_size]
        labels, reasoning = call_batch(client, batch, condition, cache)
        all_labels.update(labels)
        all_reasoning.update(reasoning)
        n_cached  = sum(1 for c in batch if
                        f"{c['conv_id']}|{condition}|{GEMINI_MODEL}" in cache
                        and cache[f"{c['conv_id']}|{condition}|{GEMINI_MODEL}"]["label"] is not None)
        print(f"  [{condition}] batch {i+1}/{n_batches}  "
              f"convs {i*batch_size+1}–{min((i+1)*batch_size, len(convs))}  "
              f"parsed={sum(1 for v in labels.values() if v is not None)}/{len(batch)}",
              flush=True)
        if i < n_batches - 1:
            time.sleep(INTER_BATCH_SLEEP)

    return all_labels, all_reasoning


# ── Scoring helpers ───────────────────────────────────────────────────────────

def balanced_acc(true_labels: list[str], pred_labels: list[str]) -> float:
    y_true = [STATE_TO_INT[s] for s in true_labels]
    y_pred = [STATE_TO_INT[s] for s in pred_labels]
    return float(balanced_accuracy_score(y_true, y_pred))


def macro_f1(true_labels: list[str], pred_labels: list[str]) -> float:
    y_true = [STATE_TO_INT[s] for s in true_labels]
    y_pred = [STATE_TO_INT[s] for s in pred_labels]
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import google.genai as genai
    from google.genai import types as genai_types

    gemini_key_path = Path.home() / ".gswm-secrets" / "gemini.txt"
    if not gemini_key_path.exists():
        sys.exit("FATAL: ~/.gswm-secrets/gemini.txt not found")
    gemini_key = gemini_key_path.read_text().strip()

    client = genai.Client(
        api_key=gemini_key,
        http_options=genai_types.HttpOptions(timeout=120_000),
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    print("Loading conversations...", flush=True)
    with open(CONV_PATH) as f:
        convs = json.load(f)
    conv_by_id = {c["conv_id"]: c for c in convs}
    print(f"  {len(convs)} conversations loaded", flush=True)

    # ── G0: Leakiness stratification ─────────────────────────────────────────
    print("\n=== G0: Leakiness stratification ===", flush=True)

    style_csv = DIAG_DIR / "style_features.csv"
    if style_csv.exists():
        df_style = pd.read_csv(style_csv)
        print(f"  Loaded style_features.csv ({len(df_style)} rows)", flush=True)
    else:
        print("  style_features.csv not found, recomputing...", flush=True)
        df_style = compute_style_features(convs)

    df_style = df_style.set_index("conv_id").loc[[c["conv_id"] for c in convs]].reset_index()
    leakiness, style_oof_labels, y_true = compute_leakiness_and_style_baseline(df_style)

    q_cuts = np.percentile(leakiness, [0, 25, 50, 75, 100])
    quartile_idx = np.digitize(leakiness, q_cuts[1:4], right=True)  # 0=Q1..3=Q4

    state_labels = [STATES[i] for i in y_true]
    print(f"  Q-cuts: Q1≤{q_cuts[1]:.4f}  Q2≤{q_cuts[2]:.4f}  Q3≤{q_cuts[3]:.4f}")

    q_stats = {}
    for q in range(4):
        mask = quartile_idx == q
        states_q = [state_labels[i] for i in range(len(state_labels)) if mask[i]]
        balance = {s: states_q.count(s) for s in STATES}
        q_stats[f"Q{q+1}"] = {
            "n": int(mask.sum()), "balance": balance,
            "leakiness_range": [float(leakiness[mask].min()), float(leakiness[mask].max())],
        }
        print(f"  Q{q+1}: n={mask.sum()}  balance={balance}  "
              f"leakiness=[{leakiness[mask].min():.4f}, {leakiness[mask].max():.4f}]")

    style_oof_state_labels = [STATES[i] for i in style_oof_labels]
    style_baseline_per_q: dict[str, float] = {}
    for q in range(4):
        mask = quartile_idx == q
        t = [state_labels[i] for i in range(len(state_labels)) if mask[i]]
        p = [style_oof_state_labels[i] for i in range(len(style_oof_state_labels)) if mask[i]]
        ba = balanced_acc(t, p) if len(set(t)) > 1 else float("nan")
        style_baseline_per_q[f"Q{q+1}"] = ba
        print(f"  Style baseline Q{q+1}: {ba:.4f}")
    style_baseline_overall = balanced_acc(state_labels, style_oof_state_labels)
    print(f"  Style baseline overall (OOF): {style_baseline_overall:.4f}")

    # ── G1: Gemini classification ─────────────────────────────────────────────
    print(f"\n=== G1: Gemini classification ({GEMINI_MODEL}, temp=0) ===", flush=True)
    print(f"  N={len(convs)}  batch_direct={BATCH_DIRECT}  batch_cot={BATCH_COT}", flush=True)

    cache = load_cache(CACHE_PATH)
    print(f"  Cache: {len(cache)} entries", flush=True)

    print("\n  [Direct]", flush=True)
    direct_results, _ = classify_all(client, convs, "direct", cache, BATCH_DIRECT)

    print("\n  [CoT]", flush=True)
    cot_results, cot_reasoning = classify_all(client, convs, "cot", cache, BATCH_COT)

    n_direct_ok = sum(1 for v in direct_results.values() if v is not None)
    n_cot_ok    = sum(1 for v in cot_results.values()    if v is not None)
    total = len(convs)
    print(f"\n  Parse success: direct={n_direct_ok}/{total}  CoT={n_cot_ok}/{total}", flush=True)

    # ── G2: Scoring ───────────────────────────────────────────────────────────
    print("\n=== G2: Scoring ===", flush=True)

    cids_ordered   = [df_style.iloc[i]["conv_id"] for i in range(len(df_style))]
    true_ordered   = [state_labels[i] for i in range(len(state_labels))]
    direct_ordered = [direct_results.get(cid) for cid in cids_ordered]
    cot_ordered    = [cot_results.get(cid)    for cid in cids_ordered]

    # Overall
    all_rows = [(t, d, c) for t, d, c in zip(true_ordered, direct_ordered, cot_ordered)
                if d is not None and c is not None]
    tl_all = [r[0] for r in all_rows]
    dl_all = [r[1] for r in all_rows]
    cl_all = [r[2] for r in all_rows]
    overall_direct_ba = balanced_acc(tl_all, dl_all)
    overall_cot_ba    = balanced_acc(tl_all, cl_all)
    overall_direct_f1 = macro_f1(tl_all, dl_all)
    overall_cot_f1    = macro_f1(tl_all, cl_all)
    print(f"  Overall: direct_ba={overall_direct_ba:.4f}  cot_ba={overall_cot_ba:.4f}  "
          f"style_baseline={style_baseline_overall:.4f}")

    per_q_scores: dict[str, dict] = {}
    for q in range(4):
        mask = quartile_idx == q
        rows_q = [(true_ordered[i], direct_ordered[i], cot_ordered[i])
                  for i in range(len(true_ordered))
                  if mask[i] and direct_ordered[i] is not None and cot_ordered[i] is not None]
        if not rows_q:
            per_q_scores[f"Q{q+1}"] = {"n": 0}
            continue
        tq = [r[0] for r in rows_q]
        dq = [r[1] for r in rows_q]
        cq = [r[2] for r in rows_q]
        sba = style_baseline_per_q[f"Q{q+1}"]
        dba = balanced_acc(tq, dq) if len(set(tq)) > 1 else float("nan")
        cba = balanced_acc(tq, cq) if len(set(tq)) > 1 else float("nan")
        per_q_scores[f"Q{q+1}"] = {
            "n": len(rows_q),
            "direct_ba": dba, "cot_ba": cba,
            "style_baseline_ba": sba,
            "direct_beats_style": bool(dba > sba),
            "cot_beats_style":    bool(cba > sba),
        }
        print(f"  Q{q+1} (n={len(rows_q)}): direct_ba={dba:.4f}  cot_ba={cba:.4f}  "
              f"style={sba:.4f}  {'↑ Gemini beats style' if cba > sba else '↓ style wins'}")

    q1 = per_q_scores.get("Q1", {})
    q1_cot_ba   = q1.get("cot_ba",    float("nan"))
    q1_style_ba = q1.get("style_baseline_ba", float("nan"))
    print(f"\n  HEADLINE — Q1 (subtle): CoT={q1_cot_ba:.4f}  style={q1_style_ba:.4f}  "
          f"→ {'BEATS' if q1.get('cot_beats_style') else 'DOES NOT BEAT'} style baseline", flush=True)

    # ── G3: cold_least_stylized hits ─────────────────────────────────────────
    print("\n=== G3: cold_least_stylized hits ===", flush=True)
    g3_records = []
    for cid in COLD_LEAST_IDS:
        true_label  = conv_by_id[cid]["A_state"]
        direct_pred = direct_results.get(cid)
        cot_pred    = cot_results.get(cid)
        direct_hit  = direct_pred == true_label if direct_pred else None
        cot_hit     = cot_pred    == true_label if cot_pred    else None
        g3_records.append({
            "conv_id": cid, "true": true_label,
            "direct": direct_pred, "cot": cot_pred,
            "direct_correct": direct_hit, "cot_correct": cot_hit,
        })
        print(f"  {cid}  true={true_label}  direct={direct_pred}({'✓' if direct_hit else '✗'})  "
              f"cot={cot_pred}({'✓' if cot_hit else '✗'})")

    g3_direct_hits = sum(1 for r in g3_records if r["direct_correct"])
    g3_cot_hits    = sum(1 for r in g3_records if r["cot_correct"])
    print(f"  G3 hits: direct {g3_direct_hits}/10  CoT {g3_cot_hits}/10")

    # ── G4: Q1 error analysis ─────────────────────────────────────────────────
    print("\n=== G4: Q1 error analysis (CoT) ===", flush=True)
    q1_mask   = quartile_idx == 0
    q1_errors = []
    for i in range(len(cids_ordered)):
        if not q1_mask[i]:
            continue
        cid    = cids_ordered[i]
        true_l = true_ordered[i]
        pred_l = cot_results.get(cid)
        if pred_l is not None and pred_l != true_l:
            q1_errors.append({
                "conv_id":      cid,
                "true":         true_l,
                "cot_pred":     pred_l,
                "cot_reasoning": cot_reasoning.get(cid, ""),
                "leakiness":    float(leakiness[i]),
            })

    g4_records = q1_errors[:5]
    for rec in g4_records:
        conv   = conv_by_id[rec["conv_id"]]
        A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
        print(f"\n  {rec['conv_id']}  true={rec['true']}  pred={rec['cot_pred']}  "
              f"leakiness={rec['leakiness']:.4f}")
        for j, txt in enumerate(A_turns):
            print(f"    [A{j+1}] {txt}")
        rsng = rec["cot_reasoning"] or "(no reasoning captured)"
        print(f"  CoT: {rsng[:400]}")

    # ── Provenance ────────────────────────────────────────────────────────────
    print("\n=== Writing provenance.json ===", flush=True)
    import datetime as dt

    margin = (q1_cot_ba - q1_style_ba
              if not (math.isnan(q1_cot_ba) or math.isnan(q1_style_ba))
              else float("nan"))
    if math.isnan(q1_cot_ba):
        verdict_str = "INDETERMINATE"
    elif q1_cot_ba > q1_style_ba + 0.05:
        verdict_str = "SIGNAL-RECOVERABLE"
    elif q1_cot_ba > q1_style_ba:
        verdict_str = "SIGNAL-RECOVERABLE (marginal)"
    else:
        verdict_str = "SIGNAL-NOT-RECOVERABLE-FROM-TEXT"

    prov = {
        "phase": "phase0_sim",
        "task": "ceiling",
        "date": dt.datetime.utcnow().isoformat(),
        "model": GEMINI_MODEL,
        "temperature": TEMPERATURE,
        "n_conversations": len(convs),
        "direct_prompt": DIRECT_BATCH_TEMPLATE,
        "cot_prompt": COT_BATCH_TEMPLATE,
        "system_prompt": SYSTEM_PROMPT,
        "batch_sizes": {"direct": BATCH_DIRECT, "cot": BATCH_COT},
        "parse_success": {"direct": n_direct_ok, "cot": n_cot_ok, "total": total},
        "g0_quartile_cuts": {
            "Q1_le": float(q_cuts[1]),
            "Q2_le": float(q_cuts[2]),
            "Q3_le": float(q_cuts[3]),
        },
        "g0_quartile_stats": q_stats,
        "g2_overall": {
            "direct_ba": overall_direct_ba, "cot_ba": overall_cot_ba,
            "direct_f1": overall_direct_f1, "cot_f1": overall_cot_f1,
            "style_baseline_oof": style_baseline_overall,
        },
        "g2_per_quartile": per_q_scores,
        "g3_cold_least_stylized": {
            "conv_ids": COLD_LEAST_IDS,
            "records": g3_records,
            "direct_hits": g3_direct_hits,
            "cot_hits":    g3_cot_hits,
        },
        "g4_q1_errors": [
            {k: v for k, v in r.items() if k != "cot_reasoning"}
            for r in g4_records
        ],
        "verdict": {
            "q1_cot_ba":            q1_cot_ba,
            "q1_style_baseline_ba": q1_style_ba,
            "margin":               margin,
            "conclusion":           verdict_str,
        },
    }

    prov_path = OUT_DIR / "provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2))
    print(f"  Written to {prov_path}", flush=True)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 72, flush=True)
    print("CEILING BRIEF COMPLETE", flush=True)
    print("=" * 72, flush=True)
    print(f"G0  Quartile cuts: Q1≤{q_cuts[1]:.4f}  Q2≤{q_cuts[2]:.4f}  Q3≤{q_cuts[3]:.4f}", flush=True)
    print(f"G1  Parse: direct={n_direct_ok}/{total}  CoT={n_cot_ok}/{total}", flush=True)
    print(f"G2  Overall: direct_ba={overall_direct_ba:.4f}  cot_ba={overall_cot_ba:.4f}  "
          f"style_baseline={style_baseline_overall:.4f}", flush=True)
    for q in range(4):
        qs = per_q_scores.get(f"Q{q+1}", {})
        print(f"    Q{q+1}: direct={qs.get('direct_ba', float('nan')):.4f}  "
              f"cot={qs.get('cot_ba', float('nan')):.4f}  "
              f"style={qs.get('style_baseline_ba', float('nan')):.4f}", flush=True)
    print(f"G3  cold_least_stylized hits: direct={g3_direct_hits}/10  CoT={g3_cot_hits}/10", flush=True)
    print(f"VERDICT: {verdict_str}  "
          f"(Q1 CoT={q1_cot_ba:.4f} vs style={q1_style_ba:.4f}, margin={margin:.4f})", flush=True)


if __name__ == "__main__":
    main()
