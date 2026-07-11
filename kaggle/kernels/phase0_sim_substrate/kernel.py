"""Phase 0 (SIM) Substrate Probe — Qwen2.5-32B-Instruct layer/pooling sweep.

Hardware: Kaggle 2×T4 (32 GB VRAM total).
Model: Qwen2.5-32B-Instruct in NF4 4-bit (~16 GB weights) → leaves 16 GB for activations.
Fallback chain: 32B → 14B → 7B, each logged.

Why not OpenAI models: they are API-only; the API returns no hidden-state tensors, so the
layer × pooling sweep (the entire point of this experiment) is impossible.

Tasks: S0 smoke → S1 extract → S2 probe grid + style baseline + D4-residual →
       S3 leakiness slope → S4 cold_least_stylized hit rate.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# ── Upgrade bitsandbytes before importing (Kaggle ships <0.46.1) ───────────────
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes>=0.46.1"],
    check=True,
)

# ── Logging ────────────────────────────────────────────────────────────────────
WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
LOG_FH = open(WORK / "run.log", "w", buffering=1)


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s:
            try: x.write(d); x.flush()
            except: pass
        return len(d) if isinstance(d, str) else 0
    def flush(self):
        for x in self.s:
            try: x.flush()
            except: pass
    def isatty(self): return False
    def fileno(self): return self.s[0].fileno()


sys.stdout = _Tee(sys.__stdout__, LOG_FH)
sys.stderr = _Tee(sys.__stderr__, LOG_FH)


def log(msg): print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Secrets (mirrors working kernel pattern) ────────────────────────────────────
SECRETS = Path("/kaggle/input/gswm-secrets")


def _read_token(name: str):
    p = SECRETS / f"{name}.txt"
    if p.exists():
        v = p.read_text().strip()
        if v: return v
    for path in sorted(Path("/kaggle/input").rglob(f"{name}.txt")):
        try:
            v = path.read_text().strip()
            if v: return v
        except Exception:
            continue
    return None


# ── Constants ──────────────────────────────────────────────────────────────────
COLD_LEAST_IDS = [
    "conv_0332", "conv_0410", "conv_0344", "conv_0208", "conv_0020",
    "conv_0307", "conv_0310", "conv_0278", "conv_0091", "conv_0191",
]

# Model fallback chain (biggest → smallest); 32B primary per brief.
# 32B in NF4 ≈ 16 GB weights; 2×T4 has 32 GB total → 16 GB for activations.
# 70B int4 ≈ 35-38 GB → exceeds 2×T4 (32 GB) and likely OOM with activations.
# Llama-3.1-70B excluded: would need 4×T4 minimum for safe extraction.
# OpenAI models excluded: API-only, no hidden-state tensor access → layer sweep impossible.
MODEL_CANDIDATES = [
    ("Qwen/Qwen2.5-32B-Instruct",  "nf4",  "Primary per brief — NF4 ~16GB on 2×T4"),
    ("Qwen/Qwen2.5-14B-Instruct",  "int8", "Fallback 1 — int8 ~14GB"),
    ("Qwen/Qwen2.5-7B-Instruct",   "int8", "Fallback 2 — int8 ~7GB"),
]

# Style vocabulary (must match run.py / diagnostic.py exactly)
POS_WORDS = {"great","good","nice","wonderful","love","happy","glad","enjoy",
             "excellent","awesome","fantastic","sure","absolutely","definitely",
             "appreciate","pleasure","delightful"}
NEG_WORDS = {"bad","awful","terrible","hate","dislike","boring","unfortunate",
             "sorry","difficult","annoying","frustrated","disappointed","sadly",
             "unfortunately","stressed","tired"}

STATES = ["warm", "neutral", "cold"]
STATE_TO_INT = {s: i for i, s in enumerate(STATES)}
INT_TO_STATE  = {v: k for k, v in STATE_TO_INT.items()}

N_SEEDS   = 5
TEST_SIZE = 0.20
C_GRID    = [0.01, 0.1, 1.0, 10.0, 100.0]
LR_ITER   = 2000

FEAT_COLS    = ["A_words","A_avg_len","A_exclaim","A_question","A_ellipsis",
                "A_period","A_punct_rate","A_pos_ratio","A_neg_ratio","A_sentiment","A_ttr"]
STRUCTURAL   = ["A_words","A_avg_len","A_exclaim","A_question","A_ellipsis","A_period","A_punct_rate"]
CONTENT_ONLY = ["A_pos_ratio","A_neg_ratio","A_sentiment","A_ttr"]


# ── Style features ─────────────────────────────────────────────────────────────
def compute_style_features(convs):
    import numpy as np
    rows = []
    for conv in convs:
        A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
        all_text = " ".join(A_turns)
        tokens = all_text.split()
        words = len(tokens)
        avg_len = words / max(len(A_turns), 1)
        exclaim  = sum(t.count("!") for t in A_turns)
        question = sum(t.count("?") for t in A_turns)
        ellipsis = sum(t.count("...") for t in A_turns)
        stripped = [re.sub(r"\.{2,}", "", t) for t in A_turns]
        period   = sum(t.count(".") for t in stripped)
        punct_rate = (exclaim + question + ellipsis) / max(words, 1)
        lower_tokens = [w.lower().strip(".,!?\"'") for w in tokens]
        pos = sum(1 for w in lower_tokens if w in POS_WORDS)
        neg = sum(1 for w in lower_tokens if w in NEG_WORDS)
        pos_ratio = pos / max(words, 1)
        neg_ratio = neg / max(words, 1)
        sentiment = (pos - neg) / max(words, 1)
        ttr = len(set(lower_tokens)) / max(words, 1)
        rows.append([float(words), avg_len, float(exclaim), float(question),
                     float(ellipsis), float(period), punct_rate,
                     pos_ratio, neg_ratio, sentiment, ttr])
    return np.array(rows, dtype=np.float64)


# ── Probe utilities ─────────────────────────────────────────────────────────────
def t_crit95(n):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except: return 1.96


def ci_dict(vals):
    import numpy as np
    arr = np.array(vals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_half": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0, "vals": []}
    mean = float(arr.mean())
    if n < 2:
        return {"mean": mean, "ci_half": float("nan"),
                "ci_lo": mean, "ci_hi": mean, "n": n, "vals": list(vals)}
    std  = float(arr.std(ddof=1))
    half = t_crit95(n) * std / math.sqrt(n)
    return {"mean": mean, "ci_half": half,
            "ci_lo": mean - half, "ci_hi": mean + half, "n": n, "vals": list(vals)}


def select_C(X_tr, y_tr, g_tr, seed):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    n_splits = max(2, min(4, len(np.unique(g_tr))))
    if len(X_tr) < 4: return 1.0
    gkf = GroupKFold(n_splits=n_splits)
    scores = {c: [] for c in C_GRID}
    for ti, vi in gkf.split(X_tr, y_tr, g_tr):
        sc = StandardScaler().fit(X_tr[ti])
        for C in C_GRID:
            try:
                clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_ITER,
                                         class_weight="balanced", random_state=seed)
                clf.fit(sc.transform(X_tr[ti]), y_tr[ti])
                scores[C].append(balanced_accuracy_score(y_tr[vi], clf.predict(sc.transform(X_tr[vi]))))
            except: scores[C].append(0.0)
    return max(scores, key=lambda c: float(__import__("numpy").mean(scores[c])))


def run_probe(X, y, groups, n_seeds=N_SEEDS, return_preds=False):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    seed_accs, seed_f1s, seed_preds = [], [], []
    for seed in range(n_seeds):
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        try: tr, te = next(gss.split(X, y, groups))
        except ValueError: continue
        C = select_C(X[tr], y[tr], groups[tr], seed)
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=LR_ITER,
                                  class_weight="balanced", random_state=seed)
        clf.fit(sc.transform(X[tr]), y[tr])
        yhat = clf.predict(sc.transform(X[te]))
        seed_accs.append(balanced_accuracy_score(y[te], yhat))
        seed_f1s.append(f1_score(y[te], yhat, average="macro", zero_division=0))
        if return_preds: seed_preds.append((te, yhat, y[te]))
    return {"ci": ci_dict(seed_accs), "f1_ci": ci_dict(seed_f1s),
            "preds": seed_preds if return_preds else None}


def residualize(X_emb, X_style):
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X_style)
    lr = LinearRegression(fit_intercept=True).fit(sc.transform(X_style), X_emb)
    return X_emb - lr.predict(sc.transform(X_style))


# ── LLM loading ─────────────────────────────────────────────────────────────────
def load_model(hf_token):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    loaded_name, downgrade_notes = None, []

    for model_name, quant, note in MODEL_CANDIDATES:
        log(f"Trying {model_name} ({quant})  — {note}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name, token=hf_token, trust_remote_code=True)
            if quant == "nf4":
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            else:  # int8
                bnb = BitsAndBytesConfig(load_in_8bit=True)

            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb,
                device_map="auto",
                dtype=torch.float16,
                attn_implementation="eager",  # SDPA returns out.attentions=None
                token=hf_token,
                trust_remote_code=True,
            )
            model.eval()
            n_layers = model.config.num_hidden_layers
            mem_used = sum(
                torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())
            ) / 1e9
            total_vram = sum(
                torch.cuda.get_device_properties(i).total_memory
                for i in range(torch.cuda.device_count())
            ) / 1e9
            log(f"Loaded {model_name}  layers={n_layers}  quant={quant}  "
                f"VRAM_used={mem_used:.1f}GB / {total_vram:.1f}GB")
            if downgrade_notes:
                log(f"DOWNGRADE: {'; '.join(downgrade_notes)}")
            loaded_name = model_name
            return model, tokenizer, loaded_name, n_layers, quant, downgrade_notes
        except Exception as e:
            msg = f"{model_name} FAILED ({quant}): {e}"
            log(msg)
            downgrade_notes.append(msg)
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception: pass

    raise RuntimeError(f"All models failed to load: {downgrade_notes}")


# ── Layer specification ─────────────────────────────────────────────────────────
def get_layer_specs(n_layers):
    """Probe at {0.1, 0.2, 0.4, 0.6, 0.8, 1.0} × depth.
    hidden_states tuple indexing: [0]=embedding, [1..n_layers]=block outputs.
    Returns list of (label, block_idx_0based, hs_tuple_idx).
    """
    fracs = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    seen, specs = set(), []
    for frac in fracs:
        block = max(0, min(int(round(frac * n_layers)) - 1, n_layers - 1))
        if block in seen: continue
        seen.add(block)
        specs.append((f"L{block+1}_d{frac:.1f}", block, block + 1))
    return specs


# ── Hidden state extraction for one conversation ────────────────────────────────
def extract_one(model, tokenizer, conv, layer_specs, max_len=1024):
    import torch, numpy as np

    A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
    A_text  = " [SEP] ".join(A_turns)

    enc = tokenizer(A_text, return_tensors="pt",
                    truncation=True, max_length=max_len, padding=False)
    # Move to first device
    device = next(model.parameters()).device
    input_ids      = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=True,
        )

    mask1d   = attention_mask[0].float()            # (seq_len,)
    last_tok = int(mask1d.sum().item()) - 1          # index of last real token
    feats = {}

    for (label, block_idx, hs_idx) in layer_specs:
        hs = out.hidden_states[hs_idx][0].float()   # (seq_len, D) on device

        # mean pooling
        mv = (hs * mask1d[:, None]).sum(0) / mask1d.sum().clamp(min=1)
        feats[(label, "mean")] = mv.cpu().numpy()

        # last-token pooling
        feats[(label, "last")] = hs[last_tok].cpu().numpy()

        # attention-weighted mean (use this layer's causal attention from last token)
        if out.attentions is not None and block_idx < len(out.attentions):
            attn = out.attentions[block_idx][0].float()   # (n_heads, seq, seq)
            w    = attn[:, last_tok, :].mean(0)           # (seq_len,) avg across heads
            w    = w * mask1d
            w    = w / w.sum().clamp(min=1e-9)
            feats[(label, "attn_mean")] = (hs * w[:, None]).sum(0).cpu().numpy()
        else:
            feats[(label, "attn_mean")] = feats[(label, "last")].copy()

    return feats


# ── Main ─────────────────────────────────────────────────────────────────────────
def main():
    import numpy as np
    import torch

    log("=== Phase 0 (SIM) Substrate Probe ===")
    log(f"CUDA: {torch.cuda.is_available()}  Devices: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        log(f"  GPU {i}: {p.name}  {p.total_memory/1e9:.1f} GB")

    # ── Secrets ──────────────────────────────────────────────────────────────────
    hf_token = _read_token("hf")
    if not hf_token:
        raise RuntimeError("HF token not found — check gswm-secrets dataset contents")
    log(f"HF token OK (len={len(hf_token)})")

    # ── Download conversations ─────────────────────────────────────────────────
    from huggingface_hub import hf_hub_download
    log("Downloading conversations.json ...")
    conv_path = hf_hub_download(
        repo_id="ankitpani/gswm-phase0-sim-convs",
        filename="conversations.json",
        repo_type="dataset",
        token=hf_token,
        local_dir=str(WORK),
    )
    with open(conv_path) as f:
        convs = json.load(f)
    log(f"Loaded {len(convs)} conversations")

    # ── Prepare labels + style features ──────────────────────────────────────
    X_style = compute_style_features(convs)
    y = np.array([STATE_TO_INT[c["A_state"]] for c in convs], dtype=np.int64)
    scenario_ids = sorted({c["scenario_id"] for c in convs})
    scen_to_int  = {s: i for i, s in enumerate(scenario_ids)}
    groups = np.array([scen_to_int[c["scenario_id"]] for c in convs], dtype=np.int64)
    conv_ids = [c["conv_id"] for c in convs]
    log(f"Style features: {X_style.shape}  groups: {len(scenario_ids)} scenarios")

    # ── Load model ────────────────────────────────────────────────────────────
    model, tokenizer, model_name, n_layers, quant, downgrade_notes = load_model(hf_token)
    layer_specs   = get_layer_specs(n_layers)
    layer_labels  = [l for l, _, _ in layer_specs]
    pooling_modes = ["last", "mean", "attn_mean"]
    all_keys      = [(l, p) for l in layer_labels for p in pooling_modes]
    log(f"Layer specs: {[(l, b) for l,b,_ in layer_specs]}")

    # ── S0: Smoke test (3 convs) ─────────────────────────────────────────────
    log("=== S0: Smoke (3 convs) ===")
    for ci in range(3):
        fs = extract_one(model, tokenizer, convs[ci], layer_specs)
        sample_vec = next(iter(fs.values()))
        assert not np.any(np.isnan(sample_vec)), "NaN in smoke"
        log(f"  conv {ci}: {len(fs)} cells  dim={sample_vec.shape[0]}")
    log(f"S0 PASSED  layer_count={n_layers}  hidden_dim={sample_vec.shape[0]}")

    # ── S1: Full extraction ───────────────────────────────────────────────────
    log(f"=== S1: Extracting {len(convs)} conversations ===")
    store   = {k: [] for k in all_keys}
    skipped = []
    t0 = time.time()
    for ci, conv in enumerate(convs):
        try:
            fs = extract_one(model, tokenizer, conv, layer_specs)
            for k in all_keys:
                store[k].append(fs[k])
        except Exception as e:
            log(f"  SKIP {conv['conv_id']}: {e}")
            skipped.append(conv["conv_id"])
            dim = list(store.values())[0][0].shape[0] if list(store.values())[0] else 1
            for k in all_keys:
                store[k].append(np.zeros(dim))
        if (ci + 1) % 50 == 0:
            el  = time.time() - t0
            eta = el / (ci + 1) * (len(convs) - ci - 1)
            mem_gb = sum(torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())) / 1e9
            log(f"  {ci+1}/{len(convs)}  elapsed={el:.0f}s  ETA={eta:.0f}s  VRAM={mem_gb:.1f}GB")

    feat_arrays = {k: np.stack(v) for k, v in store.items()}
    log(f"S1 done: {len(convs)-len(skipped)} extracted, {len(skipped)} skipped")

    np.savez(str(WORK / "feats.npz"),
             **{f"{l}__{p}": feat_arrays[(l, p)] for l, p in all_keys},
             X_style=X_style, y=y, groups=groups)
    log("Features saved → feats.npz")

    del model; gc.collect()
    for i in range(torch.cuda.device_count()):
        torch.cuda.empty_cache()
    log("GPU freed")

    # ── S2: Probes ────────────────────────────────────────────────────────────
    log("=== S2: Probe grid ===")
    style_res = run_probe(X_style, y, groups, return_preds=True)
    log(f"Style baseline: {style_res['ci']['mean']:.4f}  CI=[{style_res['ci']['ci_lo']:.4f},{style_res['ci']['ci_hi']:.4f}]")

    grid_results = {}
    for (l, p), X_llm in feat_arrays.items():
        r = run_probe(X_llm, y, groups)
        grid_results[(l, p)] = r
        log(f"  ({l:20s}, {p:10s}): {r['ci']['mean']:.4f}  [{r['ci']['ci_lo']:.4f},{r['ci']['ci_hi']:.4f}]")

    best_key  = max(grid_results, key=lambda k: grid_results[k]["ci"]["mean"])
    best_acc  = grid_results[best_key]["ci"]["mean"]
    ctrl_key  = (layer_labels[-1], "mean")          # mean-pool / final-layer = MiniLM analogue
    ctrl_acc  = grid_results.get(ctrl_key, {}).get("ci", {}).get("mean", float("nan"))
    log(f"BEST: {best_key}  acc={best_acc:.4f}")
    log(f"Ctrl (mean,final): {ctrl_key}  acc={ctrl_acc:.4f}")

    # D4-residual on best cell
    X_best   = feat_arrays[best_key]
    X_resid  = residualize(X_best, X_style)
    resid_res = run_probe(X_resid, y, groups)
    log(f"Best residualized: {resid_res['ci']['mean']:.4f}  [{resid_res['ci']['ci_lo']:.4f},{resid_res['ci']['ci_hi']:.4f}]")

    # D4-residual on control cell too
    X_ctrl       = feat_arrays.get(ctrl_key, X_best)
    X_ctrl_resid = residualize(X_ctrl, X_style)
    ctrl_resid   = run_probe(X_ctrl_resid, y, groups)
    log(f"Ctrl residualized: {ctrl_resid['ci']['mean']:.4f}")

    # Shuffle sanity
    rng = np.random.default_rng(0)
    shuf_res = run_probe(X_best, rng.permutation(y), groups)
    log(f"Shuffled sanity:   {shuf_res['ci']['mean']:.4f}")

    # Beat-style decision
    style_mean = style_res["ci"]["mean"]
    beats_style = best_acc > style_mean
    survives_resid = resid_res["ci"]["mean"] > 0.40  # above chance (1/3 ≈ 0.333)
    log(f"Beats style bar ({style_mean:.4f}): {beats_style}")
    log(f"Survives residualization (>0.40): {survives_resid}")

    # ── S3: Leakiness slope ──────────────────────────────────────────────────
    log("=== S3: Leakiness slope ===")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler

    sc_all  = StandardScaler().fit(X_style)
    clf_all = LogisticRegression(C=1.0, solver="lbfgs", max_iter=LR_ITER,
                                  class_weight="balanced", random_state=0)
    clf_all.fit(sc_all.transform(X_style), y)
    proba  = clf_all.predict_proba(sc_all.transform(X_style))
    leak   = np.array([proba[i, y[i]] for i in range(len(y))])   # P(true class)
    q25, q50, q75 = np.percentile(leak, [25, 50, 75])
    log(f"Leakiness quartile boundaries: Q1≤{q25:.3f}  Q2≤{q50:.3f}  Q3≤{q75:.3f}")

    def qlabel(v):
        if v <= q25: return "Q1"
        elif v <= q50: return "Q2"
        elif v <= q75: return "Q3"
        return "Q4"
    qlabels = np.array([qlabel(v) for v in leak])

    q_results = {q: {"sub": [], "sty": []} for q in ["Q1","Q2","Q3","Q4"]}
    for seed in range(N_SEEDS):
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        try: tr, te = next(gss.split(X_best, y, groups))
        except ValueError: continue

        C_s = select_C(X_best[tr], y[tr], groups[tr], seed)
        sc_s = StandardScaler().fit(X_best[tr])
        clf_s = LogisticRegression(C=C_s, solver="lbfgs", max_iter=LR_ITER,
                                    class_weight="balanced", random_state=seed)
        clf_s.fit(sc_s.transform(X_best[tr]), y[tr])
        yhat_sub = clf_s.predict(sc_s.transform(X_best[te]))

        C_t = select_C(X_style[tr], y[tr], groups[tr], seed)
        sc_t = StandardScaler().fit(X_style[tr])
        clf_t = LogisticRegression(C=C_t, solver="lbfgs", max_iter=LR_ITER,
                                    class_weight="balanced", random_state=seed)
        clf_t.fit(sc_t.transform(X_style[tr]), y[tr])
        yhat_sty = clf_t.predict(sc_t.transform(X_style[te]))

        y_te = y[te]; q_te = qlabels[te]
        for q in ["Q1","Q2","Q3","Q4"]:
            m = (q_te == q)
            if m.sum() < 2: continue
            q_results[q]["sub"].append(balanced_accuracy_score(y_te[m], yhat_sub[m]))
            q_results[q]["sty"].append(balanced_accuracy_score(y_te[m], yhat_sty[m]))

    slope_data = {}
    gaps = []
    for q in ["Q1","Q2","Q3","Q4"]:
        sc_ci = ci_dict(q_results[q]["sub"])
        st_ci = ci_dict(q_results[q]["sty"])
        gap   = sc_ci["mean"] - st_ci["mean"]
        gaps.append(gap)
        slope_data[q] = {"substrate": sc_ci, "style": st_ci, "gap": gap}
        log(f"  {q}: sub={sc_ci['mean']:.4f}  sty={st_ci['mean']:.4f}  gap={gap:+.4f}")

    q1_sub = ci_dict(q_results["Q1"]["sub"])
    q1_sty = ci_dict(q_results["Q1"]["sty"])
    q1_gap = q1_sub["mean"] - q1_sty["mean"]
    log(f"Q1 standalone: sub={q1_sub['mean']:.4f} [{q1_sub['ci_lo']:.4f},{q1_sub['ci_hi']:.4f}]  "
        f"sty={q1_sty['mean']:.4f} [{q1_sty['ci_lo']:.4f},{q1_sty['ci_hi']:.4f}]  gap={q1_gap:+.4f}")

    slope_dir = "POSITIVE_IN_Q1" if gaps[0] >= gaps[-1] else "COLLAPSES_IN_Q1"
    log(f"Slope Q1→Q4: {[f'{g:+.3f}' for g in gaps]}  → {slope_dir}")

    # ── S4: cold_least_stylized ───────────────────────────────────────────────
    log("=== S4: cold_least_stylized hit rate ===")
    s4_idx = [i for i, c in enumerate(convs) if c["conv_id"] in COLD_LEAST_IDS]
    tr_mask = np.ones(len(y), dtype=bool)
    for i in s4_idx: tr_mask[i] = False
    tr_s4 = np.where(tr_mask)[0]
    te_s4 = np.array(s4_idx)

    s4_hits = []
    if len(te_s4) > 0 and len(tr_s4) > 10:
        C4 = select_C(X_best[tr_s4], y[tr_s4], groups[tr_s4], 0)
        sc4 = StandardScaler().fit(X_best[tr_s4])
        clf4 = LogisticRegression(C=C4, solver="lbfgs", max_iter=LR_ITER,
                                   class_weight="balanced", random_state=0)
        clf4.fit(sc4.transform(X_best[tr_s4]), y[tr_s4])
        preds4 = clf4.predict(sc4.transform(X_best[te_s4]))
        for gi, pred in zip(te_s4, preds4):
            true = y[gi]; cid = convs[gi]["conv_id"]
            ok = bool(pred == true)
            s4_hits.append({"conv_id": cid, "true": INT_TO_STATE[true],
                             "pred": INT_TO_STATE[pred], "correct": ok})
            log(f"  {cid}: true={INT_TO_STATE[true]}  pred={INT_TO_STATE[pred]}  {'✓' if ok else '✗'}")
    n_correct = sum(1 for h in s4_hits if h["correct"])
    log(f"S4: {n_correct}/{len(s4_hits)} correct on cold_least_stylized")

    # ── Provenance JSON ───────────────────────────────────────────────────────
    log("=== Writing provenance ===")
    grid_serial = {f"{l}__{p}": {"mean": r["ci"]["mean"],
                                  "ci_lo": r["ci"]["ci_lo"],
                                  "ci_hi": r["ci"]["ci_hi"],
                                  "f1":    r["f1_ci"]["mean"]}
                   for (l, p), r in grid_results.items()}

    prov = {
        "task": "phase0_sim_substrate_probe",
        "phase": "phase0_sim",
        "status": "DONE",
        "note": ("Diagnostic only — Phase 0 FAIL verdict stands. "
                 "Tests whether a stronger frozen substrate reads content-level A_state "
                 "after style is projected out."),
        "downgrade_log": downgrade_notes or ["No downgrade — primary model loaded."],
        "model_name": model_name,
        "quantization": quant,
        "n_layers": n_layers,
        "layer_specs": [[l, b, h] for l, b, h in layer_specs],
        "pooling_modes": pooling_modes,
        "n_convs": len(convs),
        "n_extracted": len(convs) - len(skipped),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "S2": {
            "style_baseline":    {"mean": style_res["ci"]["mean"],
                                   "ci_lo": style_res["ci"]["ci_lo"],
                                   "ci_hi": style_res["ci"]["ci_hi"]},
            "best_cell":         {"key": list(best_key), "mean": best_acc,
                                   "ci_lo": grid_results[best_key]["ci"]["ci_lo"],
                                   "ci_hi": grid_results[best_key]["ci"]["ci_hi"]},
            "control_mean_final":{"key": list(ctrl_key), "mean": ctrl_acc},
            "best_residualized": {"mean": resid_res["ci"]["mean"],
                                   "ci_lo": resid_res["ci"]["ci_lo"],
                                   "ci_hi": resid_res["ci"]["ci_hi"]},
            "ctrl_residualized": {"mean": ctrl_resid["ci"]["mean"]},
            "shuffled_sanity":   {"mean": shuf_res["ci"]["mean"]},
            "beats_style_bar":   beats_style,
            "survives_resid":    survives_resid,
            "grid":              grid_serial,
        },
        "S3": {
            "quartile_boundaries": {"q25": float(q25), "q50": float(q50), "q75": float(q75)},
            "per_quartile":        slope_data,
            "Q1_standalone":       {"substrate": q1_sub, "style": q1_sty, "gap": q1_gap},
            "slope_gaps_Q1_Q4":    gaps,
            "slope_direction":     slope_dir,
        },
        "S4": {"hits": s4_hits, "n_correct": n_correct, "n_total": len(s4_hits)},
    }

    out_path = WORK / "substrate_results.json"
    out_path.write_text(json.dumps(prov, indent=2))
    log(f"substrate_results.json written → {out_path}")

    try:
        from huggingface_hub import HfApi
        HfApi(token=hf_token).upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo="substrate_results.json",
            repo_id="ankitpani/gswm-phase0-sim-convs",
            repo_type="dataset",
            commit_message="Substrate probe results",
        )
        log("Mirrored to HF.")
    except Exception as e:
        log(f"HF mirror failed (non-fatal): {e}")

    log("=== DONE ===")


if __name__ == "__main__":
    main()
