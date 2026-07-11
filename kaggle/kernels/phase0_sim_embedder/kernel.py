"""Phase 0 (SIM) — Local-Embedder Probe (NON-GATED): E0 + E1.

Hardware: Kaggle 2×T4 (≈32 GB VRAM total).

Primary model: intfloat/e5-mistral-7b-instruct (7B, FP16 ≈ 14 GB, last-token pooling).
Fallback:      BAAI/bge-large-en-v1.5 (335M, FP16 ≈ 0.67 GB, CLS pooling).
NEVER quantize — this is the hard constraint from the brief.

E0: smoke-test load + 3-conv extraction (shapes, no NaNs, A-turn masking).
E1: extract all 457 conversations (A-turns only, one vector per conv).
Output: /kaggle/working/feats.npz + embedder_provenance.json.
Mirror: HF dataset ankitpani/gswm-sim-embedder-feats.
E2/E3 probing runs locally (CPU, sklearn) after pulling the output.
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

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


# ── Secrets ────────────────────────────────────────────────────────────────────
SECRETS = Path("/kaggle/input/gswm-secrets")


def _read_token(name: str) -> str | None:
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
STATES       = ["warm", "neutral", "cold"]
STATE_TO_INT = {s: i for i, s in enumerate(STATES)}

FEAT_COLS = ["A_words", "A_avg_len", "A_exclaim", "A_question", "A_ellipsis",
             "A_period", "A_punct_rate", "A_pos_ratio", "A_neg_ratio", "A_sentiment", "A_ttr"]

# Provenance-locked quartile cuts from ceiling/provenance.json (checksum verified locally).
PROV_Q1_LE = 0.30463417752000055
PROV_Q2_LE = 0.5738760325139415
PROV_Q3_LE = 0.8418673096974169

POS_WORDS = {"great","good","nice","wonderful","love","happy","glad","enjoy",
             "excellent","awesome","fantastic","sure","absolutely","definitely",
             "appreciate","pleasure","delightful"}
NEG_WORDS = {"bad","awful","terrible","hate","dislike","boring","unfortunate",
             "sorry","difficult","annoying","frustrated","disappointed","sadly",
             "unfortunately","stressed","tired"}

# Model candidates — full precision only, NEVER quantized.
# e5-mistral: last-token pooling; bge-large: CLS pooling.
MODEL_CANDIDATES = [
    ("intfloat/e5-mistral-7b-instruct", "last_token",
     "7B FP16 ≈14GB — primary per brief"),
    ("BAAI/bge-large-en-v1.5", "cls",
     "335M FP16 ≈0.67GB — fallback if primary OOMs"),
]


# ── Style features (exact match to ceiling.py / diagnostic.py) ─────────────────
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


# ── Leakiness + quartile assignment (deterministic, verifies against provenance) ─
def compute_leakiness_quartiles(convs, X_style):
    """Exact replication of ceiling.py::compute_leakiness_and_style_baseline.
    Returns quartile_idx (0=Q1..3=Q4) and leakiness per conversation.
    Verifies cut points match provenance-locked values."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    y = np.array([STATE_TO_INT[c["A_state"]] for c in convs])
    groups = np.array([c["scenario_id"] for c in convs])

    n_splits = min(5, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    oof_proba = np.zeros((len(convs), 3))
    for tr_idx, te_idx in gkf.split(X_style, y, groups):
        sc  = StandardScaler().fit(X_style[tr_idx])
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                 class_weight="balanced", random_state=42)
        clf.fit(sc.transform(X_style[tr_idx]), y[tr_idx])
        oof_proba[te_idx] = clf.predict_proba(sc.transform(X_style[te_idx]))

    sorted_proba = np.sort(oof_proba, axis=1)
    leakiness = sorted_proba[:, 2] - sorted_proba[:, 1]

    q_cuts = np.percentile(leakiness, [0, 25, 50, 75, 100])
    quartile_idx = np.digitize(leakiness, q_cuts[1:4], right=True)  # 0=Q1..3=Q4

    tol = 1e-8
    for i, (computed, locked, name) in enumerate([
        (q_cuts[1], PROV_Q1_LE, "Q1_le"),
        (q_cuts[2], PROV_Q2_LE, "Q2_le"),
        (q_cuts[3], PROV_Q3_LE, "Q3_le"),
    ]):
        diff = abs(computed - locked)
        if diff > tol:
            raise RuntimeError(
                f"QUARTILE CHECKSUM FAILED: {name} computed={computed:.18f} "
                f"locked={locked:.18f} diff={diff:.2e} — inputs drifted, STOP."
            )
        log(f"  Quartile checksum {name}: computed={computed:.6f} locked={locked:.6f} diff={diff:.2e} OK")

    for q in range(4):
        mask = quartile_idx == q
        log(f"  Q{q+1}: n={mask.sum()}  "
            f"cold={sum(convs[i]['A_state']=='cold' for i in range(len(convs)) if mask[i])}  "
            f"warm={sum(convs[i]['A_state']=='warm' for i in range(len(convs)) if mask[i])}  "
            f"neutral={sum(convs[i]['A_state']=='neutral' for i in range(len(convs)) if mask[i])}")

    return leakiness, quartile_idx


# ── Model loading (no quantization) ───────────────────────────────────────────
def load_model(hf_token):
    import torch
    from transformers import AutoModel, AutoTokenizer

    downgrade_log = []

    for model_id, pooling, note in MODEL_CANDIDATES:
        log(f"Trying {model_id} ({pooling}) — {note}")
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, token=hf_token, trust_remote_code=True)
            model = AutoModel.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                token=hf_token,
                trust_remote_code=True,
            )
            model.eval()

            n_params = sum(p.numel() for p in model.parameters()) / 1e9
            mem_used = sum(
                torch.cuda.memory_allocated(i)
                for i in range(torch.cuda.device_count())
            ) / 1e9
            total_vram = sum(
                torch.cuda.get_device_properties(i).total_memory
                for i in range(torch.cuda.device_count())
            ) / 1e9

            log(f"Loaded {model_id}")
            log(f"  params={n_params:.2f}B  quant=none  dtype=FP16")
            log(f"  VRAM used={mem_used:.2f}GB / {total_vram:.2f}GB available")
            log(f"  pooling={pooling}")
            if downgrade_log:
                log(f"  DOWNGRADE: {'; '.join(downgrade_log)}")

            return model, tokenizer, model_id, pooling, mem_used, total_vram, downgrade_log

        except torch.cuda.OutOfMemoryError as e:
            msg = f"{model_id} OOM: {e}"
            log(f"  FAILED (OOM) — {msg}")
            downgrade_log.append(msg)
        except Exception as e:
            msg = f"{model_id} failed: {e}"
            log(f"  FAILED — {msg}")
            downgrade_log.append(msg)

        gc.collect()
        try:
            import torch as _torch
            _torch.cuda.empty_cache()
        except Exception:
            pass

    raise RuntimeError(f"All model candidates failed: {downgrade_log}")


# ── Embedding extraction for one conversation (A-turns only) ───────────────────
E5_INSTRUCTION = "Represent the social attitude expressed by person A in a conversation."


def build_input_text(conv, model_id):
    A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
    A_text = "\n".join(A_turns)
    if "e5-mistral" in model_id or "e5_mistral" in model_id:
        return f"Instruct: {E5_INSTRUCTION}\nQuery: {A_text}"
    return A_text   # bge-large: no prefix needed for classification


def extract_one(model, tokenizer, conv, model_id, max_len=512):
    import torch
    import numpy as np

    text = build_input_text(conv, model_id)
    enc = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=max_len, padding=False)

    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        out = model(**enc)

    hs = out.last_hidden_state[0].float()        # (seq_len, hidden)
    attn_mask = enc["attention_mask"][0].float()  # (seq_len,)

    # Determine pooling strategy based on model
    if "e5-mistral" in model_id or "e5_mistral" in model_id:
        # Last-token pooling: last non-padding token
        last_idx = int(attn_mask.sum().item()) - 1
        emb = hs[last_idx].cpu().numpy()
        pooling_used = "last_token"
    else:
        # CLS token for bge-large
        emb = hs[0].cpu().numpy()
        pooling_used = "cls"

    return emb, pooling_used


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    import numpy as np
    import torch

    log("=== Phase 0 (SIM) Embedder Probe — E0 + E1 ===")
    log(f"CUDA: {torch.cuda.is_available()}  Devices: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        log(f"  GPU {i}: {p.name}  {p.total_memory/1e9:.2f} GB")

    # ── Secrets ────────────────────────────────────────────────────────────────
    hf_token = _read_token("hf")
    if not hf_token:
        raise RuntimeError("HF token not found — check gswm-secrets dataset")
    log(f"HF token OK (len={len(hf_token)})")

    # ── Download conversations ──────────────────────────────────────────────────
    from huggingface_hub import hf_hub_download
    log("Downloading conversations.json from HF ...")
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
    assert len(convs) == 457, f"Expected 457 conversations, got {len(convs)}"

    # ── Style features ──────────────────────────────────────────────────────────
    log("Computing style features ...")
    X_style = compute_style_features(convs)
    assert X_style.shape == (457, 11), f"Bad style shape: {X_style.shape}"
    log(f"Style features: {X_style.shape}  no NaNs: {not np.isnan(X_style).any()}")

    # ── Leakiness + quartile verification ──────────────────────────────────────
    log("Computing leakiness + quartile assignments (checksum verification) ...")
    leakiness, quartile_idx = compute_leakiness_quartiles(convs, X_style)
    log("Leakiness quartile checksum: PASSED")

    # ── Metadata arrays ─────────────────────────────────────────────────────────
    conv_ids    = np.array([c["conv_id"] for c in convs])
    scenario_ids = np.array([c["scenario_id"] for c in convs])
    A_states    = np.array([c["A_state"] for c in convs])
    B_beliefs   = np.array([c["B_belief"] for c in convs])
    congruent   = np.array([c["congruent"] for c in convs], dtype=bool)
    y_3way      = np.array([STATE_TO_INT[c["A_state"]] for c in convs], dtype=np.int64)
    y_cold      = (A_states == "cold").astype(np.int64)   # cold=1 vs not-cold=0

    # ── Load model ─────────────────────────────────────────────────────────────
    log("Loading embedding model ...")
    model, tokenizer, model_id, pooling, mem_used, total_vram, downgrade_log = load_model(hf_token)

    # ── E0: Smoke test (3 conversations) ───────────────────────────────────────
    log("=== E0: Smoke test on 3 conversations ===")
    smoke_ids = [0, 228, 456]   # first, middle, last
    smoke_embs = []
    for idx in smoke_ids:
        conv = convs[idx]
        A_turns = [t["text"] for t in conv["turns"] if t["speaker"] == "A"]
        n_A = len(A_turns)
        emb, pool = extract_one(model, tokenizer, conv, model_id)
        smoke_embs.append(emb)
        log(f"  conv={conv['conv_id']}  A_state={conv['A_state']}  "
            f"A_turns={n_A}  emb.shape={emb.shape}  "
            f"nan={np.isnan(emb).any()}  norm={np.linalg.norm(emb):.4f}")

    assert all(e.shape == smoke_embs[0].shape for e in smoke_embs), "Shape mismatch across smoke convs"
    assert all(not np.isnan(e).any() for e in smoke_embs), "NaN in smoke embeddings"
    emb_dim = smoke_embs[0].shape[0]
    log(f"E0 PASSED: emb_dim={emb_dim}  pooling={pool}  no NaNs  shapes consistent")

    # ── E1: Extract all 457 conversations ──────────────────────────────────────
    log("=== E1: Full extraction (457 conversations) ===")
    all_embs = np.zeros((len(convs), emb_dim), dtype=np.float32)

    t0 = time.time()
    for i, conv in enumerate(convs):
        emb, _ = extract_one(model, tokenizer, conv, model_id)
        all_embs[i] = emb.astype(np.float32)
        if (i + 1) % 50 == 0 or i == len(convs) - 1:
            elapsed = time.time() - t0
            log(f"  {i+1}/{len(convs)}  elapsed={elapsed:.0f}s  "
                f"rate={( i+1)/elapsed:.1f} conv/s")

    elapsed_total = time.time() - t0
    log(f"Extraction complete: {len(convs)} convs in {elapsed_total:.0f}s")

    # Final checks
    assert all_embs.shape == (457, emb_dim), f"Unexpected shape: {all_embs.shape}"
    assert not np.isnan(all_embs).any(), "NaN in final embeddings"
    assert not np.isinf(all_embs).any(), "Inf in final embeddings"
    log(f"Final checks passed: shape={all_embs.shape}  no NaN/Inf")

    # ── Save NPZ ───────────────────────────────────────────────────────────────
    log("Saving feats.npz ...")
    npz_path = WORK / "feats.npz"
    np.savez_compressed(
        npz_path,
        embeddings=all_embs,          # (457, D) float32
        conv_ids=conv_ids,            # (457,) str
        scenario_ids=scenario_ids,    # (457,) str
        A_states=A_states,            # (457,) str
        B_beliefs=B_beliefs,          # (457,) str
        congruent=congruent,          # (457,) bool
        y_3way=y_3way,                # (457,) int64, warm=0 neutral=1 cold=2
        y_cold=y_cold,                # (457,) int64, cold=1 vs not-cold=0
        X_style=X_style.astype(np.float32),  # (457,11) style features
        leakiness=leakiness.astype(np.float32),   # (457,) leakiness score
        quartile=quartile_idx.astype(np.int32),   # (457,) 0=Q1..3=Q4
    )
    log(f"Saved {npz_path}  size={npz_path.stat().st_size/1e6:.2f}MB")

    # ── Provenance JSON ────────────────────────────────────────────────────────
    prov = {
        "phase":        "phase0_sim",
        "task":         "embedder",
        "date":         time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_id":     model_id,
        "quant":        "none",
        "dtype":        "FP16",
        "pooling":      pooling,
        "instruction":  E5_INSTRUCTION if "e5-mistral" in model_id else "none",
        "emb_dim":      emb_dim,
        "n_convs":      len(convs),
        "vram_used_gb": round(mem_used, 3),
        "vram_total_gb": round(total_vram, 3),
        "downgrade_log": downgrade_log,
        "leakiness_quartile_checksum": "PASSED",
        "prov_q1_le_locked": PROV_Q1_LE,
        "prov_q2_le_locked": PROV_Q2_LE,
        "prov_q3_le_locked": PROV_Q3_LE,
        "feat_cols": FEAT_COLS,
        "smoke_test": "PASSED",
        "extraction_time_s": round(elapsed_total),
    }
    prov_path = WORK / "embedder_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2))
    log(f"Provenance written: {prov_path}")

    # ── Upload to HF ───────────────────────────────────────────────────────────
    log("Uploading to HF dataset ankitpani/gswm-sim-embedder-feats ...")
    try:
        from huggingface_hub import HfApi
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(npz_path),
            path_in_repo="features/phase0_sim_embedder/feats.npz",
            repo_id="ankitpani/gswm-sim-embedder-feats",
            repo_type="dataset",
            token=hf_token,
        )
        api.upload_file(
            path_or_fileobj=str(prov_path),
            path_in_repo="features/phase0_sim_embedder/embedder_provenance.json",
            repo_id="ankitpani/gswm-sim-embedder-feats",
            repo_type="dataset",
            token=hf_token,
        )
        log("HF upload complete")
    except Exception as e:
        log(f"HF upload FAILED (non-fatal): {e}")

    log("=== E0 + E1 COMPLETE ===")
    log(f"model={model_id}  quant=none  pooling={pooling}  dim={emb_dim}  n={len(convs)}")
    log(f"VRAM: {mem_used:.2f}GB used / {total_vram:.2f}GB available")
    log(f"Output: {npz_path}")


if __name__ == "__main__":
    main()
