"""Phase 0 reprobe — GPU diagnostic (1 window, three assertions, STOP).

Runs the single diagnostic forward pass and asserts three things before the
architect approves the full 1200-window extraction:

  Assertion 1 — Shape.
    Print actual last_hidden_state.shape.  Empirically determine whether a
    CLS token is present (N_tok==8192 vs 8193).  Do NOT assume — branch on
    what the model actually returns.

  Assertion 2 — Spatial autocorrelation (token-ordering sanity).
    After stripping CLS and reshaping to (T=32, H=16, W=16, D=1024),
    check that temporally-averaged adjacent spatial cells are more similar
    (cosine) than distant cells.  If mean_cos_adjacent <= mean_cos_distant
    the reshape is wrong: ABORT with a clear message and do NOT proceed to
    the full extraction.

  Assertion 3 — Structured feature.
    Call _pool_structured on the cached lhs (no second forward pass).
    Confirm shape==(13312,), all values finite, L2>0, per-component stats OK.

All three results are written to diag.json.  STOP here.
The architect reviews diag.json before the full extraction kernel is pushed.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

# ── Hardened logging ─────────────────────────────────────────────────────────

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
LOG_FH = open(WORK / "run.log", "w", buffering=1)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
                s.flush()
            except Exception:
                pass
        return len(data) if isinstance(data, str) else 0

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self.streams[0].fileno()

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self.streams[0], "encoding", "utf-8")

    @property
    def closed(self) -> bool:
        return False


sys.stdout = _Tee(sys.__stdout__, LOG_FH)
sys.stderr = _Tee(sys.__stderr__, LOG_FH)

# ── Watchdog ─────────────────────────────────────────────────────────────────

T_START = time.time()
BUDGET_S = 8 * 60.0
GRACE_S  = 60.0


def _watchdog() -> None:
    last = 0.0
    while True:
        elapsed = time.time() - T_START
        if elapsed >= BUDGET_S + GRACE_S:
            try:
                sys.stdout.flush()
                os.fsync(LOG_FH.fileno())
            except Exception:
                pass
            print(f"[WD] elapsed {elapsed:.0f}s >= {BUDGET_S+GRACE_S:.0f}s "
                  f"— os._exit(124)", flush=True)
            time.sleep(0.5)
            os._exit(124)
        if elapsed - last >= 15.0:
            print(f"[WD] heartbeat elapsed={elapsed:.0f}s", flush=True)
            last = elapsed
        time.sleep(2)


threading.Thread(target=_watchdog, name="watchdog", daemon=True).start()
print(f"[diag] watchdog armed  budget={BUDGET_S:.0f}s  grace={GRACE_S:.0f}s",
      flush=True)


def _t() -> str:
    return f"[+{time.time() - T_START:.1f}s]"


# ── Secrets ──────────────────────────────────────────────────────────────────

def _read_token(name: str):
    SECRETS = Path("/kaggle/input/gswm-secrets")
    p = SECRETS / f"{name}.txt"
    if p.exists():
        v = p.read_text().strip()
        if v:
            return v
    for path in sorted(Path("/kaggle/input").rglob(f"{name}.txt")):
        try:
            v = path.read_text().strip()
            if v:
                return v
        except Exception:
            continue
    return None


hf_token = _read_token("hf")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
print(f"[diag] {_t()} hf_token_present={hf_token is not None}", flush=True)

# ── Env check ────────────────────────────────────────────────────────────────

try:
    import torch
    print(f"[diag] {_t()} torch={torch.__version__}  cuda={torch.cuda.is_available()}",
          flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        sm = cap[0] * 10 + cap[1]
        print(f"[diag]   gpu={gpu_name}  sm_{sm}", flush=True)
        if sm < 70:
            print(f"[diag] ABORT: sm_{sm} < 70 — not compatible with this PyTorch",
                  flush=True)
            sys.exit(3)
except Exception as e:
    print(f"[diag] torch FAILED: {e}", flush=True)
    sys.exit(1)

try:
    import transformers
    from transformers import AutoModel, AutoVideoProcessor
    print(f"[diag] {_t()} transformers={transformers.__version__}  "
          f"AutoModel+AutoVideoProcessor imported", flush=True)
except Exception as e:
    print(f"[diag] transformers FAILED: {e}", flush=True)
    sys.exit(1)

# ── Discover model mount ──────────────────────────────────────────────────────

candidates = list(Path("/kaggle/input").rglob("config.json"))
if not candidates:
    print("[diag] ABORT: no model mounted under /kaggle/input", flush=True)
    sys.exit(2)
MODEL_DIR = str(candidates[0].parent)
print(f"[diag] {_t()} model_dir={MODEL_DIR}", flush=True)

# ── Clone repo + minimal installs ────────────────────────────────────────────

import subprocess

REPO = WORK / "repo"
REPO_URL = "https://github.com/ankitpani8/grounded-social-world-model.git"
BRANCH = "phase-0"

if not REPO.exists():
    print(f"[diag] {_t()} git clone {BRANCH} …", flush=True)
    subprocess.run(
        ["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)],
        check=True,
    )
    print(f"[diag] {_t()} repo cloned", flush=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO)],
    check=True,
)
sys.path.insert(0, str(REPO))
print(f"[diag] {_t()} gswm installed", flush=True)

from gswm.backbone.vjepa2_extract import _STRUCTURED_POOLING_SPEC, _pool_structured

# ── Load model ───────────────────────────────────────────────────────────────

t_m = time.time()
print(f"[diag] {_t()} loading processor …", flush=True)
proc = AutoVideoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
print(f"[diag] {_t()} loading model (fp16, device_map=auto) …", flush=True)
model = AutoModel.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.float16,
    device_map="auto",
    local_files_only=True,
)
model.eval()
model_load_secs = time.time() - t_m
n_params = sum(p.numel() for p in model.parameters())
dev = next(model.parameters()).device
print(f"[diag] {_t()} model loaded {model_load_secs:.1f}s  "
      f"params={n_params/1e6:.1f}M  device={dev}  "
      f"dtype={next(model.parameters()).dtype}", flush=True)

# ── Synthetic forward pass ────────────────────────────────────────────────────

import numpy as np

fake = np.random.randint(0, 256, size=(64, 320, 256, 3), dtype=np.uint8)
print(f"[diag] {_t()} synthetic clip shape={fake.shape}", flush=True)

try:
    inputs = proc(fake, return_tensors="pt")
except Exception:
    try:
        inputs = proc(videos=[fake], return_tensors="pt")
    except Exception:
        inputs = proc(list(fake), return_tensors="pt")

pv_shape = tuple(inputs["pixel_values_videos"].shape)
print(f"[diag] {_t()} pixel_values_videos shape={pv_shape}", flush=True)

device = next(model.parameters()).device
inputs_gpu = {k: v.to(device).to(torch.float16) for k, v in inputs.items()}

t_f = time.time()
with torch.no_grad():
    out = model(**inputs_gpu)
if torch.cuda.is_available():
    torch.cuda.synchronize()
fwd_secs = time.time() - t_f

# Move to CPU fp32 immediately — all assertions run on CPU
lhs_raw = out.last_hidden_state.squeeze(0).float().cpu()  # (N_tok, D)
N_tok_actual, D_actual = lhs_raw.shape
print(f"[diag] {_t()} last_hidden_state.shape = (B=1, N_tok={N_tok_actual}, D={D_actual})  "
      f"fwd={fwd_secs:.3f}s", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# ASSERTION 1: Shape — empirical CLS detection
# ═══════════════════════════════════════════════════════════════════════════
spec = _STRUCTURED_POOLING_SPEC
T_tok = spec["T_tok"]   # 32
H_tok = spec["H_tok"]   # 16
W_tok = spec["W_tok"]   # 16
expected_base = T_tok * H_tok * W_tok   # 8192

has_cls   = (N_tok_actual == expected_base + 1)
exact_fit = (N_tok_actual == expected_base)
a1_ok = has_cls or exact_fit

print(f"\n[A1] SHAPE CHECK", flush=True)
print(f"  N_tok_actual = {N_tok_actual}", flush=True)
print(f"  expected_base (T={T_tok}×H={H_tok}×W={W_tok}) = {expected_base}", flush=True)
print(f"  has_cls = {has_cls}  (N_tok == 8193)", flush=True)
print(f"  exact_fit = {exact_fit}  (N_tok == 8192)", flush=True)
print(f"  D_actual = {D_actual}  (expected 1024)", flush=True)
print(f"  A1_PASS = {a1_ok and D_actual == 1024}", flush=True)

# Strip CLS if present for downstream assertions
if has_cls:
    lhs = lhs_raw[1:]
    print(f"[A1] CLS token stripped → lhs.shape = {tuple(lhs.shape)}", flush=True)
elif exact_fit:
    lhs = lhs_raw
    print(f"[A1] No CLS token — lhs.shape = {tuple(lhs.shape)}", flush=True)
else:
    print(f"[A1] UNEXPECTED N_tok={N_tok_actual} — neither 8192 nor 8193. "
          f"Update _STRUCTURED_POOLING_SPEC and report to architect.", flush=True)
    lhs = lhs_raw  # continue for diagnostics

# ═══════════════════════════════════════════════════════════════════════════
# ASSERTION 2: Spatial autocorrelation — token ordering sanity
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n[A2] SPATIAL AUTOCORRELATION CHECK", flush=True)
print(f"  Hypothesis: reshape(N_base=8192, D) → (T={T_tok}, H={H_tok}, W={W_tok}, D)",
      flush=True)
print(f"  Assumes C-order (T, H, W) token layout.", flush=True)

import torch.nn.functional as F

a2_ok = False
a2_detail = {}

try:
    # Reshape to spatial-temporal grid and take temporal mean → (H, W, D)
    lhs_base = lhs[:expected_base] if lhs.shape[0] >= expected_base else lhs
    grid = lhs_base.view(T_tok, H_tok, W_tok, D_actual)  # (T, H, W, D)
    grid_mean = grid.float().mean(dim=0)                  # (H, W, D)

    # Adjacent pairs: (row=0,col=0)↔(0,1), (0,0)↔(1,0), (7,7)↔(7,8), (7,7)↔(8,7)
    adj_pairs = [
        (grid_mean[0, 0],  grid_mean[0, 1]),
        (grid_mean[0, 0],  grid_mean[1, 0]),
        (grid_mean[7, 7],  grid_mean[7, 8]),
        (grid_mean[7, 7],  grid_mean[8, 7]),
        (grid_mean[15, 15], grid_mean[14, 15]),
        (grid_mean[15, 15], grid_mean[15, 14]),
    ]
    # Distant pairs: opposite corners + centre
    far_pairs = [
        (grid_mean[0, 0],  grid_mean[15, 15]),
        (grid_mean[0, 15], grid_mean[15, 0]),
        (grid_mean[0, 0],  grid_mean[8, 8]),
        (grid_mean[0, 0],  grid_mean[15, 0]),
        (grid_mean[0, 0],  grid_mean[0, 15]),
    ]

    def _cos(a, b):
        return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()

    cos_adj_list = [_cos(a, b) for a, b in adj_pairs]
    cos_far_list = [_cos(a, b) for a, b in far_pairs]
    mean_cos_adj = float(np.mean(cos_adj_list))
    mean_cos_far = float(np.mean(cos_far_list))

    print(f"  adjacent  cosine sims: {[round(c, 4) for c in cos_adj_list]}", flush=True)
    print(f"  distant   cosine sims: {[round(c, 4) for c in cos_far_list]}", flush=True)
    print(f"  mean_cos_adjacent = {mean_cos_adj:.4f}", flush=True)
    print(f"  mean_cos_distant  = {mean_cos_far:.4f}", flush=True)

    a2_ok = mean_cos_adj > mean_cos_far
    a2_detail = {
        "mean_cos_adjacent": mean_cos_adj,
        "mean_cos_distant":  mean_cos_far,
        "cos_adj_list": [round(c, 4) for c in cos_adj_list],
        "cos_far_list": [round(c, 4) for c in cos_far_list],
    }

    if a2_ok:
        print(f"  A2_PASS: adjacent > distant — (T,H,W) C-order reshape confirmed",
              flush=True)
    else:
        print(f"  A2_FAIL: adjacent ({mean_cos_adj:.4f}) <= distant ({mean_cos_far:.4f})", flush=True)
        print(f"  Token ordering may NOT be (T,H,W) C-order.", flush=True)
        print(f"  DO NOT proceed to full extraction. Report these numbers.", flush=True)

except Exception as e:
    a2_ok = False
    a2_detail = {"error": str(e)}
    print(f"  A2 EXCEPTION: {e}", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# ASSERTION 3: Structured feature shape and health
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n[A3] STRUCTURED FEATURE CHECK  (spec: structured_13312)", flush=True)
a3_ok = False
a3_detail = {}
feat = None

try:
    lhs_for_pool = lhs[:expected_base] if lhs.shape[0] >= expected_base else lhs
    t_pool = time.time()
    feat = _pool_structured(lhs_for_pool)
    pool_secs = time.time() - t_pool

    feat_t = torch.from_numpy(feat)
    L2     = float(feat_t.norm())
    finite = bool(torch.isfinite(feat_t).all())
    nonzero = bool((feat_t.abs().sum() > 0))
    shape_ok = (feat.shape[0] == spec["total_dims"])

    print(f"  feat.shape = {feat.shape}  (expected ({spec['total_dims']},))", flush=True)
    print(f"  L2 = {L2:.4f}  finite = {finite}  nonzero = {nonzero}  "
          f"shape_ok = {shape_ok}", flush=True)
    print(f"  pool_secs = {pool_secs:.3f}", flush=True)

    # Per-component breakdown using spec layout
    for comp in spec["layout"]:
        s, e = comp["slice"]
        c = feat_t[s:e]
        print(f"  {comp['name']:30s}: mean={c.mean():.4f}  std={c.std():.4f}  "
              f"min={c.min():.4f}  max={c.max():.4f}", flush=True)
        a3_detail[comp["name"]] = {
            "mean": round(c.mean().item(), 4),
            "std":  round(c.std().item(), 4),
            "min":  round(c.min().item(), 4),
            "max":  round(c.max().item(), 4),
        }

    a3_ok = shape_ok and finite and nonzero
    a3_detail["shape"] = list(feat.shape)
    a3_detail["L2"]    = round(L2, 4)
    a3_detail["finite"] = finite
    a3_detail["nonzero"] = nonzero
    a3_detail["pool_secs"] = round(pool_secs, 3)
    print(f"  A3_PASS = {a3_ok}", flush=True)

except Exception as e:
    a3_ok = False
    a3_detail = {"error": str(e)}
    print(f"  A3 EXCEPTION: {e}", flush=True)

# ═══════════════════════════════════════════════════════════════════════════
# Overall verdict
# ═══════════════════════════════════════════════════════════════════════════
a1_ok_final = a1_ok and (D_actual == 1024)
all_pass = a1_ok_final and a2_ok and a3_ok

print(f"\n[VERDICT]", flush=True)
print(f"  A1 (shape/CLS)        = {'PASS' if a1_ok_final else 'FAIL'}", flush=True)
print(f"  A2 (spatial autocorr) = {'PASS' if a2_ok else 'FAIL'}", flush=True)
print(f"  A3 (structured feat)  = {'PASS' if a3_ok else 'FAIL'}", flush=True)
print(f"  OVERALL               = {'PASS' if all_pass else 'FAIL'}", flush=True)

if not a2_ok:
    print(f"\n  [WARN] A2 FAIL: do NOT push the full extraction kernel until the",
          flush=True)
    print(f"  architect has reviewed the spatial autocorrelation numbers above.",
          flush=True)

diag = {
    "model_dir": MODEL_DIR,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.cuda.is_available(),
    "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
    "pixel_values_shape": list(pv_shape),
    "forward_secs": round(fwd_secs, 3),
    "model_load_secs": round(model_load_secs, 1),
    "A1_shape": {
        "N_tok_actual": N_tok_actual,
        "D_actual": D_actual,
        "expected_base": expected_base,
        "has_cls": has_cls,
        "exact_fit": exact_fit,
        "pass": a1_ok_final,
    },
    "A2_spatial_autocorr": dict(a2_detail, **{"pass": a2_ok}),
    "A3_structured_feat": dict(a3_detail, **{"pass": a3_ok}),
    "pooling_spec": spec,
    "verdict": "PASS" if all_pass else "FAIL",
}
(WORK / "diag.json").write_text(json.dumps(diag, indent=2))
print(f"\n[diag] {_t()} wrote diag.json  verdict={diag['verdict']}", flush=True)
print(json.dumps(diag, indent=2), flush=True)

# STOP — do not run the full extraction from this kernel.
# Push reprobe_extract only after architect reviews diag.json.
sys.exit(0 if all_pass else 1)
