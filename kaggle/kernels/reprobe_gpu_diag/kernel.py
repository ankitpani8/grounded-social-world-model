"""Phase 0 reprobe — GPU diagnostic (1 window).

Confirms before the full extraction:
  1. Model loads from the mount (no network).
  2. last_hidden_state.shape is (1, N_tok, 1024).
     For vitl-fpc64-256 we expect N_tok=8192 (T=32×H=16×W=16)
     or 8193 if a CLS token is prepended.
  3. The structured_7168 pooling runs without error and produces a
     (7168,) vector with finite L2.
  4. Reports the exact token layout so the pooling reshape can be verified.

Outputs diag.json to /kaggle/working.
Verdict=PASS iff shape is as expected AND L2 is finite AND >0.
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
BUDGET_S = 6 * 60.0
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
            print(f"[WD] elapsed {elapsed:.0f}s >= {BUDGET_S+GRACE_S:.0f}s — os._exit(124)",
                  flush=True)
            time.sleep(0.5)
            os._exit(124)
        if elapsed - last >= 15.0:
            print(f"[WD] heartbeat elapsed={elapsed:.0f}s", flush=True)
            last = elapsed
        time.sleep(2)


threading.Thread(target=_watchdog, name="watchdog", daemon=True).start()
print(f"[diag] watchdog armed  budget={BUDGET_S:.0f}s  grace={GRACE_S:.0f}s", flush=True)


def _t() -> str:
    return f"[+{time.time() - T_START:.1f}s]"


# ── Secrets ──────────────────────────────────────────────────────────────────

SECRETS = Path("/kaggle/input/gswm-secrets")


def _read_token(name: str):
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

# ── Clone repo + minimal pip installs ────────────────────────────────────────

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

from gswm.backbone.vjepa2_extract import _STRUCTURED_POOLING_SPEC, _extract_one_structured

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
      f"params={n_params/1e6:.1f}M  device={dev}", flush=True)

# ── Synthetic forward pass — inspect last_hidden_state ────────────────────────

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

lhs = out.last_hidden_state  # (B, N_tok, D)
lhs_shape = tuple(lhs.shape)
print(f"[diag] {_t()} last_hidden_state.shape={lhs_shape}  fwd={fwd_secs:.3f}s",
      flush=True)

# Detailed token layout
B, N_tok, D = lhs_shape
spec = _STRUCTURED_POOLING_SPEC
T_tok = spec["T_tok"]  # 32
H_tok = spec["H_tok"]  # 16
W_tok = spec["W_tok"]  # 16
expected_base = T_tok * H_tok * W_tok  # 8192
has_cls = (N_tok == expected_base + 1)
layout_ok = (N_tok == expected_base) or has_cls
print(f"[diag] {_t()} token layout check: "
      f"N_tok={N_tok}  expected_base={expected_base}  "
      f"has_cls={has_cls}  layout_ok={layout_ok}  D={D}", flush=True)

# ── Test structured pooling on real output ────────────────────────────────────

# Patch: move tensors to CPU for the structured extractor
# (it calls model internally; we can't call it directly with pre-computed lhs)
# So we rerun extraction via the full function on the synthetic window.
print(f"[diag] {_t()} testing _extract_one_structured …", flush=True)
t_s = time.time()
try:
    feat = _extract_one_structured(model, proc, fake)
    struct_ok = True
    struct_err = None
except Exception as e:
    feat = None
    struct_ok = False
    struct_err = str(e)
struct_secs = time.time() - t_s

if struct_ok:
    feat_t = torch.from_numpy(feat)
    L2 = float(feat_t.norm())
    finite = bool(torch.isfinite(feat_t).all())
    nonzero = bool((feat_t.abs().sum() > 0))
    print(f"[diag] {_t()} structured feat shape={feat.shape}  "
          f"L2={L2:.3f}  finite={finite}  nonzero={nonzero}  "
          f"time={struct_secs:.3f}s", flush=True)
    # Component-wise stats
    g_mean = feat[:1024]
    g_max  = feat[1024:2048]
    sp2x2  = feat[2048:6144]
    t_std  = feat[6144:7168]
    print(f"[diag]   global_mean: mean={g_mean.mean():.4f}  std={g_mean.std():.4f}",
          flush=True)
    print(f"[diag]   global_max:  mean={g_max.mean():.4f}  std={g_max.std():.4f}",
          flush=True)
    print(f"[diag]   sp2x2_tmean: mean={sp2x2.mean():.4f}  std={sp2x2.std():.4f}",
          flush=True)
    print(f"[diag]   temporal_std:mean={t_std.mean():.4f}  std={t_std.std():.4f}",
          flush=True)
else:
    L2 = None
    finite = False
    nonzero = False
    print(f"[diag] _extract_one_structured FAILED: {struct_err}", flush=True)

# ── Verdict ──────────────────────────────────────────────────────────────────

verdict = (
    "PASS"
    if (layout_ok and struct_ok and finite and nonzero and D == 1024
        and (feat is not None and feat.shape[0] == spec["total_dims"]))
    else "FAIL"
)

diag = {
    "model_dir": MODEL_DIR,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.cuda.is_available(),
    "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
    "pixel_values_shape": list(pv_shape),
    "last_hidden_state_shape": list(lhs_shape),
    "N_tok": N_tok,
    "D": D,
    "expected_base_N_tok": expected_base,
    "has_cls_token": has_cls,
    "layout_ok": layout_ok,
    "forward_secs": round(fwd_secs, 3),
    "model_load_secs": round(model_load_secs, 1),
    "structured_pooling_ok": struct_ok,
    "structured_pooling_err": struct_err,
    "structured_feature_shape": (list(feat.shape) if feat is not None else None),
    "structured_feature_L2": round(L2, 4) if L2 is not None else None,
    "structured_feature_finite": finite,
    "structured_feature_nonzero": nonzero,
    "structured_pooling_secs": round(struct_secs, 3),
    "pooling_spec": spec,
    "verdict": verdict,
}
(WORK / "diag.json").write_text(json.dumps(diag, indent=2))
print(f"[diag] {_t()} wrote diag.json  verdict={verdict}", flush=True)
print(json.dumps(diag, indent=2), flush=True)

sys.exit(0 if verdict == "PASS" else 1)
