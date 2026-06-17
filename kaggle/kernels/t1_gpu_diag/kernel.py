"""T1 GPU diagnostic — confirm the model_sources mount + per-window forward time.

Five-minute kernel, no extraction, no HF upload. Exclusively answers:

  * Does ``model_sources: ["minhtrthn/vjepa2/pyTorch/default/1"]`` mount the
    V-JEPA 2 ViT-L weights under ``/kaggle/input/...`` so
    ``AutoModel.from_pretrained(local_dir, local_files_only=True)`` works with
    NO network call?
  * How long is one ``(1, 64, 3, 256, 256) fp16`` forward pass on the kernel's
    GPU?  Project that to 800 windows and report whether it fits the budget.

Hardened belt-and-suspenders:
  * stdout reconfigured line-buffered.
  * Tee to ``/kaggle/working/run.log`` so a hang or os._exit still leaves
    a forensic trail.
  * Watchdog thread armed BEFORE any blocking import / load, with explicit
    flush + 0.5 s drain before ``os._exit(124)`` — this is the same backstop
    the v1/v2/v3 extractor relied on.  We're proving here that it actually
    fires AND that its prints land in the log.

Result is also written to ``/kaggle/working/diag.json`` so the timings
survive the kernel output pull.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

# ── Hardened logging (do this BEFORE any other import) ──────────────────────

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
LOG_FH = open(WORK / "run.log", "w", buffering=1)  # line-buffered on disk


class _Tee:
    """Mirror stdout/stderr to /kaggle/working/run.log so a hang still leaves
    a forensic trail.  flush() is called after every write so prints land
    immediately even if the process is later killed by os._exit().

    Implements the file-protocol attributes (``isatty``, ``fileno``,
    ``encoding``, ``writable``, ``readable``) that transformers + tqdm
    expect — without these, ``AutoModel.from_pretrained`` raises
    ``AttributeError: '_Tee' object has no attribute 'isatty'`` (the bug
    that ERROR'd v1 of this diagnostic in 30 s).
    """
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
        # tqdm calls fileno() for terminal-width probing; delegate to the
        # real stdout (the first stream).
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


# ── Watchdog: armed BEFORE any blocking call ────────────────────────────────

T_START = time.time()
WATCHDOG_BUDGET_S = 4 * 60.0     # 4 min budget; diag should finish in ~2
WATCHDOG_GRACE_S = 60.0          # +60 s drain window


def _watchdog() -> None:
    """Daemon thread: heartbeat every 15 s, hard-kill at budget + grace.
    Calls sys.stdout.flush + os.fsync(stdout) before os._exit(124) so the
    kill message lands in /kaggle/working/run.log."""
    last_heartbeat = 0.0
    while True:
        elapsed = time.time() - T_START
        if elapsed >= WATCHDOG_BUDGET_S + WATCHDOG_GRACE_S:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
                os.fsync(LOG_FH.fileno())
            except Exception:
                pass
            print(f"[WD] elapsed {elapsed:.0f}s "
                  f">= {WATCHDOG_BUDGET_S + WATCHDOG_GRACE_S:.0f}s — "
                  f"os._exit(124)", flush=True)
            try:
                sys.stdout.flush()
                os.fsync(LOG_FH.fileno())
            except Exception:
                pass
            time.sleep(0.5)  # let the write drain to disk
            os._exit(124)
        if elapsed - last_heartbeat >= 15.0:
            print(f"[WD] heartbeat elapsed={elapsed:.0f}s", flush=True)
            last_heartbeat = elapsed
        time.sleep(2)


threading.Thread(target=_watchdog, name="watchdog", daemon=True).start()
print(f"[diag] watchdog armed  budget={WATCHDOG_BUDGET_S:.0f}s  "
      f"grace={WATCHDOG_GRACE_S:.0f}s", flush=True)


def _t() -> str:
    return f"[+{time.time() - T_START:.1f}s]"


# ── Env probe ────────────────────────────────────────────────────────────────

print(f"[diag] {_t()} py={sys.version.split()[0]}", flush=True)

try:
    import torch
    print(f"[diag] {_t()} torch={torch.__version__}  "
          f"cuda_avail={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        sm = cap[0] * 10 + cap[1]
        print(f"[diag]    devices={torch.cuda.device_count()}  "
              f"name={gpu_name}  sm_{sm}", flush=True)
        # Abort cleanly on a GPU the Kaggle base PyTorch can't drive.
        # PyTorch 2.10.0+cu128 dropped sm_60 (P100).  Loading the model
        # appears to succeed, then the first forward pass hangs in the
        # CUDA driver waiting on a kernel-launch the GPU can't service
        # — that's the v1 hang signature.
        if sm < 70:
            diag = {
                "gpu_name": gpu_name,
                "sm": sm,
                "torch": torch.__version__,
                "verdict": "ABORT_GPU_TOO_OLD",
                "reason": (
                    f"PyTorch {torch.__version__} requires sm_70+, "
                    f"but Kaggle assigned {gpu_name} (sm_{sm}). "
                    f"Re-push the kernel to spin the GPU lottery again "
                    f"or pick T4×2 in the kernel's Settings → Accelerator."
                ),
            }
            (WORK / "diag.json").write_text(json.dumps(diag, indent=2))
            print(f"[diag] ABORT: {diag['reason']}", flush=True)
            sys.exit(3)
    else:
        print(f"[diag]    WARN: no CUDA — forward will run on CPU and be slow",
              flush=True)
except Exception as e:
    print(f"[diag] torch import FAILED: {type(e).__name__}: {e}", flush=True)
    sys.exit(1)

try:
    import transformers
    print(f"[diag] {_t()} transformers={transformers.__version__}", flush=True)
    from transformers import AutoModel, AutoVideoProcessor
    print(f"[diag] {_t()} AutoModel + AutoVideoProcessor imported", flush=True)
except Exception as e:
    print(f"[diag] transformers import FAILED: {type(e).__name__}: {e}",
          flush=True)
    sys.exit(1)


# ── Discover the mounted model ──────────────────────────────────────────────

print(f"[diag] {_t()} /kaggle/input contents:", flush=True)
for entry in sorted(Path("/kaggle/input").iterdir()):
    print(f"   {entry}", flush=True)

candidates = list(Path("/kaggle/input").rglob("config.json"))
print(f"[diag] {_t()} config.json found in {len(candidates)} location(s)",
      flush=True)
for c in candidates:
    print(f"   {c}", flush=True)

if not candidates:
    print(f"[diag] no model config.json mounted — ABORT", flush=True)
    sys.exit(2)

model_dir = str(candidates[0].parent)
print(f"[diag] {_t()} using model_dir={model_dir}", flush=True)
print(f"[diag] {_t()} model_dir listing:", flush=True)
for f in sorted(Path(model_dir).iterdir()):
    try:
        print(f"   {f.name}: {f.stat().st_size:,} bytes", flush=True)
    except Exception:
        print(f"   {f.name}: (unreadable)", flush=True)


# ── Load processor + model from local mount (no network) ────────────────────

t_p = time.time()
print(f"[diag] {_t()} loading AutoVideoProcessor "
      f"(local_files_only=True) …", flush=True)
try:
    proc = AutoVideoProcessor.from_pretrained(model_dir, local_files_only=True)
    proc_load_secs = time.time() - t_p
    print(f"[diag] {_t()} processor loaded in {proc_load_secs:.1f}s  "
          f"class={type(proc).__name__}", flush=True)
except Exception as e:
    print(f"[diag] AutoVideoProcessor.from_pretrained FAILED: "
          f"{type(e).__name__}: {e}", flush=True)
    sys.exit(3)

t_m = time.time()
print(f"[diag] {_t()} loading AutoModel (fp16, device_map=auto, "
      f"local_files_only=True) …", flush=True)
try:
    model = AutoModel.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()
    model_load_secs = time.time() - t_m
    n_params = sum(p.numel() for p in model.parameters())
    dev = next(model.parameters()).device
    dt = next(model.parameters()).dtype
    print(f"[diag] {_t()} model loaded in {model_load_secs:.1f}s  "
          f"class={type(model).__name__}  params={n_params/1e6:.1f}M  "
          f"device={dev}  dtype={dt}", flush=True)
except Exception as e:
    print(f"[diag] AutoModel.from_pretrained FAILED: "
          f"{type(e).__name__}: {e}", flush=True)
    sys.exit(4)


# ── Forward pass on a synthetic clip ────────────────────────────────────────

import numpy as np

fake = np.random.randint(0, 256, size=(64, 569, 320, 3), dtype=np.uint8)
print(f"[diag] {_t()} synthetic clip shape={fake.shape} dtype={fake.dtype}",
      flush=True)

try:
    inputs = proc(fake, return_tensors="pt")
except Exception:
    try:
        inputs = proc(videos=[fake], return_tensors="pt")
    except Exception:
        inputs = proc(list(fake), return_tensors="pt")
pv_shape = tuple(inputs["pixel_values_videos"].shape)
print(f"[diag] {_t()} pixel_values_videos shape={pv_shape}  "
      f"dtype={inputs['pixel_values_videos'].dtype}", flush=True)

device = next(model.parameters()).device
inputs = {k: v.to(device).to(torch.float16) for k, v in inputs.items()}

# Cold forward
t_f = time.time()
with torch.no_grad():
    out = model(**inputs)
if torch.cuda.is_available():
    torch.cuda.synchronize()
forward_cold_secs = time.time() - t_f
feat = out.last_hidden_state.mean(dim=1).squeeze(0).float().cpu()
L2 = float(feat.norm())
print(f"[diag] {_t()} forward (cold) {forward_cold_secs:.3f}s  "
      f"feat_shape={tuple(feat.shape)}  L2={L2:.3f}  "
      f"finite={bool(torch.isfinite(feat).all())}  "
      f"nonzero={bool((feat.abs().sum() > 0))}", flush=True)

# Warm forward (steady-state per-window cost; CUDA kernels are now JITted /
# cudnn-benchmark'd / weights paged in)
t_f2 = time.time()
with torch.no_grad():
    out2 = model(**inputs)
if torch.cuda.is_available():
    torch.cuda.synchronize()
forward_warm_secs = time.time() - t_f2
print(f"[diag] {_t()} forward (warm) {forward_warm_secs:.3f}s", flush=True)

# Third for variance check
t_f3 = time.time()
with torch.no_grad():
    _ = model(**inputs)
if torch.cuda.is_available():
    torch.cuda.synchronize()
forward_third_secs = time.time() - t_f3
print(f"[diag] {_t()} forward (3rd)  {forward_third_secs:.3f}s", flush=True)

projected_800_minutes = (forward_warm_secs * 800) / 60.0
print(f"[diag] {_t()} projected_800_windows_minutes (fwd only): "
      f"{projected_800_minutes:.1f}", flush=True)


# ── Persist result ──────────────────────────────────────────────────────────

diag = {
    "model_dir": model_dir,
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.cuda.is_available(),
    "gpu_name": (torch.cuda.get_device_name(0)
                 if torch.cuda.is_available() else None),
    "processor_class": type(proc).__name__,
    "model_class": type(model).__name__,
    "n_params_million": round(n_params / 1e6, 1),
    "processor_load_secs": round(proc_load_secs, 1),
    "model_load_secs": round(model_load_secs, 1),
    "pixel_values_shape": list(pv_shape),
    "forward_cold_secs": round(forward_cold_secs, 3),
    "forward_warm_secs": round(forward_warm_secs, 3),
    "forward_third_secs": round(forward_third_secs, 3),
    "feature_dim": int(feat.shape[0]),
    "feature_L2": L2,
    "finite": bool(torch.isfinite(feat).all()),
    "nonzero": bool((feat.abs().sum() > 0)),
    "projected_800_windows_minutes_fwd_only": round(projected_800_minutes, 1),
    "watchdog_budget_s": WATCHDOG_BUDGET_S,
    "watchdog_grace_s": WATCHDOG_GRACE_S,
    "verdict": (
        "PASS"
        if (forward_warm_secs < 2.0
            and feat.shape[0] == 1024
            and bool(torch.isfinite(feat).all())
            and bool((feat.abs().sum() > 0)))
        else "FAIL"
    ),
}
(WORK / "diag.json").write_text(json.dumps(diag, indent=2))
print(f"[diag] {_t()} wrote diag.json  verdict={diag['verdict']}", flush=True)
print(json.dumps(diag, indent=2), flush=True)

sys.exit(0 if diag["verdict"] == "PASS" else 1)
