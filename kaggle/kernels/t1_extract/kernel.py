"""T1 · V-JEPA 2 feature extraction — Kaggle GPU kernel (v4).

Hardened over v1-v3 (all of which idled with 0 shards on HF):

  * Drops ``pip install -U transformers`` — the Kaggle base image already
    ships a transformers version that imports VJEPA2Model.  A second
    network call on a fresh container was an unnecessary suspect.
  * V-JEPA 2 weights mounted via ``model_sources`` instead of downloaded
    at runtime; ``AutoModel.from_pretrained(model_dir, local_files_only=True)``
    can't fall back to a network fetch.
  * Watchdog thread armed at process start, BEFORE any blocking call
    (git clone, pip install, gswm import, model load) — the previous
    in-loop wall-clock check could never fire because execution never
    returned to the loop.
  * stdout/stderr reconfigured line-buffered + tee'd to
    ``/kaggle/working/run.log`` so the watchdog's kill message + the
    last live print before a hang both land on disk.

Reads tokens from ``/kaggle/input/gswm-secrets/{hf,wandb}.txt``.  Never
echoes a token value.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# ── Hardened logging — must come before any other work ─────────────────────

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
LOG_FH = open(WORK / "run.log", "w", buffering=1)


class _Tee:
    """Mirror to /kaggle/working/run.log so a hang still leaves a trail.

    Implements the full file-protocol attributes transformers + tqdm probe
    (isatty, fileno, encoding, writable/readable) — without these,
    AutoModel.from_pretrained raises AttributeError immediately.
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


# ── Outer watchdog — armed BEFORE any import/network/install ───────────────

T_START = time.time()
# Covers setup + extraction.  run_extraction enforces a narrower in-loop
# budget; this is the ultimate backstop.
OUTER_BUDGET_S = 55 * 60.0   # 55 min total kernel budget
OUTER_GRACE_S = 60.0


def _outer_watchdog() -> None:
    last = 0.0
    while True:
        elapsed = time.time() - T_START
        if elapsed >= OUTER_BUDGET_S + OUTER_GRACE_S:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
                os.fsync(LOG_FH.fileno())
            except Exception:
                pass
            print(f"[OWD] elapsed {elapsed:.0f}s "
                  f">= {OUTER_BUDGET_S + OUTER_GRACE_S:.0f}s — os._exit(124)",
                  flush=True)
            try:
                sys.stdout.flush()
                os.fsync(LOG_FH.fileno())
            except Exception:
                pass
            time.sleep(0.5)
            os._exit(124)
        if elapsed - last >= 30.0:
            print(f"[OWD] heartbeat elapsed={elapsed:.0f}s", flush=True)
            last = elapsed
        time.sleep(2)


threading.Thread(target=_outer_watchdog, name="outer_watchdog",
                 daemon=True).start()
print(f"[T1] outer watchdog armed  budget={OUTER_BUDGET_S:.0f}s  "
      f"grace={OUTER_GRACE_S:.0f}s", flush=True)


def _t() -> str:
    return f"[+{time.time() - T_START:.1f}s]"


# ── Secrets ─────────────────────────────────────────────────────────────────

SECRETS = Path("/kaggle/input/gswm-secrets")


def _read_token(name: str) -> str | None:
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
wandb_token = _read_token("wandb")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
if wandb_token:
    os.environ["WANDB_API_KEY"] = wandb_token
# wandb re-enabled: the v1-v3 hang was the P100/sm_60 + cu128 mismatch,
# not wandb.init (T0 already proved Kaggle→W&B works).  T4 pin removes
# the GPU root cause, so we want the W&B run id back in provenance.
os.environ["WANDB_MODE"] = "online"
print(f"[T1] {_t()} hf_token_present={hf_token is not None}  "
      f"wandb_token_present={wandb_token is not None}  "
      f"WANDB_MODE={os.environ['WANDB_MODE']}", flush=True)


# ── Env probe ──────────────────────────────────────────────────────────────

try:
    import torch
    print(f"[T1] {_t()} torch={torch.__version__}  "
          f"cuda={torch.cuda.is_available()}  "
          f"devices={torch.cuda.device_count()}", flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        sm = cap[0] * 10 + cap[1]
        print(f"[T1]   gpu={gpu_name}  sm_{sm}", flush=True)
        # Fail fast on an unsupported GPU (e.g. P100 / sm_60 + torch 2.10
        # + cu128 — the model loads but the first forward pass hangs in
        # the CUDA driver, holding the GIL, so the watchdog never runs).
        if sm < 70:
            print(f"[T1] ABORT: PyTorch {torch.__version__} requires sm_70+ "
                  f"but Kaggle assigned {gpu_name} (sm_{sm}). Re-push.",
                  flush=True)
            sys.exit(3)
except Exception as e:
    print(f"[T1] torch import failed: {e}", flush=True)

try:
    import transformers
    print(f"[T1] {_t()} transformers={transformers.__version__} "
          f"(NOT upgrading at runtime — base image only)", flush=True)
    from transformers import AutoModel  # noqa: F401  smoke import check
    from transformers import AutoVideoProcessor  # noqa: F401
    print(f"[T1] {_t()} AutoModel + AutoVideoProcessor importable", flush=True)
except Exception as e:
    print(f"[T1] transformers/VJEPA2 import failed: {e}", flush=True)
    sys.exit(1)


# ── Discover model mount ───────────────────────────────────────────────────

candidates = list(Path("/kaggle/input").rglob("config.json"))
print(f"[T1] {_t()} config.json found in {len(candidates)} location(s):",
      flush=True)
for c in candidates:
    print(f"   {c}", flush=True)
if not candidates:
    print("[T1] ABORT: no model mounted under /kaggle/input", flush=True)
    sys.exit(2)
MODEL_DIR = str(candidates[0].parent)
print(f"[T1] {_t()} model_dir={MODEL_DIR}", flush=True)


# ── Clone repo + install non-transformers deps only ────────────────────────

REPO = WORK / "repo"
REPO_URL = "https://github.com/ankitpani8/grounded-social-world-model.git"
BRANCH = "phase-0"

if not REPO.exists():
    print(f"[T1] {_t()} git clone {BRANCH} …", flush=True)
    subprocess.run(
        ["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)],
        check=True,
    )
    print(f"[T1] {_t()} repo cloned", flush=True)

# webdataset + av are not in Kaggle's base image; install just those.
# Deliberately NOT upgrading transformers — its current version is what
# imported AutoModel + AutoVideoProcessor + VJEPA2Model above.
print(f"[T1] {_t()} pip install webdataset av …", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "webdataset", "av"],
    check=True,
)
print(f"[T1] {_t()} pip install -e gswm …", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO)],
    check=True,
)
print(f"[T1] {_t()} pip installs done", flush=True)

sys.path.insert(0, str(REPO))
from gswm.backbone.vjepa2_extract import ExtractConfig, run_extraction


# ── Run extraction ─────────────────────────────────────────────────────────

cfg = ExtractConfig(
    phase="phase0",
    task="T1",
    experiment="phase0-t1-vjepa-ext",
    model_id="facebook/vjepa2-vitl-fpc64-256",
    model_dir=MODEL_DIR,                   # mount, no network
    dataset_id="facebook/seamless-interaction",
    dataset_prefix="improvised/dev/",
    target_per_class=50,
    n_classes=8,
    window_frames=64,
    window_stride=64,
    min_valid_frac=0.5,
    shard_size=50,
    max_short_side=320,
    max_sessions_scan=200,
    max_windows_scanned=8_000,
    wall_clock_budget_seconds=2700.0,   # 45-min in-loop ceiling
    watchdog_grace_seconds=120.0,       # extractor's own watchdog grace
    use_probe_shard_paths=True,
    probe_chunks=1,
    probe_shards_per_chunk=30,
    output_dir=WORK,
    hf_token=hf_token,
    wandb_token=wandb_token,
    device_map="auto",
    seed=0,
)

print(f"[T1] {_t()} entering run_extraction()", flush=True)
prov = run_extraction(cfg)

out = WORK / "t1_provenance.json"
out.write_text(json.dumps(prov, indent=2))
print(f"[T1] {_t()} provenance → {out}", flush=True)
print(json.dumps(prov, indent=2), flush=True)
sys.exit(0 if prov.get("verdict") == "T1_COMPLETE" else 1)
