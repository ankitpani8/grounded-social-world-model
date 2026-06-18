"""Phase 0 reprobe — structured-pooling V-JEPA 2 feature extraction.

Key changes vs T1:
  - pooling_mode="structured_13312": structure-preserving 13312-dim features
    (global_mean + global_max + spatial_3x3_tmean + temporal_std + temporal_max_abs_diff).
  - experiment="phase0-reprobe-structured": new HF dir; T1 features untouched.
  - target_per_class=150, probe_chunks=3: scans more shards → ~80–100 convs.
  - All other hardening (T4 pin, watchdog, resume, dual-write) carried forward.

Prerequisite: reprobe_gpu_diag must have passed (diag.json verdict=PASS).
"""
from __future__ import annotations

import json
import os
import subprocess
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

# ── Outer watchdog ────────────────────────────────────────────────────────────

T_START = time.time()
OUTER_BUDGET_S = 55 * 60.0
OUTER_GRACE_S  = 60.0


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
            print(f"[OWD] elapsed {elapsed:.0f}s >= "
                  f"{OUTER_BUDGET_S + OUTER_GRACE_S:.0f}s — os._exit(124)",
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
print(f"[reprobe] outer watchdog armed  budget={OUTER_BUDGET_S:.0f}s  "
      f"grace={OUTER_GRACE_S:.0f}s", flush=True)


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


hf_token    = _read_token("hf")
wandb_token = _read_token("wandb")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
if wandb_token:
    os.environ["WANDB_API_KEY"] = wandb_token
os.environ["WANDB_MODE"] = "online"
print(f"[reprobe] {_t()} hf_token_present={hf_token is not None}  "
      f"wandb_token_present={wandb_token is not None}  "
      f"WANDB_MODE={os.environ['WANDB_MODE']}", flush=True)

# ── GPU + transformers check ──────────────────────────────────────────────────

try:
    import torch
    print(f"[reprobe] {_t()} torch={torch.__version__}  "
          f"cuda={torch.cuda.is_available()}  "
          f"devices={torch.cuda.device_count()}", flush=True)
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        sm = cap[0] * 10 + cap[1]
        print(f"[reprobe]   gpu={gpu_name}  sm_{sm}", flush=True)
        if sm < 70:
            print(f"[reprobe] ABORT: sm_{sm} < 70 (P100 / old GPU) — re-push.",
                  flush=True)
            sys.exit(3)
except Exception as e:
    print(f"[reprobe] torch FAILED: {e}", flush=True)

try:
    import transformers
    from transformers import AutoModel  # noqa
    from transformers import AutoVideoProcessor  # noqa
    print(f"[reprobe] {_t()} transformers={transformers.__version__}  "
          f"AutoModel+AutoVideoProcessor importable", flush=True)
except Exception as e:
    print(f"[reprobe] transformers FAILED: {e}", flush=True)
    sys.exit(1)

# ── Discover model mount ──────────────────────────────────────────────────────

candidates = list(Path("/kaggle/input").rglob("config.json"))
if not candidates:
    print("[reprobe] ABORT: no model mounted under /kaggle/input", flush=True)
    sys.exit(2)
MODEL_DIR = str(candidates[0].parent)
print(f"[reprobe] {_t()} model_dir={MODEL_DIR}", flush=True)

# ── Clone + install ───────────────────────────────────────────────────────────

REPO = WORK / "repo"
REPO_URL = "https://github.com/ankitpani8/grounded-social-world-model.git"
BRANCH = "phase-0"

if not REPO.exists():
    print(f"[reprobe] {_t()} git clone {BRANCH} …", flush=True)
    subprocess.run(
        ["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)],
        check=True,
    )
    print(f"[reprobe] {_t()} repo cloned", flush=True)

print(f"[reprobe] {_t()} pip install webdataset av …", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "webdataset", "av"],
    check=True,
)
print(f"[reprobe] {_t()} pip install -e gswm …", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO)],
    check=True,
)
print(f"[reprobe] {_t()} pip installs done", flush=True)

sys.path.insert(0, str(REPO))
from gswm.backbone.vjepa2_extract import ExtractConfig, run_extraction

# ── Run extraction ────────────────────────────────────────────────────────────

cfg = ExtractConfig(
    phase="phase0",
    task="reprobe_extract",
    experiment="phase0-reprobe-structured",

    model_id="facebook/vjepa2-vitl-fpc64-256",
    model_dir=MODEL_DIR,
    dataset_id="facebook/seamless-interaction",
    dataset_prefix="improvised/dev/",

    # Structured pooling: the key change vs T1.
    pooling_mode="structured_13312",

    # BREADTH RUN — goal: ≥80 distinct conversations (was 19 after T1b).
    # Strategy: cap windows per conversation at 10 so GPU budget buys new
    # conversations rather than depth inside the same 19.
    #   target_per_class=9999: no emotion-class cap — let all windows through.
    #   max_windows_per_conversation=10: hard conv-level cap (new in vjepa2_extract).
    #   probe_chunks=8 × 20 shards = 160 shard paths (vs 60 before).
    #   ~1.5 convs/shard × 160 shards = ~240 candidate conversations.
    # Expected per run: ~27 new shards × 1.5 convs × 10 windows = ~400 new
    # windows, +~40 new convs.  ~2–3 resumed runs reach ≥80 distinct convs.
    target_per_class=9999,
    n_classes=8,
    max_windows_per_conversation=10,
    use_probe_shard_paths=True,
    probe_chunks=8,
    probe_shards_per_chunk=20,
    max_sessions_scan=2000,
    max_windows_scanned=50_000,

    window_frames=64,
    window_stride=64,
    min_valid_frac=0.5,
    shard_size=100,
    max_short_side=320,

    # With conv cap=10, GPU time per new shard ≈ 20×1.8s=36s vs 133s before.
    # Shard streaming ≈ 52s/shard.  ~27 shards fit in 40 min active budget.
    # Outer watchdog is 55 min; give loop 45 min.
    wall_clock_budget_seconds=2700.0,
    watchdog_grace_seconds=120.0,

    output_dir=WORK,
    hf_token=hf_token,
    wandb_token=wandb_token,
    device_map="auto",
    seed=0,
)

CONV_TARGET = 80

print(f"[reprobe] {_t()} entering run_extraction() "
      f"(pooling_mode={cfg.pooling_mode}, "
      f"max_windows_per_conversation={cfg.max_windows_per_conversation}, "
      f"experiment={cfg.experiment}, "
      f"conv_target={CONV_TARGET})", flush=True)
prov = run_extraction(cfg)

n_convs = prov.get("n_distinct_conversations", 0)
print(f"[reprobe] {_t()} distinct_conversations={n_convs}  target={CONV_TARGET}", flush=True)

out = WORK / "reprobe_provenance.json"
out.write_text(json.dumps(prov, indent=2))
print(f"[reprobe] {_t()} provenance → {out}", flush=True)
print(json.dumps(prov, indent=2), flush=True)
# Exit 0 only when conversation target reached; otherwise re-push to resume.
sys.exit(0 if n_convs >= CONV_TARGET else 1)
