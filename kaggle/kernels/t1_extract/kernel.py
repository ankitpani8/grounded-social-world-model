"""T1 · V-JEPA 2 feature extraction — Kaggle GPU kernel.

Thin wrapper that:
  1. Reads ``hf.txt`` / ``wandb.txt`` from the private ``gswm-secrets`` dataset.
  2. Clones the ``phase-0`` branch of the repo (so the kernel runs the exact
     code in the commit pushed alongside it).
  3. Installs the gswm package + V-JEPA 2 deps (transformers, webdataset, av).
  4. Delegates to ``gswm.backbone.vjepa2_extract.run_extraction`` — the
     pipeline writes shards to HF + ``/kaggle/working``, consolidates, and
     updates ``experiments/phase0/provenance.json`` (mirrored locally).

GPU: required (T4×2 or P100 both fit ViT-L fp16).  Internet: required.
Never echoes a token value.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SECRETS = Path("/kaggle/input/gswm-secrets")
WORK = Path("/kaggle/working")
REPO = WORK / "repo"
REPO_URL = "https://github.com/ankitpani8/grounded-social-world-model.git"
BRANCH = "phase-0"


def _read_token(name: str) -> str | None:
    """Read a token from /kaggle/input/gswm-secrets/<name>.txt — never print it."""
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


def _log(msg: str) -> None:
    print(msg, flush=True)


class _Tee:
    """Mirror stdout/stderr to /kaggle/working/run.log so a hang or timeout
    leaves a forensic trail in the kernel output."""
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


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    log_fh = open(WORK / "run.log", "w", buffering=1)  # line-buffered
    sys.stdout = _Tee(sys.__stdout__, log_fh)
    sys.stderr = _Tee(sys.__stderr__, log_fh)

    hf_token = _read_token("hf")
    wandb_token = _read_token("wandb")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    if wandb_token:
        os.environ["WANDB_API_KEY"] = wandb_token
    # v3: isolate wandb as a suspected hang cause — v1+v2 both stalled before
    # the first shard flush; wandb.init(online) can block silently on a slow
    # Kaggle→W&B connection.  Disable until we confirm the rest is healthy.
    os.environ["WANDB_MODE"] = "disabled"
    _log(f"[T1] hf_token_present={hf_token is not None}  "
         f"wandb_token_present={wandb_token is not None}  "
         f"WANDB_MODE={os.environ.get('WANDB_MODE')}")

    # GPU visibility (logged but not gating — surfaces config issues fast).
    try:
        import torch
        _log(f"[T1] torch={torch.__version__}  "
             f"cuda={torch.cuda.is_available()}  "
             f"devices={torch.cuda.device_count()}")
    except Exception as e:
        _log(f"[T1] torch import failed: {e}")

    # Clone the matching commit of the repo so the kernel runs versioned code.
    if not REPO.exists():
        subprocess.run(
            ["git", "clone", "--branch", BRANCH, "--depth", "1", REPO_URL, str(REPO)],
            check=True,
        )

    # Deps (transformers must be -U for VJEPA2; av + webdataset are required).
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "webdataset", "av"],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO)],
        check=True,
    )

    sys.path.insert(0, str(REPO))
    from gswm.backbone.vjepa2_extract import ExtractConfig, run_extraction

    cfg = ExtractConfig(
        phase="phase0",
        task="T1",
        experiment="phase0-t1-vjepa-ext",
        model_id="facebook/vjepa2-vitl-fpc64-256",
        dataset_id="facebook/seamless-interaction",
        dataset_prefix="improvised/dev/",
        # v1 ran 2.5h with 0 shards uploaded — likely got stuck somewhere
        # before the first shard flush. v2 cuts the initial target so even
        # heavy class skew finishes within budget, and the wall-clock cap +
        # progress.json checkpoints guarantee termination + forensic trail.
        target_per_class=50,
        n_classes=8,
        window_frames=64,
        window_stride=64,
        min_valid_frac=0.5,
        shard_size=50,
        max_short_side=320,
        max_sessions_scan=200,
        max_windows_scanned=8_000,
        wall_clock_budget_seconds=2700.0,  # 45 min hard ceiling
        watchdog_grace_seconds=120.0,
        # v3: skip list_repo_files (huge dataset) — probe a small numbered
        # shard layout instead. 1 chunk × 30 shards = at most 30 HEAD checks.
        use_probe_shard_paths=True,
        probe_chunks=1,
        probe_shards_per_chunk=30,
        output_dir=WORK,
        hf_token=hf_token,
        wandb_token=wandb_token,
        device_map="auto",
        seed=0,
    )

    prov = run_extraction(cfg)

    out = WORK / "t1_provenance.json"
    out.write_text(json.dumps(prov, indent=2))
    _log(f"[T1] provenance → {out}")
    _log(json.dumps(prov, indent=2))
    return 0 if prov.get("verdict") == "T1_COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())
