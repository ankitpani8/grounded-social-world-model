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


def main() -> int:
    hf_token = _read_token("hf")
    wandb_token = _read_token("wandb")
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    if wandb_token:
        os.environ["WANDB_API_KEY"] = wandb_token
    _log(f"[T1] hf_token_present={hf_token is not None}  "
         f"wandb_token_present={wandb_token is not None}")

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
        target_per_class=100,
        n_classes=8,
        window_frames=64,
        window_stride=64,
        min_valid_frac=0.5,
        shard_size=100,
        max_short_side=320,
        max_sessions_scan=400,
        # Rare-class safety net: stop hunting once we've enumerated this many
        # windows, regardless of class balance. Balanced accuracy tolerates
        # skew; the GPU budget is the bigger risk.
        max_windows_scanned=20_000,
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
