"""HuggingFace Hub persistence for GSWM.

Feature shards  (dataset repo, ankitpani/gswm-seamless-vjepa-feats):
  features/<experiment>/part_{idx:04d}.npz

Model checkpoints (model repo, ankitpani/gswm-<phase>):
  checkpoints/<experiment>/step_{step:07d}.ckpt

Dual-write: on Kaggle kernels, files are also written to /kaggle/working so
they survive the session even if the HF upload fails mid-run.

Adapted from the project's HF checkpoint helpers; see CONVENTIONS.md.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

# Pinned repo IDs — keep in sync with CONVENTIONS.md
FEATURE_REPO_ID = "ankitpani/gswm-seamless-vjepa-feats"

_KAGGLE_WORK = Path("/kaggle/working")


def _api(token: str) -> HfApi:
    return HfApi(token=token)


# ── Feature shards ────────────────────────────────────────────────────────────

def upload_feature_shard(
    experiment: str,
    idx: int,
    array_dict: dict[str, np.ndarray],
    token: str,
    repo_id: str = FEATURE_REPO_ID,
) -> None:
    """Serialise array_dict as .npz and upload to the feature dataset repo.

    Dual-writes to /kaggle/working when running on Kaggle so the shard
    survives a mid-run HF error.
    Layout: features/<experiment>/part_{idx:04d}.npz
    """
    buf = io.BytesIO()
    np.savez(buf, **array_dict)
    buf.seek(0)
    data = buf.read()

    # Dual-write to /kaggle/working
    if _KAGGLE_WORK.exists():
        local = _KAGGLE_WORK / "features" / experiment / f"part_{idx:04d}.npz"
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)

    api = _api(token)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=True)
    api.upload_file(
        path_or_fileobj=io.BytesIO(data),
        path_in_repo=f"features/{experiment}/part_{idx:04d}.npz",
        repo_id=repo_id,
        repo_type="dataset",
    )


def list_feature_shards(
    experiment: str,
    token: str,
    repo_id: str = FEATURE_REPO_ID,
) -> list[int]:
    """Return sorted list of shard indices already on HF Hub (for resume)."""
    api = _api(token)
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset")
    except Exception:
        return []
    prefix = f"features/{experiment}/part_"
    indices: list[int] = []
    for f in files:
        if f.startswith(prefix) and f.endswith(".npz"):
            m = re.search(r"part_(\d+)\.npz$", f)
            if m:
                indices.append(int(m.group(1)))
    return sorted(indices)


def load_feature_shard(
    experiment: str,
    idx: int,
    token: str,
    local_dir: Path,
    repo_id: str = FEATURE_REPO_ID,
) -> dict[str, np.ndarray]:
    """Download a single shard and return the numpy array dict."""
    path_in_repo = f"features/{experiment}/part_{idx:04d}.npz"
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=path_in_repo,
        repo_type="dataset",
        token=token,
        local_dir=str(local_dir),
    )
    return dict(np.load(local_path, allow_pickle=False))


def upload_artifact(
    local_path: Path,
    path_in_repo: str,
    token: str,
    repo_id: str = FEATURE_REPO_ID,
    repo_type: str = "dataset",
) -> None:
    """Upload an arbitrary local file (consolidated cache, meta.json, …) to HF.

    Dual-writes are not done here — the caller is responsible for writing the
    local file. Use this for the per-experiment consolidated outputs that sit
    alongside the per-K shards.
    """
    api = _api(token)
    api.create_repo(repo_id, repo_type=repo_type, exist_ok=True, private=True)
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
    )


# ── Model checkpoints ─────────────────────────────────────────────────────────

def save_checkpoint(
    ckpt_path: Path,
    repo_id: str,
    experiment: str,
    step: int,
    token: str,
) -> None:
    """Upload ckpt_path to HF Hub under checkpoints/<experiment>/step_{step:07d}.ckpt."""
    api = _api(token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True, private=True)
    api.upload_file(
        path_or_fileobj=str(ckpt_path),
        path_in_repo=f"checkpoints/{experiment}/step_{step:07d}.ckpt",
        repo_id=repo_id,
        repo_type="model",
    )


def list_checkpoints(
    repo_id: str,
    experiment: str,
    token: str,
) -> list[int]:
    """Return sorted list of step numbers for experiment on HF Hub."""
    api = _api(token)
    try:
        files = api.list_repo_files(repo_id, repo_type="model")
    except Exception:
        return []
    prefix = f"checkpoints/{experiment}/step_"
    steps: list[int] = []
    for f in files:
        if f.startswith(prefix) and f.endswith(".ckpt"):
            m = re.search(r"step_(\d+)\.ckpt$", f)
            if m:
                steps.append(int(m.group(1)))
    return sorted(steps)


def load_latest_checkpoint(
    repo_id: str,
    experiment: str,
    token: str,
    local_dir: Path,
) -> Path | None:
    """Download the highest-numbered checkpoint. Returns None if none exist."""
    steps = list_checkpoints(repo_id, experiment, token)
    if not steps:
        return None
    path_in_repo = f"checkpoints/{experiment}/step_{steps[-1]:07d}.ckpt"
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=path_in_repo,
        repo_type="model",
        token=token,
        local_dir=str(local_dir),
    )
    return Path(local_path)
