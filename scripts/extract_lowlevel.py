"""Build + cache the T2 low-level (appearance + motion) baseline.

CPU only.  Re-streams the same 11 ``improvised/dev`` shards that produced
the V-JEPA cache, locates the 400 cached windows, decodes only the 64
frames per window via the shared ``gswm.data.seamless`` decode path, and
writes a row-aligned ``lowlevel_features.npy`` next to ``features.npy`` on
HF.

Usage:
    python scripts/extract_lowlevel.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from gswm.baseline.lowlevel import build_lowlevel_cache
from gswm.storage import FEATURE_REPO_ID, upload_artifact

EXPERIMENT = "phase0-t1-vjepa-ext"
CONSOLIDATED_PREFIX = f"features/{EXPERIMENT}/consolidated"
DEFAULT_LOCAL_ROOT = Path("_cache") / "hf"


def _read_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip() or None
    p = Path.home() / ".gswm-secrets" / "hf.txt"
    if p.exists():
        return p.read_text().strip() or None
    return None


def _download_consolidated(local_root: Path, hf_token: str) -> Path:
    """Pull the V-JEPA consolidated cache files (idempotent — hf_hub_download
    short-circuits when the local copy matches)."""
    local_root.mkdir(parents=True, exist_ok=True)
    for name in (
        "features.npy", "labels.npy", "group_ids.npy",
        "conversation_ids.npy", "window_starts.npy", "meta.json",
    ):
        hf_hub_download(
            repo_id=FEATURE_REPO_ID,
            filename=f"{CONSOLIDATED_PREFIX}/{name}",
            repo_type="dataset",
            token=hf_token,
            local_dir=str(local_root),
        )
    return local_root / CONSOLIDATED_PREFIX


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--local-root", type=Path, default=DEFAULT_LOCAL_ROOT,
        help="Local mirror root for the HF feature repo.",
    )
    ap.add_argument(
        "--no-upload", action="store_true",
        help="Skip the HF upload step (build local cache only).",
    )
    args = ap.parse_args()

    hf_token = _read_hf_token()
    if hf_token is None:
        print("[lowlevel] FATAL: no HF token (env HF_TOKEN or ~/.gswm-secrets/hf.txt)",
              file=sys.stderr)
        return 2

    print(f"[lowlevel] downloading V-JEPA consolidated cache → {args.local_root}")
    cache_dir = _download_consolidated(args.local_root, hf_token)
    print(f"[lowlevel] cache dir = {cache_dir}")

    print(f"[lowlevel] streaming shards + decoding 400 windows (CPU) …")
    meta = build_lowlevel_cache(
        cache_dir=cache_dir,
        output_dir=cache_dir,         # row-aligned siblings of features.npy
        hf_token=hf_token,
    )
    print(f"[lowlevel] built: {meta['n_windows']} windows × {meta['feature_dim']} dims "
          f"in {meta['wall_clock_elapsed_seconds']}s "
          f"(decode {meta['decode_seconds_total']}s, feat {meta['feature_seconds_total']}s)")

    if args.no_upload:
        print("[lowlevel] --no-upload set; skipping HF push")
        return 0

    for name in ("lowlevel_features.npy", "lowlevel_meta.json"):
        path_in_repo = f"{CONSOLIDATED_PREFIX}/{name}"
        upload_artifact(
            cache_dir / name, path_in_repo, hf_token,
            repo_id=FEATURE_REPO_ID, repo_type="dataset",
        )
        print(f"[lowlevel] uploaded {path_in_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
