"""Low-level (appearance + motion) per-window features — the T2 control.

Plan.md / brief calls this the "physical-action-only" baseline: it asks
*could any video feature predict emotion?*  If a tiny CPU-side appearance +
motion vector matches the V-JEPA probe, the probe is reading colour/motion
artefacts of the recording session (lighting, camera angle, fidget rate),
not social signal.

The vector is intentionally small (D=33) and deterministic:

* per-channel RGB mean + std over the 64 frames               (3 + 3 = 6)
* per-channel mean absolute temporal RGB difference between
  consecutive frames — a motion-energy proxy                  (3)
* per-channel colour histogram, 8 bins over [0, 256], summed
  over frames and normalised to a probability simplex per
  channel                                                     (8 * 3 = 24)

The extractor re-streams the exact 11 shards listed in the cached
``meta.json``, locates each (group_id, window_start) pair, decodes only the
64 needed frames per window via the same PyAV path V-JEPA used, and writes
features into the index slot matching the V-JEPA cache so the two arrays
are row-aligned.  CPU only; no GPU, no V-JEPA.
"""
from __future__ import annotations

import io
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import hf_hub_download

from ..data.seamless import iter_sessions

# ── Feature spec ─────────────────────────────────────────────────────────────

HIST_BINS = 8
N_CHANNELS = 3
FEATURE_DIM = (2 * N_CHANNELS) + N_CHANNELS + (HIST_BINS * N_CHANNELS)  # 33


def compute_lowlevel_features(window: np.ndarray) -> np.ndarray:
    """Compute the (33,) low-level feature vector for a single window.

    ``window`` is ``(T, H, W, 3)`` uint8 — exactly what V-JEPA was fed
    (same decode path, same frames).  Returns float32.
    """
    if window.ndim != 4 or window.shape[-1] != N_CHANNELS:
        raise ValueError(f"window shape {window.shape!r}, expected (T,H,W,3)")
    if window.dtype != np.uint8:
        raise ValueError(f"window dtype {window.dtype!r}, expected uint8")

    x = window.astype(np.float32)  # (T,H,W,3)

    mean_per_ch = x.mean(axis=(0, 1, 2))                         # (3,)
    std_per_ch = x.std(axis=(0, 1, 2))                           # (3,)

    # Motion-energy proxy: mean |frame[t+1] - frame[t]| per channel.
    if x.shape[0] >= 2:
        diff = np.abs(x[1:] - x[:-1])                            # (T-1,H,W,3)
        motion_per_ch = diff.mean(axis=(0, 1, 2))                # (3,)
    else:
        motion_per_ch = np.zeros(N_CHANNELS, dtype=np.float32)

    # Per-channel histogram over [0, 256), summed across frames + pixels,
    # then normalised per channel so the vector is scale-invariant to clip
    # length / resolution.
    hist_parts: list[np.ndarray] = []
    for c in range(N_CHANNELS):
        h, _ = np.histogram(
            window[..., c].ravel(), bins=HIST_BINS, range=(0, 256),
        )
        total = h.sum()
        if total > 0:
            h = h.astype(np.float32) / float(total)
        else:
            h = h.astype(np.float32)
        hist_parts.append(h)
    hist = np.concatenate(hist_parts, axis=0)                    # (24,)

    vec = np.concatenate(
        [mean_per_ch, std_per_ch, motion_per_ch, hist], axis=0,
    ).astype(np.float32)
    assert vec.shape == (FEATURE_DIM,)
    return vec


# ── Streaming per-session decoder ───────────────────────────────────────────

def _process_session_streaming(
    mp4_bytes: bytes,
    windows: list[tuple[int, int]],
    window_frames: int,
    max_short_side: int,
    out: np.ndarray,
    filled: np.ndarray,
) -> tuple[float, float]:
    """Decode one mp4 once, emit per-window features without buffering the
    whole video.  ``windows`` is a list of ``(start_frame, orig_idx)`` pairs.

    The OOM-killer hit the prior implementation because
    ``decode_video_frames`` accumulated all ~4500 frames per session
    (~1 GB in uint8) into a dict before features were computed.  This
    refactor walks the video once and keeps at most one window's worth of
    frames (64 × ~230 KB ≈ 15 MB) in memory at a time, regardless of
    session length.

    Returns ``(decode_seconds, feature_seconds)`` for accounting.
    """
    import av

    decode_seconds = 0.0
    feature_seconds = 0.0

    windows_sorted = sorted(windows, key=lambda x: x[0])
    if not windows_sorted:
        return 0.0, 0.0

    win_iter = iter(windows_sorted)
    next_start, next_orig = next(win_iter)
    end_of_targets = windows_sorted[-1][0] + window_frames
    current_buf: list[np.ndarray] | None = None
    current_end = next_start + window_frames

    t_decode_start = time.time()
    container = av.open(io.BytesIO(mp4_bytes))
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        i = 0
        for frame in container.decode(stream):
            if i >= end_of_targets:
                break
            # Close out the current window before considering this frame.
            if current_buf is not None and i >= current_end:
                window_arr = np.stack(current_buf, axis=0)
                decode_seconds += time.time() - t_decode_start
                t0 = time.time()
                vec = compute_lowlevel_features(window_arr)
                feature_seconds += time.time() - t0
                t_decode_start = time.time()
                out[next_orig] = vec
                filled[next_orig] = True
                current_buf = None
                try:
                    next_start, next_orig = next(win_iter)
                except StopIteration:
                    next_start = None
                    break
                current_end = next_start + window_frames

            if next_start is None:
                break

            if i >= next_start and i < next_start + window_frames:
                if current_buf is None:
                    current_buf = []
                w, h = frame.width, frame.height
                short = min(w, h)
                if short > max_short_side:
                    scale = max_short_side / short
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    frame = frame.reformat(width=nw, height=nh)
                current_buf.append(frame.to_ndarray(format="rgb24"))
            i += 1

        # Flush trailing window if it completed exactly at video end.
        if (
            current_buf is not None
            and len(current_buf) == window_frames
            and next_start is not None
        ):
            window_arr = np.stack(current_buf, axis=0)
            decode_seconds += time.time() - t_decode_start
            t0 = time.time()
            vec = compute_lowlevel_features(window_arr)
            feature_seconds += time.time() - t0
            out[next_orig] = vec
            filled[next_orig] = True
        else:
            decode_seconds += time.time() - t_decode_start
    finally:
        container.close()

    return decode_seconds, feature_seconds


# ── Cached extraction (re-stream the same 400 windows) ──────────────────────

def build_lowlevel_cache(
    cache_dir: Path,
    output_dir: Path,
    hf_token: str | None,
    dataset_id: str | None = None,
    shard_cache_dir: Path | None = None,
    delete_shards_after_use: bool = True,
) -> dict[str, Any]:
    """Stream the shards listed in ``cache_dir/meta.json`` and produce a
    ``(N, FEATURE_DIM)`` low-level feature array row-aligned with the V-JEPA
    cache.  Writes ``lowlevel_features.npy`` + ``lowlevel_meta.json`` into
    ``output_dir`` and returns the meta dict.

    Implementation note — robustness over zero-disk.  T1 streamed shards
    through a curl pipe; that pipe truncated on roughly every shard (curl
    exit 56/92), losing whole sessions.  Here we download each ~1 GB shard
    to ``shard_cache_dir`` first (HF Hub cache, resumable), iterate the
    on-disk tar via webdataset, and delete the shard when done unless the
    caller opts to keep it.  Worst-case disk = one shard (~1.1 GB).
    """
    cache_dir = Path(cache_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if shard_cache_dir is None:
        shard_cache_dir = output_dir / "_shard_cache"
    shard_cache_dir = Path(shard_cache_dir)
    shard_cache_dir.mkdir(parents=True, exist_ok=True)

    group_ids = np.load(cache_dir / "group_ids.npy")
    starts = np.load(cache_dir / "window_starts.npy")
    meta = json.loads((cache_dir / "meta.json").read_text())
    shard_paths: list[str] = meta["shards_consumed"]
    window_frames = int(meta["windowing"]["frames_per_window"])
    max_short_side = int(meta["windowing"]["video_decode_max_short_side"])
    dataset_id = dataset_id or meta["dataset_id"]

    # (gid, start) → original index in the V-JEPA cache.
    target: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, (g, s) in enumerate(zip(group_ids, starts)):
        target[str(g)].append((int(s), i))
    n_windows = int(len(group_ids))

    out = np.zeros((n_windows, FEATURE_DIM), dtype=np.float32)
    filled = np.zeros(n_windows, dtype=bool)
    decode_seconds_total = 0.0
    feature_seconds_total = 0.0
    download_seconds_total = 0.0
    sessions_matched = 0
    sessions_seen = 0
    t_start = time.time()

    for shard_path in shard_paths:
        if filled.all():
            break
        print(
            f"[lowlevel] shard {shard_path}  "
            f"({int(filled.sum())}/{n_windows} filled) — downloading …",
            flush=True,
        )
        t_dl = time.time()
        local_shard = hf_hub_download(
            repo_id=dataset_id,
            filename=shard_path,
            repo_type="dataset",
            token=hf_token,
            local_dir=str(shard_cache_dir),
        )
        download_seconds_total += time.time() - t_dl
        local_shard_path = Path(local_shard)
        size_mb = local_shard_path.stat().st_size / 1e6
        print(
            f"[lowlevel]   downloaded {size_mb:.1f} MB → iterating …",
            flush=True,
        )
        # webdataset accepts a local path here (same constructor as URL);
        # the on-disk tar is read sequentially, with no curl pipe in the way.
        for session_id, mp4_bytes, _npz in iter_sessions(str(local_shard_path), hf_token):
            sessions_seen += 1
            if session_id not in target:
                continue
            sessions_matched += 1
            wins = sorted(target[session_id], key=lambda x: x[0])
            t0 = time.time()
            decoded_seconds, feature_seconds = _process_session_streaming(
                mp4_bytes=mp4_bytes,
                windows=wins,
                window_frames=window_frames,
                max_short_side=max_short_side,
                out=out,
                filled=filled,
            )
            decode_seconds_total += decoded_seconds
            feature_seconds_total += feature_seconds
            del mp4_bytes
            print(
                f"[lowlevel]   {session_id}  "
                f"windows={len(wins)}  filled={int(filled.sum())}/{n_windows}  "
                f"(decode {decoded_seconds:.1f}s feat {feature_seconds:.2f}s session_total {time.time()-t0:.1f}s)",
                flush=True,
            )
            if filled.all():
                break

        if delete_shards_after_use:
            try:
                local_shard_path.unlink()
            except Exception:
                pass

    elapsed = time.time() - t_start
    missing = int((~filled).sum())
    if missing > 0:
        missing_idx = np.where(~filled)[0].tolist()
        raise RuntimeError(
            f"low-level extraction left {missing} windows unfilled; "
            f"missing indices (first 20): {missing_idx[:20]}"
        )

    np.save(output_dir / "lowlevel_features.npy", out)

    lowlevel_meta = {
        "experiment": meta["experiment"],
        "phase": meta["phase"],
        "task": "T2_lowlevel_baseline",
        "row_alignment": (
            "row i matches row i of features.npy / labels.npy / "
            "group_ids.npy / conversation_ids.npy / window_starts.npy"
        ),
        "feature_dim": FEATURE_DIM,
        "feature_spec": {
            "rgb_mean_per_channel": 3,
            "rgb_std_per_channel": 3,
            "motion_mean_abs_temporal_diff_per_channel": 3,
            "rgb_histogram_per_channel_normalized": HIST_BINS * N_CHANNELS,
            "hist_bins_per_channel": HIST_BINS,
            "hist_range": [0, 256],
        },
        "windowing": meta["windowing"],
        "n_windows": n_windows,
        "shards_streamed": shard_paths,
        "sessions_seen": sessions_seen,
        "sessions_matched": sessions_matched,
        "decode_seconds_total": round(decode_seconds_total, 1),
        "feature_seconds_total": round(feature_seconds_total, 3),
        "download_seconds_total": round(download_seconds_total, 1),
        "wall_clock_elapsed_seconds": round(elapsed, 1),
        "shard_streaming_mode": (
            "download-iterate-delete (one shard on disk at a time; "
            "curl-pipe streaming truncated on Phase 0 T1 retry)"
        ),
        "dataset_id": dataset_id,
        "dataset_prefix": meta["dataset_prefix"],
        "source_consolidated_meta": "meta.json",
        "gpu": "none — CPU only",
    }
    with open(output_dir / "lowlevel_meta.json", "w") as f:
        json.dump(lowlevel_meta, f, indent=2)
    return lowlevel_meta
