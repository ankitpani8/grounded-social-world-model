"""Frozen V-JEPA 2 feature extraction with shard-and-resume (Phase 0 / T1 + reprobe).

Pipeline
--------
1. List shards under ``dataset_prefix`` in ``facebook/seamless-interaction``.
2. Stream sessions; for each session enumerate non-overlapping ``window_frames``
   windows and label each with ``argmax(mean(emotion_scores[start:end]))``
   (same frames as fed to V-JEPA — temporal alignment is exact).
3. Keep windows whose class is still below ``target_per_class`` until all 8
   classes are filled (``target_per_class * n_classes`` windows in total).
4. For each kept window: pool the encoder's ``last_hidden_state`` according to
   ``cfg.pooling_mode``:
     - ``"mean"`` (T1/default): global mean over all tokens → (1024,)
     - ``"structured_13312"`` (reprobe): compact structure-preserving → (13312,)
       See ``_STRUCTURED_POOLING_SPEC`` for the exact scheme.
5. Every ``shard_size`` windows, flush a ``part_NNNN.npz`` to
   ``features/<experiment>/`` on the HF feature repo + ``/kaggle/working``.
6. At end, consolidate ``features.npy / labels.npy / group_ids.npy /
   window_starts.npy / meta.json`` and upload alongside the shards.

Resume: on startup, every existing shard under the experiment prefix on HF is
pulled, decoded, and merged into the running ``class_counts`` and ``done_set``
so a re-run picks up where the previous one left off (CONVENTIONS.md §3).

This module is imported by both the CPU smoke test and the Kaggle GPU kernel.
"""
from __future__ import annotations

import datetime
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data.seamless import (
    DATASET_ID,
    N_EMOTION_CLASSES,
    assemble_window,
    decode_video_frames,
    derive_conversation_id,
    enumerate_windows,
    iter_sessions,
    list_shard_paths,
    probe_shard_paths,
    shard_url,
)
from ..storage import (
    FEATURE_REPO_ID,
    list_feature_shards,
    load_feature_shard,
    upload_artifact,
    upload_feature_shard,
)
from ..tracking import init_run, write_provenance


# ── Config ───────────────────────────────────────────────────────────────────

@dataclass
class ExtractConfig:
    phase: str = "phase0"
    task: str = "T1"
    experiment: str = "phase0-t1-vjepa-ext"

    model_id: str = "facebook/vjepa2-vitl-fpc64-256"
    # When set, load from this local directory with local_files_only=True
    # (used to consume a Kaggle model_sources mount and avoid runtime HF d/l).
    # Overrides model_id for both AutoVideoProcessor and AutoModel loading.
    model_dir: str | None = None

    dataset_id: str = DATASET_ID
    dataset_prefix: str = "improvised/dev/"

    target_per_class: int = 100
    n_classes: int = N_EMOTION_CLASSES
    window_frames: int = 64
    window_stride: int = 64
    min_valid_frac: float = 0.5

    shard_size: int = 100
    max_short_side: int = 320         # video decode cap to keep RAM bounded
    max_sessions_scan: int = 400      # hard cap on sessions iterated
    max_windows_scanned: int = 20_000 # hard cap on windows enumerated (rare-
    # class safety net: balanced accuracy tolerates imbalance, so we'd rather
    # stop and accept skew than chase a rare class until the GPU budget burns).
    wall_clock_budget_seconds: float = 4500.0  # 75-min hard ceiling on the
    # extraction loop; on expiry, flush whatever we have, consolidate, and
    # mark termination_cause=wall_clock_budget. Prevents the kernel from
    # ever silently hanging within Kaggle's 12-hour limit.

    # Hard-kill backstop: if a sync library call (wandb.init, from_pretrained,
    # list_repo_files, webdataset curl) blocks past the budget, the in-loop
    # check can never fire. A background watchdog thread calls os._exit() at
    # this many seconds past the budget so /kaggle/working is still flushed.
    watchdog_grace_seconds: float = 120.0

    # Use probe_shard_paths instead of list_repo_files (huge dataset listing
    # can hang on Kaggle). When True, derive shard URLs by HEAD-checking a
    # numbered layout under ``dataset_prefix``.
    use_probe_shard_paths: bool = False
    probe_chunks: int = 1
    probe_shards_per_chunk: int = 10

    feature_repo_id: str = FEATURE_REPO_ID
    output_dir: Path = field(default_factory=lambda: Path("/kaggle/working"))

    hf_token: str | None = None
    wandb_token: str | None = None

    device_map: str = "auto"
    seed: int = 0

    # Pooling strategy applied to last_hidden_state.
    # "mean"             — original T1 global mean → (1024,) [default; backward-compat]
    # "structured_13312" — reprobe structure-preserving pooling → (13312,)
    pooling_mode: str = "mean"

    # Cap on windows extracted from any single conversation_id.  Default is
    # effectively unlimited (9999).  Set to a small value (8–12) for breadth
    # runs where the goal is many distinct conversations, not depth per conv.
    max_windows_per_conversation: int = 9999

    # Test hook: when True, skip model load + HF push; use random features.
    # Only the local smoke test should set this.
    dry_run: bool = False


# ── Model ────────────────────────────────────────────────────────────────────

def _load_model(cfg: ExtractConfig):
    """Load V-JEPA 2 frozen in fp16. Returns (model, processor).

    When ``cfg.model_dir`` is set, loads from that local directory with
    ``local_files_only=True`` — required to consume a Kaggle ``model_sources``
    mount and prevent a silent fallback to a runtime HF download.
    """
    import torch
    from transformers import AutoModel, AutoVideoProcessor

    src = cfg.model_dir or cfg.model_id
    local_only = cfg.model_dir is not None
    processor = AutoVideoProcessor.from_pretrained(
        src, local_files_only=local_only,
    )
    model = AutoModel.from_pretrained(
        src,
        torch_dtype=torch.float16,
        device_map=cfg.device_map,
        local_files_only=local_only,
    )
    model.eval()
    return model, processor


def _process_video_inputs(processor, window_frames: np.ndarray):
    """Adapt to differences in AutoVideoProcessor signatures across transformers
    versions. ``window_frames`` is ``(T, H, W, 3) uint8``."""
    # Preferred form for V-JEPA 2 processors: pass the frame array directly.
    try:
        return processor(window_frames, return_tensors="pt")
    except Exception:
        pass
    # Fallback 1: keyword ``videos=`` with a list-of-videos.
    try:
        return processor(videos=[window_frames], return_tensors="pt")
    except Exception:
        pass
    # Fallback 2: list of frames.
    return processor(list(window_frames), return_tensors="pt")


def _extract_one(model, processor, window_frames: np.ndarray) -> np.ndarray:
    """Run V-JEPA on ``(T, H, W, 3) uint8`` → mean-pool → ``(D,)`` fp32."""
    import torch

    inputs = _process_video_inputs(processor, window_frames)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    # last_hidden_state: (B=1, N_patches × N_temporal, D).
    feats = outputs.last_hidden_state.mean(dim=1).squeeze(0)
    return feats.float().cpu().numpy()


# ── Structured compact pooling (reprobe) ─────────────────────────────────────
#
# Model: facebook/vjepa2-vitl-fpc64-256
#   last_hidden_state: (1, N_tok, 1024)
#   N_tok = T_tok × H_tok × W_tok = 32 × 16 × 16 = 8192  (or 8193 with CLS)
#     T_tok = 64 frames / tube_size=2 = 32
#     H_tok = 256 / patch_size=16 = 16
#     W_tok = 256 / patch_size=16 = 16
#   Token ordering assumed: C-order (T, H, W) — verified empirically by
#   reprobe_gpu_diag spatial-autocorrelation check before any full extraction.
#
# Approved layout (architect sign-off on 2026-06-18):
#   Component                 Dims  Rationale
#   global_mean               1024  Background signal; replicates T1 mean
#   global_max                1024  Peak activation
#   spatial_3x3_tmean         9216  3×3 cell avg (adaptive_avg_pool2d 16→3),
#                                   mean over T; coarse spatial locality for
#                                   gaze/gesture/posture (3×3 covers ~85×85 px)
#   temporal_std              1024  Std of spatial-mean time series; static bias removed
#   temporal_max_abs_diff     1024  mean_t|spatial_mean[t]−spatial_mean[t−1]|;
#                                   mean absolute frame-to-frame change rate
#   ─────────────────────────────────────────────────────────────────────
#   Total                    13312

_STRUCTURED_POOLING_SPEC: dict = {
    "name": "structured_13312",
    "model": "facebook/vjepa2-vitl-fpc64-256",
    "last_hidden_state_shape_expected": [1, 8192, 1024],
    "T_tok": 32,   # 64 frames / tube_size=2
    "H_tok": 16,   # 256 / patch_size=16
    "W_tok": 16,   # 256 / patch_size=16
    "cls_strip": True,   # strip leading CLS if N_tok = T*H*W + 1
    "components": {
        "global_mean": 1024,
        "global_max": 1024,
        "spatial_3x3_temporal_mean": 9216,   # 3*3*1024
        "temporal_std": 1024,
        "temporal_max_abs_diff": 1024,       # mean |spatial_mean[t]-spatial_mean[t-1]|
    },
    "total_dims": 13312,   # 1024+1024+9216+1024+1024
    "layout": [
        {"name": "global_mean",           "slice": [0, 1024]},
        {"name": "global_max",            "slice": [1024, 2048]},
        {"name": "spatial_3x3_tmean",     "slice": [2048, 11264]},
        {"name": "temporal_std",          "slice": [11264, 12288]},
        {"name": "temporal_max_abs_diff", "slice": [12288, 13312]},
    ],
    "description": (
        "global_mean(1024) + global_max(1024) "
        "+ spatial_3x3_tmean(9216: reshape→(T=32,H=16,W=16,D=1024), "
        "adaptive_avg_pool2d(16→3)→(T,D,3,3), mean(T)→(D,3,3), "
        "permute(1,2,0).reshape→(9*D=9216,)) "
        "+ temporal_std(1024: grid.mean(H,W)→(T,D), std(T)) "
        "+ temporal_max_abs_diff(1024: mean_t|spatial_mean[t]-spatial_mean[t-1]|)"
    ),
}


def _pool_structured(lhs: "torch.Tensor") -> np.ndarray:
    """Pool (N_base=8192, D=1024) last_hidden_state → (13312,) fp32.

    ``lhs`` must already have the CLS token stripped.
    Matches ``_STRUCTURED_POOLING_SPEC`` exactly.
    Exported so the diagnostic kernel can reuse a cached forward pass.
    """
    import torch
    import torch.nn.functional as F

    spec = _STRUCTURED_POOLING_SPEC
    T_tok = spec["T_tok"]   # 32
    H_tok = spec["H_tok"]   # 16
    W_tok = spec["W_tok"]   # 16
    D = lhs.shape[1]        # 1024

    # 1. Global mean + max
    global_mean = lhs.mean(dim=0)               # (D,)
    global_max  = lhs.max(dim=0).values         # (D,)

    # 2. Spatial 3×3 grid, mean over temporal
    grid = lhs.view(T_tok, H_tok, W_tok, D)     # (T, H, W, D)
    # Permute → (T, D, H, W), flatten T*D into batch dim for adaptive pool
    grid_tdhw = grid.permute(0, 3, 1, 2).reshape(T_tok * D, 1, H_tok, W_tok)
    pooled_33 = F.adaptive_avg_pool2d(grid_tdhw, output_size=(3, 3))  # (T*D, 1, 3, 3)
    pooled_33 = pooled_33.view(T_tok, D, 3, 3)  # (T, D, 3, 3)
    # Mean over T → (D, 3, 3); layout order: iterate rows then cols within each D dim
    spatial_3x3 = pooled_33.mean(dim=0).permute(1, 2, 0).reshape(-1)  # (9*D=9216,)

    # 3. Temporal std on the spatially-averaged (T, D) series
    spatial_mean_t = grid.mean(dim=(1, 2))      # (T, D)
    temporal_std = spatial_mean_t.std(dim=0)    # (D,)
    temporal_std = torch.nan_to_num(temporal_std, nan=0.0)

    # 4. Temporal mean absolute difference on the same (T, D) series
    # mean_t |spatial_mean[t] − spatial_mean[t−1]|
    abs_diffs = (spatial_mean_t[1:] - spatial_mean_t[:-1]).abs()  # (T-1, D)
    temporal_mad = abs_diffs.mean(dim=0)        # (D,)

    feat = torch.cat([global_mean, global_max, spatial_3x3, temporal_std, temporal_mad])
    assert feat.shape[0] == spec["total_dims"], \
        f"structured pooling output {feat.shape[0]} != {spec['total_dims']}"
    return feat.numpy()


def _extract_one_structured(model, processor, window_frames: np.ndarray) -> np.ndarray:
    """Run V-JEPA forward pass + ``_pool_structured`` → (13312,) fp32.

    The diagnostic kernel (reprobe_gpu_diag) must pass all three assertions
    before this is used in the full extraction.
    """
    import torch

    spec = _STRUCTURED_POOLING_SPEC
    expected_base = spec["T_tok"] * spec["H_tok"] * spec["W_tok"]

    inputs = _process_video_inputs(processor, window_frames)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)

    lhs = outputs.last_hidden_state.squeeze(0).float().cpu()  # (N_tok, D)
    N_tok = lhs.shape[0]

    if N_tok == expected_base + 1:
        lhs = lhs[1:]   # strip CLS
    elif N_tok != expected_base:
        raise ValueError(
            f"last_hidden_state N_tok={N_tok}, expected {expected_base} "
            f"(T={spec['T_tok']}×H={spec['H_tok']}×W={spec['W_tok']}) "
            f"or {expected_base + 1} with CLS. "
            f"Re-check tube_size/patch_size; update _STRUCTURED_POOLING_SPEC."
        )

    return _pool_structured(lhs)


# ── Resume ───────────────────────────────────────────────────────────────────

def _load_existing_state(cfg: ExtractConfig):
    """Pull every existing shard on HF for ``cfg.experiment`` and rebuild
    running state.  Re-derives ``conversation_ids`` from ``group_ids`` for
    legacy shards that pre-date the conversation-id plumbing.

    Returns:
        (feats_chunks, labels_chunks, gids_chunks, conv_chunks,
         starts_chunks, done_set, next_shard_idx, class_counts).
    """
    feats_chunks: list[np.ndarray] = []
    labels_chunks: list[np.ndarray] = []
    gids_chunks: list[np.ndarray] = []
    conv_chunks: list[np.ndarray] = []
    starts_chunks: list[np.ndarray] = []
    done_set: set[tuple[str, int]] = set()
    class_counts = [0] * cfg.n_classes

    if not cfg.hf_token:
        return (feats_chunks, labels_chunks, gids_chunks, conv_chunks,
                starts_chunks, done_set, 0, class_counts)

    try:
        indices = list_feature_shards(
            cfg.experiment, cfg.hf_token, repo_id=cfg.feature_repo_id,
        )
    except Exception as e:
        print(f"[T1] Resume: list_feature_shards failed ({e}); starting fresh.")
        return (feats_chunks, labels_chunks, gids_chunks, conv_chunks,
                starts_chunks, done_set, 0, class_counts)

    local_cache = Path(cfg.output_dir) / "_resume_shards"
    local_cache.mkdir(parents=True, exist_ok=True)

    for idx in indices:
        try:
            d = load_feature_shard(
                cfg.experiment, idx, cfg.hf_token, local_cache,
                repo_id=cfg.feature_repo_id,
            )
        except Exception as e:
            print(f"[T1] Resume: shard {idx:04d} skipped ({e})")
            continue
        feats_chunks.append(d["features"])
        labels_chunks.append(d["labels"])
        gids_chunks.append(d["group_ids"])
        if "conversation_ids" in d:
            conv_chunks.append(d["conversation_ids"])
        else:
            # Legacy shard — derive on read so downstream T2 still sees them.
            conv_chunks.append(np.array(
                [derive_conversation_id(str(g))[0] for g in d["group_ids"]],
                dtype=str,
            ))
            print(f"[T1] Resume: shard {idx:04d} legacy (no conversation_ids); re-derived.")
        starts_chunks.append(d["window_starts"])
        for g, s in zip(d["group_ids"], d["window_starts"]):
            done_set.add((str(g), int(s)))
        for c in d["labels"]:
            class_counts[int(c)] += 1

    next_shard_idx = (indices[-1] + 1) if indices else 0
    return (
        feats_chunks, labels_chunks, gids_chunks, conv_chunks, starts_chunks,
        done_set, next_shard_idx, class_counts,
    )


# ── Main pipeline ────────────────────────────────────────────────────────────

def _start_watchdog(cfg: ExtractConfig, t_start: float) -> None:
    """Background thread that calls os._exit() if total elapsed exceeds
    ``wall_clock_budget + watchdog_grace_seconds``. Belt-and-suspenders for
    blocking sync calls (wandb.init, from_pretrained, list_repo_files,
    webdataset curl) where the in-loop wall-clock check can't fire.

    Hardened: flushes stdout and fsyncs before os._exit so the kill message
    lands in /kaggle/working/run.log instead of being swallowed by buffered
    I/O.  Sleeps 0.5 s after the print to let the write reach disk.
    """
    import threading

    def _watchdog() -> None:
        deadline = cfg.wall_clock_budget_seconds + cfg.watchdog_grace_seconds
        last_heartbeat = 0.0
        while True:
            elapsed = time.time() - t_start
            if elapsed >= deadline:
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                except Exception:
                    pass
                print(
                    f"[T1] WATCHDOG: elapsed {elapsed:.0f}s "
                    f">= {deadline:.0f}s — os._exit(124)",
                    flush=True,
                )
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                except Exception:
                    pass
                time.sleep(0.5)  # drain to disk before hard-exit
                os._exit(124)
            if elapsed - last_heartbeat >= 30.0:
                print(f"[T1] heartbeat: elapsed={elapsed:.0f}s", flush=True)
                last_heartbeat = elapsed
            time.sleep(5)

    t = threading.Thread(target=_watchdog, name="t1_watchdog", daemon=True)
    t.start()
    print(f"[T1] watchdog armed  budget={cfg.wall_clock_budget_seconds:.0f}s  "
          f"grace={cfg.watchdog_grace_seconds:.0f}s", flush=True)


def run_extraction(cfg: ExtractConfig) -> dict[str, Any]:
    """End-to-end T1 extraction. Returns the T1 provenance record (also written
    to ``experiments/<phase>/provenance.json`` under ``tasks.T1_vjepa_extract``).
    """
    cfg.output_dir = Path(cfg.output_dir)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Watchdog must start BEFORE any potentially-blocking call.
    t_extract_start = time.time()
    if not cfg.dry_run:
        _start_watchdog(cfg, t_extract_start)

    # ── Tracking ────────────────────────────────────────────────────────────
    # WANDB_MODE=disabled in env skips wandb.init entirely; the kernel sets
    # this when we want to isolate W&B-related hangs.
    if cfg.wandb_token:
        os.environ["WANDB_API_KEY"] = cfg.wandb_token
    run = None
    if not cfg.dry_run and os.environ.get("WANDB_MODE", "").lower() not in ("disabled",):
        print(f"[T1] [{time.time()-t_extract_start:.0f}s] wandb init …", flush=True)
        run = init_run(
            cfg.phase, cfg.task,
            config={
                "model_id": cfg.model_id,
                "dataset_id": cfg.dataset_id,
                "dataset_prefix": cfg.dataset_prefix,
                "target_per_class": cfg.target_per_class,
                "n_classes": cfg.n_classes,
                "window_frames": cfg.window_frames,
                "window_stride": cfg.window_stride,
                "min_valid_frac": cfg.min_valid_frac,
                "shard_size": cfg.shard_size,
                "experiment": cfg.experiment,
            },
            seed=cfg.seed,
        )
        print(f"[T1] [{time.time()-t_extract_start:.0f}s] wandb init done", flush=True)
    elif not cfg.dry_run:
        print("[T1] WANDB_MODE=disabled — skipping wandb.init", flush=True)

    # ── Resume ──────────────────────────────────────────────────────────────
    (feats_chunks, labels_chunks, gids_chunks, conv_chunks, starts_chunks,
     done_set, next_shard, class_counts) = _load_existing_state(cfg)
    target_total = cfg.target_per_class * cfg.n_classes

    # Per-conversation window count rebuilt from resumed shards.
    conv_window_counts: dict[str, int] = {}
    for conv_arr in conv_chunks:
        for cid in conv_arr.tolist():
            key = str(cid)
            conv_window_counts[key] = conv_window_counts.get(key, 0) + 1

    print(f"[T1] Resume: {sum(class_counts)}/{target_total} windows done; "
          f"per-class={class_counts}; next_shard={next_shard}; "
          f"distinct_convs={len(conv_window_counts)}; "
          f"max_windows_per_conversation={cfg.max_windows_per_conversation}")

    # ── Model ───────────────────────────────────────────────────────────────
    needed_total = target_total - sum(class_counts)
    if cfg.dry_run:
        print("[T1] DRY RUN — skipping model load (will use random features).",
              flush=True)
        model = processor = None
    elif needed_total <= 0:
        print("[T1] All windows already extracted; skipping model load.",
              flush=True)
        model = processor = None
    else:
        t_m = time.time()
        print(f"[T1] [{t_m - t_extract_start:.0f}s] Loading {cfg.model_id} "
              f"(fp16, device_map={cfg.device_map}) …", flush=True)
        model, processor = _load_model(cfg)
        print(f"[T1] [{time.time() - t_extract_start:.0f}s] model loaded "
              f"(took {time.time() - t_m:.1f}s)", flush=True)

    # ── Pending shard buffer ────────────────────────────────────────────────
    buf_feats: list[np.ndarray] = []
    buf_labels: list[int] = []
    buf_gids: list[str] = []
    buf_convs: list[str] = []
    buf_starts: list[int] = []

    def _flush_shard() -> None:
        nonlocal next_shard
        if not buf_feats:
            return
        max_gid_len = max(len(s) for s in buf_gids)
        max_conv_len = max(len(s) for s in buf_convs)
        arrays = {
            "features": np.stack(buf_feats).astype(np.float32),
            "labels": np.array(buf_labels, dtype=np.int64),
            "group_ids": np.array(buf_gids, dtype=f"<U{max(1, max_gid_len)}"),
            "conversation_ids": np.array(
                buf_convs, dtype=f"<U{max(1, max_conv_len)}",
            ),
            "window_starts": np.array(buf_starts, dtype=np.int64),
        }
        if cfg.dry_run or not cfg.hf_token:
            local = cfg.output_dir / "features" / cfg.experiment / f"part_{next_shard:04d}.npz"
            local.parent.mkdir(parents=True, exist_ok=True)
            np.savez(local, **arrays)
            print(f"[T1] (dry) shard {next_shard:04d}: wrote {len(buf_feats)} windows → {local}")
        else:
            upload_feature_shard(
                cfg.experiment, next_shard, arrays, cfg.hf_token,
                repo_id=cfg.feature_repo_id,
            )
            print(f"[T1] shard {next_shard:04d}: uploaded {len(buf_feats)} windows")
        feats_chunks.append(arrays["features"])
        labels_chunks.append(arrays["labels"])
        gids_chunks.append(arrays["group_ids"])
        conv_chunks.append(arrays["conversation_ids"])
        starts_chunks.append(arrays["window_starts"])
        if run is not None:
            run.log({"shard_idx": next_shard, "windows_total": sum(class_counts)})
        buf_feats.clear(); buf_labels.clear()
        buf_gids.clear(); buf_convs.clear(); buf_starts.clear()
        next_shard += 1

    # ── Enumerate shards ────────────────────────────────────────────────────
    t_loop_start = time.time()
    t_list = time.time()
    if cfg.use_probe_shard_paths:
        print(f"[T1] Probing shards under {cfg.dataset_prefix} "
              f"({cfg.probe_chunks} chunks × {cfg.probe_shards_per_chunk} shards, "
              f"HEAD-checked) …", flush=True)
        shard_paths = probe_shard_paths(
            cfg.dataset_prefix,
            chunks=cfg.probe_chunks,
            shards_per_chunk=cfg.probe_shards_per_chunk,
            hf_token=cfg.hf_token,
            repo_id=cfg.dataset_id,
        )
    else:
        print(f"[T1] Listing shards under {cfg.dataset_prefix} on {cfg.dataset_id} …",
              flush=True)
        shard_paths = list_shard_paths(
            cfg.dataset_prefix, cfg.hf_token, repo_id=cfg.dataset_id,
        )
    print(f"[T1] Found {len(shard_paths)} shards "
          f"(took {time.time()-t_list:.1f}s).", flush=True)

    shards_consumed: list[str] = []
    sessions_consumed = 0
    windows_scanned = 0  # all enumerated windows, before filtering
    extract_seconds_total = 0.0
    termination_cause: str | None = None
    done_extraction = sum(class_counts) >= target_total
    if done_extraction:
        termination_cause = "balanced_target_reached_on_resume"
    rng = np.random.default_rng(cfg.seed)  # for dry-run feature stand-in

    def _elapsed() -> float:
        return time.time() - t_loop_start

    def _checkpoint(extra: dict[str, Any] | None = None) -> None:
        """Write a tiny progress.json after every shard flush so we have
        visible state even if the kernel later hangs or hits a wall-clock
        timeout (Kaggle still saves /kaggle/working in those cases)."""
        cp = {
            "experiment": cfg.experiment,
            "elapsed_seconds": round(_elapsed(), 1),
            "sessions_consumed": sessions_consumed,
            "windows_scanned": windows_scanned,
            "windows_extracted_total": sum(class_counts),
            "distinct_conversations": len(conv_window_counts),
            "class_counts": list(class_counts),
            "shards_uploaded_through": next_shard,
            "shards_consumed": list(shards_consumed),
            "termination_cause": termination_cause,
            "extract_seconds_total": round(extract_seconds_total, 1),
            "utc": datetime.datetime.utcnow().isoformat(),
        }
        if extra:
            cp.update(extra)
        try:
            (cfg.output_dir / "progress.json").write_text(json.dumps(cp, indent=2))
        except Exception:
            pass

    _checkpoint()

    for shard_path in shard_paths:
        if done_extraction:
            break
        if sessions_consumed >= cfg.max_sessions_scan:
            termination_cause = "max_sessions_scan"
            break
        if windows_scanned >= cfg.max_windows_scanned:
            termination_cause = "max_windows_scanned"
            break
        if _elapsed() >= cfg.wall_clock_budget_seconds:
            termination_cause = "wall_clock_budget"
            print(f"[T1] wall-clock budget {cfg.wall_clock_budget_seconds:.0f}s "
                  f"reached at outer shard loop; stopping.", flush=True)
            break
        shards_consumed.append(shard_path)
        url = shard_url(shard_path, repo_id=cfg.dataset_id)
        print(f"[T1] [{_elapsed():.0f}s] Streaming shard {shard_path} "
              f"(windows={sum(class_counts)}/{target_total}, "
              f"convs={len(conv_window_counts)}) …", flush=True)

        for session_id, mp4_bytes, npz in iter_sessions(url, cfg.hf_token):
            sessions_consumed += 1
            if sessions_consumed > cfg.max_sessions_scan:
                termination_cause = "max_sessions_scan"
                break
            if _elapsed() >= cfg.wall_clock_budget_seconds:
                termination_cause = "wall_clock_budget"
                print(f"[T1] wall-clock budget reached mid-session; stopping.",
                      flush=True)
                break
            conv_id, _participant = derive_conversation_id(str(session_id))
            emo = npz.get("movement:emotion_scores")
            is_valid = npz.get("movement:is_valid")
            if emo is None:
                continue

            try:
                windows = enumerate_windows(
                    emo, is_valid,
                    window_frames=cfg.window_frames,
                    stride=cfg.window_stride,
                    min_valid_frac=cfg.min_valid_frac,
                )
            except Exception as e:
                print(f"[T1] window enumeration failed for {session_id}: {e}",
                      flush=True)
                continue
            windows_scanned += len(windows)
            print(f"[T1] [{_elapsed():.0f}s]   session {session_id} "
                  f"mp4={len(mp4_bytes)/1e6:.1f}MB "
                  f"frames={emo.shape[0]} windows={len(windows)} "
                  f"conv={conv_id}", flush=True)

            keep: list[tuple[int, int, int]] = []
            # How many more windows we may take from this conversation.
            remaining_for_conv = (
                cfg.max_windows_per_conversation
                - conv_window_counts.get(str(conv_id), 0)
            )
            for s, e_, c in windows:
                if len(keep) >= remaining_for_conv:
                    break  # conv_id is fixed per session; no point scanning further
                if (session_id, s) in done_set:
                    continue
                if class_counts[c] >= cfg.target_per_class:
                    continue
                keep.append((s, e_, c))

            if not keep:
                if windows_scanned >= cfg.max_windows_scanned:
                    termination_cause = "max_windows_scanned"
                    break
                continue

            all_indices = sorted({i for (s, e_, _) in keep for i in range(s, e_)})
            try:
                frame_dict = decode_video_frames(
                    mp4_bytes, all_indices, max_short_side=cfg.max_short_side,
                )
            except Exception as ex:
                print(f"[T1] decode failed for session {session_id}: {ex}")
                continue
            decoded_idx = set(frame_dict.keys())

            for s, e_, c in keep:
                if class_counts[c] >= cfg.target_per_class:
                    continue
                if not all(i in decoded_idx for i in range(s, e_)):
                    print(f"[T1] session {session_id} window {s}-{e_}: "
                          f"missing frames after decode, skipping", flush=True)
                    continue
                window_arr = assemble_window(frame_dict, s, e_)
                t0 = time.time()
                try:
                    if cfg.dry_run or model is None:
                        _dim = (_STRUCTURED_POOLING_SPEC["total_dims"]
                                if cfg.pooling_mode == "structured_13312"
                                else 1024)
                        feat = rng.standard_normal(_dim).astype(np.float32)
                    elif cfg.pooling_mode == "structured_13312":
                        feat = _extract_one_structured(model, processor, window_arr)
                    else:
                        feat = _extract_one(model, processor, window_arr)
                except Exception as ex:
                    print(f"[T1] V-JEPA failed for {session_id} {s}-{e_}: {ex}",
                          flush=True)
                    continue
                dt = time.time() - t0
                extract_seconds_total += dt

                buf_feats.append(feat)
                buf_labels.append(int(c))
                buf_gids.append(str(session_id))
                buf_convs.append(str(conv_id))
                buf_starts.append(int(s))
                class_counts[c] += 1
                done_set.add((str(session_id), int(s)))
                conv_window_counts[str(conv_id)] = (
                    conv_window_counts.get(str(conv_id), 0) + 1
                )

                if run is not None:
                    run.log({
                        f"class_{c}_count": class_counts[c],
                        "windows_total": sum(class_counts),
                        "distinct_conversations": len(conv_window_counts),
                        "extract_seconds": dt,
                    })

                if len(buf_feats) >= cfg.shard_size:
                    _flush_shard()
                    _checkpoint()

                if sum(class_counts) >= target_total:
                    done_extraction = True
                    termination_cause = "balanced_target_reached"
                    break

            del frame_dict
            _checkpoint()

            if done_extraction:
                break
            if windows_scanned >= cfg.max_windows_scanned:
                termination_cause = "max_windows_scanned"
                break
            if _elapsed() >= cfg.wall_clock_budget_seconds:
                termination_cause = "wall_clock_budget"
                break

    if termination_cause is None:
        # exhausted the shard list before any cap fired
        termination_cause = "shard_list_exhausted"

    _flush_shard()

    # ── Consolidate ─────────────────────────────────────────────────────────
    if feats_chunks:
        features = np.concatenate(feats_chunks, axis=0).astype(np.float32)
        labels = np.concatenate(labels_chunks, axis=0).astype(np.int64)
        # Re-normalise dtype across resumed shards (different <U widths).
        gids_str = np.concatenate(
            [np.asarray(g, dtype=str) for g in gids_chunks], axis=0,
        )
        conv_str = np.concatenate(
            [np.asarray(c, dtype=str) for c in conv_chunks], axis=0,
        )
        starts_arr = np.concatenate(starts_chunks, axis=0).astype(np.int64)
    else:
        features = np.zeros((0, 0), dtype=np.float32)
        labels = np.zeros((0,), dtype=np.int64)
        gids_str = np.array([], dtype=str)
        conv_str = np.array([], dtype=str)
        starts_arr = np.zeros((0,), dtype=np.int64)

    consolidated_dir = cfg.output_dir / "features" / cfg.experiment / "consolidated"
    consolidated_dir.mkdir(parents=True, exist_ok=True)
    np.save(consolidated_dir / "features.npy", features)
    np.save(consolidated_dir / "labels.npy", labels)
    np.save(consolidated_dir / "group_ids.npy", gids_str)
    np.save(consolidated_dir / "conversation_ids.npy", conv_str)
    np.save(consolidated_dir / "window_starts.npy", starts_arr)

    final_counts = [int((labels == c).sum()) for c in range(cfg.n_classes)]
    n_distinct_conversations = int(len(set(conv_str.tolist()))) if conv_str.size else 0
    n_distinct_participants = int(len(set(gids_str.tolist()))) if gids_str.size else 0
    meta = {
        "experiment": cfg.experiment,
        "phase": cfg.phase,
        "task": cfg.task,
        "dataset_id": cfg.dataset_id,
        "dataset_prefix": cfg.dataset_prefix,
        "shards_consumed": shards_consumed,
        "sessions_scanned": sessions_consumed,
        "windows_scanned": windows_scanned,
        "termination_cause": termination_cause,
        "caps": {
            "max_sessions_scan": cfg.max_sessions_scan,
            "max_windows_scanned": cfg.max_windows_scanned,
            "wall_clock_budget_seconds": cfg.wall_clock_budget_seconds,
        },
        "extract_seconds_total": round(extract_seconds_total, 1),
        "throughput_seconds_per_window": (
            round(extract_seconds_total / max(1, int(labels.shape[0])), 3)
            if labels.shape[0] else None
        ),
        "wall_clock_elapsed_seconds": round(_elapsed(), 1),
        "model_id": cfg.model_id,
        "model_dtype": "float16",
        "model_frozen": True,
        "windowing": {
            "frames_per_window": cfg.window_frames,
            "stride_between_window_starts": cfg.window_stride,
            "frame_subsampling": "none — contiguous source frames at native fps",
            "min_valid_frac": cfg.min_valid_frac,
            "video_decode_max_short_side": cfg.max_short_side,
        },
        "pooling": (
            _STRUCTURED_POOLING_SPEC["description"]
            if cfg.pooling_mode == "structured_13312"
            else "mean over the (patch × temporal) token axis of "
                 "encoder.last_hidden_state → (D,)"
        ),
        "pooling_mode": cfg.pooling_mode,
        "pooling_spec": (
            _STRUCTURED_POOLING_SPEC
            if cfg.pooling_mode == "structured_13312"
            else None
        ),
        "feature_dim": (int(features.shape[1]) if features.ndim == 2 and features.size else None),
        "label_scheme": (
            "argmax(mean(movement:emotion_scores[start:start+W])) — "
            "labelled over the same frames fed to V-JEPA"
        ),
        "n_classes": cfg.n_classes,
        "n_windows": int(labels.shape[0]),
        "class_distribution": final_counts,
        "target_per_class": cfg.target_per_class,
        "group_id_source": "WebDataset __key__ (per-participant)",
        "conversation_id_source": (
            "derive_conversation_id(__key__) — strips trailing _P<digits>[A-Z]?; "
            "use this for T2's grouped train/test split to avoid cross-"
            "participant leakage of dyadic conversations"
        ),
        "n_distinct_participants": n_distinct_participants,
        "n_distinct_conversations": n_distinct_conversations,
        "shard_size": cfg.shard_size,
        "feature_repo": cfg.feature_repo_id,
        "utc": datetime.datetime.utcnow().isoformat(),
        "dry_run": cfg.dry_run,
    }
    with open(consolidated_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    # ── Upload consolidated ─────────────────────────────────────────────────
    if not cfg.dry_run and cfg.hf_token:
        for name in (
            "features.npy", "labels.npy", "group_ids.npy",
            "conversation_ids.npy", "window_starts.npy", "meta.json",
        ):
            try:
                upload_artifact(
                    consolidated_dir / name,
                    f"features/{cfg.experiment}/consolidated/{name}",
                    cfg.hf_token,
                    repo_id=cfg.feature_repo_id,
                )
                print(f"[T1] consolidated/{name} uploaded")
            except Exception as e:
                print(f"[T1] consolidated/{name} upload FAILED: {e}")

    # ── Provenance ──────────────────────────────────────────────────────────
    balanced = all(c >= cfg.target_per_class for c in final_counts)
    verdict = "T1_COMPLETE" if balanced else "T1_PARTIAL"
    prov = {
        "task": "T1_vjepa_extract",
        "phase": cfg.phase,
        "experiment": cfg.experiment,
        "model_id": cfg.model_id,
        "dataset_id": cfg.dataset_id,
        "dataset_prefix": cfg.dataset_prefix,
        "windowing": meta["windowing"],
        "pooling": meta["pooling"],
        "pooling_mode": cfg.pooling_mode,
        "feature_dim": meta["feature_dim"],
        "n_windows": meta["n_windows"],
        "n_classes": cfg.n_classes,
        "class_distribution": final_counts,
        "target_per_class": cfg.target_per_class,
        "balanced": balanced,
        "shards_uploaded_through": next_shard,
        "dataset_shards_consumed": shards_consumed,
        "sessions_scanned": sessions_consumed,
        "windows_scanned": windows_scanned,
        "termination_cause": termination_cause,
        "caps": meta["caps"],
        "extract_seconds_total": meta["extract_seconds_total"],
        "throughput_seconds_per_window": meta["throughput_seconds_per_window"],
        "wall_clock_elapsed_seconds": meta["wall_clock_elapsed_seconds"],
        "n_distinct_participants": n_distinct_participants,
        "n_distinct_conversations": n_distinct_conversations,
        "conversation_id_source": meta["conversation_id_source"],
        "feature_repo": cfg.feature_repo_id,
        "consolidated_artifacts": [
            f"features/{cfg.experiment}/consolidated/{n}"
            for n in (
                "features.npy", "labels.npy", "group_ids.npy",
                "conversation_ids.npy", "window_starts.npy", "meta.json",
            )
        ],
        "utc": meta["utc"],
        "verdict": verdict,
        "dry_run": cfg.dry_run,
    }
    if not cfg.dry_run:
        write_provenance(cfg.phase, prov, task="T1_vjepa_extract")

    if run is not None:
        run.summary.update({
            "n_windows": meta["n_windows"],
            "feature_dim": meta["feature_dim"],
            "verdict": verdict,
            **{f"class_{i}_count": v for i, v in enumerate(final_counts)},
        })
        run.finish()

    return prov
