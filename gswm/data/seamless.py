"""Streaming + windowing helpers for facebook/seamless-interaction.

This module is the *data* half of T1 — backbone-agnostic so it can also be
exercised on CPU by the local smoke test.  No torch dependency.

The dataset ships as WebDataset TARs at ``<subset>/<split>/<chunk>/<idx>.tar``
where each sample is one human dyadic interaction (``__key__`` is the session
id).  Per sample:
  * ``mp4`` — interaction video (multi-thousand frames at native fps)
  * ``npz`` — per-frame social annotations (``movement:emotion_scores`` etc.)
  * ``wav``, ``json`` — audio + transcript (unused here)

The label scheme for T1 is documented in CLAUDE.md / brief: argmax of mean
``emotion_scores`` over the **same** frame window we feed to V-JEPA 2.
"""
from __future__ import annotations

import io
import os
import re
from collections.abc import Iterator
from typing import Any

import numpy as np

DATASET_ID = "facebook/seamless-interaction"
HF_BASE = "https://huggingface.co/datasets"

# Per dataset card, ``movement:emotion_scores`` has shape (T, 8).
N_EMOTION_CLASSES = 8

# WebDataset ``__key__`` is per-participant in seamless-interaction.
# Both sides of one dyadic interaction appear as separate samples sharing the
# ``V<NN>_S<NNNN>_I<NNNNNNNN>`` prefix; the trailing ``_P<digits>[A-Z]?``
# identifies which participant the sample belongs to.  Empirically verified
# across the first 6 dev shards: 58/58 keys matched, 2 conversation prefixes
# carried both participants (e.g. ``V01_S0346_I00000721_P1693`` +
# ``…_P1694``).  T2 must group its train/test split on the conversation id,
# not the per-participant ``__key__``, otherwise both sides of one exchange
# leak across the split and inflate the probe.
_KEY_RE = re.compile(r"^(V\d+_S\d+_I\d+)(?:_(P\d+[A-Z]?))?$")


# ── Shard discovery ──────────────────────────────────────────────────────────

def list_shard_paths(
    prefix: str,
    hf_token: str | None = None,
    repo_id: str = DATASET_ID,
) -> list[str]:
    """Return sorted ``.tar`` paths under ``prefix`` (e.g. ``improvised/dev/``)."""
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token)
    files = api.list_repo_files(repo_id, repo_type="dataset")
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".tar"))


def probe_shard_paths(
    prefix: str,
    chunks: int = 1,
    shards_per_chunk: int = 10,
    hf_token: str | None = None,
    repo_id: str = DATASET_ID,
    timeout_seconds: float = 10.0,
) -> list[str]:
    """HEAD-check a numbered shard layout — avoids list_repo_files on huge
    datasets that may stall the network.

    Builds candidate paths ``<prefix><cccc>/<ssss>.tar`` for chunk ``cccc``
    in ``[0, chunks)`` and shard ``ssss`` in ``[0, shards_per_chunk)``, and
    returns only those that respond 200/302 within ``timeout_seconds``.
    """
    import urllib.request
    out: list[str] = []
    for cidx in range(chunks):
        for sidx in range(shards_per_chunk):
            path = f"{prefix}{cidx:04d}/{sidx:04d}.tar"
            url = shard_url(path, repo_id=repo_id)
            req = urllib.request.Request(url, method="HEAD")
            if hf_token:
                req.add_header("Authorization", f"Bearer {hf_token}")
            try:
                with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                    if resp.status == 200:
                        out.append(path)
            except Exception:
                continue
    return out


def shard_url(path_in_repo: str, repo_id: str = DATASET_ID) -> str:
    return f"{HF_BASE}/{repo_id}/resolve/main/{path_in_repo}"


# ── Conversation id derivation ───────────────────────────────────────────────

def derive_conversation_id(session_key: str) -> tuple[str, str | None]:
    """Split ``__key__`` into ``(conversation_id, participant_id)``.

    Empirically the key has the form ``V<NN>_S<NNNN>_I<NNNNNNNN>_P<digits>[A]``
    where the ``_P…`` suffix is per-participant.  Stripping it yields the
    conversation prefix, which is what T2's grouped-split must use to avoid
    cross-participant leakage (both sides of one dyad share the prefix).

    If the key does not match the expected shape, the full key is returned as
    the conversation id and the participant id is ``None`` — the caller logs
    the unmatched count so we notice if the dataset's naming convention
    changes.
    """
    m = _KEY_RE.match(session_key)
    if m:
        return m.group(1), m.group(2)
    return session_key, None


# ── Session streaming ────────────────────────────────────────────────────────

def iter_sessions(
    shard_url_: str,
    hf_token: str | None = None,
    max_per_shard: int | None = None,
) -> Iterator[tuple[str, bytes, dict[str, np.ndarray]]]:
    """Yield ``(session_id, mp4_bytes, npz_dict)`` from a single shard URL.

    Uses webdataset streaming; mp4/wav are left as raw bytes, npz is decoded
    in-memory.  ``session_id`` is the WebDataset ``__key__`` field — stable
    per-interaction so it can be used as the leakage-safe ``group_id``.
    """
    import webdataset as wds

    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    def _decode(sample: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in sample.items():
            if k.endswith(".npz") or k == "npz":
                out[k] = dict(np.load(io.BytesIO(v), allow_pickle=False))
            else:
                out[k] = v
        return out

    ds = (
        wds.WebDataset(shard_url_, shardshuffle=False, handler=wds.warn_and_continue)
        .map(_decode)
    )
    n = 0
    for sample in ds:
        session_id = str(sample.get("__key__", f"unknown_{n}"))
        mp4_bytes = next(
            (sample[k] for k in sample if k == "mp4" or k.endswith(".mp4")), None
        )
        npz_dict = next(
            (sample[k] for k in sample if k == "npz" or k.endswith(".npz")), None
        )
        if mp4_bytes is None or npz_dict is None:
            continue
        if not isinstance(mp4_bytes, (bytes, bytearray)) or len(mp4_bytes) == 0:
            continue
        yield session_id, bytes(mp4_bytes), npz_dict
        n += 1
        if max_per_shard is not None and n >= max_per_shard:
            return


# ── Windowing + labelling ────────────────────────────────────────────────────

def enumerate_windows(
    emotion_scores: np.ndarray,
    is_valid: np.ndarray | None = None,
    window_frames: int = 64,
    stride: int = 64,
    min_valid_frac: float = 0.5,
) -> list[tuple[int, int, int]]:
    """Return ``(start, end, label_class)`` for each non-overlapping window.

    Temporal alignment (this is the load-bearing detail for T1):
      * the window indexes source frames ``[start, end)``,
      * the label is ``argmax(mean(emotion_scores[start:end]))`` over the same
        frames, so the V-JEPA features and the label come from exactly the
        same temporal slice.

    Windows whose ``is_valid`` mass falls below ``min_valid_frac`` are skipped
    (dropped tracking, occlusion, etc.).
    """
    if emotion_scores.ndim != 2 or emotion_scores.shape[1] != N_EMOTION_CLASSES:
        raise ValueError(
            f"emotion_scores shape {emotion_scores.shape!r}, "
            f"expected (T, {N_EMOTION_CLASSES})"
        )
    T = emotion_scores.shape[0]
    out: list[tuple[int, int, int]] = []
    for start in range(0, T - window_frames + 1, stride):
        end = start + window_frames
        if is_valid is not None:
            valid = is_valid[start:end].astype(bool)
            if float(valid.mean()) < min_valid_frac:
                continue
        mean_scores = emotion_scores[start:end].mean(axis=0)
        out.append((start, end, int(np.argmax(mean_scores))))
    return out


# ── Video decode (PyAV) ──────────────────────────────────────────────────────

def decode_video_frames(
    mp4_bytes: bytes,
    frame_indices: Iterator[int] | list[int] | range,
    max_short_side: int = 320,
) -> dict[int, np.ndarray]:
    """Decode requested frame indices from mp4 bytes via PyAV.

    Returns ``{frame_idx: (H, W, 3) uint8}``.  Frames are downscaled so the
    shorter side ≤ ``max_short_side`` (aspect-preserving) to keep RAM bounded
    when assembling 64-frame windows; the V-JEPA processor will redo the
    model-specific resize/crop/normalisation.
    """
    import av

    needed = {int(i) for i in frame_indices}
    if not needed:
        return {}
    max_idx = max(needed)

    out: dict[int, np.ndarray] = {}
    container = av.open(io.BytesIO(mp4_bytes))
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        i = 0
        for frame in container.decode(stream):
            if i in needed:
                w, h = frame.width, frame.height
                short = min(w, h)
                if short > max_short_side:
                    scale = max_short_side / short
                    nw = max(1, int(round(w * scale)))
                    nh = max(1, int(round(h * scale)))
                    frame = frame.reformat(width=nw, height=nh)
                out[i] = frame.to_ndarray(format="rgb24")
            i += 1
            if i > max_idx:
                break
    finally:
        container.close()
    return out


def count_video_frames(mp4_bytes: bytes) -> int:
    """Return the decoded frame count of an mp4 — used for alignment sanity."""
    import av
    container = av.open(io.BytesIO(mp4_bytes))
    try:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        n = 0
        for _ in container.decode(stream):
            n += 1
        return n
    finally:
        container.close()


def assemble_window(
    frame_dict: dict[int, np.ndarray],
    start: int,
    end: int,
) -> np.ndarray:
    """Stack decoded frames ``[start, end)`` into ``(T, H, W, 3)`` uint8."""
    return np.stack([frame_dict[i] for i in range(start, end)], axis=0)
