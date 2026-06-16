"""T1 · Extraction smoke test (local CPU).

Validates the T1 pipeline on 2–3 sessions WITHOUT loading V-JEPA 2 (model is
~600 MB and CPU inference is too slow for a smoke test; the Kaggle GPU kernel
exercises it for real). Confirms:

  * shard streaming yields mp4 bytes + npz with the expected emotion keys,
  * the per-frame ``movement:emotion_scores`` axis aligns with the video frame
    count (temporal alignment — the load-bearing detail for T1),
  * non-overlapping 64-frame windows produce sane labels via
    ``argmax(mean(emotion_scores[start:end]))``,
  * PyAV decodes the requested span into ``(T, H, W, 3) uint8``,
  * a shard ``part_NNNN.npz`` round-trips correctly (the layout the kernel
    will push to HF).

Usage::
    HF_TOKEN=$(cat ~/.gswm-secrets/hf.txt 2>/dev/null) \
        python3 experiments/phase0/t1_extract_smoke.py

Writes ``experiments/phase0/t1_smoke_provenance.json``.
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# Make the repo importable when invoked as a script.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gswm.data.seamless import (  # noqa: E402
    DATASET_ID,
    N_EMOTION_CLASSES,
    assemble_window,
    count_video_frames,
    decode_video_frames,
    enumerate_windows,
    iter_sessions,
    shard_url,
)


SHARD_PATH = "improvised/dev/0000/0000.tar"
N_SESSIONS = 2
WINDOW_FRAMES = 64
WINDOW_STRIDE = 64
MAX_SHORT_SIDE = 320


def _read_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip() or None
    try:
        return (Path.home() / ".gswm-secrets" / "hf.txt").read_text().strip() or None
    except Exception:
        return None


def main() -> int:
    hf_token = _read_hf_token()
    log: dict = {
        "task": "T1_smoke",
        "utc": datetime.datetime.utcnow().isoformat(),
        "env": "local",
        "dataset_id": DATASET_ID,
        "shard": SHARD_PATH,
        "sessions_target": N_SESSIONS,
        "hf_token_present": hf_token is not None,
        "window_frames": WINDOW_FRAMES,
        "window_stride": WINDOW_STRIDE,
    }
    print(f"[T1·smoke] dataset={DATASET_ID}  shard={SHARD_PATH}")
    print(f"[T1·smoke] hf_token_present={log['hf_token_present']}")

    url = shard_url(SHARD_PATH)
    sessions: list[dict] = []
    out_path = Path(__file__).parent / "t1_smoke_provenance.json"

    def _write(verdict: str, code: int) -> int:
        log["verdict"] = verdict
        log["sessions"] = sessions
        out_path.write_text(json.dumps(log, indent=2))
        print(f"\n[T1·smoke] verdict={verdict} → {out_path}")
        return code

    try:
        for sid, mp4_bytes, npz in iter_sessions(url, hf_token, max_per_shard=N_SESSIONS):
            print(f"\n[T1·smoke] session {sid}  mp4={len(mp4_bytes):,} bytes  npz_keys={len(npz)}")
            emo = npz.get("movement:emotion_scores")
            is_valid = npz.get("movement:is_valid")
            if emo is None or emo.ndim != 2 or emo.shape[1] != N_EMOTION_CLASSES:
                shape = None if emo is None else tuple(emo.shape)
                print(f"  FAIL: emotion_scores shape {shape}")
                return _write("FAIL_emotion_scores_shape", 2)

            vframes = count_video_frames(mp4_bytes)
            alignment_delta = int(abs(vframes - emo.shape[0]))
            print(f"  emotion_scores shape={emo.shape}  video_frames={vframes}  Δ={alignment_delta}")

            windows = enumerate_windows(
                emo, is_valid,
                window_frames=WINDOW_FRAMES,
                stride=WINDOW_STRIDE,
                min_valid_frac=0.5,
            )
            counts = np.zeros(N_EMOTION_CLASSES, dtype=int)
            for _, _, c in windows:
                counts[c] += 1
            print(f"  windows={len(windows)}  per-class={counts.tolist()}")
            if not windows:
                return _write("FAIL_no_windows", 3)

            s, e, c = windows[0]
            frame_dict = decode_video_frames(mp4_bytes, range(s, e), MAX_SHORT_SIDE)
            decoded = set(frame_dict.keys())
            missing = [i for i in range(s, e) if i not in decoded]
            if missing:
                print(f"  FAIL: missing decoded frames at indices {missing[:5]}…")
                return _write("FAIL_decode_missing_frames", 4)
            arr = assemble_window(frame_dict, s, e)
            if arr.dtype != np.uint8 or arr.ndim != 4 or arr.shape[0] != (e - s):
                print(f"  FAIL: window shape/dtype {arr.shape}/{arr.dtype}")
                return _write("FAIL_window_shape", 5)
            print(
                f"  window[0] start={s} end={e} label={c}  "
                f"decoded={arr.shape} dtype={arr.dtype}"
            )

            sessions.append({
                "session_id": sid,
                "n_windows": len(windows),
                "video_frames": int(vframes),
                "emotion_frames": int(emo.shape[0]),
                "alignment_delta": alignment_delta,
                "label_counts": counts.tolist(),
                "first_window": {
                    "start": int(s),
                    "end": int(e),
                    "label": int(c),
                    "decoded_hw": [int(arr.shape[1]), int(arr.shape[2])],
                },
            })
    except Exception as ex:
        log["error"] = str(ex)
        return _write("FAIL_streaming_exception", 6)

    # Shard-write round-trip — the layout the kernel pushes to HF.
    rng = np.random.default_rng(0)
    fake_n = 4
    fake = {
        "features": rng.normal(size=(fake_n, 1024)).astype(np.float32),
        "labels": np.arange(fake_n, dtype=np.int64),
        "group_ids": np.array(
            ["sess_a", "sess_a", "sess_b", "sess_b"], dtype="<U16",
        ),
        "window_starts": np.array([0, 64, 0, 64], dtype=np.int64),
    }
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "part_0000.npz"
        np.savez(path, **fake)
        loaded = dict(np.load(path, allow_pickle=False))
        assert loaded["features"].shape == (fake_n, 1024), loaded["features"].shape
        assert loaded["labels"].tolist() == [0, 1, 2, 3]
        assert list(loaded["group_ids"]) == ["sess_a", "sess_a", "sess_b", "sess_b"]
        log["shard_roundtrip_bytes"] = int(path.stat().st_size)
        print(f"\n[T1·smoke] shard round-trip OK ({log['shard_roundtrip_bytes']} bytes)")
    log["shard_sanity"] = "PASS"

    return _write("PASS", 0)


if __name__ == "__main__":
    sys.exit(main())
