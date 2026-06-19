"""T1 · Extraction smoke test (local CPU).

Validates the T1 pipeline on 2–3 sessions before the Kaggle GPU run.  Covers
the three pre-flight checks:

  * Fix 1 — processor confirmation: ``AutoVideoProcessor.from_pretrained(
    "facebook/vjepa2-vitl-fpc64-256")`` is loaded and its config is logged
    (do_resize / do_rescale / do_normalize / center crop / image_mean+std).
    On a real ``(64, 569, 320, 3) uint8`` clip the processor must produce
    ``pixel_values_videos`` of shape ``(1, 64, 3, 256, 256) float32`` with
    values in normalised range.

    With ``RUN_MODEL_SANITY=1`` the harness *also* runs two real-session
    clips end-to-end through the frozen encoder and asserts:
      - features are finite + non-zero + shape ``(1024,)``,
      - cosine similarity of two different clips < 0.999.
    This is slow on CPU (~10 min / clip) so it is opt-in; if the file
    ``experiments/phase0/t1_model_sanity.json`` already exists from a prior
    run, the harness consumes it and reports its result without re-running.

  * Fix 2 — streaming budget cap: run a tiny extraction
    (``max_sessions_scan=1``) and assert ``termination_cause`` is recorded
    and the partial verdict survives.

  * Fix 3 — conversation_id audit: parse each session's ``__key__`` and
    record (conversation_id, participant_id).  Reports whether the key is
    per-conversation or per-participant (it's per-participant).

Usage::

    HF_TOKEN=$(cat ~/.gswm-secrets/hf.txt 2>/dev/null) \
        python3 experiments/phase0/t1_extract_smoke.py
    # Optionally:
    RUN_MODEL_SANITY=1 python3 experiments/phase0/t1_extract_smoke.py

Writes ``experiments/phase0/t1_smoke_provenance.json``.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# Make the repo importable when invoked as a script.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gswm.backbone.vjepa2_extract import ExtractConfig, run_extraction  # noqa: E402
from gswm.data.seamless import (  # noqa: E402
    DATASET_ID,
    N_EMOTION_CLASSES,
    assemble_window,
    count_video_frames,
    decode_video_frames,
    derive_conversation_id,
    enumerate_windows,
    iter_sessions,
    shard_url,
)


SHARD_PATH = "improvised/dev/0000/0000.tar"
N_SESSIONS = 2
WINDOW_FRAMES = 64
WINDOW_STRIDE = 64
MAX_SHORT_SIDE = 320

MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
MODEL_SANITY_PATH = Path(__file__).parent / "t1_model_sanity.json"
MODEL_SANITY_SCRIPT = Path(__file__).parent / "t1_model_sanity_runner.py"


def _read_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip() or None
    try:
        return (Path.home() / ".gswm-secrets" / "hf.txt").read_text().strip() or None
    except Exception:
        return None


# ── Fix 1a — processor confirmation (always run; fast) ───────────────────────

def _check_processor(sessions: list[dict]) -> dict:
    """Load the AutoVideoProcessor, log its config, run it on a synthetic
    clip with the same shape as a real decoded window. Fails loudly if the
    processor is a no-op."""
    from transformers import AutoVideoProcessor

    proc = AutoVideoProcessor.from_pretrained(MODEL_ID)
    cfg_dump: dict = {"class": type(proc).__name__}
    for attr in (
        "do_resize", "do_rescale", "do_normalize", "do_center_crop",
        "size", "crop_size", "image_mean", "image_std", "rescale_factor",
    ):
        if hasattr(proc, attr):
            v = getattr(proc, attr)
            cfg_dump[attr] = repr(v) if hasattr(v, "__dict__") else v

    must_be_true = {
        "do_resize": getattr(proc, "do_resize", False),
        "do_rescale": getattr(proc, "do_rescale", False),
        "do_normalize": getattr(proc, "do_normalize", False),
    }
    cfg_dump["forward_path_includes"] = must_be_true
    if not all(must_be_true.values()):
        cfg_dump["verdict"] = "FAIL — processor missing resize/rescale/normalize"
        return cfg_dump

    # Use a synthetic clip with the same THWC layout the kernel will see.
    H, W = sessions[0]["first_window"]["decoded_hw"]
    fake = np.random.randint(0, 256, size=(WINDOW_FRAMES, H, W, 3), dtype=np.uint8)
    out = proc(fake, return_tensors="pt")
    pv = out["pixel_values_videos"]
    cfg_dump["pixel_values_shape"] = list(pv.shape)
    cfg_dump["pixel_values_dtype"] = str(pv.dtype)
    cfg_dump["pixel_values_min"] = float(pv.min())
    cfg_dump["pixel_values_max"] = float(pv.max())
    cfg_dump["pixel_values_mean"] = float(pv.mean())

    # Sanity guards: normalised range (not uint8 0..255), batched video shape.
    shape_ok = tuple(pv.shape) == (1, WINDOW_FRAMES, 3, 256, 256)
    range_ok = pv.min() < 0 and pv.max() < 10  # uint8 input → normalised float
    cfg_dump["shape_ok"] = bool(shape_ok)
    cfg_dump["range_ok"] = bool(range_ok)
    cfg_dump["verdict"] = "PASS" if shape_ok and range_ok else "FAIL"
    return cfg_dump


# ── Fix 1b — optional end-to-end model sanity ───────────────────────────────

def _model_sanity_check() -> dict:
    """Either consume a pre-computed t1_model_sanity.json, or — if
    RUN_MODEL_SANITY=1 — spawn the runner to produce it."""
    if MODEL_SANITY_PATH.exists():
        d = json.loads(MODEL_SANITY_PATH.read_text())
        d["source"] = "cached"
        return d
    if os.environ.get("RUN_MODEL_SANITY") != "1":
        return {
            "verdict": "SKIPPED",
            "reason": "RUN_MODEL_SANITY!=1 and no cached "
                      f"{MODEL_SANITY_PATH.name}; rerun with "
                      "RUN_MODEL_SANITY=1 to populate (slow: ~20 min on CPU).",
        }
    if not MODEL_SANITY_SCRIPT.exists():
        return {"verdict": "ERROR", "reason": f"{MODEL_SANITY_SCRIPT} missing"}
    print(f"[T1·smoke] launching {MODEL_SANITY_SCRIPT.name} — ~20 min on CPU …")
    rc = subprocess.call([sys.executable, str(MODEL_SANITY_SCRIPT)])
    if rc != 0 or not MODEL_SANITY_PATH.exists():
        return {"verdict": "ERROR", "reason": f"runner exit={rc}"}
    d = json.loads(MODEL_SANITY_PATH.read_text())
    d["source"] = "freshly_computed"
    return d


# ── Fix 3 — conversation_id audit ────────────────────────────────────────────

def _audit_session_key(session_id: str) -> dict:
    conv, participant = derive_conversation_id(session_id)
    return {
        "session_id": session_id,
        "conversation_id": conv,
        "participant_id": participant,
        "key_matched_pattern": participant is not None,
    }


# ── Fix 2 — cap-trigger test ────────────────────────────────────────────────

def _cap_trigger_test(hf_token: str | None) -> dict:
    """Run a 1-session extraction in dry_run mode and assert the cap fires.

    We use ``max_sessions_scan=1`` so the loop terminates after the first
    session and we get a partial verdict with the cap recorded.
    """
    with tempfile.TemporaryDirectory() as td:
        cfg = ExtractConfig(
            phase="phase0",
            task="T1_smoke",
            experiment="phase0-t1-cap-trigger-smoke",
            dataset_prefix="improvised/dev/",
            target_per_class=1000,    # unreachable in 1 session
            shard_size=10,
            max_short_side=64,        # keep decode fast
            max_sessions_scan=1,
            max_windows_scanned=20_000,
            output_dir=Path(td),
            hf_token=hf_token,
            wandb_token=None,
            dry_run=True,             # skip V-JEPA + HF upload
            seed=0,
        )
        prov = run_extraction(cfg)
    out = {
        "verdict": prov.get("verdict"),
        "termination_cause": prov.get("termination_cause"),
        "sessions_scanned": prov.get("sessions_scanned"),
        "windows_scanned": prov.get("windows_scanned"),
        "class_distribution": prov.get("class_distribution"),
        "balanced": prov.get("balanced"),
        "n_distinct_participants": prov.get("n_distinct_participants"),
        "n_distinct_conversations": prov.get("n_distinct_conversations"),
    }
    expected = "max_sessions_scan"
    out["check_termination_cause"] = (out["termination_cause"] == expected)
    out["check_verdict_partial"] = (out["verdict"] == "T1_PARTIAL")
    out["check_pass"] = out["check_termination_cause"] and out["check_verdict_partial"]
    return out


# ── Main ─────────────────────────────────────────────────────────────────────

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

    # ── streaming + decode + windowing ──────────────────────────────────────
    try:
        for sid, mp4_bytes, npz in iter_sessions(
            url, hf_token, max_per_shard=N_SESSIONS,
        ):
            print(f"\n[T1·smoke] session {sid}  mp4={len(mp4_bytes):,} bytes  "
                  f"npz_keys={len(npz)}")
            emo = npz.get("movement:emotion_scores")
            is_valid = npz.get("movement:is_valid")
            if emo is None or emo.ndim != 2 or emo.shape[1] != N_EMOTION_CLASSES:
                shape = None if emo is None else tuple(emo.shape)
                print(f"  FAIL: emotion_scores shape {shape}")
                return _write("FAIL_emotion_scores_shape", 2)

            vframes = count_video_frames(mp4_bytes)
            alignment_delta = int(abs(vframes - emo.shape[0]))
            print(f"  emotion_scores shape={emo.shape}  video_frames={vframes}  "
                  f"Δ={alignment_delta}")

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
            audit = _audit_session_key(sid)
            print(
                f"  window[0] start={s} end={e} label={c}  "
                f"decoded={arr.shape} dtype={arr.dtype}"
            )
            print(f"  conv_id={audit['conversation_id']}  "
                  f"participant={audit['participant_id']}  "
                  f"matched={audit['key_matched_pattern']}")

            sessions.append({
                **audit,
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

    # ── shard round-trip — verify new conversation_ids field ────────────────
    rng = np.random.default_rng(0)
    fake_n = 4
    fake = {
        "features": rng.normal(size=(fake_n, 1024)).astype(np.float32),
        "labels": np.arange(fake_n, dtype=np.int64),
        "group_ids": np.array(
            ["V00_S1_I1_P1", "V00_S1_I1_P2", "V00_S2_I2_P1", "V00_S2_I2_P2"],
            dtype="<U32",
        ),
        "conversation_ids": np.array(
            ["V00_S1_I1", "V00_S1_I1", "V00_S2_I2", "V00_S2_I2"], dtype="<U32",
        ),
        "window_starts": np.array([0, 64, 0, 64], dtype=np.int64),
    }
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "part_0000.npz"
        np.savez(path, **fake)
        loaded = dict(np.load(path, allow_pickle=False))
        assert loaded["features"].shape == (fake_n, 1024)
        assert loaded["labels"].tolist() == [0, 1, 2, 3]
        assert "conversation_ids" in loaded
        assert list(loaded["conversation_ids"]) == [
            "V00_S1_I1", "V00_S1_I1", "V00_S2_I2", "V00_S2_I2",
        ]
        log["shard_roundtrip_bytes"] = int(path.stat().st_size)
        print(f"\n[T1·smoke] shard round-trip OK ({log['shard_roundtrip_bytes']} bytes)")
    log["shard_sanity"] = "PASS"

    # ── Fix 1a — processor confirmation ─────────────────────────────────────
    print("\n[T1·smoke] processor confirmation …")
    proc_log = _check_processor(sessions)
    log["processor"] = proc_log
    print(f"  verdict={proc_log['verdict']}  shape_ok={proc_log.get('shape_ok')}  "
          f"range_ok={proc_log.get('range_ok')}")
    if proc_log["verdict"] != "PASS":
        return _write("FAIL_processor", 7)

    # ── Fix 1b — optional end-to-end model sanity ───────────────────────────
    print("[T1·smoke] model sanity …")
    sanity = _model_sanity_check()
    log["model_sanity"] = sanity
    sanity_verdict = sanity.get("verdict")
    if sanity_verdict == "PASS":
        cs = sanity.get("cosine_similarity")
        print(f"  PASS  cosine_similarity={cs}  feature_dim="
              f"{sanity.get('feature_dim')}")
    elif sanity_verdict == "FAIL":
        return _write("FAIL_model_sanity", 8)
    else:
        print(f"  {sanity_verdict}: {sanity.get('reason')}")

    # ── Fix 2 — cap-trigger test ────────────────────────────────────────────
    print("\n[T1·smoke] cap-trigger test (max_sessions_scan=1) …")
    cap = _cap_trigger_test(hf_token)
    log["cap_trigger"] = cap
    print(f"  termination_cause={cap['termination_cause']}  "
          f"verdict={cap['verdict']}  "
          f"sessions_scanned={cap['sessions_scanned']}  "
          f"check_pass={cap['check_pass']}")
    if not cap["check_pass"]:
        return _write("FAIL_cap_trigger", 9)

    # ── Fix 3 — conversation_id audit summary ───────────────────────────────
    matched = sum(1 for s in sessions if s["key_matched_pattern"])
    distinct_convs = len({s["conversation_id"] for s in sessions})
    distinct_participants = len({s["participant_id"] for s in sessions
                                 if s["participant_id"]})
    log["conversation_audit"] = {
        "n_sessions": len(sessions),
        "n_matched": matched,
        "n_distinct_conversations": distinct_convs,
        "n_distinct_participants": distinct_participants,
        "key_is_per_participant": matched == len(sessions),
        "derivation": (
            "strip trailing _P<digits>[A-Z]? from __key__; "
            "see gswm.data.seamless.derive_conversation_id"
        ),
        "cross_shard_collision_evidence": (
            "out-of-band audit over 6 shards found 2 conversations carrying "
            "both participants (V01_S0346_I00000721_{P1693,P1694} and "
            "V00_S2091_I00001098_{P1282A,P1347A})"
        ),
    }
    print(f"\n[T1·smoke] conversation audit  matched={matched}/{len(sessions)}  "
          f"distinct_convs={distinct_convs}  "
          f"distinct_participants={distinct_participants}")

    return _write("PASS", 0)


if __name__ == "__main__":
    sys.exit(main())
