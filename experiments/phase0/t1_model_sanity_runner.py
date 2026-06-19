"""End-to-end V-JEPA 2 sanity runner — invoked by t1_extract_smoke.py.

Loads ``facebook/vjepa2-vitl-fpc64-256`` (fp16, CPU), streams two real
sessions from the seamless-interaction dev split, runs each first window
through the processor + frozen encoder, and asserts:

  * pooled features are finite, non-zero, shape ``(1024,)``,
  * cosine similarity between two different clips < 0.999.

Writes ``experiments/phase0/t1_model_sanity.json``.  Slow: ~10 min / clip
on a CPU; intended for a single pre-flight run, not the default smoke path.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, AutoVideoProcessor  # noqa: E402

from gswm.data.seamless import (  # noqa: E402
    assemble_window,
    decode_video_frames,
    enumerate_windows,
    iter_sessions,
    shard_url,
)


MODEL_ID = "facebook/vjepa2-vitl-fpc64-256"
SHARD = "improvised/dev/0000/0000.tar"
OUT = ROOT / "experiments/phase0/t1_model_sanity.json"


def _read_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    return (Path.home() / ".gswm-secrets" / "hf.txt").read_text().strip()


def _process(proc, clip: np.ndarray):
    try:
        return proc(clip, return_tensors="pt")
    except Exception:
        try:
            return proc(videos=[clip], return_tensors="pt")
        except Exception:
            return proc(list(clip), return_tensors="pt")


def main() -> int:
    os.environ.setdefault("HF_TOKEN", _read_hf_token())
    print("[sanity] loading processor + model …", flush=True)
    proc = AutoVideoProcessor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.float16)
    model.eval()

    print("[sanity] streaming 2 sessions …", flush=True)
    clips: list[np.ndarray] = []
    sess_meta: list[dict] = []
    for sid, mp4, npz in iter_sessions(
        shard_url(SHARD), os.environ["HF_TOKEN"], max_per_shard=2,
    ):
        emo = npz["movement:emotion_scores"]
        iv = npz.get("movement:is_valid")
        windows = enumerate_windows(emo, iv, window_frames=64, stride=64,
                                    min_valid_frac=0.5)
        s, e, c = windows[0]
        fd = decode_video_frames(mp4, range(s, e), max_short_side=320)
        clip = assemble_window(fd, s, e)
        clips.append(clip)
        sess_meta.append({
            "session_id": sid,
            "start": int(s), "end": int(e), "label": int(c),
            "clip_shape_THWC": list(clip.shape),
        })
        print(f"  {sid}  window[{s}:{e}] label={c}  decoded={clip.shape}",
              flush=True)

    def forward(clip: np.ndarray):
        inputs = _process(proc, clip)
        pv = inputs["pixel_values_videos"]
        pv_stats = {
            "pixel_values_shape": list(pv.shape),
            "pixel_values_dtype": str(pv.dtype),
            "pixel_values_min": float(pv.min()),
            "pixel_values_max": float(pv.max()),
            "pixel_values_mean": float(pv.mean()),
        }
        inputs = {k: v.to(torch.float16) for k, v in inputs.items()}
        t0 = time.time()
        with torch.no_grad():
            out = model(**inputs)
        dt = time.time() - t0
        feat = out.last_hidden_state.mean(dim=1).squeeze(0).float()
        return feat, dt, pv_stats

    print("[sanity] clip 0 forward …", flush=True)
    f1, dt1, pv1 = forward(clips[0])
    print(
        f"  shape={tuple(f1.shape)}  dtype={f1.dtype}  "
        f"finite={torch.isfinite(f1).all().item()}  "
        f"nonzero={(f1.abs().sum() > 0).item()}  "
        f"L2={f1.norm().item():.3f}  secs={dt1:.1f}",
        flush=True,
    )

    print("[sanity] clip 1 forward …", flush=True)
    f2, dt2, pv2 = forward(clips[1])
    print(
        f"  shape={tuple(f2.shape)}  dtype={f2.dtype}  "
        f"finite={torch.isfinite(f2).all().item()}  "
        f"nonzero={(f2.abs().sum() > 0).item()}  "
        f"L2={f2.norm().item():.3f}  secs={dt2:.1f}",
        flush=True,
    )

    cos = torch.nn.functional.cosine_similarity(f1, f2, dim=0).item()
    print(f"[sanity] cosine_similarity={cos:.6f}  (< 0.999 required)",
          flush=True)

    finite_ok = bool(
        torch.isfinite(f1).all().item() and torch.isfinite(f2).all().item()
    )
    nonzero_ok = bool(
        (f1.abs().sum() > 0).item() and (f2.abs().sum() > 0).item()
    )
    shape_ok = bool(f1.shape[0] == 1024 and f2.shape[0] == 1024)
    cos_ok = bool(cos < 0.999)
    verdict = "PASS" if (finite_ok and nonzero_ok and shape_ok and cos_ok) else "FAIL"

    result = {
        "model_id": MODEL_ID,
        "dtype": "torch.float16",
        "device": "cpu",
        "feature_dim": int(f1.shape[0]),
        "sessions": sess_meta,
        "pixel_values_clip0": pv1,
        "pixel_values_clip1": pv2,
        "clip0_l2": float(f1.norm().item()),
        "clip1_l2": float(f2.norm().item()),
        "finite_check": finite_ok,
        "nonzero_check": nonzero_ok,
        "shape_check_1024": shape_ok,
        "cosine_similarity": cos,
        "cosine_lt_0_999": cos_ok,
        "forward_seconds": [dt1, dt2],
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(result, indent=2))
    print(f"[sanity] wrote {OUT}  verdict={verdict}", flush=True)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
