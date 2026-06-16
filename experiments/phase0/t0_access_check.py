"""T0 · Access check (local smoke-test version).

Verifies:
  1. HuggingFace Hub can resolve the shard URL (ungated, no token needed).
  2. Streaming 1 sample via webdataset yields mp4 bytes AND the expected
     emotion keys inside the npz — without needing torchcodec or audio decode.

Run locally (CPU) BEFORE pushing the Kaggle kernel.
Streams only enough data for the first sample — does NOT download the full shard.

Usage:
  HF_TOKEN=<your_token> python3 experiments/phase0/t0_access_check.py
  # or without token (dataset is ungated):
  python3 experiments/phase0/t0_access_check.py
"""
import io
import json
import os
import sys
import datetime

import numpy as np

DATASET_ID = "facebook/seamless-interaction"
SHARD_PATH = "improvised/dev/0000/0000.tar"
HF_BASE = "https://huggingface.co/datasets"

# Emotion keys the npz must contain (per dataset card and brief §T0)
REQUIRED_EMOTION_KEYS = [
    "movement:emotion_scores",
    "movement:emotion_valence",
    "movement:emotion_arousal",
]

prov = {
    "task": "T0_access_check",
    "dataset_id": DATASET_ID,
    "shard_tested": SHARD_PATH,
    "utc": datetime.datetime.utcnow().isoformat(),
    "env": "local",
}


def shard_url(token: str | None = None) -> str:
    """Return the HTTPS URL for the target shard, with auth if provided."""
    base = f"{HF_BASE}/{DATASET_ID}/resolve/main/{SHARD_PATH}"
    return base


def check_hf_visibility(url: str) -> bool:
    """HEAD request to confirm the shard URL is reachable."""
    try:
        import urllib.request
        hf_token = os.environ.get("HF_TOKEN") or None
        req = urllib.request.Request(url, method="HEAD")
        if hf_token:
            req.add_header("Authorization", f"Bearer {hf_token}")
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = resp.status
        prov["hub_head_status"] = status
        print(f"[T0] HEAD {url} → {status}")
        return status == 200
    except Exception as e:
        prov["hub_visibility_error"] = str(e)
        print(f"[T0] HF Hub visibility check failed: {e}", file=sys.stderr)
        return False


def stream_one_sample(url: str) -> dict | None:
    """
    Stream the first sample from the shard using the webdataset library.
    Only decodes mp4 (raw bytes) and npz (numpy); skips audio decode entirely.
    """
    try:
        import webdataset as wds

        hf_token = os.environ.get("HF_TOKEN") or None
        prov["hf_auth"] = "with_token" if hf_token else "no_token"

        open_kwargs = {}
        if hf_token:
            open_kwargs["headers"] = {"Authorization": f"Bearer {hf_token}"}

        # Decode only what we need; leave audio/video as raw bytes.
        def decode_sample(sample: dict) -> dict:
            out = {}
            for k, v in sample.items():
                if k.endswith(".npz"):
                    out[k] = dict(np.load(io.BytesIO(v), allow_pickle=False))
                else:
                    out[k] = v  # mp4, wav, json, txt → raw bytes
            return out

        ds = (
            wds.WebDataset(url, shardshuffle=False, handler=wds.warn_and_continue)
            .map(decode_sample)
        )
        sample = next(iter(ds))
        return sample
    except StopIteration:
        prov["stream_error"] = "shard appears empty"
        return None
    except Exception as e:
        prov["stream_error"] = str(e)
        print(f"[T0] Streaming error: {e}", file=sys.stderr)
        return None


def assert_sample(sample: dict) -> bool:
    """Assert mp4 bytes present and required emotion keys in npz."""
    ok = True

    prov["sample_keys"] = list(sample.keys())
    print(f"[T0] Sample top-level keys: {list(sample.keys())}")

    # --- mp4 bytes ---
    mp4_key = next((k for k in sample if k.endswith(".mp4") or k == "mp4"), None)
    if mp4_key is None:
        prov["mp4_present"] = False
        print("[T0] FAIL: no mp4 key in sample", file=sys.stderr)
        ok = False
    else:
        mp4_bytes = sample[mp4_key]
        if not isinstance(mp4_bytes, (bytes, bytearray)) or len(mp4_bytes) == 0:
            prov["mp4_present"] = False
            print(f"[T0] FAIL: '{mp4_key}' is not non-empty bytes", file=sys.stderr)
            ok = False
        else:
            prov["mp4_present"] = True
            prov["mp4_key"] = mp4_key
            prov["mp4_size_bytes"] = len(mp4_bytes)
            print(f"[T0] mp4 bytes [{mp4_key}]: {len(mp4_bytes):,} bytes  OK")

    # --- npz / emotion keys ---
    npz_key = next((k for k in sample if k.endswith(".npz") or k == "npz"), None)
    if npz_key is None:
        prov["npz_present"] = False
        print("[T0] FAIL: no npz key in sample", file=sys.stderr)
        ok = False
    else:
        npz_data = sample[npz_key]
        if isinstance(npz_data, (bytes, bytearray)):
            npz_data = dict(np.load(io.BytesIO(npz_data), allow_pickle=False))

        available_keys = list(npz_data.keys())
        prov["npz_key"] = npz_key
        prov["npz_keys"] = available_keys
        print(f"[T0] npz key count: {len(available_keys)}")

        missing = [k for k in REQUIRED_EMOTION_KEYS if k not in npz_data]
        if missing:
            prov["emotion_keys_present"] = False
            prov["emotion_keys_missing"] = missing
            print(f"[T0] FAIL: emotion keys missing: {missing}", file=sys.stderr)
            ok = False
        else:
            prov["emotion_keys_present"] = True
            arr = npz_data["movement:emotion_scores"]
            prov["emotion_scores_shape"] = list(arr.shape)
            prov["emotion_scores_dtype"] = str(arr.dtype)
            print(f"[T0] emotion keys found: {REQUIRED_EMOTION_KEYS}  OK")
            print(f"[T0] emotion_scores shape={arr.shape} dtype={arr.dtype}")

    return ok


def main():
    print(f"[T0] Dataset: {DATASET_ID}")
    print(f"[T0] Shard:   {SHARD_PATH}")

    url = shard_url()
    prov["shard_url"] = url

    # Step 1: HEAD check — confirm reachable without downloading
    if not check_hf_visibility(url):
        prov["verdict"] = "FAIL_visibility"
        _write_and_exit(1)

    # Step 2: Stream 1 sample (downloads only the first sample from the shard)
    print("[T0] Streaming first sample…")
    sample = stream_one_sample(url)
    if sample is None:
        prov["verdict"] = "FAIL_stream"
        _write_and_exit(1)

    # Step 3: Assert structure
    ok = assert_sample(sample)
    prov["verdict"] = "PASS" if ok else "FAIL_assert"
    _write_and_exit(0 if ok else 1)


def _write_and_exit(code: int):
    out_path = os.path.join(os.path.dirname(__file__), "t0_provenance_local.json")
    with open(out_path, "w") as f:
        json.dump(prov, f, indent=2)
    print(f"\n[T0] Provenance written to {out_path}")
    print(json.dumps(prov, indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
