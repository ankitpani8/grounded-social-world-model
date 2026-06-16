"""T0 · Access check + pipeline validation — Kaggle kernel.

Phase 0, Task T0.  Validates THREE things in one cheap CPU run:
  1. ACCESS  — stream 1 sample from facebook/seamless-interaction;
               assert mp4 bytes + emotion keys in npz.
  2. TRACKING — log a throwaway W&B run to ankitpani-esade/gswm
               (group=phase0, job_type=smoke) to confirm token delivery.
  3. STORAGE  — create_repo(exist_ok=True) for ankitpani/gswm-seamless-vjepa-feats
               and upload a tiny _pipeline_ok.txt sentinel file.

Tokens read from /kaggle/input/gswm-secrets/{wandb,hf}.txt (private dataset).
GPU: not required.   Internet: required.
Never echoes a token value.
"""
from __future__ import annotations

import io
import json
import os
import sys
import datetime
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_ID  = "facebook/seamless-interaction"
SHARD_PATH  = "improvised/dev/0000/0000.tar"
HF_BASE     = "https://huggingface.co/datasets"
FEATURE_REPO_ID = "ankitpani/gswm-seamless-vjepa-feats"
SECRETS_DIR = Path("/kaggle/input/gswm-secrets")
WORK        = Path("/kaggle/working")

REQUIRED_EMOTION_KEYS = [
    "movement:emotion_scores",
    "movement:emotion_valence",
    "movement:emotion_arousal",
]

prov: dict = {
    "task":       "T0_access_check",
    "phase":      0,
    "dataset_id": DATASET_ID,
    "shard_tested": SHARD_PATH,
    "utc":        datetime.datetime.utcnow().isoformat(),
    "env":        "kaggle",
}


# ---------------------------------------------------------------------------
# Token helpers
# ---------------------------------------------------------------------------

def _read_token(name: str) -> str | None:
    """Read a token from the secrets dataset; never print its value.

    Expected path: /kaggle/input/gswm-secrets/{name}.txt
    Falls back to rglob in case the dataset creates an extra subdirectory.
    """
    primary = SECRETS_DIR / f"{name}.txt"
    try:
        val = primary.read_text().strip()
        if val:
            return val
    except Exception:
        pass

    # Fallback: search the entire /kaggle/input tree
    for path in sorted(Path("/kaggle/input").rglob(f"{name}.txt")):
        try:
            val = path.read_text().strip()
            if val:
                return val
        except Exception:
            continue

    prov[f"{name}_token_error"] = "not found under /kaggle/input"
    return None


# ---------------------------------------------------------------------------
# Step 1 — Access check
# ---------------------------------------------------------------------------

def _shard_url() -> str:
    return f"{HF_BASE}/{DATASET_ID}/resolve/main/{SHARD_PATH}"


def _head_check(url: str, hf_token: str | None) -> bool:
    req = urllib.request.Request(url, method="HEAD")
    if hf_token:
        req.add_header("Authorization", f"Bearer {hf_token}")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            prov["hub_head_status"] = resp.status
            _log(f"[T0] HEAD {url} → {resp.status}")
            return resp.status == 200
    except Exception as e:
        prov["hub_head_error"] = str(e)
        _log(f"[T0] HEAD failed: {e}")
        return False


def _stream_one_sample(url: str, hf_token: str | None) -> dict | None:
    import webdataset as wds

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token  # huggingface_hub and wds respect this

    def _decode(sample: dict) -> dict:
        out = {}
        for k, v in sample.items():
            if k.endswith(".npz"):
                out[k] = dict(np.load(io.BytesIO(v), allow_pickle=False))
            else:
                out[k] = v
        return out

    try:
        ds = (
            wds.WebDataset(url, shardshuffle=False, handler=wds.warn_and_continue)
            .map(_decode)
        )
        return next(iter(ds))
    except StopIteration:
        prov["stream_error"] = "shard empty"
        return None
    except Exception as e:
        prov["stream_error"] = str(e)
        _log(f"[T0] stream error: {e}")
        return None


def _assert_sample(sample: dict) -> bool:
    ok = True
    prov["sample_keys"] = list(sample.keys())
    _log(f"[T0] sample keys: {list(sample.keys())}")

    mp4_key = next((k for k in sample if k == "mp4" or k.endswith(".mp4")), None)
    if mp4_key is None or not isinstance(sample.get(mp4_key), (bytes, bytearray)) or len(sample[mp4_key]) == 0:
        prov["mp4_present"] = False
        _log("[T0] FAIL: mp4 bytes missing or empty")
        ok = False
    else:
        prov["mp4_present"] = True
        prov["mp4_size_bytes"] = len(sample[mp4_key])
        _log(f"[T0] mp4: {len(sample[mp4_key]):,} bytes  OK")

    npz_key = next((k for k in sample if k == "npz" or k.endswith(".npz")), None)
    if npz_key is None:
        prov["npz_present"] = False
        _log("[T0] FAIL: npz missing")
        ok = False
    else:
        npz_data = sample[npz_key]
        if isinstance(npz_data, (bytes, bytearray)):
            npz_data = dict(np.load(io.BytesIO(npz_data), allow_pickle=False))
        prov["npz_keys"] = list(npz_data.keys())
        _log(f"[T0] npz: {len(npz_data)} keys")
        missing = [k for k in REQUIRED_EMOTION_KEYS if k not in npz_data]
        if missing:
            prov["emotion_keys_present"] = False
            prov["emotion_keys_missing"] = missing
            _log(f"[T0] FAIL: emotion keys missing: {missing}")
            ok = False
        else:
            prov["emotion_keys_present"] = True
            arr = npz_data["movement:emotion_scores"]
            prov["emotion_scores_shape"] = list(arr.shape)
            prov["emotion_scores_dtype"] = str(arr.dtype)
            _log(f"[T0] emotion keys OK  shape={arr.shape} dtype={arr.dtype}")

    return ok


# ---------------------------------------------------------------------------
# Step 2 — W&B tracking smoke-test
# ---------------------------------------------------------------------------

def _validate_wandb(wandb_token: str | None) -> bool:
    if not wandb_token:
        prov["wandb_check"] = "SKIP_no_token"
        _log("[T0] W&B: no token — skipping")
        return False
    try:
        import wandb
        run = wandb.init(
            project="gswm",
            entity="ankitpani-esade",
            group="phase0",
            job_type="smoke",
            name=f"t0-pipeline-validation-{prov['utc'][:10]}",
            config={"task": "T0", "note": "pipeline validation run — not a real experiment"},
            mode="online",
        )
        run.log({"pipeline_ok": 1})
        run_url = run.get_url()
        run_id  = run.id
        run.finish()
        prov["wandb_check"] = "PASS"
        prov["wandb_run_id"] = run_id
        prov["wandb_run_url"] = run_url
        _log(f"[T0] W&B run created: {run_url}  OK")
        return True
    except Exception as e:
        prov["wandb_check"] = f"FAIL: {e}"
        _log(f"[T0] W&B check FAILED: {e}")
        return False


# ---------------------------------------------------------------------------
# Step 3 — HF storage smoke-test
# ---------------------------------------------------------------------------

def _validate_hf_storage(hf_token: str | None) -> bool:
    if not hf_token:
        prov["hf_storage_check"] = "SKIP_no_token"
        _log("[T0] HF storage: no token — skipping")
        return False
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        api.create_repo(
            FEATURE_REPO_ID,
            repo_type="dataset",
            exist_ok=True,
            private=True,
        )
        sentinel = b"pipeline_ok\n"
        api.upload_file(
            path_or_fileobj=io.BytesIO(sentinel),
            path_in_repo="_pipeline_ok.txt",
            repo_id=FEATURE_REPO_ID,
            repo_type="dataset",
            commit_message="T0 pipeline validation",
        )
        prov["hf_storage_check"] = "PASS"
        prov["hf_feature_repo"] = FEATURE_REPO_ID
        _log(f"[T0] HF storage: repo created + sentinel uploaded  OK")
        return True
    except Exception as e:
        prov["hf_storage_check"] = f"FAIL: {e}"
        _log(f"[T0] HF storage check FAILED: {e}")
        return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _log(msg: str):
    print(msg, flush=True)


def main():
    # Install webdataset (not pre-installed on Kaggle)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "webdataset"], check=True)

    # Read tokens (never print values)
    hf_token    = _read_token("hf")
    wandb_token = _read_token("wandb")
    prov["hf_token_present"]    = hf_token is not None
    prov["wandb_token_present"] = wandb_token is not None

    if wandb_token:
        os.environ["WANDB_API_KEY"] = wandb_token

    # ── Step 1: Access ───────────────────────────────────────────────────────
    _log("\n=== STEP 1: Access check ===")
    url = _shard_url()
    prov["shard_url"] = url

    if not _head_check(url, hf_token):
        prov["access_check"] = "FAIL_visibility"
        prov["verdict"] = "FAIL"
        _finish(1)

    _log("[T0] Streaming first sample…")
    sample = _stream_one_sample(url, hf_token)
    if sample is None:
        prov["access_check"] = "FAIL_stream"
        prov["verdict"] = "FAIL"
        _finish(1)

    access_ok = _assert_sample(sample)
    prov["access_check"] = "PASS" if access_ok else "FAIL_assert"

    # ── Step 2: W&B tracking ─────────────────────────────────────────────────
    _log("\n=== STEP 2: W&B tracking ===")
    wandb_ok = _validate_wandb(wandb_token)

    # ── Step 3: HF storage ───────────────────────────────────────────────────
    _log("\n=== STEP 3: HF storage ===")
    hf_ok = _validate_hf_storage(hf_token)

    # ── Overall verdict ───────────────────────────────────────────────────────
    all_ok = access_ok and wandb_ok and hf_ok
    prov["verdict"] = "PASS" if all_ok else "PARTIAL_FAIL"
    _log(f"\n[T0] access={prov['access_check']}  wandb={prov.get('wandb_check')}  hf={prov.get('hf_storage_check')}")
    _log(f"[T0] verdict: {prov['verdict']}")
    _finish(0 if all_ok else 1)


def _finish(code: int):
    WORK.mkdir(parents=True, exist_ok=True)
    out_path = WORK / "t0_provenance.json"
    with open(out_path, "w") as f:
        json.dump(prov, f, indent=2)
    _log(f"\n[T0] Provenance → {out_path}")
    _log(json.dumps(prov, indent=2))
    sys.exit(code)


if __name__ == "__main__":
    main()
