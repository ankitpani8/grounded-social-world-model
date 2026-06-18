"""Phase 0 — T2b target derivation (CPU, pre-registered).

Derives three binary/categorical labels for each window in the reprobe
feature set from the npz annotations on the SAME windows.  This script
is the pre-registration artifact for tasks.T2b_social_probe: its code
is committed and immutable BEFORE any probe run opens (Session B).

Targets
-------
P  (positive control) — coarse body-motion class from smplh:body_pose.
   V-JEPA must carry this (whole-body motion is its core signal); low-level
   color/motion stats should not.  If V-JEPA fails here the pooling or
   pipeline is broken — nothing else is interpretable.

S  (social signal)    — visual-attention / gaze-toward-partner, derived from
   movement:gaze_encodings (or movement:head_encodings as fallback).
   This is the primary social target for the re-probe.

E  (emotion, diagnostic only) — argmax(mean(emotion_scores)) over the window.
   Identical to T1/T2 but on the NEW reprobe windows.  Purely diagnostic:
   the T2_probe FAIL verdict stands regardless of E's outcome.

Thresholds (locked — same form as T2_probe, registered before any probe):
   V-JEPA probe beats the strongest of {majority, low-level} by ≥10 pts
   balanced-acc with non-overlapping 95% CIs across ≥5 seeds, AND the
   shuffled control is at chance.

Usage
-----
Run after the reprobe GPU extraction completes and the consolidated
artifacts are available on HF.

    python experiments/phase0/t2b_derive_targets.py \\
        --hf_token_file ~/.gswm-secrets/hf.txt \\
        [--max_sessions 500]

Writes:
    experiments/phase0/reprobe_targets/
        P_labels.npy          (N_windows,) int
        S_labels.npy          (N_windows,) int
        E_labels.npy          (N_windows,) int
        group_ids.npy         (N_windows,) str  — same as reprobe consolidated
        conversation_ids.npy  (N_windows,) str
        window_starts.npy     (N_windows,) int
        target_meta.json      — target definitions, shapes inspected, decisions

Commits all outputs before Session B (probe session).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPROBE_EXPERIMENT  = "phase0-reprobe-structured"
FEATURE_REPO_ID     = "ankitpani/gswm-seamless-vjepa-feats"
DATASET_ID          = "facebook/seamless-interaction"
DATASET_PREFIX      = "improvised/dev/"
OUT_DIR             = PROJECT_ROOT / "experiments" / "phase0" / "reprobe_targets"

# ── Locked pre-registration record (written to provenance BEFORE probe) ───────

PRE_REGISTRATION = {
    "pre_registration_utc": None,   # filled at runtime
    "targets": {
        "P": {
            "name": "body_motion_class",
            "source_key": "smplh:body_pose",
            "description": (
                "Body joint configuration class: median split on the per-window "
                "L2 norm of the mean body_pose vector (mean over T within window, "
                "then L2 over the flattened joint dims from shape (T,21,3)→(T,63)). "
                "Median computed across all reprobe windows; windows above median "
                "form class 1 (extended/active configuration), below form class 0. "
                "Rationale: measures RESTING JOINT CONFIGURATION across the window, "
                "NOT temporal motion flux. Low-level temporal features (frame diffs, "
                "optical flow) capture motion amplitude but not joint configuration; "
                "V-JEPA's spatial grid can encode limb positions directly. "
                "Positive-control interpretation: V-JEPA must beat the low-level "
                "baseline. If low-level alone scores high on P, that would indicate "
                "the split is confounded with global motion energy (extended poses "
                "correlate with gesturing) and P's role as a structural positive "
                "control would be weakened — we would note this in results."
            ),
            "derivation": "binary: window_mean_body_pose_L2 >= dataset_median → 1 else 0",
            "n_classes": 2,
        },
        "S": {
            "name": "gaze_lateral_class",
            "source_key": "movement:gaze_encodings",
            "source_key_fallback": "movement:head_encodings",
            "description": (
                "Lateral gaze direction: binary classification on the "
                "per-window mean of gaze_encodings[:, 0] — the horizontal "
                "(lateral) component of the 2D gaze encoding. "
                "Threshold: 0.0 (fixed geometric origin of the horizontal axis). "
                "Class 1: mean_gaze_horizontal > 0  (rightward gaze deflection). "
                "Class 0: mean_gaze_horizontal ≤ 0  (leftward or neutral gaze). "
                "Rationale: in a face-to-face dyadic setup one lateral direction "
                "consistently corresponds to the partner's face location; "
                "horizontal gaze component > 0 is a geometrically motivated, "
                "non-data-driven proxy for 'attending toward partner'. "
                "Unlike a median split this threshold is fixed, so the class "
                "balance depends on the actual distribution of gaze in the "
                "dataset and is NOT guaranteed to be 50/50. "
                "The split is expected to be harder for low-level (spatially "
                "averaged RGB stats) than for V-JEPA's 3×3 spatial grid, which "
                "spans the upper-face/eye region and can encode lateral gaze."
            ),
            "derivation": (
                "binary: window_mean(gaze_encodings[:, 0]) > 0.0 → 1 else 0 "
                "(fixed threshold at the geometric zero of horizontal gaze)"
            ),
            "n_classes": 2,
        },
        "E": {
            "name": "emotion_reprobe",
            "source_key": "movement:emotion_scores",
            "description": (
                "8-class emotion label (identical to T1/T2) on the NEW reprobe "
                "windows: argmax(mean(emotion_scores[start:end])).  "
                "Diagnostic only — the T2_probe FAIL verdict stands regardless."
            ),
            "derivation": "argmax(mean(movement:emotion_scores[start:end], axis=0))",
            "n_classes": 8,
        },
    },
    "protocol": {
        "split": "GroupShuffleSplit on conversation_ids (same as T2_probe)",
        "n_seeds": 5,
        "test_fraction": 0.2,
        "inner_cv": "GroupKFold(n_splits=4) within train conversations; tune L2 C",
        "C_grid": [0.01, 0.1, 1.0, 10.0, 100.0],
        "probe": "L2 LogisticRegression(class_weight=balanced) on V-JEPA reprobe features",
        "baselines": ["majority_class", "lowlevel_reprobe", "shuffled"],
        "metric_primary": "balanced_accuracy",
        "metric_secondary": "macro_f1",
        "ci_method": "Student-t, df=n_seeds-1",
    },
    "kill_criterion": {
        "description": (
            "Same locked form as T2_probe (registered before any probe run)."
        ),
        "cond1": (
            "V-JEPA probe balanced-acc beats strongest of {majority, lowlevel} "
            "by ≥10 pts AND the 95% CIs are non-overlapping (across ≥5 seeds)"
        ),
        "cond2": "shuffled control within chance ± 0.05",
        "delta_threshold_pts": 10.0,
        "shuffled_chance_tolerance": 0.05,
        "verdict_logic": {
            "P_fails": "pipeline/pooling broken → fix before any conclusion",
            "P_pass_S_pass": "premise SURVIVES → Phase 0 graduates (with caveat on facial affect)",
            "P_pass_S_fail": "genuine premise concern → STOP/reassess backbone",
        },
    },
}


# ── Load reprobe consolidated artifacts ───────────────────────────────────────

def load_reprobe_consolidated(hf_token: str) -> dict:
    """Download the reprobe consolidated arrays from HF."""
    from huggingface_hub import hf_hub_download
    base = f"features/{REPROBE_EXPERIMENT}/consolidated"
    local_dir = PROJECT_ROOT / "experiments" / "phase0" / "_reprobe_cache"
    local_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in ("features.npy", "labels.npy", "group_ids.npy",
                 "conversation_ids.npy", "window_starts.npy"):
        p = hf_hub_download(
            repo_id=FEATURE_REPO_ID,
            filename=f"{base}/{name}",
            repo_type="dataset",
            token=hf_token,
            local_dir=str(local_dir),
        )
        arrays[name.replace(".npy", "")] = np.load(p, allow_pickle=False)
    with open(hf_hub_download(
        repo_id=FEATURE_REPO_ID, filename=f"{base}/meta.json",
        repo_type="dataset", token=hf_token, local_dir=str(local_dir),
    )) as f:
        arrays["meta"] = json.load(f)
    return arrays


# ── Stream npz annotations for the reprobe windows ────────────────────────────

def stream_window_annotations(
    group_ids: np.ndarray,
    window_starts: np.ndarray,
    hf_token: str,
    max_sessions: int = 500,
) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """For each (group_id, window_start) in the reprobe set, stream the
    corresponding npz and extract the annotation slice [start:start+64].

    Returns {(group_id, window_start): {annotation_key: window_slice}}.
    """
    import webdataset as wds
    from gswm.data.seamless import iter_sessions, list_shard_paths, shard_url

    wanted: dict[str, list[int]] = {}
    for gid, ws in zip(group_ids.tolist(), window_starts.tolist()):
        gid, ws = str(gid), int(ws)
        wanted.setdefault(gid, []).append(ws)

    shard_paths = list_shard_paths(DATASET_PREFIX, hf_token)
    print(f"[t2b] {len(wanted)} sessions to annotate across "
          f"{len(shard_paths)} shard paths", flush=True)

    WINDOW_FRAMES = 64
    result: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    sessions_done = 0

    ANNO_KEYS = [
        "smplh:body_pose",
        "movement:gaze_encodings",
        "movement:head_encodings",
        "movement:emotion_scores",
    ]

    for shard_path in shard_paths:
        if not wanted:
            break
        if sessions_done >= max_sessions:
            break
        url = shard_url(shard_path)
        for session_id, _mp4, npz in iter_sessions(url, hf_token):
            if str(session_id) not in wanted:
                continue
            starts = wanted.pop(str(session_id))
            sessions_done += 1
            for ws in starts:
                ann = {}
                for k in ANNO_KEYS:
                    arr = npz.get(k)
                    if arr is not None:
                        ann[k] = arr[ws: ws + WINDOW_FRAMES]
                result[(str(session_id), ws)] = ann
            if not wanted:
                break
        if not wanted:
            break

    if wanted:
        print(f"[t2b] WARNING: {len(wanted)} sessions not found in streamed shards",
              flush=True)
    return result


# ── Inspect annotation shapes ─────────────────────────────────────────────────

def inspect_shapes(
    annots: dict[tuple[str, int], dict],
) -> dict[str, dict]:
    """Inspect and report annotation shapes for the first few windows."""
    info = {}
    sampled = 0
    for (gid, ws), ann in annots.items():
        for k, v in ann.items():
            if k not in info:
                info[k] = {"shape": list(v.shape), "dtype": str(v.dtype),
                            "min": float(v.min()), "max": float(v.max())}
        sampled += 1
        if sampled >= 5:
            break
    print("[t2b] Annotation shapes from first 5 windows:")
    for k, v in info.items():
        print(f"  {k}: shape={v['shape']}  dtype={v['dtype']}  "
              f"range=[{v['min']:.3f}, {v['max']:.3f}]")
    return info


# ── Target derivation ─────────────────────────────────────────────────────────

def derive_P(annots: dict, group_ids: np.ndarray, window_starts: np.ndarray,
             shape_info: dict) -> tuple[np.ndarray, dict]:
    """Binary body-motion class from smplh:body_pose."""
    key = "smplh:body_pose"
    norms = []
    valid_mask = []
    for gid, ws in zip(group_ids.tolist(), window_starts.tolist()):
        ann = annots.get((str(gid), int(ws)), {})
        bp = ann.get(key)
        if bp is not None and bp.ndim >= 2 and bp.shape[0] > 0:
            # body_pose is (T, J, 3) or (T, J*3) — flatten joint dims then mean over T
            bp_flat = bp.reshape(bp.shape[0], -1).astype(np.float32)
            mean_pose = bp_flat.mean(axis=0)
            norm = float(np.linalg.norm(mean_pose))
            norms.append(norm)
            valid_mask.append(True)
        else:
            norms.append(0.0)
            valid_mask.append(False)

    norms_arr = np.array(norms, dtype=np.float32)
    valid = np.array(valid_mask)
    valid_norms = norms_arr[valid]
    median_val = float(np.median(valid_norms)) if valid.any() else 0.0

    labels = (norms_arr >= median_val).astype(np.int64)
    # Mark invalid as -1 (will be filtered in the probe)
    labels[~valid] = -1

    meta = {
        "source_key": key,
        "feature": "window_mean_body_pose L2",
        "median_threshold": median_val,
        "n_valid": int(valid.sum()),
        "n_invalid": int((~valid).sum()),
        "class_counts": {
            "0": int((labels == 0).sum()),
            "1": int((labels == 1).sum()),
        },
        "shape_info": shape_info.get(key, {}),
    }
    print(f"[t2b] P label: median={median_val:.4f}  "
          f"n_valid={meta['n_valid']}  class_0={meta['class_counts']['0']}  "
          f"class_1={meta['class_counts']['1']}")
    return labels, meta


def derive_S(annots: dict, group_ids: np.ndarray, window_starts: np.ndarray,
             shape_info: dict) -> tuple[np.ndarray, dict]:
    """Binary lateral-gaze class from gaze_encodings dim 0 with fixed threshold 0.0.

    gaze_encodings is (T, 2); dim 0 is the horizontal (lateral) component.
    Threshold 0.0 is the geometric origin of the horizontal axis — not a
    data-driven split.  Class 1 = rightward (> 0), class 0 = leftward/neutral.
    """
    primary_key  = "movement:gaze_encodings"
    fallback_key = "movement:head_encodings"
    THRESHOLD    = 0.0   # fixed geometric threshold — NOT a median split

    valid_mask = []
    horizontal_means = []
    chosen_key = primary_key

    for gid, ws in zip(group_ids.tolist(), window_starts.tolist()):
        ann = annots.get((str(gid), int(ws)), {})
        enc = ann.get(primary_key)
        if enc is None or enc.ndim != 2 or enc.shape[0] == 0:
            enc = ann.get(fallback_key)
            if enc is not None and enc.ndim == 2:
                chosen_key = fallback_key
        if enc is not None and enc.ndim == 2 and enc.shape[0] > 0 and enc.shape[1] >= 1:
            # dim 0 = horizontal gaze component
            horizontal_means.append(float(enc[:, 0].mean()))
            valid_mask.append(True)
        else:
            horizontal_means.append(0.0)
            valid_mask.append(False)

    valid = np.array(valid_mask)
    n_valid = int(valid.sum())
    if n_valid == 0:
        print(f"[t2b] WARNING: S — no valid {primary_key} or {fallback_key} "
              f"found; all labels set to -1")
        labels = np.full(len(group_ids), -1, dtype=np.int64)
        return labels, {"n_valid": 0, "chosen_key": None, "error": "no_valid_encodings"}

    enc_dim = annots[next(iter(annots))].get(primary_key,
              annots[next(iter(annots))].get(fallback_key)).shape[1]
    h_arr = np.array(horizontal_means, dtype=np.float32)

    # Fixed threshold: class 1 = rightward (> 0), class 0 = leftward/neutral
    labels = (h_arr > THRESHOLD).astype(np.int64)
    labels[~valid] = -1

    frac_right = float((labels[valid] == 1).sum()) / n_valid
    print(f"[t2b] S label: key={chosen_key}  enc_dim={enc_dim}  "
          f"threshold=0.0 (fixed)  frac_right={frac_right:.3f}  "
          f"class_0={(labels==0).sum()}  class_1={(labels==1).sum()}",
          flush=True)

    meta = {
        "source_key": chosen_key,
        "feature": "window_mean(gaze_encodings[:, 0]) — horizontal gaze component",
        "threshold": THRESHOLD,
        "threshold_type": "fixed_geometric_zero",
        "semantics": {
            "class_1": "rightward horizontal gaze (mean > 0)",
            "class_0": "leftward or neutral horizontal gaze (mean <= 0)",
        },
        "enc_dim": enc_dim,
        "frac_rightward": frac_right,
        "n_valid": n_valid,
        "n_invalid": int((~valid).sum()),
        "class_counts": {
            "0": int((labels == 0).sum()),
            "1": int((labels == 1).sum()),
        },
        "shape_info": shape_info.get(primary_key, shape_info.get(fallback_key, {})),
    }
    return labels, meta


def derive_E(annots: dict, group_ids: np.ndarray, window_starts: np.ndarray,
             shape_info: dict) -> tuple[np.ndarray, dict]:
    """8-class emotion label (same scheme as T1/T2, diagnostic only)."""
    key = "movement:emotion_scores"
    labels = []
    valid_mask = []
    for gid, ws in zip(group_ids.tolist(), window_starts.tolist()):
        ann = annots.get((str(gid), int(ws)), {})
        es = ann.get(key)
        if es is not None and es.ndim == 2 and es.shape[1] == 8 and es.shape[0] > 0:
            labels.append(int(np.argmax(es.mean(axis=0))))
            valid_mask.append(True)
        else:
            labels.append(-1)
            valid_mask.append(False)

    labels_arr = np.array(labels, dtype=np.int64)
    valid = np.array(valid_mask)
    counts = {str(c): int((labels_arr == c).sum()) for c in range(8)}
    meta = {
        "source_key": key,
        "feature": "argmax(mean(emotion_scores[start:end], axis=0))",
        "n_valid": int(valid.sum()),
        "n_invalid": int((~valid).sum()),
        "class_counts": counts,
        "note": "DIAGNOSTIC ONLY — T2_probe FAIL verdict stands regardless.",
    }
    print(f"[t2b] E label: n_valid={meta['n_valid']}  counts={counts}")
    return labels_arr, meta


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    import datetime

    parser = argparse.ArgumentParser()
    parser.add_argument("--hf_token_file", default="~/.gswm-secrets/hf.txt")
    parser.add_argument("--max_sessions", type=int, default=500)
    args = parser.parse_args()

    hf_path = Path(args.hf_token_file).expanduser()
    hf_token = hf_path.read_text().strip() if hf_path.exists() else os.environ.get("HF_TOKEN")
    if not hf_token:
        print("ERROR: no HF token. Provide --hf_token_file or set HF_TOKEN.", file=sys.stderr)
        sys.exit(1)

    print("[t2b] Loading reprobe consolidated artifacts from HF …")
    consolidated = load_reprobe_consolidated(hf_token)
    group_ids     = consolidated["group_ids"]
    conv_ids      = consolidated["conversation_ids"]
    window_starts = consolidated["window_starts"]
    N = len(group_ids)
    print(f"[t2b] {N} reprobe windows  "
          f"({len(set(conv_ids.tolist()))} distinct conversations)")

    print("[t2b] Streaming npz annotations for reprobe windows …")
    annots = stream_window_annotations(
        group_ids, window_starts, hf_token, max_sessions=args.max_sessions,
    )
    print(f"[t2b] Annotations retrieved for {len(annots)}/{N} windows")

    shape_info = inspect_shapes(annots)

    print("[t2b] Deriving targets P, S, E …")
    P_labels, P_meta = derive_P(annots, group_ids, window_starts, shape_info)
    S_labels, S_meta = derive_S(annots, group_ids, window_starts, shape_info)
    E_labels, E_meta = derive_E(annots, group_ids, window_starts, shape_info)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "P_labels.npy",          P_labels)
    np.save(OUT_DIR / "S_labels.npy",          S_labels)
    np.save(OUT_DIR / "E_labels.npy",          E_labels)
    np.save(OUT_DIR / "group_ids.npy",         group_ids)
    np.save(OUT_DIR / "conversation_ids.npy",  conv_ids)
    np.save(OUT_DIR / "window_starts.npy",     window_starts)

    pre_reg = dict(PRE_REGISTRATION)
    pre_reg["pre_registration_utc"] = datetime.datetime.utcnow().isoformat()
    pre_reg["n_windows"] = N
    pre_reg["n_conversations"] = len(set(conv_ids.tolist()))
    pre_reg["annotation_shape_info"] = shape_info
    pre_reg["derived_meta"] = {"P": P_meta, "S": S_meta, "E": E_meta}
    pre_reg["feature_repo"] = FEATURE_REPO_ID
    pre_reg["experiment"] = REPROBE_EXPERIMENT
    pre_reg["output_dir"] = str(OUT_DIR)

    with open(OUT_DIR / "target_meta.json", "w") as f:
        json.dump(pre_reg, f, indent=2)

    # Mirror to provenance
    from gswm.tracking import write_provenance
    prov_entry = {
        "task": "T2b_social_probe",
        "phase": "phase0",
        "status": "TARGETS_DERIVED",
        "experiment": REPROBE_EXPERIMENT,
        "feature_repo": FEATURE_REPO_ID,
        "feature_artifacts": {
            "features": f"features/{REPROBE_EXPERIMENT}/consolidated/features.npy",
            "group_ids": f"features/{REPROBE_EXPERIMENT}/consolidated/group_ids.npy",
            "conversation_ids": f"features/{REPROBE_EXPERIMENT}/consolidated/conversation_ids.npy",
            "window_starts": f"features/{REPROBE_EXPERIMENT}/consolidated/window_starts.npy",
        },
        "target_artifacts": {
            "P_labels": str(OUT_DIR / "P_labels.npy"),
            "S_labels": str(OUT_DIR / "S_labels.npy"),
            "E_labels": str(OUT_DIR / "E_labels.npy"),
            "target_meta": str(OUT_DIR / "target_meta.json"),
        },
        "n_windows": N,
        "n_conversations": len(set(conv_ids.tolist())),
        "pre_registration": pre_reg,
        "verdict": "PENDING",
        "note": (
            "Targets pre-registered and committed before any probe run. "
            "Session B (Part 3) runs the probe and computes conditions. "
            "Architect renders the verdict."
        ),
    }
    write_provenance("phase0", prov_entry, task="T2b_social_probe")
    print(f"[t2b] Targets written to {OUT_DIR}  provenance updated.")
    print("[t2b] Commit experiments/phase0/reprobe_targets/ + provenance.json "
          "before running Session B (probe).")


if __name__ == "__main__":
    main()
