"""Experiment tracking for GSWM.

Public API:
  init_run(phase, task, config, seed)  → wandb.Run | None
  write_provenance(phase, d)           → Path  (experiments/<phase>/provenance.json)

Adapted from the project's resume helper; see CONVENTIONS.md for pinned config.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).parent.parent

# Pinned W&B config — keep in sync with CONVENTIONS.md
WANDB_ENTITY = "ankitpani-esade"
WANDB_PROJECT = "gswm"


# ── Internal helpers ──────────────────────────────────────────────────────────

def _git_sha7() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _read_wandb_token() -> str | None:
    """WANDB_API_KEY env var takes precedence; fall back to secrets file."""
    token = os.environ.get("WANDB_API_KEY")
    if token:
        return token.strip() or None
    try:
        return (Path.home() / ".gswm-secrets" / "wandb.txt").read_text().strip() or None
    except Exception:
        return None


# ── Resume helper (adapted from project template) ─────────────────────────────

def get_or_create_run_id(
    project: str,
    entity: str,
    run_name: str,
    wandb_token: str | None,
) -> str | None:
    """Return existing W&B run ID matching run_name, or None to start fresh.

    Returns None silently when wandb is unavailable or the token is absent
    (e.g. local CPU smoke-tests without credentials).
    """
    if not wandb_token:
        return None
    try:
        import wandb
        api = wandb.Api(api_key=wandb_token)
        runs = api.runs(f"{entity}/{project}", filters={"displayName": run_name})
        for run in runs:
            return run.id
    except Exception:
        pass
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def init_run(
    phase: str,
    task: str,
    config: dict[str, Any],
    seed: int,
) -> Any:
    """Initialize a W&B run, or return None if credentials are absent / offline.

    Name:      <phase>-<task>-<sha7>-<seed>
    Group:     <phase>
    Job type:  <task>
    Re-runs with the same name resume the existing run (no duplicate cards).
    """
    mode = os.environ.get("WANDB_MODE", "online")
    token = _read_wandb_token()
    if not token and mode != "offline":
        return None

    try:
        import wandb
    except ImportError:
        return None

    sha = _git_sha7()
    run_name = f"{phase}-{task}-{sha}-{seed}"
    existing_id = get_or_create_run_id(WANDB_PROJECT, WANDB_ENTITY, run_name, token)

    run = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        group=phase,
        job_type=task,
        name=run_name,
        config=config,
        resume="allow",
        id=existing_id,
        mode=mode,
    )
    return run


def write_provenance(
    phase: str,
    d: dict[str, Any],
    task: str | None = None,
) -> Path:
    """Write experiments/<phase>/provenance.json and mirror to wandb.summary.

    Backward-compat: with ``task=None`` (legacy callers), ``d`` overwrites
    the file as-is.

    Phase-aware: with ``task=<name>``, the record is merged under
    ``payload["tasks"][task]``. The first call against a flat legacy file
    migrates the existing record under its own ``task`` key so prior tasks'
    provenance is preserved. The file therefore accumulates one entry per
    task within a phase, matching CONVENTIONS.md (provenance is canonical
    per phase).
    """
    out_dir = PROJECT_ROOT / "experiments" / phase
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "provenance.json"

    if task is None:
        payload: dict[str, Any] = d
    else:
        existing: dict[str, Any] = {}
        if out_path.exists():
            try:
                with open(out_path) as f:
                    existing = json.load(f) or {}
            except Exception:
                existing = {}
        if "tasks" not in existing:
            # Migrate legacy flat record (if any) into the task-keyed shape.
            legacy_task = (existing or {}).get("task") or "legacy"
            existing = {
                "phase": phase,
                "tasks": ({legacy_task: existing} if existing else {}),
            }
        existing["phase"] = phase
        existing["tasks"][task] = d
        payload = existing

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    try:
        import wandb
        if wandb.run is not None:
            if task is not None:
                wandb.run.summary.update({f"{task}.{k}": v for k, v in d.items()})
            else:
                wandb.run.summary.update(d)
    except Exception:
        pass

    return out_path
