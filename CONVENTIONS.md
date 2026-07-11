# GSWM — Conventions & Pinned Config

Single source of truth for IDs, repo names, and experiment taxonomy.
Code reads these constants from `gswm/tracking.py` and `gswm/storage.py`, not from here directly.
Edit here first, then update the constants in those modules.

## W&B

| Field      | Value                       |
|------------|-----------------------------|
| entity     | `ankitpani-esade`           |
| project    | `gswm`                      |
| group      | phase name (`phase0`, …)    |
| job_type   | task name (`T0`, `T1`, …)   |
| run name   | `<phase>-<task>-<sha7>-<seed>` |

## HuggingFace

| Purpose                          | Repo ID                              | Type    |
|----------------------------------|--------------------------------------|---------|
| Feature cache (Phase 0 onward)   | `ankitpani/gswm-seamless-vjepa-feats`| dataset |
| Model checkpoints (Phase 1+)     | `ankitpani/gswm-<phase>`             | model   |

HF user: **ankitpani**

Feature shard layout:  `features/<experiment>/part_{idx:04d}.npz`
Checkpoint layout:     `checkpoints/<experiment>/step_{step:07d}.ckpt`

## Kaggle

Kaggle user: **ankitpani**

Secrets are staged in a **private** dataset `ankitpani/gswm-secrets`
(created by `kaggle/make_secrets_dataset.sh`).  Kernels attach it via
`dataset_sources` and read tokens from `/kaggle/input/gswm-secrets/`.

Never commit tokens.  Never print their values in kernel output.

## Secret delivery flow

1. Tokens live at `~/.gswm-secrets/wandb.txt` and `~/.gswm-secrets/hf.txt` (whitespace-stripped).
2. `kaggle/make_secrets_dataset.sh` uploads them as a private Kaggle dataset.
3. Kernels that need secrets: set `"dataset_sources": ["ankitpani/gswm-secrets"]`
   and `"is_private": true` in `kernel-metadata.json`.
4. In the kernel, read via `Path("/kaggle/input/gswm-secrets/{wandb,hf}.txt").read_text().strip()`.
5. Never echo a token; never store it in provenance.

## Provenance discipline

Every experiment writes `experiments/<phase>/provenance.json` (committed).
The file is also mirrored to `wandb.run.summary` for the matching run.
A claim without a provenance record does not count (plan.md §0).

## Derived-quantity persistence (standing rule)

Any derived quantity a downstream run depends on — leakiness scores, quartile
assignments, extracted features, split indices, OOF predictions — **MUST be
written to disk and committed in the run that produces it.**

A downstream run must **load the committed artifact**, or fail loudly. It must
**never** silently recompute an upstream derived quantity from code alone, even
if the code is deterministic. Provenance is canonical; a derived quantity
without a committed file does not exist.

*Why:* Phase 0 (SIM) ceiling run computed per-conversation leakiness in-memory
and never wrote it to disk. The downstream embedder session had to re-derive and
checksum-verify before it could proceed — a fragile, time-consuming workaround
that this rule prevents from recurring.
