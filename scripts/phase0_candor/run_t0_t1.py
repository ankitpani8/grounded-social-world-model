"""Entry point: run T0 then T1 in sequence for Phase 0 CANDOR kill-test.

On real data (after BetterUp download + ConvoKit conversion):
    PYTHONPATH=. python scripts/phase0_candor/run_t0_t1.py \\
        --corpus-path /path/to/candor_convokit \\
        --speakers-csv /path/to/0speakers.csv

On synthetic fixture (smoke-test — no real data, no model download):
    PYTHONPATH=. python scripts/phase0_candor/run_t0_t1.py \\
        --fixture --embed-model __random__
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-path", type=Path, default=None)
    ap.add_argument("--speakers-csv", type=Path, default=None)
    ap.add_argument("--fixture", action="store_true",
                    help="Use synthetic fixture instead of real corpus")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2",
                    help="Sentence-transformers model; use '__random__' for fixture tests")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--target", default="you_like_me",
                    choices=["you_like_me", "you_are_funny", "you_are_polite"])
    ap.add_argument("--div-threshold-abs", type=float, default=None,
                    help="Passed through to T1: absolute Likert-gap threshold")
    ap.add_argument("--div-threshold-quantile", type=float, default=None,
                    help="Passed through to T1: quantile of pooled per-perspective divergence")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    base_cmd = [sys.executable, "-m", "scripts.phase0_candor."]

    def _run(script: str, extra: list[str]) -> int:
        cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "phase0_candor" / script)]
        cmd += extra
        if args.no_wandb:
            cmd.append("--no-wandb")
        print(f"\n{'='*60}\n[run_t0_t1] {' '.join(cmd)}\n{'='*60}")
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        return result.returncode

    # ── T0 ────────────────────────────────────────────────────────────────────
    t0_extra: list[str] = []
    if args.fixture:
        t0_extra.append("--fixture")
    else:
        if args.corpus_path:
            t0_extra += ["--corpus-path", str(args.corpus_path)]
        if args.speakers_csv:
            t0_extra += ["--speakers-csv", str(args.speakers_csv)]

    rc = _run("t0_assembly.py", t0_extra)
    if rc != 0:
        print(f"[run_t0_t1] T0 exited with code {rc}", file=sys.stderr)
        return rc

    # ── T1 ────────────────────────────────────────────────────────────────────
    t1_extra: list[str] = ["--embed-model", args.embed_model,
                            "--n-seeds", str(args.n_seeds),
                            "--target", args.target]
    if args.fixture:
        t1_extra.append("--fixture")
    if args.div_threshold_abs is not None:
        t1_extra += ["--div-threshold-abs", str(args.div_threshold_abs)]
    if args.div_threshold_quantile is not None:
        t1_extra += ["--div-threshold-quantile", str(args.div_threshold_quantile)]

    rc = _run("t1_language_probe.py", t1_extra)
    if rc != 0:
        print(f"[run_t0_t1] T1 exited with code {rc}", file=sys.stderr)
        return rc

    print("\n[run_t0_t1] T0+T1 complete. "
          "See experiments/phase0_candor/provenance.json for the record.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
