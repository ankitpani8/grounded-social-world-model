#!/usr/bin/env bash
# Push a Kaggle kernel, poll until done, pull its output.
#
# Usage:
#   ./kaggle/push.sh <kernel-dir>          # push that kernel
#   ./kaggle/push.sh                       # pushes kaggle/ itself (legacy)
#
# Example:
#   ./kaggle/push.sh kaggle/kernels/t0_access_check
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERNEL_DIR="${1:-$HERE}"
KERNEL_DIR="$(cd "$KERNEL_DIR" && pwd)"

SLUG="$(python3 -c "import json; print(json.load(open('$KERNEL_DIR/kernel-metadata.json'))['id'])")"
SLUG_SAFE="${SLUG//\//_}"
OUT="$(pwd)/kaggle/experiments/$(date +%Y%m%d_%H%M%S)_${SLUG_SAFE##*_}"

echo ">> Pushing kernel : $SLUG"
echo ">> From directory : $KERNEL_DIR"
kaggle kernels push -p "$KERNEL_DIR"

echo ">> Polling status (Ctrl-C only stops watching; the run continues on Kaggle)"
while true; do
  STATUS="$(kaggle kernels status "$SLUG" 2>/dev/null || true)"
  echo "   $(date +%H:%M:%S)  $STATUS"
  echo "$STATUS" | grep -qiE "complete|error|cancelAcknowledged|KernelWorkerError" && break
  sleep 20
done

echo ">> Pulling output → $OUT"
mkdir -p "$OUT"
kaggle kernels output "$SLUG" -p "$OUT"

echo ">> Output files:"
ls -lh "$OUT/"
echo ">> Done — see $OUT/"
