#!/usr/bin/env bash
# Push the Kaggle kernel, wait for it to finish, pull its output.
# Usage: ./kaggle/push.sh [kernel-slug]   (default: slug from kernel-metadata.json)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLUG="${1:-$(python3 -c "import json;print(json.load(open('$HERE/kernel-metadata.json'))['id'])")}"
OUT="experiments/$(date +%Y%m%d_%H%M%S)_${SLUG##*/}"

echo ">> pushing kernel: $SLUG"
kaggle kernels push -p "$HERE"

echo ">> polling status (Ctrl-C only stops watching; the run continues on Kaggle)"
while true; do
  STATUS="$(kaggle kernels status "$SLUG" 2>/dev/null || true)"
  echo "   $STATUS"
  echo "$STATUS" | grep -qiE "complete|error|cancelAcknowledged|KernelWorkerError" && break
  sleep 20
done

echo ">> pulling output to $OUT"
mkdir -p "$OUT"
kaggle kernels output "$SLUG" -p "$OUT"
echo ">> done — see $OUT/provenance.json"
