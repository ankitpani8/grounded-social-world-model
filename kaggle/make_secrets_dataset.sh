#!/usr/bin/env bash
# Creates (or refreshes) the private Kaggle dataset ankitpani/gswm-secrets.
#
# Reads tokens from ~/.gswm-secrets/{wandb,hf}.txt — whitespace-stripped.
# Never echoes token values.  Safe to re-run: adds a new version if the
# dataset already exists.
#
# Usage: bash kaggle/make_secrets_dataset.sh
set -euo pipefail

SECRETS_DIR="$HOME/.gswm-secrets"
DATASET_SLUG="ankitpani/gswm-secrets"

# Verify secrets exist and are non-empty
for fname in wandb.txt hf.txt; do
  fpath="$SECRETS_DIR/$fname"
  [[ -f "$fpath" ]] || { echo "ERROR: $fpath not found"; exit 1; }
  content="$(tr -d '[:space:]' < "$fpath")"
  [[ -n "$content" ]] || { echo "ERROR: $fpath is empty after stripping whitespace"; exit 1; }
done

# Stage in a temp dir — gets cleaned up on exit
STAGEDIR="$(mktemp -d)"
trap "rm -rf '$STAGEDIR'" EXIT

# Strip whitespace so tokens don't have trailing newlines inside Kaggle kernels
tr -d '[:space:]' < "$SECRETS_DIR/wandb.txt" > "$STAGEDIR/wandb.txt"
tr -d '[:space:]' < "$SECRETS_DIR/hf.txt"   > "$STAGEDIR/hf.txt"

# Dataset metadata (singular filename — matches Kaggle CLI expectation)
cat > "$STAGEDIR/dataset-metadata.json" << 'METADATA'
{
  "id": "ankitpani/gswm-secrets",
  "title": "GSWM Project Secrets",
  "licenses": [{"name": "other"}]
}
METADATA

echo ">> Staging:"
echo "   wandb.txt : $(wc -c < "$STAGEDIR/wandb.txt") bytes"
echo "   hf.txt    : $(wc -c < "$STAGEDIR/hf.txt") bytes"

# Check if dataset already exists
echo ">> Checking if $DATASET_SLUG already exists..."
if kaggle datasets status "$DATASET_SLUG" 2>&1 | grep -qv "404\|403\|Error"; then
  DATASET_EXISTS=1
else
  DATASET_EXISTS=0
fi

if [[ "$DATASET_EXISTS" -eq 0 ]]; then
  echo ">> Creating dataset $DATASET_SLUG (private by default)..."
  # -r tar = uncompressed directory upload; no -u flag = private
  kaggle datasets create -p "$STAGEDIR" -r tar -q
  echo ">> Dataset created."
else
  echo ">> Dataset already exists — adding a new version..."
  kaggle datasets version -p "$STAGEDIR" -m "Refreshed tokens" -r tar -q
  echo ">> New version added."
fi

echo ""
echo ">> Verifying (listing user datasets)..."
kaggle datasets list --user ankitpani 2>/dev/null || true

echo ""
echo ">> Done."
echo "   Attach to kernels via: \"dataset_sources\": [\"ankitpani/gswm-secrets\"]"
echo "   Tokens in kernel at  : /kaggle/input/gswm-secrets/{wandb,hf}.txt"
echo "   Verify privacy at    : https://www.kaggle.com/datasets/ankitpani/gswm-secrets/settings"
