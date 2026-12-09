#!/usr/bin/env bash
# Upload hub/lightgbm to the Hugging Face Hub.
# Run from anywhere; the script resolves its own location.
#
# Override the destination repo via the REPO env var (default:
# anonymous-4FAD/LightGBMGlucosePrediction). Extra args are forwarded to ``huggingface-cli upload``.
#
# Requires:
#   - huggingface-cli installed (it ships with huggingface_hub).
#   - You are logged in: ``huggingface-cli login``.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-anonymous-4FAD/LightGBMGlucosePrediction}"

echo "Uploading ${HERE} -> ${REPO}"
huggingface-cli upload "$REPO" "$HERE" . --repo-type model "$@"
