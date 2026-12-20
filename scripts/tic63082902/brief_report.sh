#!/usr/bin/env bash
# Run from the repository root. Each pass starts from the saved common DA draws.
set -euo pipefail
here=scripts/tic63082902
out="${1:-results/followup/tic63082902/comparison}"
export SOURCE_DATE_EPOCH=1797724800 FORCE_SOURCE_DATE=1 TZ=UTC
export TEXMFVAR="${TMPDIR:-/tmp}/texmf-tic63082902"
mkdir -p "$TEXMFVAR"
for module in brief_data brief_plot brief_report; do
    bash "$here/analysis.sh" "$module" --out "$out"
done
