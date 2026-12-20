#!/usr/bin/env bash
# Portable review by default. With --objects, audit the local trial store too.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mceg=.venv-mceg/bin/mceg
p=mceg/evidence/20261220/tic63082902
contract=mceg/contracts/tic63082902_followup.yaml
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --objects ]; }; then
    echo "Usage: bash scripts/tic63082902/audit.sh [--objects]" >&2
    exit 2
fi
"$mceg" coverage . --stage exploration --inventory "$p/models.yaml" --tracking "$p/tracking.yaml"
"$mceg" check "$contract" --root . --decision radius_interpretation --no-trial-guidance
for assessment in localization orbit_solution phase_amplitudes pulse_radius shared_radius matched_exposures companion_report physical_radius; do
    "$mceg" check "$contract" --root . --assessment "${assessment}_review" \
        --require-handling --no-trial-guidance
done
if [ "$#" -eq 1 ]; then
    n=0
    for product in mceg/products/tic63082902_*.json; do
        # Keep a one-line status per product. pipefail preserves audit failures.
        "$mceg" audit "$product" --root . --artifact-locations "$p/locations.json" | awk 'NR==1 || /FAIL/ || /UNKNOWN/'
        n=$((n+1))
    done
    test "$n" -eq 30
    printf 'Checked %s TIC 63082902 products with local archived objects.\n' "$n"
fi
