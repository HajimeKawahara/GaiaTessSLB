#!/usr/bin/env bash
# Regenerate figures from saved samples and inputs; no sampling or downloads.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

task="${1:-all}"
case "$task" in
  all|fit|population|comparison) ;;
  -h|--help)
    printf '%s\n' 'Usage: bash run_results.sh [all|fit|population|comparison]' \
      'Uses saved inputs only. Set SLB_PYTHON to select another Python environment.'
    exit 0 ;;
  *) printf 'Unknown result set: %s\n' "$task" >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then
  printf '%s\n' 'Only one result-set argument is accepted.' >&2
  exit 2
fi

if [[ -n "${SLB_PYTHON:-}" ]]; then
  slb_python="$SLB_PYTHON"
elif [[ -x .venv-nuts/bin/python ]]; then
  slb_python=.venv-nuts/bin/python
else
  slb_python=python
fi
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/gaiatessslb-matplotlib}"
mkdir -p -- "$MPLCONFIGDIR"

run_python() {
  env -u LD_LIBRARY_PATH JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 "$slb_python" "$@"
}
if [[ "$task" == all || "$task" == fit ]]; then
  run_python -m joint_slb.plot_pulsedip
fi
if [[ "$task" == all || "$task" == population ]]; then
  run_python plot_wdms_period_mass.py
fi
if [[ "$task" == all || "$task" == comparison ]]; then
  run_python -m joint_slb.compare_zenodo
fi
