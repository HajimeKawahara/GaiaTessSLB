#!/usr/bin/env bash
# Reproduce doc_SLB6 Figures 1--4, Table 1, and the SLB5 pixel diagnostic.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n "${SLB_PYTHON:-}" ]]; then
  slb_python="$SLB_PYTHON"
elif [[ -x .venv-nuts/bin/python ]]; then
  slb_python=.venv-nuts/bin/python
else
  slb_python=python
fi
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/gaiatessslb-matplotlib}"
exec env -u LD_LIBRARY_PATH JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 "$slb_python" -m scripts.figures.reproduce "$@"
