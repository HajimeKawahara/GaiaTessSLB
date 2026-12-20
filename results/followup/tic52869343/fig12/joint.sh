#!/bin/bash
set -eu
base="$PWD/results/followup/tic52869343"
export PYTHONPATH="$base/fig12:$base:$PWD"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR=/tmp/tic52869343-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="$PWD/.venv-nuts/bin/python"
cd "$base"
"$py" -u fig12/figure2.py fig12/nuts fig12/joint
"$py" -u fig12/render.py fig12/joint
"$py" -u fig12/verify_plot.py fig12/joint
"$py" -u fig12/sheet.py fig12/joint
