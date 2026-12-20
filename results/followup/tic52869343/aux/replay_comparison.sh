#!/bin/bash
set -eu
export PYTHONPATH="$PWD:$PWD/results/followup/tic52869343/aux:$PWD/results/followup/tic52869343"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/tic52869343-mpl
PY="$PWD/.venv-nuts/bin/python"
cd results/followup/tic52869343
mkdir aux/comparison
for step in compare_release shape shape_check release_summary
do
    echo "$step"
    "$PY" -u "aux/$step.py" aux/comparison
done
