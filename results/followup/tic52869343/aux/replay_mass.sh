#!/bin/bash
set -eu
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR=/tmp/tic52869343-mpl
cd results/followup/tic52869343/aux
mkdir -p mass
"$PYTHONPATH/.venv-nuts/bin/python" -u boundary.py mass
