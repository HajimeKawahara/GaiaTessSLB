#!/bin/bash
set -eu
export PYTHONPATH="$PWD:$PWD/results/followup/tic52869343:$PWD/results/followup/tic52869343/fig12"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLCONFIGDIR=/tmp/tic52869343-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_COMPILATION_CACHE_DIR=/tmp/gtslb-tic52869343-fig12-cache
py="$PWD/.venv-nuts/bin/python"
cd results/followup/tic52869343
"$py" -u fig12/fit.py fig12/nuts
