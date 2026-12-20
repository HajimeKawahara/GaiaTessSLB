#!/bin/bash
set -eu
export PYTHONPATH="$PWD:$PWD/results/followup/tic52869343:$PWD/results/followup/tic52869343/fig12"
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/tic52869343-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py="${PIX:-/tmp/gaiatessslb-reorg-env/bin/python}"
cd results/followup/tic52869343
"$py" -u fig12/centroid.py fig12/pixels
"$py" -u fig12/field.py fig12/pixels
