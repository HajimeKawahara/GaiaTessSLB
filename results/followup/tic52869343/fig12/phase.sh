#!/bin/bash
set -eu
base="$PWD/results/followup/tic52869343"
export PYTHONPATH="$base/fig3:$base:$PWD"
export MPLCONFIGDIR=/tmp/tic52869343-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$PWD/.venv-nuts/bin/python"
cd "$base"
"$py" -u fig3/sap.py fig12/joint/phase_draws.npz fig12/phase
"$py" -u fig3/draw.py --outdir fig12/phase
"$py" -u fig3/checks.py fig12/phase
"$py" -u fig3/packet.py fig12/joint fig12/phase
