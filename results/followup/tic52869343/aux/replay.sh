#!/bin/bash
set -eu
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/tic52869343-mpl
PY="$PWD/.venv-nuts/bin/python"
PIX=${PIX:-/tmp/gaiatessslb-reorg-env/bin/python}
XP=${XP:-/tmp/tic52869343-gx/bin/python}
cd results/followup/tic52869343
sha256sum --check --quiet SHA256SUMS
cd aux
mkdir recorded
for step in uvflux crosscal gaialight modulation controls rvstack blend neighbors extra_lc survey calxp xp alternatives probes windows spxfit present
do
    echo "$step"
    engine="$PY"
    if [ "$step" = blend ]; then engine="$PIX"; fi
    if [ "$step" = calxp ]; then engine="$XP"; fi
    "$engine" -u "$step.py" recorded
done
