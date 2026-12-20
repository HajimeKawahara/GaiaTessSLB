#!/usr/bin/env bash
# Run from the repository root. Measurements and PRFs use TESS_PRF.
set -eu
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_PLATFORMS=cpu MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-tic63082902"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-12}" NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/tic63082902-numba"
pixel="${TESS_PIXEL_PY:-/tmp/gaiatessslb-reorg-env/bin/python}"
fit="${FIT_PY:-$PWD/.venv-nuts/bin/python}"
case "$1" in
  measurements) exec "$pixel" -u -m scripts.tic63082902.extract ;;
  pixels) exec "$pixel" -u -m scripts.tic63082902.pixels ;;
  *) name="$1"; shift; exec "$fit" -u -m "scripts.tic63082902.$name" "$@" ;;
esac
