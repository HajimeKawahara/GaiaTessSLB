#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec env -u LD_LIBRARY_PATH \
  JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  MPLCONFIGDIR=/tmp/slc6-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-nuts/bin/python -m slc6.run "$@"
