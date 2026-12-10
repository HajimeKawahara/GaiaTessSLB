#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

exec env -u LD_LIBRARY_PATH \
  JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-nuts/bin/python -m joint_slb.jax_fit \
  --warmup 1000 --samples 1000 --chains 4 \
  --target-accept 0.9 --max-tree-depth 10 --output nuts_gpu "$@"
