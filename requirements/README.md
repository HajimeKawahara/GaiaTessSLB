# Python environments

Run installation commands from the repository root with Python 3.12.

| File | Purpose |
| --- | --- |
| `base.txt` | Recorded production and analysis packages |
| `figures.txt` | CPU reproduction, including the PRF package |
| `cuda12.txt` | Production packages with the CUDA 12 JAX runtime |
| `pixels.txt` | Pixel analysis without the fitting stack |
| `original.txt` | Original search environment, retained for reference |

For example, install the CPU figure environment with
`python -m pip install -r requirements/figures.txt`.
The `-r base.txt` includes resolve relative to this directory.

These are recorded versions; the directory cleanup does not upgrade packages.
See the [fitting guide](../scripts/fitting/README.md) and
[pixel guide](../scripts/pixels/README.md) for their execution commands.
