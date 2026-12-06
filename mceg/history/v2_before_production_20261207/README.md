# Joint SLB model records

The active differentiable model is
[contracts/joint_slb_jax.yaml](contracts/joint_slb_jax.yaml), mathematical-model
revision **2**. It uses JAX float64, the **jaxoplanet 0.2.0** transit kernel for
both occultation and the inverted-transit lens pulse, and a NumPyro NUTS
potential. The original NumPy [v1 contract](contracts/joint_slb.yaml) remains
unchanged. Its exports, validation and documentation are preserved under
[history/v1](history/v1/archive_manifest.json); support was not silently
transferred to the new implementation.

Both records use **MCEG schema 0.6**, read by Core **0.1.1** at upstream commit
[`6ec17655c20e3afa36dd0ef3a1685647a491d475`](https://github.com/HajimeKawahara/mceg/commit/6ec17655c20e3afa36dd0ef3a1685647a491d475),
checked against upstream main on 2026-12-06. The older sibling checkout was not
modified. [toolchain.json](toolchain.json) records the authoring environment;
[jax_runtime.json](jax_runtime.json) records scientific dependency versions.

The JAX record connects **28 equations through 71 explicitly defined quantities**:
finite-temperature WD radius, TESS/G photon flux ratios, a nonsingular Kepler
orbit, lensing plus occultation, exposure integration, binary light travel, RVs,
the luminous photocentre, covariance/noise models, marginalized local baselines,
priors, and the exact sampling-coordinate density transformation. The 21 bounded
parameter coordinates are mapped from affine-scaled logits. Their Jacobian is
included once, separately from the existing log-noise prior Jacobians.

`coupling_review` supports only the pinned JAX source snapshot and **11 numerical
checks**. These include reference parity, selected finite-difference gradients,
all 21 finite gradients at a circular orbit, contact/grid-knot cases, OU and
marginalized-baseline checks, and the logit Jacobian. Cooling-grid derivatives
remain piecewise; numerical differentiation support is not a claim of global
smoothness or physical accuracy.

`nuts_execution_review` separately supports the recorded **20-warmup / 20-draw,
one-chain** execution check: all states and energies were finite, bounds held,
and no divergences occurred. **All 20 retained transitions reached the depth-4
limit**, so this does not establish mixing or convergence.

`physical_review` and `sampling_review` remain **unknown**. Blackbody fluxes,
the WD envelope choice, approximate lensing, compressed Gaia constraints and
the tentative secondary signal need physical review. A short NUTS run is an
execution check, not a converged scientific posterior. The open follow-ups
record these separate requirements. Structural validation and matching hashes
do not certify the science.

The default Gaia term uses the full marginal covariance of six quantities;
h/k are omitted because their low-eccentricity Gaussian transformation is not
calibrated. The optional full-eight mode is a sensitivity check. The input
catalogue solution must be astrometry-only `Orbital`; the same epoch RVs are
not also counted through a derived mass or RV-orbit prior.

## Inspect and regenerate

From the **GaiaTessSLB root**, use a separate MCEG authoring environment:

```bash
python -m venv .venv-mceg
.venv-mceg/bin/pip install -r mceg/requirements.txt
.venv-mceg/bin/mceg mceg/contracts/joint_slb_jax.yaml
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment coupling_review --root . --json
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment physical_review --require-handling --root . --json
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment sampling_review --require-handling --root . --json
.venv-mceg/bin/mceg graph mceg/contracts/joint_slb_jax.yaml --root . --provider GaiaTessSLB > mceg/graph.json
.venv-mceg/bin/mceg model mceg/contracts/joint_slb_jax.yaml --model joint_slb --revision 2 --format json --output mceg/mathematical_model.json
.venv-mceg/bin/mceg model mceg/contracts/joint_slb_jax.yaml --model joint_slb --revision 2 --format tex --output mceg/model_definition.tex
```

Open [graph.json](graph.json), an official `mceg_graph_v1` export, in the
separately installed MCEG Viewer (`mceg-viewer --no-ai`, **Open graph JSON**).
The [mathematical-model JSON](mathematical_model.json) and
[TeX definition](model_definition.tex) are standard MCEG exports.
No external publishing or AI request is required.

The [validation receipt](validation.json), [coupling check](coupling_check.json),
[physical check](physical_check.json) and [sampling check](sampling_check.json)
preserve actual outcomes, including scientific unknowns. Code/data changes
require affected tests and a new reviewed Subject/Assessment; replacing hashes
alone must not renew support. MCEG remains separate from the runtime model.
