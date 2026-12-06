# Joint SLB model record

The authoritative record is [contracts/joint_slb.yaml](contracts/joint_slb.yaml).
It uses **MCEG schema 0.6**, read by Core **0.1.1** at upstream commit
[`6ec17655c20e3afa36dd0ef3a1685647a491d475`](https://github.com/HajimeKawahara/mceg/commit/6ec17655c20e3afa36dd0ef3a1685647a491d475),
checked against upstream main on 2026-12-06. The older sibling MCEG checkout
was not modified. [toolchain.json](toolchain.json) records the validator versions.

The record connects 24 equations through 68 explicitly defined quantities:
finite-temperature WD radius, photon-weighted TESS/G flux ratios, one Kepler
orbit, approximate self-lensing plus occultation, exposure integration,
first-order binary light travel, epoch RVs, the luminous photocentre orbit,
noise covariances, marginalized local baselines, priors and joint likelihood.

The `coupling_review` assessment supports only the inspected source snapshot
and recorded numerical checks: 14 forward-model/likelihood tests and 3,081 WD
grid-node comparisons. The `physical_review` assessment remains **unknown**.
In particular, blackbody flux ratios, the chosen WD envelope, approximate lensing,
compressed Gaia likelihood and tentative secondary feature have not received
independent physical validation. The open `physical_calibration` follow-up
records the required work. Source-audit unknowns are retained; a successful
structural check is not scientific certification.

The default Gaia constraint uses the full marginal covariance of six quantities
(parallax, photocentre size, inclination, node, period and mean longitude).
The nonlinear low-eccentricity h/k transformation failed a Gaussianity audit;
`--gaia-full` is an explicitly approximate sensitivity option. Epoch RVs are
combined only with an astrometry-only Gaia `Orbital` solution, without adding
an RV-derived mass prior.

## Inspect and regenerate

Run these from the **GaiaTessSLB repository root** in a separate authoring
environment. MCEG is not a runtime dependency of the physical model.

```bash
python -m venv .venv-mceg
.venv-mceg/bin/pip install -r mceg/requirements.txt
.venv-mceg/bin/mceg mceg/contracts/joint_slb.yaml
.venv-mceg/bin/mceg check mceg/contracts/joint_slb.yaml --assessment coupling_review --root . --json
.venv-mceg/bin/mceg check mceg/contracts/joint_slb.yaml --assessment physical_review --require-handling --root . --json
.venv-mceg/bin/mceg graph mceg/contracts/joint_slb.yaml --root . --provider GaiaTessSLB > mceg/graph.json
.venv-mceg/bin/mceg model mceg/contracts/joint_slb.yaml --model joint_slb --format json --output mceg/mathematical_model.json
.venv-mceg/bin/mceg model mceg/contracts/joint_slb.yaml --model joint_slb --format tex --output mceg/model_definition.tex
```

[graph.json](graph.json) is an official `mceg_graph_v1` export. Open it in the
separately installed MCEG Viewer using `mceg-viewer --no-ai`, then **Open graph
JSON**. [mathematical_model.json](mathematical_model.json) and
[model_definition.tex](model_definition.tex) are standard mathematical-model
exports. No website, external record or AI request was published by this work.

The [coupling check](coupling_check.json), [physical check](physical_check.json),
and [validation receipt](validation.json) preserve actual check outcomes.
Changed source/data bytes require scientific review, affected tests and a new
Subject/Assessment record; replacing hashes alone must not renew support.
The initial local optimization is a separate artifact under
`results/full_sample/candidate_272090787/joint_model/`; a local optimum is not
posterior convergence or WD confirmation.
