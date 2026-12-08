# Adopted analyses and evidence

This is the current evidence index for the SLB6 manuscript. Reproduction
commands are in the [repository README](../README.md). Dated records describe
the data, model assumptions, decisions and checks at their recorded time;
subsequent adoption is identified here without rewriting earlier evidence.

## Current primary analyses

| Analysis | Adopted evidence | Manuscript use |
| --- | --- | --- |
| SLB6 pixels | [Follow-up review](evidence/20261207/tic382044802/review.json), [bundle](evidence/20261207/tic382044802/pixel_bundle_review.json), [centroid-tail interpretation](evidence/20261208/tic382044802/centroid_tail_review.json) | Figure 1; 35 events / 2345 injections |
| SLB5 pixels | [Retained PRF index](evidence/20261208/tic272090787/pixel_index.json) | Contamination discussion; 10 primary + 7 secondary events |
| SLB6 WD+MS with secondary | [DA primary/secondary fit](evidence/20261208/tic382044802/secondary_fit.json), [Figure 2 update](evidence/20261208/tic382044802/secondary_figure2.json), [numerical adoption](evidence/20261208/tic382044802/secondary_manuscript_numbers.json) | Figure 2; Table 1; Figure 5 |
| SLB6 primary-only reference | [Primary-only epoch fit](evidence/20261207/tic382044802/joint_primary_epochs.json), [original sky-inset display](evidence/20261208/tic382044802/figure_update.json) | Historical results and the original SAP prediction check |
| SLB6 NS+MS | [Independent NS-limit fit](evidence/20261208/tic382044802/ns_joint_primary_epochs.json) | Table 1 |
| SLB5 WD+MS | [DA epoch refit](evidence/20261208/tic272090787/epoch_refit.json), [manuscript update](evidence/20261208/tic272090787/manuscript_update.json), [sky inset](evidence/20261208/tic272090787/sky_orbit_inset.json) | Figure 3; Table 1; Figure 5 mass |
| Compact mass–period plot | [Updated SLB5 point](evidence/20261208/tic272090787/manuscript_update.json), [three literature additions and J1314 mass correction](evidence/20261208/figure4_literature_update.json) | Figure 5; SLB6 and SLB5 DA posteriors |

SLB6 WD adopts `slb6_secondary_DA_v4_20261208` (2000 draws per chain);
the NS fit adopts `nuts_gpu_ns` (3250). SLB5 adopts `full_DA` (2750).
All three use four chains and epoch astrometry in place of the catalogue
orbital/parallax term. Both WD fits include primary and secondary photometry;
the NS fit includes primary photometry only. SED data are outside these joint
likelihoods. The SLB6 DA posterior uses 40 primary and 36 secondary PDCSAP
windows and the original Gaia epoch data. It is adopted in Figure 2, Table 1,
the text's WD numerical results, and Figure 5. The updated [SAP prediction
check](evidence/20261209/tic382044802/phasecurve_secondary_update.json) uses
the same posterior and excludes all 76 fit windows. Figure 4 shows the
[intrinsic beaming and ellipsoidal components](evidence/20261209/tic382044802/phasecurve_components_display.json)
as a qualitative check, with one residual panel. The projected comparison and
amplitude diagnostics remain in the historical analysis records.
The [numerically equivalent Kepler derivative](evidence/20261208/tic382044802/secondary_fit_acceleration.json),
[sampler configuration review](evidence/20261208/tic382044802/secondary_sampler_review.json),
and [legacy source compatibility checks](evidence/20261208/tic382044802/secondary_legacy_compatibility.json)
record the execution and reproduction support for this fit.

The NS receipt's statement that it had not entered the manuscript describes
its recording time. The later manuscript record includes it in Table 1.
The former period–mass Figure 3 became Figure 4 when the SLB5 fit figure was
added, and is now Figure 5 after the SAP figure was inserted. The reproduction
task keeps the name `figure4`. SLB5's `old_BB`, atmosphere transports and
prior/noise sensitivity comparisons remain supplementary; failed importance diagnostics are retained
as limitations. The two pixel selections are independent of the fit selections.

## Record scope

The fit records are evidence indexes, not new formal MCEG
physical-adequacy assessments. Their adoption does not transfer support from
the older SLB5 catalogue-summary contract. WD radii remain conditional on the
cooling relation; SLB6's WD and dark-companion fits do not independently settle
companion identity. Pixel injections do not calibrate unresolved blending or
PRF-model errors.

- [SLB6 follow-up contract](contracts/tic382044802_followup.yaml): numerical
  follow-up evidence, with physical source/companion identity still unknown.
- [SLB5 JAX revision 2](contracts/joint_slb_jax.yaml): historical catalogue-summary
  fit, production diagnostics and scoped decisions. Its global sampling and
  physical-adequacy assessments remain unknown.
- [Original NumPy contract](contracts/joint_slb.yaml), [v1 history](history/v1/README.md)
  and [pre-production v2 history](history/v2_before_production_20261207/README.md):
  preserved earlier model records.

[Reorganization evidence](evidence/20261208/reorganization.json) records the
source relocation, newly retained SLB5 files and current reproduction checks.
This is a repository/reproduction change, with no new posterior sampling or
formal physical-assessment renewal.

## Historical records and contract checks

The [pre-reorganization index](history/pre_reorganization_20261208/README.md)
contains the former repository/model READMEs, search logs, exact source-layout
snapshot and path mapping. Historical source hashes refer to that layout.
Use the pinned MCEG commit, not just its package version string:

```bash
python3.12 -m venv .venv-mceg
.venv-mceg/bin/python -m pip install -r mceg/requirements.txt
.venv-mceg/bin/python -m scripts.history /tmp/gaiatessslb-historical
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml \
  --assessment production_diagnostics_review --root /tmp/gaiatessslb-historical --json
.venv-mceg/bin/mceg check mceg/contracts/tic382044802_followup.yaml \
  --decision followup_interpretation --root /tmp/gaiatessslb-historical --json
```

The restored view contains verified source/record copies of the referenced
scientific inputs and products. Use it for historical read-only
checks; run new calculations through the current isolated-output entry points.
New evidence must name its inputs, implementation, result and validation scope.
Changing paths or hashes alone does not renew scientific support.
