# Gaia–TESS self-lensing binary analysis

Analysis and saved results for **TIC 272090787 / Gaia 5213080743808714112**, the
self-lensing binary identified in the Gaia–TESS search. Updated 2026-12-07.
The internal report, including pixel checks, fit figures and the WD mass–period
comparison, is maintained in [doc_SLB5](https://github.com/HajimeKawahara/doc_SLB5)
([compiled PDF](https://github.com/HajimeKawahara/doc_SLB5/blob/main/internal_report.pdf)).

Historical `candidate_272090787` paths are retained so saved manifests and report
links remain valid. The earlier exploration notes are preserved in
[README_history.md](README_history.md); their classification language and some
commands are historical. The current report adopts the SLB identification.

## Current results

The saved production fit combines **8 TESS pulse windows + 4 occultation
windows**, **40 Gaia DR4 epoch RVs**, and a **six-dimensional Gaia catalogue
astrometric likelihood**. It does not fit epoch astrometry, fix the catalogue
orbit, or use a catalogue WD-mass prior. There is no SED likelihood.

| Parameter | Median and 16–84% interval |
| --- | --- |
| Orbital period | 79.603392 (+0.000237 / −0.000239) d |
| WD mass | 0.6373 (+0.0466 / −0.0447) solar masses |
| WD temperature | 7932 (+1079 / −1012) K |
| WD radius | 0.012190 (+0.000555 / −0.000567) solar radii |

The radius follows the adopted finite-temperature CO/thick-H cooling tracks;
the photometric flux model uses blackbodies. These are conditional parameter
uncertainties. The primary-star mass constraint dominates the WD-mass error.
Four chains, each with 1,000 warm-up and 1,000 retained draws, have zero
divergences, maximum R-hat 1.00393 and minimum bulk/tail ESS 915/763. Direct
sampling covers one inclination/node branch; see the saved mode analysis.

| Result | Files |
| --- | --- |
| Photometry + RV fit, with pulse/dip components | [Figure](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip.png), [components](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip_components.csv), [checks](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip.json) |
| Posterior and diagnostics | [Analysis](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/analysis.json), [parameter table](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/posterior_summary.csv), [figure report](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/posterior_analysis.pdf) |
| Updated Kawahara et al. (2018) Figure 8 | [WD mass–period plot](results/full_sample/candidate_272090787/period_mass_comparison/period_mass_updated.pdf), [SLB zoom](results/full_sample/candidate_272090787/period_mass_comparison/period_mass_slb_zoom.pdf), [catalogue provenance](results/full_sample/candidate_272090787/period_mass_comparison/provenance.json) |
| Aryg archive comparison | [WD temperature/radius](results/full_sample/candidate_272090787/joint_model/zenodo_comparison/wd_temperature_radius_comparison.pdf), [spectra](results/full_sample/candidate_272090787/joint_model/zenodo_comparison/wd_spectral_comparison.pdf), [comparison notes](results/full_sample/candidate_272090787/joint_model/zenodo_comparison/comparison.txt), [numerical checks](results/full_sample/candidate_272090787/joint_model/zenodo_comparison/comparison.json) |
| Pixel localization | [Primary/PRF assessment](results/full_sample/candidate_272090787/prf_centroids/assessment.json), [secondary sector assessments](results/full_sample/candidate_272090787/secondary/secondary_assessment.json); result figure/tables in the internal report |
| SLB0 comparison | [Kruse–Agol 2014 and Yahalomi 2019 values](mceg/evidence/20261207/slb0_comparison.json) |
| Astrometry and SED | [Latest epoch-data check](results/full_sample/candidate_272090787/joint_model/epoch_astrometry_feasibility.json), [information-content assessment](mceg/evidence/20261207/astrometry_priority.json), [W3 check](results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/w3_consistency.json) |

The latest saved epoch-astrometry check is **2026-12-07 01:41 UTC**:
`has_epoch_astrometry=true`, but both DataLink data structures and metadata
returned HTTP 503. No astrometric epochs were downloaded. The predicted WD
contribution in W3 is only **0.0246%**, consistent with the absence of a detected
excess at the 2.21% catalogue flux uncertainty.

The Aryg comparison separates the DA atmosphere calculation from the joint
C0 solution. WD temperatures agree; the approximately 2.5% radius difference
mostly follows the different masses within the shared cooling-model family.
The living WD–MS catalogue is frozen at commit `e408acb`; literature replacements,
selection cuts and the removal of the duplicate target entry are recorded.

## Reproduce saved figures

Run all three figure tasks, without downloading data or starting a fit:

```bash
bash run_results.sh
```

Individual tasks are `bash run_results.sh fit`, `population`, or `comparison`.
The script uses `.venv-nuts/bin/python` when present; set `SLB_PYTHON` to select
another environment. The comparison checks all **560 manifest-listed archive
files**, reconstructs weighted posterior quantiles, and reads the external
products without executing the archive's analysis pipeline.

For a separate environment (Python 3.12), install [requirements.txt](requirements.txt).
Its versions match the recorded production/analysis environment. The original
search-environment list remains in [requirements-original.txt](requirements-original.txt).
[requirements-cuda12.txt](requirements-cuda12.txt) adds the recorded GPU packages;
figure regeneration uses the CPU and does not require them.
The current environment, rather than a new package installation, was used for
this repository's regeneration check.

To launch a **new production NUTS fit** in a configured CUDA environment:

```bash
bash run_nuts.sh
```

This runs four chains with 1,000 warm-up and 1,000 retained draws and writes the
`nuts_gpu` products. Use a different `--output` prefix to preserve the saved run.
Full posterior re-analysis is available as
`python -m joint_slb.analyze_nuts`; it checks the sampling-source hashes.

## Repository contents and provenance

- `joint_slb/`: physical model, data likelihood, NUTS sampler, validation and saved-result analysis.
- `results/full_sample/candidate_272090787/`: numerical summaries, posterior samples, figures and dated assessments.
- `data/raw/`: fitted inputs, response curves, WD cooling grids, catalogue snapshot and retrieval receipts.
- `zenodo/`: the supplied Aryg archive, preserved with its original manifest and licences; see [its provenance note](zenodo/README.txt).
- `mceg/`: versioned model contracts, formal assessment snapshots and evidence; see [the model record](mceg/README.md).
- `README_history.md`: frozen search and earlier model notes, including historical diagnostics and caveats.

The full survey/pixel pipeline is not present in this checkout. In particular,
the old per-event difference-image montages and pixel cubes are absent; the
saved numerical/manual assessments remain available and the report plots their
summary statistics. Historical links to missing files do not imply that those
files can be regenerated from this checkout alone.

The external archive and source material keep their original author/provider
terms. Local environments, agent settings, credentials and transient output are
excluded from Git. Existing scientific paths and fitted-model source files are
preserved so their recorded hashes remain meaningful.
