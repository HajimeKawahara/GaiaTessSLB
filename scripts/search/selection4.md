# Selection 4 — RV SB1 without an astrometric orbit

This is a local search. The working directory is
`results/selection4_search_20261213/`. The public catalog is unchanged.

## Parent

The Gaia DR4 SB1 and stellar cuts are the same as in Selection 3. We
require 0 < period < 1,000 days, positive period error, K1 > 0,
0 ≤ eccentricity < 0.99, significance > 10, goodness of fit < 5,
G < 13, positive source parallax with S/N > 10, log g ≥ 3.5, FLAME
mass between 0.3 and 30 solar masses and radius between 0.2 and 20
solar radii. All four mass and radius bounds are open.

We checked every SB1 source against both NSS two-body orbit tables.
We excluded any Orbital, OrbitalAlternative, OrbitalPoorlyConstrained,
AstroSpectroSB1, AstroSpectroSB2 or VIMO solution, irrespective of its
inclination, period or quality. See the [Gaia DR4 astrometric models](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html).
A photometric EclipsingBinary solution alone does not provide an
astrometric orbit. Its presence is flagged for 434 new systems. The
supplementary table contained zero qualifying SB1s. Tables below count
distinct source IDs. Prior overlap is counted after the orbit veto.

| Period (days) | SB1 | With astrometric orbit | RV only | Prior overlap | New |
| --- | ---: | ---: | ---: | ---: | ---: |
| (0, 10) | 41,597 | 4,928 | 36,669 | 941 | 35,728 |
| [10, 50) | 28,640 | 10,975 | 17,665 | 644 | 17,021 |
| [50, 1,000) | 22,600 | 14,039 | 8,561 | 231 | 8,330 |
| All | 92,837 | 29,942 | 62,895 | 1,816 | 61,079 |

The overlap consists of 1,816 sources from the Selection 2 NS/BH channel.
The exclusion list includes all prior assessments, even coverage gaps.
The new parent has no inclination, mass-function or favorable-draw cut.

## Predictions and TESS search

We propagate the SB1 covariance with 4,096 draws per system, using an
isotropic orientation prior stratified in cos(i). The RV mass function
sets a minimum companion mass for a given primary mass. The near-edge-on
timing calculation uses the foreground branch and Gaia TCB to TDB
conversion. We evaluate the WD occultation and NS/BH point-lens hypotheses
separately. When no draw gives a detached positive transit, the search
uses a central-duration fallback. The prior and mass assumptions affect
the processing order and estimated widths. They cannot establish
companion type or population incidence.

The search uses the same TIC matching, footprint audit, supplied data
and TESScut fallback as Selection 3. It searches all available sectors
regardless of conjunction time. We search for single positive events
at periods ≥ 10 days and repeated brightenings below 50 days. The
10–50 day interval gets both tests. Below 50 days, two orbital harmonics
are removed before searching. Formal triggers at score ≥ 6 are checked
against the original prepared photometry, individual cycles and RV
timing. These are review priorities. Periodic variability, eclipses,
blending and shared systematics can mimic pulses.

## Local reproduction

Run from the repository root in the existing survey environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export GAIA_TESS_BATCH=selection4_search_20261213
.venv/bin/python -m scripts.search.selection4_fetch
.venv/bin/python -m scripts.search.selection4_parent
.venv/bin/python -m scripts.search.selection4_prepare --workers 10
.venv/bin/python -m scripts.search.selection4_search --workers 8 --passes 5
.venv/bin/python -m scripts.search.selection4_screen --workers 3
```

The archive folder contains ADQL queries, split ranges and response
checksums. The parent ledger records the exclusion reason for every
source. The search resumes existing checkpoints under a process lock.
Use `progress.json` for photometry status and `screen/summary.json`
for diagnostic coverage. The screen also runs with `--watch` during
the survey. The priority list is in `screen/priority.csv`. Missing
observations and failed requests must be reported separately.
