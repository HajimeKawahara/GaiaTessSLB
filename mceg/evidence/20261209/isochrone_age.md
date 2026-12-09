# SLB6 isochrone reproduction and SLB5 feasibility

SLB6 is consistent with the collaborator's supplied diagram using
[kemasuda/jaxstar](https://github.com/kemasuda/jaxstar) and MIST v1.2.
SLB5 also has usable published FEROS parameters, but its inferred age is broad
and strongly dependent on the age prior. These ages were exploratory when this
study was recorded. The [manuscript adoption record](isochrone_manuscript.json)
now documents their use in Figure 5 and the age discussion; the adopted joint
WD+MS fits and cooling ages are unchanged.

The machine-readable [record](isochrone_age.json) links input hashes, results,
diagnostics and validation scope. Products are in
[`results/followup/isochrone_20261209`](../../../results/followup/isochrone_20261209).

## Inputs and model

- **SLB6:** GALAH DR4 allstar `180101001601066`, Gaia
  `4763604543604790272`, 2MASS `05172408-5633108`. The exact identifiers and
  position agree. `flag_sp=flag_sp_fit=flag_red=0` and CCD3 S/N is 221.78.
  Temperature is 6522.61 +/- 66.64 K and surface [Fe/H] is
  -0.05339 +/- 0.05725 dex. The 2MASS Ks magnitude is 8.947 +/- 0.023.
  The official allstar table supplies the errors and quality flags omitted
  from the VizieR summary. See the
  [GALAH data guidance](https://www.galah-survey.org/dr4/using_the_data/).
  GALAH's own model-derived mass and age and its parallax-constrained logg
  are not additional fit observations.
- **SLB5:** no match in the GALAH DR4 allstar table, either by Gaia ID or
  a 10 arcsec positional query. Gaia DR3 and DR4 GSP-Spec metallicities have
  `vradM=2` and are not adopted. Instead, use Table 4 of
  [Yamaguchi et al. (2026)](https://arxiv.org/abs/2512.07972), downloaded from
  the [Corrigendum's supplementary data](https://iopscience.iop.org/article/10.1088/1538-3873/ae862b/data):
  Teff = 5534.75 +/- 13 K and [Fe/H] = +0.191 +/- 0.01638 dex.
  The correction fixes incorrectly stored Gaia identifiers; the revision2
  table has one exact string/integer match to `5213080743808714112`.
  Its logg was fixed at 4.458 from an XP-based estimate: this dependency and
  missing parameter covariances remain limitations. It is not independently
  fit again. 2MASS `07425931-7711196` has Ks = 8.999 +/- 0.019, quality AAA,
  and contamination flag 000.
- **Errors:** use a 100 K temperature floor, matching the approximate
  observed horizontal error bar in the supplied SLB6 image. The direct SLB6
  reconstruction retains GALAH's metallicity uncertainty. A common comparison
  uses a 0.1 dex metallicity floor for both targets. These floors are analysis
  assumptions, not the published measurement errors. The small internal FEROS
  errors are not taken as complete errors on an isochrone age.
- **Distances:** the reconstruction uses the Gaia DR4 AstroSpectroSB1 parallax
  4.25916994 mas minus `tentative_parallax_bias=-0.05895085` mas, giving
  4.31812079 +/- 0.00559005 mas. A second case uses the current SLB6 joint
  posterior marginal, 4.32849519 +/- 0.02042579 mas. SLB5 uses its joint
  marginal, 8.14494496 +/- 0.02017130 mas. No second zero-point correction is
  applied to joint-fit parallaxes. These are sequential conditional fits;
  correlations with other joint-fit parameters are not propagated.
- **Extinction:** jaxstar's prediction has no extinction. For SLB6 subtract
  AK = 0.36 x E(B-V) = 0.0126 mag using GALAH's SFD E(B-V)=0.035. This is
  a total-column estimate, not a measured distance-resolved extinction.
  SLB5 uses the existing SED prior E(B-V)=0.015 +/- 0.015, subtracting 0.0054
  mag and adding 0.0054 mag in quadrature to its Ks error. This is an explicit
  approximate reddening prior, not a new dust measurement. Zero-extinction
  reweighting changes the common-comparison age medians by only about 0.01 Gyr
  for SLB6 and 0.06 Gyr for SLB5.

Pin jaxstar commit `bd5fcff8192d2094bf71d59b3c33de2f99fe8a6a` and its native
MIST v1.2 isochrone grid (rotation v/vcrit=0.4, solar-scaled abundances,
UBVRIplus photometry). The likelihood fits Teff, **surface** [Fe/H], dereddened
Ks and parallax; initial [Fe/H] is a latent parameter with MIST diffusion.
Use the package's mass/EEP Jacobian and defaults, explicitly restricted to
EEP 202--600 and age 0.1--13.8038 Gyr, with a uniform linear-age prior and
`flat_age_marginal=False`. Initial [Fe/H] is uniform from -1 to +0.5;
the soft mass bounds are 0.1--2.5 solar masses and the distance prior is
Gamma(3, scale=1.35 kpc). No stellar mass, radius, cooling age, progenitor
lifetime or age read from the diagram enters the likelihood.

## Results

Intervals below are posterior 16th--84th percentiles, conditional on the inputs
and stellar model; they do not include MIST model uncertainties.

| Case | Median age (Gyr) | 16--84% (Gyr) |
| --- | ---: | ---: |
| SLB6, GALAH error and corrected DR4 orbital parallax | 2.472 | 2.141--2.802 |
| SLB6, GALAH error and current joint parallax | 2.472 | 2.158--2.803 |
| SLB6, 0.1 dex floor and current joint parallax | 2.452 | 2.070--2.836 |
| SLB5, FEROS, 100 K / 0.1 dex floors | 3.070 | 1.026--6.041 |
| SLB5, same observations, uniform log-age prior | 0.724 | 0.183--2.725 |

The supplied diagram shows 2.05, 2.43 and 2.82 Gyr with initial
[Fe/H]=+0.002. The common-floor fit gives initial [Fe/H]=-0.003, and reproduces
the age and width closely. The earlier reconstruction gives initial
[Fe/H]=-0.010. This is a consistency reproduction, **not an exact recovery of
the collaborator's fit**: the original input file, priors, posterior and meaning
of the displayed three ages have not been supplied. No age was imposed to
obtain agreement.

The SLB5 main-sequence locus is much less sensitive to age. Its 95% interval
with the linear-age prior is 0.30--9.56 Gyr. Its median changes by more than a
factor of four under the log-age prior, whose lower age bound also matters.
Thus 3.1 Gyr is a conditional summary, not a precise independent stellar clock.
The primary-star masses in the common comparison are approximately
1.320 (1.287--1.355) solar masses for SLB6 and 0.970 (0.929--1.001) for SLB5;
they are separate isochrone results, not revisions of the joint-fit masses.

Both stars have undergone binary interaction. Single-star evolutionary ages
need not equal the system age after accretion or rejuvenation. WD cooling ages
remain separate and exclude the progenitor lifetime.

## Validation

All four main runs use four chains, 2000 warmup steps and 3000 retained draws
per chain. Each has zero divergences and tree-depth hits, maximum Rhat < 1.01,
bulk/tail ESS > 400, and no flagged unvisited region in jaxstar's native-grid
mode diagnostic. The mode scan is a fixed-distance slice and is not proof of
global convergence. Predictions and saved percentiles were checked from the
draws, and Teff--absolute-Ks diagrams and traces were inspected.
The SLB6 0.1 dex case has a small older, metal-poor tail: fractions above
3.5 Gyr range from 0.2% to 3.5% across chains. The central interval is the
reported comparison; the rare older tail is less well determined.

The first log-age sensitivity run had Rhat=1.011 and 11 depth-limit hits. It
is superseded by `slb5_logage_v2`: four chains, 3000 warmup / 6000 draws, depth
12, maximum Rhat=1.0043, minimum bulk/tail ESS 930/770, no divergences or depth
hits. Direct 1/age reweighting of the linear-age draws independently favors a
young, broad distribution (median 0.88 Gyr; weight ESS 3792). Its tail-dependent
quantiles have visible Monte Carlo variation; this check supports the strong
prior sensitivity, not agreement at the 0.01 Gyr level.

The first reconstruction's sampling and summaries completed before an ArviZ
plotting cache error. Its trace was recovered from saved samples without
resampling; the runner now disables the shared environment's Numba cache.
The later optional tree-depth argument changes no main-run model or default.
The original run hashes are retained.

## Reproduction

Use a dedicated environment. The recorded runtime used JAX 0.10.0,
NumPyro 0.21.0, NumPy 2.1.0 and ArviZ 0.21.0. Install the pinned jaxstar source:

```bash
python -m pip install 'jaxstar @ git+https://github.com/kemasuda/jaxstar@bd5fcff8192d2094bf71d59b3c33de2f99fe8a6a'
```

The generated grid is a local cache, not a Git artifact. Its SHA-256 and the
official archive receipt are retained in `data/raw/isochrone_20261209/`.
To rebuild it with the pinned package:

```python
from jaxstar.mistfit.mistgrid.create_grid import create_mistgrid
create_mistgrid("data/raw/isochrone_20261209/mistgrid_iso.npz")
```

Run each retained input JSON into a **new** output directory. For example:

```bash
JAX_PLATFORMS=cpu python -m scripts.followup.isochrone_age \
  --input results/followup/isochrone_20261209/inputs/slb5_feros.json \
  --grid data/raw/isochrone_20261209/mistgrid_iso.npz \
  --out results/followup/isochrone_recheck/slb5_feros
```

Use the same command for `slb6_catalogue`, `slb6_joint` and `slb6_floors`.
For `slb5_logage_v2`, use `slb5_logage.json` with
`--warmup 3000 --samples 6000 --tree-depth 12 --seed 20261210`.
Then reproduce the comparison and reweighting checks:

```bash
python -m scripts.followup.summarize_isochrone \
  --runs results/followup/isochrone_20261209
```

The small downloaded tables, query receipts, input JSONs, posterior NPZ files,
diagnostic summaries and figures are retained. The full GALAH catalogue,
generated MIST grid, duplicate NetCDF posterior containers and the superseded
log-age samples stay in local caches. This record is not a renewed formal MCEG
physical-adequacy assessment and does not alter the adopted WD cooling ages.
