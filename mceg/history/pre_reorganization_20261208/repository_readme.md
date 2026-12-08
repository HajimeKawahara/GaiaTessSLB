> Historical record captured before the 2026-12-08 reorganization. Commands and scientific status are dated; links point to retained files where available. The exact original bytes are in `source.tar.gz`.

# Gaia–TESS self-lensing binary analysis

Gaia–TESS self-lensing searches and saved results for **TIC 272090787 / Gaia
5213080743808714112** and **TIC 382044802 / Gaia 4763604543604790272 (SLB6)**.
Updated 2026-12-08. SLB6 now has a simultaneous GPU HMC fit to primary
photometry, epoch RVs and epoch astrometry, conditional on the WD model.
Its fit figure and parameter summary are included in
[doc_SLB6](https://github.com/HajimeKawahara/doc_SLB6)
([compiled manuscript](https://github.com/HajimeKawahara/doc_SLB6/blob/main/sample701.pdf)).
The internal report, including pixel checks, fit figures and the WD mass–period
comparison, is maintained in [doc_SLB5](https://github.com/HajimeKawahara/doc_SLB5)
([compiled PDF](https://github.com/HajimeKawahara/doc_SLB5/blob/main/internal_report.pdf)).

Historical `candidate_272090787` paths are retained so saved manifests and report
links remain valid. The earlier exploration notes are preserved in
[README_history.md](README_history.md); their classification language and some
commands are historical. The current report adopts the SLB identification.

## Current search and new candidate

The merged search ledger covers **3,979 assessed targets**, of which **3,912**
have searched photometry in **24,932 target-sector pairs**. The compact-companion
extension includes a completed 150-target pilot spanning WD-, NS- and BH-mass
selection hypotheses. The frozen selection leaves **10,568** unassessed sources.
See the [search notes](README_search.md), [assessment ledger](../../../results/all_assessed_status.csv),
[search summary](../../../results/all_assessed_summary.json) and
[remaining parent sample](../../../results/compact_extension_20261207/remaining_ms_sources.csv).

**TIC 382044802** has a 21.70524-day repeated brightening in 42 usable TESS
sectors, with 38 covered predicted pulses. The initial eight-image check has
been extended to all 38 epochs; detailed PRF localization is summarized below.
Its nominal dark-companion mass is about 1.08 solar masses; selection under the
NS hypothesis is not a classification. Novelty and physical interpretation
remain unverified. The checkout includes all 42 selected native light curves,
the processed series, pixel diagnostics and the following Gaia inputs:

- **31 valid epoch RVs** and their original archive product.
- **84 astrometric FoV transits**, including **681 AF CCD measurements across
  77 transits** selected for follow-up, with the full original VOTable and ECSV.
- Complete Gaia catalogue rows for all 150 pilot sources, with
  [subset provenance](../../../results/compact_pilot_20261207/gaia_parameters_provenance.json).

The [candidate summary](../../../results/compact_pilot_20261207/tic382044802/candidate_summary.json),
[diagnostic figure](../../../results/compact_pilot_20261207/tic382044802/candidate_diagnostics.png)
and [epoch-data summary](../../../results/compact_pilot_20261207/tic382044802/gaia_epochs/epoch_data_summary.json)
record the selections and time conventions. `summarize_tic382044802.py` regenerates
the candidate figure from the included processed series and pixel arrays.
`fetch_candidate_epochs.py` retrieves or validates the cached epoch products.
Its `AstroSpectroSB1` catalogue orbit shares observations with these epochs;
the new SLB6 fit uses the epoch likelihoods without multiplying them by a
catalogue orbital/parallax likelihood.
**`joint_slb.jax_fit` and `run_nuts.sh` still fit TIC 272090787 only.**

### SLB6: simultaneous primary, epoch RV and epoch astrometry fit

The fit uses **40 primary windows / 10,877 ten-minute PDCSAP points**, **31
epoch RVs**, and **681 AF CCDs / 77 astrometric transits**. Primary windows are
selected by coverage, without flux clipping. Secondary photometry and the SED
are excluded. The earlier search and pixel selections above serve different
purposes and have different event counts.

Four vectorized NumPyro NUTS chains ran on an **NVIDIA A100 80GB**, with
1,000 warm-up and **3,750 retained draws per chain**. The same chains were
continued using their saved states until two consecutive checkpoints passed
the specified diagnostics: **zero divergences and depth-limit hits**, maximum
rank R-hat **1.00560**, minimum bulk/tail ESS **555/440**, and E-BFMI **0.841–0.895**.

| Quantity | Median and 16–84% interval |
| --- | --- |
| Period | 21.705309 (+0.000043 / −0.000044) d |
| Primary mass | 1.372 (+0.177 / −0.159) solar masses |
| Primary radius | 1.602 (+0.104 / −0.090) solar radii |
| WD mass | 1.034 (+0.070 / −0.066) solar masses |
| WD radius | 0.00770 (+0.00076 / −0.00081) solar radii |
| Primary peak, ten-minute exposure | 303 ± 18 ppm |

These are conditional WD-model results. The primary/WD mass correlation is
0.994, and the primary mass and radius use 15% Gaussian prior widths. The WD
radius follows the CO/thick-H cooling grid; blackbodies approximate TESS/G
flux ratios. Without secondary or SED data, the WD temperature remains close
to its broad log-uniform prior. Sampling diagnostics do not establish physical
identity or resolve the localization limitations below.

The primary kernel uses **jaxoplanet 0.2.0** for the additive lensing pulse and
negative WD transit. The JAX RV and astrometric models share a nonsingular
Kepler orbit with binary light travel. An independent jaxoplanet orbit check
agrees within **1.7e−11 km/s** in RV and **1.3e−13 mas** in AL position.
Both inclination signs are exactly marginalized. Photometric OU noise and
quadratic baselines, and astrometric white/common-transit noise and linear
nuisances, are included. No formal MCEG assessment from TIC 272090787 is
transferred to this fit.

| Product | Files |
| --- | --- |
| Title-free primary/astrometry/RV figure, with thin pulse/dip curves and a sky-orbit inset | [PNG](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/joint_fit_orbit_inset.png), [PDF](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/joint_fit_orbit_inset.pdf), [projection checks](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/joint_fit_orbit_inset.json) |
| Period–mass comparison including both TIC targets | [Full figure](../../../results/compact_pilot_20261207/tic382044802/period_mass_comparison/period_mass_updated.pdf), [SLB zoom](../../../results/compact_pilot_20261207/tic382044802/period_mass_comparison/period_mass_slb_zoom.pdf), [provenance](../../../results/compact_pilot_20261207/tic382044802/period_mass_comparison/provenance.json) |
| Final posterior and diagnostics | [Samples](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_samples.npz), [analysis](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/analysis.json), [traces](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/nuts_gpu_primary_epochs_final_analysis/traces.png) |
| Model and numerical validation | [Definition](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/fit_definition.json), [preflight](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/preflight.json), [orbit cross-check](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/jaxoplanet_orbit_crosscheck.json), [input hashes](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs/input_manifest.json) |
| Secondary assessment, excluded from the fit | [Assessment](../../../results/compact_pilot_20261207/tic382044802/secondary/secondary_assessment.txt), [season comparison](../../../results/compact_pilot_20261207/tic382044802/secondary/primary_secondary_seasons.png) |

The folded secondary feature does not persist in the latest covered seasons;
the saved assessment treats it as unconfirmed. The thin negative curve in the
new fit figure is the **primary WD transit**, not a secondary eclipse.

The 2026-12-08 figure revision keeps the AL time-series panel with unconnected
model marks at the actual Gaia epochs and scan angles. The enlarged inset shows
the same draw's photocentre orbit with equal angular scales, east left and
north up, together with all 77 transit constraints. Black segments indicate
the unmeasured across-scan direction; dotted links show AL residuals and gray
bars show AL +/-1 sigma errors. Their locations along the across-scan direction
use the model, not an independent 2D position measurement
([Torres 2007, Fig. 2](https://arxiv.org/pdf/0708.2220#page=3)).
Its very narrow shape follows the nearly edge-on inclination.
The original posterior, pulse/dip curves and residuals are unchanged.
The updated period–mass figure retains all 3,452 previous comparison rows and
adds SLB6 from the final posterior after a coordinate/name duplicate check.
The horizontal axis is compact object mass, with stellar companion mass encoded by
colour. SLB6 is the adopted self-lensing-binary designation; it does not settle
the companion's physical identity. Its plotted mass remains conditional on
the WD model of this fit, and the WD-specific reference curves keep that meaning.
These figures appear as Figures 2 and 3 in `doc_SLB6`.

With the recorded environment, regenerate the final summaries and figure:

```bash
JAX_PLATFORMS=cpu .venv-nuts/bin/python analyze_slc6.py --prefix nuts_gpu_primary_epochs_final
JAX_PLATFORMS=cpu .venv-nuts/bin/python plot_slc6_pulsedip.py
JAX_PLATFORMS=cpu .venv-nuts/bin/python plot_slc6_orbit_inset.py
.venv-nuts/bin/python plot_slc6_period_mass.py
```

To start a new GPU run using the saved Hessian metric (choose an unused prefix):

```bash
bash run_slc6_nuts.sh --output nuts_gpu_primary_epochs_new --samples 3750 \
  --parallel-ou --fixed-metric --target-accept 0.95 \
  --initial-metric results/compact_pilot_20261207/tic382044802/joint_primary_epochs/initial_metric.npz
```

The `slc6/` implementation preserves the existing TIC 272090787 model sources.
The final source snapshot, run states and continuation lineage are saved with
the posterior. The two added 1.25/1.30-solar-mass cooling tracks are isolated in
`data/raw/slc6_wd_extension/`, preserving the original cooling-grid inputs.

### SLB6: separate NS-limit fit

The [NS case definition](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/fit_definition.json)
sets the compact object's geometric shadow and TESS/G flux to zero. The
astrometric photocentre is consequently the luminous primary. The companion
mass remains free under a uniform **0.400001–3 solar mass** prior, instead of
the WD cooling grid's upper bound of 1.299999 solar masses. No canonical NS
mass, NS population distribution or equation-of-state prior is imposed.
Temperatures integrate out because the dark-companion likelihood does not
depend on them.

This case uses exactly the same 40 primary windows, 31 RV epochs and 681 AF
CCDs as the WD fit, with the same primary mass/radius priors, shared orbit,
light travel, limb darkening, third light, noise models and nuisance
marginalization. Secondary and SED data are excluded. The
[13-check preflight](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/preflight.json)
verifies the pulse against independent removal of WD occultation/dilution,
gradients and exposure integration. An illustrative 12-km NS produces at most
0.00014 ppm of central geometric shadow at the reference parameters.

Four vectorized A100 NUTS chains retained **3,250 draws each**, after 1,000
warm-up steps, with two consecutive passing checkpoints. Final diagnostics
are **zero divergences/depth-limit hits**, maximum rank R-hat **1.00561**,
minimum bulk/tail ESS **1089/470**, and E-BFMI **0.822–0.916**.

| Quantity | WD model | NS limit |
| --- | --- | --- |
| Compact object mass (solar masses) | 1.034 (+0.070 / −0.066) | 1.025 (+0.075 / −0.078) |
| Primary mass (solar masses) | 1.372 (+0.177 / −0.159) | 1.350 (+0.192 / −0.187) |
| Primary radius (solar radii) | 1.602 (+0.104 / −0.090) | 1.652 (+0.098 / −0.104) |
| Primary impact parameter | 0.285 (+0.102 / −0.154) | 0.379 (+0.068 / −0.095) |
| Primary peak, ten-minute exposure (ppm) | 303 ± 18 | 304 ± 19 |

Intervals are the 16th–84th posterior percentiles. The companion mass changes
little; the median primary radius increases by about 3%. Removing the WD
shadow does not make the inferred companion mass a canonical 1.4 solar masses.
At the fixed WD representative draw, removing shadow and optical dilution
changes the primary curve by up to 26.1 ppm. The refit adjusts radius and
impact parameter while retaining nearly the same net pulse height.

The separate [posterior analysis](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/analysis/analysis.json),
[WD/NS comparison table](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/analysis/wd_ns_comparison.csv),
[joint fit figure](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/analysis/joint_fit_ns.png)
and [mass comparison](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/analysis/wd_ns_mass_comparison.png)
are stored under `joint_primary_epochs_ns/`. The solid NS and dashed WD
curves are representative posterior draws, not maximum-likelihood fits.
These conditional results do not identify the companion as a neutron star.
The [saved-product validation](../../../results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/validation.json)
passes all 21 checks, including 59 input-file hashes, both posterior summaries,
all displayed residuals and preservation of 27 earlier WD/figure products.

The sampler requires a GPU and refuses to overwrite an existing posterior:

```bash
# Initial run, before the NS posterior exists:
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-nuts/bin/python run_slb6_ns.py
# Regenerate the analysis from a completed saved run:
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-nuts/bin/python analyze_slb6_ns.py
# Recheck the saved products and rebuild the separate evidence index:
.venv-nuts/bin/python finalize_slb6_ns.py --run-log results/compact_pilot_20261207/tic382044802/joint_primary_epochs_ns/sampling.log
```

`--resume --max-samples N` continues the saved four chains to a larger total
draw count if needed. Sampling source snapshots, RNG/state, diagnostics and
input hashes are retained with the NS result. The frozen WD posterior and
`doc_SLB6` figures retain their earlier model definition.

### Pixel localization of TIC 382044802

See [README_pixels.md](../../../README_pixels.md) for the included analysis code, a minimal
environment, offline Figure 1 reproduction and omitted-image retrieval.

The paper now uses the **same per-pulse procedure as TIC 272090787**, following
[Kawahara et al. (2018), Appendix A.1 and Figure 11](https://arxiv.org/html/1801.07874#A1).
Of 38 coverage-selected epochs, **35 pulses in 31 sectors** have complete
quality-zero in-pulse and adjacent out-of-pulse windows; S12, S67 and S88 do not.
Each difference image is fitted separately with the existing TESS PRF fitter,
relative to the pulse-masked sector-mean image. Each event has **67 single-pulse
injections** at other times in its own sector (**2,345 injections**), with the
measured 5.03-hour duration and 323 ppm peak. Sectors 1–3 use their separate PRF
grid. No amplitude, S/N, centroid or residual cut is applied.

The figure uses **eight colors combined with upward/downward triangles, squares
and circles** to identify sectors. Observed events use large outlined symbols;
injections use the same sector symbols at smaller size and lower opacity. The
**unweighted observed mean is a purple cross**. The centroid panels show all
offsets and the central region, respectively. The mean is **(-1.83, +4.25) arcsec**,
not the earlier common-position fit.
Of the 35 events, 33 lie within the median-centered radial 95th percentile of
their own mock offsets. S32 and the first S39 event lie outside it. The latter
has a weak off-centre PRF fit about **100 arcsec** from the reference, while the
second S39 event lies near the target. These events remain in the figure and
mean. Their signed image residuals and the other per-event results are recorded
in the [assessment](../../../results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/assessment.json).
This supports a provisional association, not a claim that every pulse is
securely localized. Mock ranks are not calibrated p-values or detection
false-alarm probabilities; the injections do not calibrate PRF model error or
unresolved blends.

The paper figure adds an observed **2MASS J-band image from 1999 November 9**
from [NASA/IPAC IRSA](https://doi.org/10.26131/IRSA121) on the left. Its
310-by-310-arcsec field matches the full centroid panel, with north up and east
right. A dashed box marks the central 70-by-70-arcsec view and a scale bar shows
**one nominal TESS pixel (21 arcsec)**. The target marker includes Gaia proper
motion to the image epoch. Original Atlas FITS cutouts and their retrieval record
are saved under `data/raw/tic382044802_2mass/`.
Run `python plot_382044802_pixel_field.py` to reproduce the composite from the
cached images and saved centroids; [image provenance](../../../results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/sky_context.json)
records the WCS checks, processing, input hashes and scale.

See the [centroid figure with the observed field](../../../results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/centroid_offsets_with_field.png),
[per-event table](../../../results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/centroid_summary.csv),
[summary](../../../results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/summary.json)
and [validation](../../../results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/validation.json).
All 35 observed and 2,345 mock optimizations converged. Seventeen boundary mock
fits are retained. Raw-image/PRF hashes, all injection windows, difference-image
construction and saved-image refits passed verification.
Run `python inspect_382044802_event_centroids.py` in the search environment
(`requirements-original.txt`) with the raw TESScut cache; `--plot-only` rebuilds
the figure and summary offline from the committed event products.

The earlier [sector-stack/common-position analysis](../../../results/compact_pilot_20261207/tic382044802/prf_centroids/summary.json)
(offset +2.30, +1.05 arcsec) remains a supplemental diagnostic. Its 16.1 arcsec
mock scatter scale does not describe the new per-event mean. The independent
[aperture check](../../../results/compact_pilot_20261207/tic382044802/prf_centroids/aperture_growth.png)
retains all 38 epochs and gives 361 ppm at radius 1.6 pixels and 343 ppm at radius
3.5 pixels, with sector-bootstrap scatter of 47 and 42 ppm. Self-lensing,
companion type and novelty remain unconfirmed.

### SED and radio follow-up of TIC 382044802

The [SED figure](../../../results/compact_pilot_20261207/tic382044802/sed/sed.png) compares
TIC/Tycho optical, Gaia DR3, 2MASS and AllWISE photometry with a CK04 atmosphere.
Only the optical and 2MASS bands enter the fit; all four WISE bands are held out.
The conditional photosphere fit gives **6639 K**, **1.603 solar radii** and
**Av = 0.040 mag**, using the Gaia DR4 parallax and the stated temperature/dust
priors. A 2% model/calibration floor is included. Synthetic photometry integrates
the SVO bandpasses against the atmosphere and CALSPEC Vega. The sparse CK04
10--20 micron interval uses log-log continuum interpolation, independently
checked against an analytic spectrum.

| Band | Observed flux | Photosphere | Observed/model | Excess significance |
| --- | --- | --- | --- | --- |
| W3 | 8.684 +/- 0.176 mJy | 8.557 mJy | 1.015 | +0.44 sigma |
| W4 | 3.388 +/- 0.537 mJy | 2.270 mJy | 1.493 | +2.07 sigma |

**No secure infrared excess is established.** The W4 elevation remains marginal
in metallicity, gravity, error-floor and near-IR-normalization checks. W1 has a
large reported error and 1% saturated pixels. AllWISE has `cc_flags=0000` and
`ext_flg=0`; the nearest other resolved entry is 33.7 arcsec away, but unresolved
blends/backgrounds remain possible. W4 is a S/N 6.3 detection, not an upper limit.
There is no GALEX AIS match within 30 arcsec; no UV flux limit is inferred without
coverage/sensitivity information. See the [photometry table](../../../results/compact_pilot_20261207/tic382044802/sed/photometry.csv)
and [SED result and sensitivities](../../../results/compact_pilot_20261207/tic382044802/sed/summary.json).

The [radio images](../../../results/compact_pilot_20261207/tic382044802/radio/radio_images.png)
and [radio record](../../../results/compact_pilot_20261207/tic382044802/radio/summary.json)
show **no secure radio counterpart**. RACS-low1 (887.5 MHz), RACS-mid1 (1367.5 MHz)
and SUMSS (843 MHz) have no catalogue match within 10 arcsec; the nearest RACS
source is about 122 arcsec away. The two RACS images give target-position values
of -0.034 and -0.037 local RMS. A displaced mid-band pixel reaches 3.36 RMS at
8.44 arcsec, but the low-band value there is -1.21 RMS; this weak feature is
retained explicitly. ATNF **2.9.0**, with all **4503** positions parsed, has no
pulsar within 5 arcmin. This is a continuum/catalogue check, not a pulsation search.
The HiPS products omit beam/BUNIT metadata, so no calibrated flux-density limit
is claimed. **These non-detections do not exclude an NS companion.**

Original catalogue responses, request URLs, atmosphere/filter files and radio
cutouts are stored under `data/raw/candidate_382044802_sed/` and
`data/raw/candidate_382044802_radio/`. Run the following with the project's
NumPy/SciPy/Astropy/Matplotlib environment; no new dependency is required:

```bash
python inspect_382044802_sed.py
python inspect_382044802_radio.py
python validate_382044802_followup.py
```

The [MCEG follow-up contract](../../contracts/tic382044802_followup.yaml) records
these findings together with the per-event centroids and real 2MASS sky panel.
It uses schema 0.6 / Core 0.1.1, verified against upstream main on 2026-12-07.
The [review](../../evidence/20261207/tic382044802/review.json) and
[18-check verification](../../evidence/20261207/tic382044802/validation.json) retain
all limitations. The candidate's physical identity remains **unknown** in this
record. No TIC 272090787 model support is transferred to this target.

## TIC 272090787 results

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
| Photometry + RV fit, with pulse/dip components | [Figure](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip.png), [components](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip_components.csv), [checks](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip.json) |
| Posterior and diagnostics | [Analysis](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/analysis.json), [parameter table](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/posterior_summary.csv), [figure report](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/posterior_analysis.pdf) |
| Updated Kawahara et al. (2018) Figure 8 | [WD mass–period plot](../../../results/full_sample/candidate_272090787/period_mass_comparison/period_mass_updated.pdf), [SLB zoom](../../../results/full_sample/candidate_272090787/period_mass_comparison/period_mass_slb_zoom.pdf), [catalogue provenance](../../../results/full_sample/candidate_272090787/period_mass_comparison/provenance.json) |
| Aryg archive comparison | [WD temperature/radius](../../../results/full_sample/candidate_272090787/joint_model/zenodo_comparison/wd_temperature_radius_comparison.pdf), [spectra](../../../results/full_sample/candidate_272090787/joint_model/zenodo_comparison/wd_spectral_comparison.pdf), [comparison notes](../../../results/full_sample/candidate_272090787/joint_model/zenodo_comparison/comparison.txt), [numerical checks](../../../results/full_sample/candidate_272090787/joint_model/zenodo_comparison/comparison.json) |
| Pixel localization | [Primary/PRF assessment](../../../results/full_sample/candidate_272090787/prf_centroids/assessment.json), [secondary sector assessments](../../../results/full_sample/candidate_272090787/secondary/secondary_assessment.json); result figure/tables in the internal report |
| SLB0 comparison | [Kruse–Agol 2014 and Yahalomi 2019 values](../../evidence/20261207/slb0_comparison.json) |
| Astrometry and SED | [Retrieved epoch astrometry](../../../results/full_sample/candidate_272090787/epoch_astrometry/retrieval_summary.json), [information-content assessment](../../evidence/20261207/astrometry_priority.json), [W3 check](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/w3_consistency.json) |

TIC 272090787 epoch astrometry was successfully retrieved on
**2026-12-07 09:52 UTC**: **90 FoV transits**, with **660 usable AF CCD
measurements across 74 transits**. The selected observations cover
**2014-11-10 to 2020-01-02**; their median formal AL uncertainty is
**0.0950 mas per CCD**. See the [retrieval summary](../../../results/full_sample/candidate_272090787/epoch_astrometry/retrieval_summary.json),
[full ECSV](../../../results/full_sample/candidate_272090787/epoch_astrometry/epoch_astrometry.ecsv),
[selected AF CSV](../../../results/full_sample/candidate_272090787/epoch_astrometry/epoch_astrometry_af.csv)
and [original VOTable](../../../data/raw/candidate_272090787_epoch_astrometry/retrieved_20261207/epoch_astrometry.vot).
The ECSV preserves all fields, nested masks and units. Run
`python fetch_272090787_astrometry.py` to validate the cached download and
regenerate the prepared data. The [earlier HTTP 503 record](../../../results/full_sample/candidate_272090787/joint_model/epoch_astrometry_feasibility.json)
remains a dated snapshot.

The current NUTS fit still uses the catalogue astrometric summary. A future
epoch likelihood must replace its astrometric/parallax term to avoid double
counting. CCD errors within a transit need not be independent. Times and
selection follow the [Gaia DR4 epoch-astrometry data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html).

The predicted WD contribution in W3 is only **0.0246%**, consistent with the
absence of a detected excess at the 2.21% catalogue flux uncertainty.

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

For a separate environment (Python 3.12), install [requirements.txt](../../../requirements.txt).
Its versions match the recorded production/analysis environment. The original
search-environment list remains in [requirements-original.txt](../../../requirements-original.txt).
[requirements-cuda12.txt](../../../requirements-cuda12.txt) adds the recorded GPU packages;
figure regeneration uses the CPU and does not require them.
The current environment, rather than a new package installation, was used for
this repository's regeneration check.

Clone the private repository on the GPU server and create its own environment
(Python 3.12 and a compatible NVIDIA CUDA 12 driver/runtime):

```bash
git clone git@github.com:HajimeKawahara/GaiaTessSLB.git
cd GaiaTessSLB
python3.12 -m venv .venv-nuts
.venv-nuts/bin/python -m pip install -r requirements-cuda12.txt
JAX_PLATFORMS=cuda .venv-nuts/bin/python -c 'import jax; print(jax.devices())'
```

The fitted inputs are in Git, so sampling needs no Gaia or MAST downloads.
To launch a **new TIC 272090787 production NUTS fit**, choose a new output prefix:

```bash
bash run_nuts.sh --output nuts_gpu_new
```

This runs four chains with 1,000 warm-up and 1,000 retained draws and writes the
`nuts_gpu_new` products in this example, preserving the saved `nuts_gpu` run.
Full posterior re-analysis is available as
`python -m joint_slb.analyze_nuts`; it checks the sampling-source hashes.

## Repository contents and provenance

- `joint_slb/`: physical model, data likelihood, NUTS sampler, validation and saved-result analysis.
- `results/full_sample/candidate_272090787/`: numerical summaries, posterior samples, figures and dated assessments.
- `data/raw/`: fitted inputs, response curves, WD cooling grids, catalogue snapshot and retrieval receipts.
- `zenodo/`: the supplied Aryg archive, preserved with its original manifest and licences; see [its provenance note](../../../zenodo/README.txt).
- `mceg/`: versioned model contracts, formal assessment snapshots and evidence; see [the model record](../../README.md).
- `README_search.md`: current local search notes and dated checks; `README_history.md` preserves the earlier GPU-repository snapshot.
- `requirements-original.txt`: the original search environment, including TESS_PRF; use a separate environment for survey/pixel work.
- `nuts_transfer_files.txt`: an optional TIC 272090787 runtime/MCEG transfer list; cloning this repository also brings the new candidate and saved analyses.

The survey/pixel source scripts, frozen rankings, selection and vetting ledgers,
and both candidates' follow-up records are included. The roughly 93 GiB local
search workspace also contains survey-wide downloaded TESS images/light curves,
processed caches and orbit draws that are deliberately omitted. Full-survey
reprocessing needs those caches or fresh archive retrievals; links in the dated
search notes can refer to omitted workspace artifacts. The 340 MiB full Gaia
parameter table is omitted; the exact 150-source pilot subset is included.

New files under `data/` and `results/` are ignored by default to keep caches and
new sampler output out of automatic commits. Existing tracked inputs and results
remain versioned. Add a new scientific artifact explicitly with `git add -f PATH`
after choosing what to preserve. No local environment is transferred.

MCEG integration retains the newer production contract and evidence. The original
local record already matches `mceg/history/v2_before_production_20261207/`;
no model equations or scientific assessment statuses were changed by integration.

The external archive and source material keep their original author/provider
terms. Local environments, agent settings, credentials and transient output are
excluded from Git. Existing scientific paths and fitted-model source files are
preserved so their recorded hashes remain meaningful.

The [integration receipt](../../../results/repository_integration_20261207.json) records
25 passing CPU tests, all 10 MCEG assessment integrity checks, both input-loader
modes and offline regeneration of the new candidate summaries from staged files.
