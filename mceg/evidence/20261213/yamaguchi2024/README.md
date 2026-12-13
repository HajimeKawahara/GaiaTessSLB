# Gaia DR4 check of the Yamaguchi, El-Badry & Sorabella TESS candidates

**13 December 2026.** None of the 26 candidates in [Table 1 of the accepted version](https://arxiv.org/html/2410.13939v2#A3.T1)
has a self-lensing identification supported by this comparison. Gaia DR4 supplies
an orbit for 14, up from four in DR3. Twelve still lack a published NSS orbit.
Absence of an orbit leaves the lensing geometry open.

[All candidates and derived quantities](candidates.csv) · [Individual Gaia solutions](orbits.csv) ·
[Input hashes and phase measurements](evidence.json) · [Reproduction code](../../../../scripts/followup/yamaguchi2024.py)

## What changed with DR4

The [DR3–DR4 neighbourhood](https://gea.esac.esa.int/archive/documentation/GDR4/Catalogue_consolidation/chap_cu9dr3xm/sec_cu9dr3xm_quick_inspection/)
gives exactly one probable match per target. All matched identifiers happen to be
unchanged. The [DR4 two-body table](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_two_body_orbit.html)
has 23 rows for the 14 Table 1 systems. The supplementary table adds none.
The [multiple-orbit table](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_multiple_orbits.html)
adds an alternative model for TIC 61845524. Its 144.97 d orbit has an inclination
of 72.92 ± 0.66°. No additional target gains an orbit from that table or the RVS orbit table.

### Eleven measured inclinations

The displayed solution order is AstroSpectroSB1, Orbital, OrbitalAlternative,
OrbitalPoorlyConstrained, then SB1. Separate SB1 and astrometric rows retain
their own periods. This order is a reporting choice. See [orbits.csv](orbits.csv)
for alternatives and fit diagnostics. Dashes in the DR3 column indicate no
two-body row. Periods are in days.

| TIC | DR3 P | DR4 P | DR4 e | Inclination (deg) | Minimum projected separation in stellar radii¹ |
|---|---:|---:|---:|---:|---:|
| 82324681 | — | 154.660 | 0.186 | 49.10 ± 0.84 | 46.3 |
| 61845524 | 147.4 | 145.642 | 0.279 | 74.13 ± 1.09 | 13.7 |
| 314487191 | — | 2710 ± 428 | 0.529 | 43.16 ± 14.85 | 66.1 |
| 468473101 | — | 1851.42 | 0.270 | 59.82 ± 0.62 | 172.0 |
| 394019762 | — | 1034.18 | 0.068 | 117.95 ± 0.42 | 69.1 |
| 65191369 | — | 44.396 | 0.242 | 124.51 ± 2.37 | 14.6 |
| 247480759 | — | 38.647 | 0.472 | 120.80 ± 2.52 | 15.0 |
| 369000430 | — | 733.11 | 0.085 | 133.35 ± 2.67 | 76.4 |
| 293164329 | 584.0 | 583.89 | 0.261 | 113.15 ± 0.19 | 99.1 |
| 320193939 | 14.60 | 14.608 | 0.037 | 153.26 ± 8.52 | 18.9 |
| 63119966 | 802.5 ± 141.5 | 893.77 | 0.022 | 107.87 ± 0.45 | 60.3 |

¹ A conservative geometric lower bound at nominal parameters is
`b_floor = a_min (1 − e) |cos i| / R₁`, with `a_min³ = M₁ (P / yr)²` in
AU and solar masses. This uses the DR4 FLAME primary mass and radius and
sets the companion mass to zero only to minimize the relative semimajor
axis. The separation is always at least the periastron distance and its
sky projection is at least the separation times |cos i|. The bound uses
point estimates and has no assigned confidence level. A stellar disk crossing requires
b ≲ 1. All 11 nominal orbits miss by a wide margin. **TIC 314487191** has an
explicitly poorly constrained solution and deserves less weight. TIC 82324681
uses OrbitalAlternative. Separate SB1 and astrometric orbits can refer to
different components of a multiple system.

### Three single-lined spectroscopic orbits without inclination

- **TIC 320193438** has P = 146.386 ± 0.068 d and e = 0.584. The Sector 44
  pulse is at BTJD 2519.958, 57.57 d earlier than the predicted foreground
  conjunction at 2577.53 (16th–84th percentiles 2576.54–2578.49).
- **TIC 230114166** has P = 13.46702 d and e = 0.418. The brightest phase bins
  occur 1.68–1.82 d after foreground conjunction in three disjoint observing
  intervals. Periastron occurs 1.86 d after conjunction. The recurring rise of
  855–1058 ppm near periastron resembles heartbeat variability. A physical
  tidal model has yet to be tested.
- **TIC 29850601** has P = 8.96701 d and e = 0.046. Four sectors show no
  clear narrow brightening at the nominal foreground conjunction. The median
  within 0.01 in phase of that conjunction is −44 ppm relative to the sector
  medians. This check sets no upper limit on weak pulses.

![TESS phase curves of the short-period SB1 systems](phase.png)

The bottom 14 rows of Table 1 have no published event centers in Figure 16.
For the two short-period SB1 systems above the comparison uses all retrieved
TESS-SPOC sectors listed in [the record](evidence.json), without assigning
a specific peak to the original authors. Only finite PDCSAP with QUALITY = 0
is used. Each sector is divided by its median. The median absolute successive
difference exceeded 1,000 ppm in TIC 230114166 Sector 17, which was omitted.
The folds have 100 bins and use the nominal Gaia ephemeris. There are 198,494
points in 39 sectors for TIC 230114166 and 15,905 in four for TIC 29850601.

For TIC 230114166, we also compared median SAP in two windows of phase
half-width 0.02 centered on the PDCSAP peak (0.13) and the conjunction (0).
Of 36 sectors with at least nine samples per window, 35 were brighter near
0.13. This checks sensitivity to the photometric correction. The choice of
peak phase comes from the same observations.

### Twelve without an NSS orbit

| DR4 result | TIC |
|---|---|
| JerkColour astrometric acceleration | 229510522, 453368802, 238004509 |
| No orbit or acceleration in the queried NSS tables | 247719397, 457200146, 155813746, 124508784, 299891691, 9293371, 307364849, 234632282, 151937435 |

Among these, TIC 151937435 and 457200146 have the largest
`rv_renormalised_gof` (51.0 and 26.2). Their robust RV ranges are 45.0 and
23.8 km/s. These are useful leads for RV follow-up. A velocity range alone
does not identify a compact object or establish the phase of an event.
The comparison uses DR4 catalogue solutions and RV summaries. ESA DataLink
returned errors and timeouts and Gaia@AIP was under maintenance, so no
new orbital fit to epoch RVs was performed.

## TESS checks on the illustrated signals

For the 12 [Figure 16](https://arxiv.org/pdf/2410.13939v2#page=21) windows,
a smoothed positive box on a local linear trend estimates the pulse center
from [TESS-SPOC](https://archive.stsci.edu/hlsp/tess-spoc) PDCSAP.
The fitted times and widths in the CSV are independent measurements.
For rows with RV orbits, the edge-on prediction for the companion to
be in front uses true anomaly ν = 90° − ω₁ for the primary. We solve
Kepler's equation, convert J2017.5 TCB plus the epoch offset to
BTJD (BJD TDB − 2457000), and select the nearest cycle. The covariance
check draws 100,000 Gaussian samples of P, e, ω₁ and periastron epoch
using the DR4 correlations. It retains P > 0 and 0 ≤ e < 1. Percentiles
describe catalogue uncertainty under this approximation. They exclude
photometric systematics and alternative orbital models. For TIC 468473101
the SB1 period is very uncertain and the timing is inconclusive.

In particular, **TIC 82324681** has a separate 154.433 d SB1 orbit. Its
pulse at 2517.180 leads the expected conjunction at 2554.685 by 37.51 d
(16th–84th percentiles for conjunction 2551.95–2557.16). Thus even the
spectroscopic timing alone disfavors this candidate.

![Moving residuals across the photometric apertures](pixels.png)

The Sector 44 target pixels show positive residuals crossing the aperture of
**TIC 247719397** and **TIC 247480759**. Both events likely involve moving
contaminants. No particular solar-system object is identified. The tracks
persist with a linear time baseline alone and after adding the two SPOC
pointing corrections. The plot uses the latter model fitted to each pixel
1.4–3 fitted widths from the pulse center, subtracts each frame's median
residual, and averages in intervals of 0.32 fitted widths.

## Relation to the existing search

None of the 26 appears in the [14,547 assessed sources of Selections 1 and 2](../../20261210/manuscript_search_selections.json)
or in the [v0.1.0 displayed pulse sample](../pulse_catalog.json).
The search cuts can exclude genuine binaries. No completeness claim follows.
Neither SLB5 nor SLB6 is one of the 26.

**TIC 55276301** is a separate control. The authors withdrew the initial
candidate after finding a faint asteroid crossing in [Appendix A](https://arxiv.org/html/2410.13939v2#A1).
The existing [S1-0996 event](../pulse_catalog.json#L6603) independently
flags a moving residual in Sector 45 at BTJD 2541.874. The DR4
AstroSpectroSB1 solution has P = 362.158 ± 0.166 d and i = 82.27 ± 3.64°.
The multiple-orbit table also has a 362.31 d model with acceleration.
The star can be a binary even though this event is spurious.

## Reproduction

Run from the repository root with Python, NumPy, SciPy, Astropy, Beautiful
Soup 4, Matplotlib and curl. The script reuses files in its cache and fetches
missing inputs. The second path must be new.

```bash
python scripts/followup/yamaguchi2024.py \
  results/followup/yamaguchi_dr4_cache results/followup/yamaguchi_dr4_check
```

Keep Gaia identifiers as strings. The [DR4 NSS masses](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_masses/ssec_cu4nss_masses_processing.html)
in the CSV retain their combination method. For SB1_M1, m2_lower is a
one-sigma lower limit. Component masses do not establish WD identity.
The final row of candidates.csv is the Appendix A control. This dated
comparison leaves the original search dispositions and manuscript unchanged.
