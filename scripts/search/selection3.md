# Selection 3: nearly edge-on SB1 systems

Selection on 12 December 2026 included a period-associated SB1 and astrometric parent
for WD, NS, and BH self-lensing searches. Catalogue retrieval and subtraction
of previously assessed sources are complete. The [completion record](../../mceg/evidence/20261212/selection3_search_complete.json)
accounts for all 2,122 new sources. Usable photometry covers 2,089 sources
and 17,270 target–sector pairs. The other 33 sources lack usable photometry.
The [single-event review](../../catalogs/selection3_singles/guide.md) covers
137 high-priority triggers. Full scientific vetting remains incomplete.

## Conditions

| Quantity | Condition |
| --- | --- |
| RV solution | `SB1`, main or supplementary NSS table |
| SB1 period | `0 < P < 1000` days; no fixed positive lower cutoff |
| Magnitude | `G < 13` |
| Source parallax | positive, S/N > 10 |
| FLAME primary mass / radius | `0.3 < M1 < 30` solar masses; `0.2 < R1 < 20` solar radii |
| Primary gravity | `gaia_source.logg >= 3.5` |
| RV validity | `K1 > 0`, `0 <= e < 0.99`, positive period uncertainty |
| Astrometric solution | `Orbital` or `AstroSpectroSB1`, main or supplementary |
| Astrometric subtype | `Elliptical` or `Circular`; excludes fixed face-on solutions |
| Inclination | `80 <= i <= 100` degrees; `0 < sigma_i < 5` degrees |
| Astrometric parallax | positive, S/N > 10 |
| Quality of both solutions | `significance > 10`, `gof < 5` |
| Period association | difference <= 3 combined standard errors AND <= 5% of SB1 period |
| Companion mass / mass function | no lower or upper cut |

Both period uncertainties must be positive. The combined period error is
`sqrt(sigma_P_RV^2 + sigma_P_astro^2)`; this is an association heuristic, not a
joint likelihood or a confirmed same-orbit identification. Correlation between
solutions, aliases, eccentricity, phase consistency, and alternative orbits
require later review. All 3,258 selected orbit pairs are retained.

The 1000-day upper bound is the present search scope. The 10-day and 50-day
boundaries only partition archive queries and reporting; they do not remove
short-period targets. A separately published SB1 row is required; sources
with only an AstroSpectroSB1 joint solution are outside this additional branch.
Missing required stellar or orbital parameters fail the selection. This is not a census of all compact binaries, including systems
without a usable astrometric inclination or outside the stated host range.

## Why remove the 50-day lower bound?

There is no universal 50-day physical limit. For fixed masses and primary
radius in the large-source approximation, lensing amplification scales roughly
with separation, while transit probability increases as separation decreases.
Short periods also provide more repetitions. WD occultation can cancel lensing
in close binaries; NS and BH hypotheses require a different occultation model.
The source must fit inside its Roche lobe and the finite observing cadence must
resolve or adequately model the signal. These are subsequent physical and
observational diagnostics, rather than a fixed period cut. See
[Wiktorowicz et al. (2021)](https://academic.oup.com/mnras/article/507/1/374/6330465).

## Inventory

The six period/catalogue joins completed. The supplementary SB1 parent is empty
even under the wider stellar and period conditions, so main SB1 joined to both
astrometric tables covers the selected parent. Counts are deduplicated by source.

| SB1 period (days) | Selected sources | Previously assessed | New sources |
| --- | ---: | ---: | ---: |
| `(0, 10)` | 0 | 0 | 0 |
| `[10, 50)` | 593 | 18 | 575 |
| `[50, 1000)` | 2,536 | 989 | 1,547 |
| Total | **3,129** | **1,007** | **2,122** |

The exclusion union contains 14,547 source IDs from
`results/all_assessed_status.csv` and
`results/compact_remaining_20261210/targets.csv`. Previous assessment does not
imply complete photometric coverage. The 2,122 new sources are search targets,
not detected SLB candidates. The parent selection uses no TESS availability requirement. The absence of selected sources below 10 days is an archive-query
result under the astrometric and quality cuts, not a physical exclusion of
short-period self-lensing systems.

## Nominal diagnostics and remaining work

For an independent astrometric orbit, use the SB1 RV mass function and the
matched inclination to solve `f(M) = M2^3 sin(i)^3 / (M1 + M2)^2`. For an
`AstroSpectroSB1` counterpart, use its joint solution's RV parameters and
inclination together; do not multiply a second likelihood from the same RVs.
These masses do not use the dark-photocentre approximation. Catalogue-Gaussian covariance propagation is implemented for the search.
Systematic uncertainties and same-orbit validation remain to be assessed. Of the 2,122 new
representatives, 36 have eccentricity differences exceeding three combined
standard errors. These are association-review flags, not automatic rejections.

The inventory representative prefers main astrometry, then a joint solution,
then main RV and smaller period discrepancy. This choice is for bookkeeping;
129 sources retain multiple selected pairs for later assessment. All new
representatives pass a nominal primary Roche-filling factor < 0.9 at periastron.
This nominal diagnostic is not used to discard sources. Ordinary stellar
companions can occupy the inferred mass intervals: mass alone does not identify
a WD, NS, or BH.

The legacy SB1 `sample_orbit` implementation generates isotropic inclinations.
The new `selection3_orbits` module uses the measured inclination and appropriate
RV or joint covariance. All 2,122 inputs passed numerical checks; 1,495 cases
with zero usable draws remain in the blind search using finite central-width
fallbacks, without changing their recorded geometric fractions. Net lensing, WD
occultation, ellipsoidal variability, beaming, finite exposure time, and pixel
contamination need assessment. The selected periods and finite search widths passed the numerical preparation
and execution checks recorded in the search batch. No finite Monte Carlo
sample containing zero transits is used as a membership veto.

## Files and reproduction

All outputs are local under `results/selection3_edgeon_20261212/`:

- `archive/fetch_summary.json`: exact ADQL, catalogue partitions, completed
  archive jobs, and raw CSV hashes.
- `archive/joined_orbits.csv`: all retrieved orbital pairs and covariances.
- `pairs.csv`: all pairs with nominal mass, Roche, and consistency diagnostics.
- `sources.csv`: one inventory representative per source.
- `new_sources.csv`: representatives after subtracting prior assessment IDs.
- `summary.json`: counts, input/implementation hashes, and interpretation scope.

```bash
python3 -m scripts.search.selection3_edgeon_fetch
python3 -m scripts.search.selection3_edgeon \
  results/selection3_edgeon_20261212/archive/joined_orbits.csv
```

The fetch step resumes verified caches and uses at most two concurrent archive
queries. `GAIA_SELECTION3_OUTPUT` can override its archive directory; pass the
resulting CSV explicitly to the second command. No TESS search is launched.

The earlier unrestricted-inclination SB1 feasibility census remains in
`results/selection3_sb1_20261212/`. Its narrower primary range, period limits,
and counts describe that earlier parent, not this current selection.

## Running the TESS search

The fixed input is `results/selection3_search_20261212/targets.csv`.
Every usable available sector is searched; RV conjunction predictions do not
restrict the time windows. Positive singles are searched throughout this
actual 10--999 day sample, with an additional repeated-positive search below
50 days. Search status and scientific vetting are separate.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.search.selection3_search run --workers 8 --passes 3
.venv/bin/python -m scripts.search.selection3_search status
```

The runner locks the batch, verifies frozen input/model/sample hashes, and
resumes target-sector checkpoints. The local runner records progress in
`results/selection3_search_20261212/progress.json`; the immutable
[launch record](../../mceg/evidence/20261212/selection3_search_launch.json)
records numerical and initial execution validation. No publishing is performed.

The reviewed runtime update `runtime_revision_001/transition.json` records
explicit handling of TESScut sectors with no cadences surviving the unchanged
strict quality mask. They are retained as missing-data coverage gaps, not
nondetections. Successful photometric checkpoints are unchanged. Detailed
trigger reviews and portable reproduction scripts are in the batch `vetting/`
directory. Local formal SNRs and priority flags do not validate a candidate.
