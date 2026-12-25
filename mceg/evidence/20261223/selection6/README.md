# Selection 6 · OpenOrbit v2.4 and TESS

[Japanese summary](../../../../catalogs/selection6/README.md) ·
[Summary figures](../../../../catalogs/selection6/selection6.pdf) ·
[35 illustrated cases](../../../../catalogs/selection6/highlights.csv) ·
[Methods](../../../../scripts/search/selection6/README.md)

The search recovered SLB5, SLB6 and the two Selection 5 candidates.
**No additional self-lensing binary was confirmed.** The analysis cutoff
was 24 December 2026 at 22:46 UTC. The directory date identifies the
start of the study. The review preserves the decisions at that cutoff.

| Sample | DR4 sources | Usable TESS photometry | Target–sector pairs |
| --- | ---: | ---: | ---: |
| All four disjoint input lists | 74,620 | 73,567 | 455,353 |
| Outside Selections 1–5 | 46,034 | 45,429 | 274,075 |
| In Selections 1–5 | 28,586 | 28,138 | 181,278 |
| No match in the inspected DR4 NSS tables | 9,920 | 9,795 | 53,751 |

All 9,920 stars in the last row are in the second row. The
[membership table](../../../../catalogs/selection6/membership.csv.gz)
retains decimal Gaia source IDs, TIC IDs, the four subsamples, previous
coverage, NSS flags and usable sector counts. Read identifiers as strings.
The primary key is `source_id`. Eighteen rows have no TIC assignment.
`previous_selection` records the historical campaign. In `catalog_selection`,
the [manuscript convention](../../../../docs/targets.py) allocates 6,382 of
the S2 overlaps to the WD channel in Selection 1. A zero in either field
denotes a source outside all five earlier lists. The previous lists
contained 96,513 distinct DR4 sources. The union now contains 142,547.

## How to read the review

- [Final decisions](../../../../catalogs/selection6/final_candidates.csv)
  cover 1,750 stars, including references, rejected signals and cases with
  insufficient evidence. The `assessment`, `label_ja` and `reason_ja` fields
  describe each case. The [follow-up guide](../../../../scripts/search/selection6/FOLLOWUP.md)
  explains how to join individual assessments to earlier event IDs.
- [TIC 274625582](../../../../catalogs/selection6/followup_274625582.pdf)
  has the highest follow-up priority. It has an NSS orbit. Its pulse signal
  depends on timing selected from TESS and the source position is uncertain.
- The [NSS status table](../../../../catalogs/selection6/nss_status.csv.gz)
  includes 72 stars outside available sectors and 53 without usable
  measurements. The [19 positive wide-search cases](../../../../catalogs/selection6/rise_sources.csv)
  come from [28 rules](../../../../catalogs/selection6/rise_checks.csv).
  TIC 56033923 alone passes the combined image, scale and comparison-star
  checks. Orbit warning bits 17 and the time-shift comparisons leave it on hold.
- Further image and orbit checks for 116 NSS-matched triggers were
  unfinished at cutoff. The other unfinished items include additional
  Gaia fits for earlier missions, motion checks and observations for TESS
  coverage gaps. No negative inference follows from these gaps. Different
  reductions of the same images share noise. The study gives no survey-wide
  completeness estimate.

## Public verification

Use the Python 3.12 environment in the [model guide](../../../README.md)
with the [pinned MCEG reader](../../../requirements.txt), version 0.2.4 at
`b511d0026f75b4ae94b29b83b36a82f34e9a6ba2`. From the repository root run

```bash
m=.venv-mceg/bin/mceg
d=mceg/evidence/20261223/selection6
c=mceg/contracts/selection6.yaml
.venv-mceg/bin/python -m scripts.search.selection6_release
"$m" check "$c" --decision selection6_public_use --root .
"$m" audit "$c" --root . --map /subjects/0/selected_files
"$m" coverage . --inventory "$d/models.yaml" --tracking "$d/tracking.yaml" --stage exploration
```

The [public contract](../../../contracts/selection6.yaml) concerns the files
in this checkout. The [source inventory](models.yaml) covers the survey
package, shared code and release checks. The [tracking entry](tracking.yaml)
remains `incomplete`, so the exploration review is `PENDING`. The
[main model inventory](../../../models.yaml) and [joint adoptions](../../../adoptions/README.md)
have a separate publication check. That result applies only to the existing
manuscript fits.

The [offline verifier](../../../../scripts/search/selection6_release.py)
checks the released hashes, counts, joins, recorded graph and original
decision bases without fetching observations. The compressed membership
table is a projection of the original census plus the manuscript channel.
With a copy of the full census, append `--census /path/to/census.csv.gz`
to the Python command to verify that projection byte for byte after
decompression. The [unit-test instructions](../../../../scripts/search/selection6/README.md#offline-unit-tests)
explain which tests need local inputs.

## Full study at cutoff

The [original verification receipt](full/verification.json) refers to
the **full local workspace**. Its [contract](full/selection6.yaml.gz) and
[inventory](full/models.yaml.gz) retain all original paths, evidence,
decisions and hashes after decompression. Their references to
`mceg/contracts/selection6.yaml` and `models.yaml` describe those historical
versions. The active public contract and inventory have a smaller scope.
The original 15 assessment bases and 19 provenance traces can be checked
from the archived contract itself.

- The [selection record](selection.json) describes the initial parent.
  Use the [final census](../../../../catalogs/selection6/census.json) for
  the combined sample. The [validation record](validation.json) contains
  199 numerical cross-checks and digests for 988 products. This checkout
  includes 50 of the original products and the new membership table.
- The [trial index](trials.json) preserves 476 completed trials and 2,707
  directed links, with no open trial at cutoff. Four failed setup or
  acquisition attempts remain separate. The validation trial references
  all 475 successful predecessors. The index verifies the recorded
  relationships. Rechecking the actual trial inputs requires the local
  archive, including the start and finish files.
- The transfer named `held_ground` retained six tables from an earlier
  137-star reduction. The check covers the transfer and preserved hashes.
  Provenance of that earlier calculation is limited to its manifest,
  inputs, program and tables.
- The event atlases, local browsers, raw observations, complete trial
  store and large intermediate tables stay outside Git. The released
  science programs retain their original bytes. Two test modules add
  guards for local dependencies. The release guides document this subset.
