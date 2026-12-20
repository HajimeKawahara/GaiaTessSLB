# Models behind the two adopted DA fits

Use these entries for the joint WD fits in Figure 2 and Table 1. Each entry selects
one revision of the [epoch model contract](../contracts/epoch_wd.yaml) and the
numerical assessment for the named run. The fit configuration in each run preserves
all parameter bounds, nominal values, scales, seeds and original source hashes.

| Selected fit | Windows (primary + secondary) | RV / Gaia AL CCDs | Coordinates | Saved draws | Replay |
| --- | --- | --- | --- | --- | --- |
| [SLB5, TIC 272090787](slb5_epoch_da.yaml) · [full_DA](../../results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA/fit_definition.json) | 11 + 6 | 40 / 660 | 26 | 4 × 2,750 | [errors](../evidence/20261213/epoch_wd/slb5_epoch_da.json) |
| [SLB6, TIC 382044802](slb6_epoch_da.yaml) · [secondary DA v4](../../results/runs/slb6_secondary_DA_v4_20261208/fit_definition.json) | 40 + 36 | 31 / 681 | 22 | 4 × 2,000 | [errors](../evidence/20261213/epoch_wd/slb6_epoch_da.json) |

SLB5 uses TIC primary priors, the standard thick-H cooling tracks and both
PDCSAP and QLP. It fits four additional QLP log parameters for the signal
scale, error scale, red noise amplitude and timescale. SLB6 uses FLAME
primary priors, the radius grid extended to 1.30 solar masses and PDCSAP only.
Both fits use the epoch astrometric likelihood. The earlier catalogue orbit
fit, primary-only reference, NS limit, SAP check, SED and age comparisons
have separate roles in the [evidence index](../README.md).

## Check a selection

From the repository root, install the reader once in an isolated environment.
The [requirements](../requirements.txt) pin the implementation from
[MCEG PR 52](https://github.com/HajimeKawahara/mceg/pull/52) with trial recording and the SymPy extra.

```bash
python3.12 -m venv .venv-mceg
.venv-mceg/bin/python -m pip install -r mceg/requirements.txt
.venv-mceg/bin/mceg coverage . --stage exploration
.venv-mceg/bin/mceg coverage . --stage publication
.venv-mceg/bin/mceg adoption mceg/adoptions/slb5_epoch_da.yaml --root . --require-connections
.venv-mceg/bin/mceg adoption mceg/adoptions/slb6_epoch_da.yaml --root . --require-connections
.venv-mceg/bin/python -m scripts.model_records.tests -v
```

Add `--json` to an adoption check for the composed expressions, residuals
and file-level diagnostics. The check reads files and verifies pins without
loading the JAX model. This also works on CPU-only machines. A missing file,
stale review, failed identity or inconclusive identity gives a nonzero exit.
The tests also change the G-band inputs to TESS and count the Jacobian twice
in memory. Each error must break its intended check.

To inspect the equations, quantity maps or evidence graph, use the same
environment. The model command also accepts `--format mermaid` and
`--format json`. Replace `slb5` with `slb6` for the second model.

```bash
.venv-mceg/bin/mceg model mceg/contracts/epoch_wd.yaml --model slb5_epoch_da --revision 1 --format tex
.venv-mceg/bin/mceg check mceg/contracts/epoch_wd.yaml --assessment slb5_epoch_da_interfaces --root .
.venv-mceg/bin/mceg check mceg/contracts/epoch_wd.yaml --assessment slb5_epoch_da_adequacy --root .
.venv-mceg/bin/mceg graph mceg/contracts/epoch_wd.yaml --root .
```

## Keep the model current through a new analysis

The [inventory](../models.yaml) scans `joint_slb/`, `slb5_epochs/`,
`slc6/`, `scripts/fitting/` and `scripts/figures/`. Its 77 reviewed files
include six earlier fit definitions. The [tracking record](../tracking.yaml)
independently identifies the selected model revisions, output paths, adoption
hashes and five required checks per fit. Version control retains the previous
milestones.

- During exploration record `stale` after a change, `incomplete` while
  writing the model, or `deferred` with the reason for postponing it.
  Supply `reason` and `next_review`. The exploration command displays
  `PENDING` for acknowledged work. Unknown sources or missing registrations
  still require a review.
- At adoption, review the five sections, the numerical boundaries and the
  independent symbolic expectations. Verify each changed source before
  refreshing its inventory hash. Review the selection file before recording
  its SHA-256 digest in the tracking record. Keep the exact result paths
  synchronized with the [case definitions](../../scripts/model_records/cases.py).
  The publication check rejects any pending active fit.
- For a replacement keep the old entry with `state: superseded`, its
  `reason` and the active `superseded_by` ID. The SLB5 catalogue model
  and two earlier SLB6 choices are historical for this use. The SLB6
  primary-only and NS-limit fits have no formal contracts. Plain
  `mceg coverage .` reports those two registration gaps and exits 1.
  Both staged reports retain these facts in the `inventory` JSON.
- In a Git checkout the tests check every tracked `results/**/fit_definition.json`
  against the active fits or the reviewed history. They also compare the
  saved [Figure 2 receipts](../../results/figure2_pointwise_medians_20261209/)
  and [Table 1 inputs](../../paper_materials/tables/joint_system_parameters.json)
  with the adopted chains. The table file retains the historical NS column.
  Ignored local runs remain outside this check. Review the inventory roots
  when adding a new model package or a different result naming convention.

The [workflow](../../.github/workflows/model-records.yml) runs exploration on
branch pushes and the publication check plus the tests for PRs to `main`,
pushes to `main` and manual runs. The [agent instructions](../../AGENTS.md)
cover the same steps locally. A failed check on a direct push reports the
problem after the push. Branch protections are managed separately.

Use `--json` with either staged command to inspect `verified_relations` and
`outside_symbolic_checks` for each section. In each fit 13 of the 30
relations participate in the five identities. The 17 outside those checks
include the two symbolic limb-darkening equations and the 15 LaTeX
definitions. A `partial` section has both kinds of relations. The prior
is a `boundary` because the posterior assembly uses the provider's prior
as input. Neither label assesses physical adequacy.

## What is connected

Each model has 30 relations. Fifteen use authoritative SymPy equalities.
Fifteen use LaTeX to specify numerical algorithms, distributions and other
boundaries. The [definitions](../../scripts/model_records/definitions.py) and
[independent references](../../scripts/model_records/verification.py) are
separate. The following five identities are checked on their common domains.

1. Kepler's law and the mass fraction give the primary axis
   $a_1=a M_2/(M_1+M_2)$.
2. For surface photon flux $S_{jb}$ define $W_{jb}=R_j^2 S_{jb}$. The
   orbital photocentre is
   $o=\varpi(W_{1G}s_1+W_{2G}s_2)/(W_{1G}+W_{2G})$.
   The $s_j$ are apparent along-scan positions in units of one au, with
   light travel time included separately for each component.
3. Each inclination branch adds the annual parallax term to that orbital
   contribution, $\mu_A=\varpi f_\pi+o$. The likelihood marginalizes
   offsets, proper motion, colour and parallax bias, with a common noise
   term per Gaia transit.
4. The nominal full secondary depth before QLP scaling is
   $10^6 W_{2T}/[(W_{1T}+W_{2T})(1+l_3)]$ ppm. The measured light curve uses
   exposure integration, lensing, shadowing and partial occultations. Each
   event likelihood integrates a quadratic baseline and includes OU noise.
5. The unconstrained NUTS potential is
   $U=-\ell_T-\ell_R-\log[(\exp(\ell_+)+\exp(\ell_-))/2]-\ell_p-J$.
   The equal-weight inclination mixture is evaluated with log-sum-exp in JAX.
   The bounded-coordinate prior includes the log-amplitude density factors.
   The sampling transform contributes its own log Jacobian $J$ once.

The implementation bindings identify Python declarations and mapped
arguments. Passing the algebra tests establishes identities of the declared
relations. Cooling and atmosphere interpolation, the implicit Kepler solve,
the occultation integrator, covariance operations and priors still rely on
the numerical implementation. The two physical adequacy assessments remain
`unknown`. No convergence, physical validation or new sampling is inferred.

## Replay and review changes

The [CPU replay](../../scripts/model_records/sample.py) takes the final draw
of each chain, loads the observations and uses the retained JAX provider in
64-bit mode. The second step compares the composed expressions with these
values and the saved potential. It checks both signs of the inclination at
every Gaia CCD. These eight draws exercise the interfaces at actual posterior
points. They are a sparse check, and share several inputs with the provider.

| Maximum absolute difference | SLB5 | SLB6 | Tolerance |
| --- | ---: | ---: | ---: |
| Orbital photocentre vs JAX (mas) | 4.44e-16 | 1.11e-16 | 1e-12 |
| Nominal depth vs JAX (ppm) | 1.71e-13 | 2.84e-14 | 1e-8 |
| Composed potential vs JAX | 3.64e-12 | 2.91e-11 | 1e-8 |
| JAX potential vs saved chain | 6.91e-11 | 2.91e-11 | 1e-8 |
| TESS in place of G (mas, deliberate error) | 7.34e-4 | 5.38e-5 | must exceed 1e-12 |

For a replay, use the fitting environment with `JAX_PLATFORMS=cpu`.
A CPU environment installed from [base.txt](../../requirements/base.txt)
also supplies the fitting dependencies. Generate candidates in a new
directory. The generator refuses to replace an existing destination.

```bash
work=$(mktemp -d)
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-nuts/bin/python -m scripts.model_records.sample "$work/draws.json"
.venv-mceg/bin/python -m scripts.model_records.generate \
  --draws "$work/draws.json" --output "$work/candidate"
diff -u mceg/contracts/epoch_wd.yaml "$work/candidate/mceg/contracts/epoch_wd.yaml"
```

Inspect the selection and receipt differences as well. Floating-point
differences can change receipt hashes even below tolerance. The current
[provider tree](https://github.com/HajimeKawahara/GaiaTessSLB/commit/b432dfa6f7a4ecbd6b7b8de252204af3f420ea5b)
supplies the retained implementation. The dated fit definitions describe
the historical execution. Each selection checks the declared provider
sources, inputs listed by the observation manifest, grid, fit configuration,
preflight, chains, analysis, evidence index, verification scripts and receipt.

For a changed fit, update the [case](../../scripts/model_records/cases.py),
provider revision, affected quantity and equation definitions, bindings and
model revision. Keep old revisions and their evidence accessible. Review
the independent identities against the intended physical or statistical
model, rerun the replay and inspect the candidate before selecting it.
A changed hash alone provides no scientific justification for new support.
