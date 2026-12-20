# Reproducing the TIC 63082902 analysis

[SLB candidate (SLC) review](README.md) · [English analysis note](tic63082902_en.pdf) · [Archived report](tic63082902_report.pdf) · [Figures 1–3](report/tic63082902_figures_1-3.pdf) · [Japanese note](report/tic63082902.pdf) · [Analysis code](../../../../scripts/tic63082902)

Run the commands from the GaiaTessSLB repository root. TIC 52869343 supplied the report layout only. All posterior draws belong to TIC 63082902. Each trial records hashes for its shared code and data dependencies.

## Rebuild the English note and archived report

Both editions use the [archived report](tic63082902_report.tex) and four PDF figures in `comparison/`. The [English note](tic63082902_en.tex) sets the candidate title, updates the SkyDex citation on page 3 and adds `radius/radius.pdf` and `closure/mass_radius.pdf`. Run the three-page build from `comparison/` to preserve the figure paths embedded by pdfTeX. Both builds need only Bash and pdfLaTeX.

```bash
p=mceg/evidence/20261220/tic63082902
typeset=$(mktemp -d)
(
    set -e
    cd "$p"
    tex=(pdflatex -no-shell-escape -halt-on-error -interaction=nonstopmode -output-directory="$typeset")
    for pass in 1 2
    do
        "${tex[@]}" tic63082902_en.tex
        (cd comparison && "${tex[@]}" ../tic63082902_report.tex)
    done
)
printf '%s\n' "$typeset"/*.pdf
```

## MCEG records

| Record | Contents |
| --- | --- |
| [Contract](../../../contracts/tic63082902_followup.yaml) and [graph](graph.json) | MCEG 0.6, 73 quantities, 41 relations and code mappings, 3 models, 17 evidence records, 8 assessments, decision and review triggers |
| [Inventory](models.yaml) and [tracking](tracking.yaml) | Target code and trial settings. Physical interpretation remains `incomplete`. |
| [Trial table](trials.csv) | IDs, parents, timestamps, commands and product hashes for 30 completed trials |
| [Products](../../../products/) and [trial records](../../../trials/) | Each `tic63082902_` product links to a `finish.json` and its corresponding `start.json`. |
| [Artifact ledger](artifacts.csv) | Relative paths, trial names, sizes and SHA-256 hashes for 179 archived files |
| [Locations](locations.json) | Local storage for 577 distinct input and output path–hash pairs |
| [History](history.json) | Two failed save-interval preflight checks and an interrupted sensitivity trial. All three were rerun. |

The two-page Figure 2 uses `geometry`, with separate occulting radius, eclipse depth and G-band light fraction. Both English reports use `common`, which fits one radius for occultation and emission with XP and far-UV data. The `common_track` fit also enforces a thick-H cooling track. The `standard` comparison uses a blackbody primary and omits UV data. In `no_pulse`, foreground windows contain only baseline and noise. Any pulse computed from those draws is hypothetical. These selections apply only to this candidate. The manuscript fits for SLB5 and SLB6 retain their own records.

### Verify the checkout

Use the [pinned MCEG reader](../../../requirements.txt) with Python 3.12. Skip the first two lines if the environment already exists. A fresh installation requires network access.

```bash
python3.12 -m venv .venv-mceg
.venv-mceg/bin/python -m pip install -r mceg/requirements.txt
bash scripts/tic63082902/audit.sh
```

Expect `PENDING` for candidate exploration and `provisional` for `radius_interpretation`. Seven numerical assessments are `supported`. The `physical_radius_review` assessment remains `unknown` pending further observations. The audit verifies 155 selected files and 342 evidence references. Root coverage checks the adopted SLB5 and SLB6 analyses separately.

```bash
c=mceg/contracts/tic63082902_followup.yaml
.venv-mceg/bin/mceg check "$c" --root . --assessment physical_radius_review --require-handling
.venv-mceg/bin/mceg explain "$c" --root . --decision radius_interpretation
.venv-mceg/bin/mceg graph "$c" --root . > /tmp/tic63082902-graph.json
```

### Verify archived inputs and complete chains

```bash
bash scripts/tic63082902/audit.sh --objects
```

This step needs the local `results/trial-store/objects/sha256/` directory. It checks all 30 `mceg/products/tic63082902_<product>.json` records against stored objects without downloading data, sampling or rerendering figures.

## Observations and conventions

- [Gaia](https://gea.esac.esa.int/archive/) supplies DR4 epoch data and the DR3 XP mean spectrum. [MAST](https://mast.stsci.edu/) supplies TESScut, TESS-SPOC, QLP and GALEX. [IRSA](https://irsa.ipac.caltech.edu/) supplies 2MASS and ZTF. Timing corrections use TESS positions from [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/). Ground-based RVs come from [Motherway et al. (2026), Table 1](https://arxiv.org/html/2601.14378v2). We did not repeat the full SED or PHOEBE analysis.
- `scripts/tic63082902/fetch*.py` and `ephem.py` help retrieve public data. Archive responses and catalog releases can change. Use each trial's input hashes to identify the original files. Filter curves, CK04 primary spectra, [Warwick WD atmospheres](https://warwick.ac.uk/fac/sci/physics/research/astro/people/tremblay/modelgrids/), [Montréal tracks](https://www.astro.umontreal.ca/~bergeron/CoolingModels/) and [SVO Koester models](https://svo2.cab.inta-csic.es/theory/newov2/index.php?models=koester2) vary by trial.
- The PRF extraction uses a fixed position on a 9 × 9 pixel stamp with a background plane per exposure. The main windows span ±0.55 d around conjunction. Within ±0.14 d we require at least 60% coverage and gaps no larger than the greater of 0.04 d and 2.5 cadences. Each side needs at least ten points beyond 0.25 d. See the [sector settings](measurements/sectors.json) and [windows](geometry/windows.csv) for the sector 46 asteroid, short leading baseline in sector 72 and missing central data in special sector 1751.
- In `summary.csv`, `t_front` and `t_back` are the pulse and eclipse centers in BTJD = BJD(TDB) − 2457000. `t_geo` is the geometric reference epoch before light travel time. Masses `m1` and `m2` and radius `r1` use solar units. `rwd`, `einstein` and `r_model` quantities use Earth radii. `d_ppm` and `peak` use ppm. `p95` is a one-sided 95th percentile.
- In `geometry`, `G_fraction` is the WD fraction of Gaia G light. The TESS eclipse depth is a separate parameter. In `common` the two XP bands share one multiplier with a normal prior of width 0.03 on its natural logarithm. The far-UV constraint uses only GALEX GR6 obsID 5475 and adds 5% in quadrature. Two other observations have far-UV flag 256.
- GALEX, XP and TESS observed at different epochs. The `common` likelihood excludes the two-color inversion, ZTF, the published SED radius and the separately estimated eclipse depth. The `large` sensitivity test uses a Gaussian prior on the published radius without refitting the SED.

## Replay in isolated directories

The following commands require the local trial store. The analysis used Python 3.12.2. See `fit` and `pixel` in the [environment record](replication/recovery.json) for package versions. The pixel environment includes TESS_PRF 0.1.3. PDF and literature-table comparisons use Poppler. Set the interpreter paths before changing directories. These are the original host paths.

```bash
export FIT_PY="$PWD/.venv-nuts/bin/python"
export TESS_PIXEL_PY=/tmp/gaiatessslb-reorg-env/bin/python
box=$(mktemp -d)
```

[replay.py](../../../../scripts/tic63082902/replay.py) verifies the trial records and SHA-256 hashes, copies the requested files into a new directory and prints the recorded command. It refuses an existing destination. The [import supplement](../../../../scripts/tic63082902/imports.json) pins shared imports and package definitions absent from some early records. The `replication` trial verified this supplement while preserving the original starts.

### Recompute the three-page report

The `comparison` trial uses the `common` posterior and records 120 inputs including package definitions. Only the layout reference hash was recorded for the TIC 52869343 PDF. Replay does not require that PDF.

```bash
"$FIT_PY" scripts/tic63082902/replay.py comparison "$box/comparison"
(cd "$box/comparison" && NUMBA_NUM_THREADS=8 bash scripts/tic63082902/brief_report.sh)
"$FIT_PY" scripts/tic63082902/replay.py common "$box/da" --outputs
```

Find the results in `$box/comparison/results/followup/tic63082902/comparison/`. The evidence directory places `tic63082902_report.pdf` and its TeX source one level above the figures. In the [Figure 2 arrays](comparison/joint_da.npz), `lc` indexes percentile (2.5, 16, 50, 84, 97.5), component (net, lensing, occultation, eclipse) and time in that order. Flux is in ppm. Both `ph` and `hours` measure hours from the relevant conjunction. `vobs` is in km/s after removing instrument offsets. Gaia `adata` gives along-scan displacements in mas after removing linear astrometric terms. The model supplies the across-scan coordinate in the inset.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$FIT_PY" -m scripts.tic63082902.check_comparison > "$box/check.json"
```

The [independent check](comparison_review.json) reproduced all 23 output hashes including the PDF. All three recompiled pages matched pixel for pixel at 160 dpi. The check recovered 117 rounded table entries from the 16th, 50th and 84th percentiles of 39 quantities. An independent Kepler solver and light travel time calculation for both stars over 256 orbits reproduced the Figure 3 prediction within $3.24\times10^{-11}$ ppm. The check also solved the time-series design matrix including baselines and verified flux, model and errors in all 220 bins. It reuses the saved chains.

### Check earlier source versions

The [source review](source_review.json) compares six original and current hashes. The [original sources](trial_sources/) have a `.txt` suffix. The current `joint_plot.py` passes the shared-radius light fractions to the same predictor. The current `spectra.py` catches empty atmosphere grids. The other changes remove unused imports or rename indices. Five isolated replays matched 30 file hashes and every pixel of five PDFs at 160 dpi.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$FIT_PY" -m scripts.tic63082902.source_review > "$box/source_review.json"
```

### Redraw Figure 2 of the two-page set and retrieve samples

```bash
"$FIT_PY" scripts/tic63082902/replay.py joint "$box/joint"
(cd "$box/joint" && bash scripts/tic63082902/analysis.sh joint_plot)
"$FIT_PY" scripts/tic63082902/replay.py geometry "$box/posterior" --outputs
```

The plot goes to `$box/joint/results/followup/tic63082902/joint/`. The samples are `chains.npz` and `physical.npz` under `$box/posterior/results/followup/tic63082902/geometry/`. The last axis of `q` in `chains.npz` follows `keys` in the adjacent `model.json`. To rerun sampling, stage inputs in a fresh directory without `--outputs` and run the [recorded trial command](trials.csv).

### Verify extraction, Figures 1–3 and all 13 fits

```bash
"$FIT_PY" scripts/tic63082902/replay.py replication "$box/recovery"
(cd "$box/recovery" && bash scripts/tic63082902/run.sh replication)
```

The [fit checks](replication/fits.csv) cover 817 quantities, 16 chains per fit and 800,000 saved draws. Summary values matched exactly. The maximum relative mass-function error was below $2.6\times10^{-15}$. Across fits the maximum $\hat R$ was 1.0057 and minimum bulk and tail effective sample sizes were 2,944 and 1,680. These checks cover the sampled period mode.

We replayed extraction and Figures 1–3 in four separate directories. Of 31 files, 28 matched by SHA-256. Three PDFs had different timestamps and identical pixels at 160 dpi. This step runs no new MCMC.

### Rebuild the Japanese note and two-page figure set

```bash
"$FIT_PY" scripts/tic63082902/replay.py report "$box/note"
(cd "$box/note" && bash scripts/tic63082902/note.sh)
```

The build uses upLaTeX, dvipdfmx, HaranoAji and TeX Gyre fonts. The archived and rebuilt PDFs were compared across all eleven pages at 100 dpi. Both `note.tex` and `figures.tex` contain numerical results from this trial. Review those values before using a different posterior.

### Reproduce the matched-exposure comparison

```bash
"$FIT_PY" scripts/tic63082902/replay.py paired "$box/paired"
(cd "$box/paired" && NUMBA_NUM_THREADS=8 bash scripts/tic63082902/analysis.sh paired)
```

The eight outputs including the [comparison plot](paired/paired.pdf) matched by hash for numerical files and PNG and by rendering at 160 dpi for PDF. Radius quantiles use ordinary likelihood ratios. ArviZ 0.21.0 issued overflow warnings in an auxiliary Pareto shape calculation. A [check with stable normalization](../../../../scripts/tic63082902/check_paired.py) recovered the six shape parameters within $10^{-8}$. Quantiles from the weighted empirical distribution and interpolation differed by less than 0.00003 Earth radii.

```bash
cp scripts/tic63082902/check_paired.py "$box/paired/scripts/tic63082902/"
(cd "$box/paired" && NUMBA_NUM_THREADS=8 bash scripts/tic63082902/analysis.sh check_paired)
```

The `paired` trial followed the original figures and note. The PRF reference uses 19 windows. Both extractions share 18. The candidate inventory and contract include `check_paired.py`.
