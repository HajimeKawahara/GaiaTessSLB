# SLB5/SLB6 manuscript materials (arXiv:2612.16695)

Supporting code and saved products for [arXiv:2612.16695](https://arxiv.org/abs/2612.16695).
The manuscript checkout keeps the TeX source, bibliography, AASTeX files,
ORCID icon, six included figure PDFs, and compiled manuscript PDF at its root.
Figure 2 places SLB5 above SLB6. Table 1 is written directly in `sample701.tex`,
with SLB5 then SLB6, cooling ages and noise terms; it does not input `tables/`.

- `plot_*.py`: saved-result renderers moved from the manuscript repository.
- `tabulate_noise_parameters.py`: Table 1 noise and calibration summaries.
- `tables/`: retained numerical tables, provenance and validation receipts,
  including historical WD/NS comparisons.
- `old_figures/`: saved plot inputs, alternate images and historical products.
  These were recovered from manuscript commit `1100e13`, before their deletion
  from Overleaf in `d50383c`; they remain outside the submission checkout.
- `joint_fit_provenance.json`, `search_sample_provenance.json`: adopted-product
  and completed-search records.
- `README.legacy.txt`: the previous manuscript README, preserved as history.
  Its older figure numbers, table columns and commands are not current guidance.
- `template/`: unused AASTeX template artwork.
- `migration.json`: source commits, path mapping and SHA-256 hashes.

## Regenerate saved figures and noise rows

Run from the GaiaTessSLB root with NumPy, Matplotlib and Astropy installed:

```bash
python paper_materials/plot_phasecurve_results.py
python paper_materials/plot_age_comparison.py
python paper_materials/plot_period_mass.py
python paper_materials/plot_wd_cooling_age.py
python paper_materials/tabulate_noise_parameters.py --check-manuscript \
  --manuscript ../doc_SLB6/sample701.tex
```

The first three commands reproduce Figures 3 (full-phase SAP display),
4 (cooling and isochrone ages) and 5 (WD mass–period comparison), respectively.
Figure 3 uses 122,346 SAP points including the primary/secondary events; the
100,536-point masked phase check remains a supplemental validation product.
Figure 5 includes all five Yamaguchi et al. (2024) ultramassive-WD systems.
The fourth command renders the archived temperature–cooling-age panel.
Outputs go to ignored `generated/` (noise summaries to `generated/tables/`);
`--outdir PATH` selects another output directory. Regeneration does not update
the manuscript figures automatically. The noise script reads the retained
posterior files under this analysis checkout; `--analysis-root PATH` can select
another checkout. Its manuscript check accepts both marked additions and the
accepted text with the same table cells.

`plot_pixel_results.py` is a historical SLB5 diagnostic, not the current
manuscript Figure 1 renderer. It requires `--report-root PATH` containing
`evidence/prf_assessment.json` and `evidence/secondary_assessment.json` and writes
its diagnostic and TeX tables there. Those report inputs are not supplied by
this directory; the script is retained for historical use.

Historical JSON records retain their recorded paths and hashes. Relative
`old_figures/` and `tables/` references now resolve within this directory.
References to older analysis layouts or manuscript commits describe the
recorded version; they are not rewritten as new validation claims.
