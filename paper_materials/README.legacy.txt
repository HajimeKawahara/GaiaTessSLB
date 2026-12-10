SLBs identified by GAIA/TESS

Figure directories
figures/ contains only the six image files included by sample701.tex.
old_figures/ retains unused images, alternate formats, and reproduction data.
The plotting scripts read their saved inputs from old_figures/; default runs
put manuscript PDFs in figures/ and auxiliary outputs in old_figures/.
Earlier provenance records retain paths and checksums from their recorded
versions; files no longer in figures/ are in old_figures/ under the same name.
The current Figure 5 is reproduced with python plot_age_comparison.py.
Its adopted Kento Masuda isochrone ages and BaSTI comparison inputs are
indexed by old_figures/age_comparison_data.json.
The earlier two-panel Figure 5 source and images are retained in old_figures/;
plot_wd_cooling_age.py now writes its archived cooling-curve panel there.

SLB6 orbital-phase display (Figure 3)
Section 3.1 and Figure 3 compare the fixed beaming and ellipsoidal predictions
with SAP over the full orbit, retaining primary and secondary events. The
122,346 ten-minute measurements in 40 sectors are folded into 220 equal phase
bins, with the primary pulse at phase zero. Per-sector linear baselines use
all retained phases. Pulse and eclipse signals remain in the residuals.
Regenerate the adopted title-free figure without refitting:
  python plot_phasecurve_results.py
Requires NumPy and Matplotlib. Use --outdir NEW_DIRECTORY for a separate copy.
The current saved fold, input hashes, display choices and renderer receipt are:
  old_figures/tic382044802_phasecurve_full_phase_fold.csv
  old_figures/tic382044802_phasecurve_full_phase_data.json
  old_figures/tic382044802_phasecurve_full_phase_provenance.json
The intrinsic component curves are unchanged. Earlier masked-phase products
remain in old_figures/ with their original provenance and validation scope.

TIC 382044802 / SLB6 joint fit
The System Parameters section and Table 1 compare WD+MS and NS+MS fits to
the same primary-only TESS + Gaia epoch RV + Gaia epoch astrometry data.
Figure 2 and the SLB6 mass plotted in Figure 4 use the WD+MS fit.
The thin primary curves separate lensing and WD transit. Secondary data are
excluded, and the new figure has no titles.
Figure 2 retains AL data and model marks without connecting predictions.
The larger sky-orbit inset shows all 77 transits as short across-scan loci,
with dotted AL residuals and gray AL +/-1 sigma bars (Torres 2007, Fig. 2).
Across-scan positions use the model; these are not independent 2D measurements.
Figure 4 shows TIC 382044802 as SLB6 (red outline; SLB5 blue), with White
dwarf mass on the x axis and Stellar companion mass on the colour bar.
Both plotted masses use the WD+MS fits including primary and secondary photometry.

Manuscript source: sample701.tex
Compiled manuscript: sample701.pdf (rebuilt with the SLB6 phase-curve check)
Build: latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build sample701.tex

Analysis repository: https://github.com/HajimeKawahara/GaiaTessSLB
Analysis commit: 970e8d815fa9dbe64630c1811595e410807572f4
Figure update commit: f76001a3c6e7ae2e456a3e4e626d497fd796f3fb
Reproduce from that repository:
  JAX_PLATFORMS=cpu .venv-nuts/bin/python plot_slc6_orbit_inset.py
  bash scripts/figures/run_results.sh figure4 --outdir results/figure4_check
Figure inputs, output checksums, posterior identity and sampling diagnostics
are recorded in joint_fit_provenance.json,
old_figures/tic382044802_joint_fit_orbit_inset.json, and
old_figures/period_mass_provenance.json.

Table 1 NS+MS update
Analysis commit: 703ed5745ffa9505d5140b3bcc70da76104f4704
NS limit: zero geometric shadow and zero companion TESS/G flux; same selected
data, primary mass/radius priors, shared orbit and noise model. Companion mass
is free over 0.400001--3 solar masses, with no NS population or EOS prior.
The NS radius is not inferred and is shown as an ellipsis in Table 1.
The four A100 NUTS chains retain 3250 draws each after 1000 warm-up iterations:
zero divergences/depth limits, maximum R-hat 1.00561, minimum bulk/tail ESS
1089/470. The original WD values are preserved; both columns use M2 and R2
for the compact object. The table data and source hashes are in
tables/tic382044802_wd_ns_parameters.csv and
tables/tic382044802_wd_ns_provenance.json.
The table/PDF checks are in tables/tic382044802_wd_ns_validation.json.

SLB5 epoch-data update (2026-12-08)
Table 1 adds TIC 272090787 / SLB5 at the right of the two SLB6 model columns.
Catalogue G/T magnitudes and approximate primary classes are listed separately
from joint-fit quantities. Distances are posterior inverse parallaxes. SLB6
temperatures and secondary depth are blank; its original nine WD/NS entries
are preserved exactly. All WD radii remain conditional on the cooling model.
Figure 3 has four main columns: pulse, secondary, epoch astrometry, and RV,
with residual subpanels, no titles, and thin primary pulse/shadow components.
Quadratic baselines are removed, but no correlated-noise realization is removed.
The previous period-mass diagram is Figure 4; only its SLB5 point is updated.
The other 3452 comparison rows, including SLB6, remain unchanged.
Reproduce in GaiaTessSLB: slb5_manuscript.py, then slb5_document.py.
New data provenance: tables/joint_system_parameters.json and
old_figures/tic272090787_joint_fit_pulsedip_epochs.json.

SLB5 Figure 3 sky-orbit inset (2026-12-08)
The astrometry column now includes the same sky-orbit display used in Figure 2.
All 74 transits appear as one-dimensional AL constraints, with AL error bars
and residuals anchored to the model in the unmeasured across-scan direction.
East and North use equal scales; east is left and north is up. The inset and
its labels occupy reserved space above all main-panel points and intervals.
The original fitted data, model curves, intervals, and Table 1 are unchanged.
Reproduce in GaiaTessSLB: JAX_PLATFORMS=cpu .venv-nuts/bin/python slb5_orbit_inset.py
Sky coordinates and measurement constraints are saved with the figure files.
