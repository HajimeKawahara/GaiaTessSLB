TIC 272090787 - light-curve analysis for the self-lensing-binary Letter.  Run order (python -I <script>, from this folder).
All numbers in lc_results.json are produced by these scripts; nothing is edited by hand.

modules
  slb_common.py     paths, constants, loaders of QLP / TESS-SPOC / SPOC 2-min / own photometry files
  slb_data.py       series(sector, product): common time system, dilution-corrected relative flux, quality mask (SPOC + QLP flags)
  slb_model.py      lensing pulse (exact finite-source point lens with opaque disc, tabulated), occultation, orbit geometry
  slb_fit.py        local template fits, BIC order choice, window/segment rules, null scans
  slb_joint.py      joint likelihood (baselines marginalised analytically), priors, ensemble sampler, diagnostics, derived quantities

steps
  s01_download.py        TESScut 15x15 cutouts (S11, 34, 37, 66, 87, 90, 93) and SPOC 2-min light curves (S6, 11, 12)   -> cache/
  s02_limbdark.py        Claret (2017) TESS limb darkening (VizieR, CfA mirror)                                           -> ld_prior.json
  s03_ffi_phot.py        own FFI aperture photometry for the occultation sectors                                          -> phot/
  s04_dilution.py        scene-model dilution per sector and aperture, check against SPOC CROWDSAP, QLP normalisation     -> dilution.json
  s05_assemble.py        all products per epoch, empirical noise (null scans), primary product                            -> epoch_products.csv, lc_windows.csv, assemble.json
  s06_model_tests.py     model against closed forms and an image-plane integration of the lens equation                   -> model_tests.json
  s07_epoch_quality.py   quality metrics per epoch; sector-87 occultation epoch                                           -> epoch_quality.csv, s87_epoch.json
  s08_joint_fit.py       MCMC, five prior configurations (a_free, b_aRprior, b2_aRfixed, c_aR_gaiak, d_aR_rvk); about 30 min  -> joint_fit.json, chains_*.fits
  s09_systematics.py     MAP refits for other products / baselines / epoch selections                                     -> systematics.json, systematics_variants.csv
  s10_epochs.py          per-epoch mid-times, amplitudes, durations; timing analysis                                      -> epochs_table.csv, timing.json
  s11_significance.py    empirical null distributions and injections                                                      -> significance.json
  s12_diffimage.py       difference-image localisation of the occultation dip                                             -> diffimage.json
  s16_ingress.py         model-independent ingress limit; symmetry of the pulse                                           -> ingress.json
  s13_figures.py         paper figures and data-release tables                                                            -> fig_*.pdf/png, folded_*_binned.csv, detrended_points.csv
  s14_predictions.py     predicted mid-times 2026-11-15 .. 2028-12-31                                                     -> predictions.csv
  s15_results.py         collects everything                                                                              -> lc_results.json, tab_*.tex

  v01_independent_checks.py  independent checks: brute-force lens integration, box+quadratic amplitude, plain folded occultation -> verify_independent.json
                         (run before s15; s15 copies its summary into lc_results.json)

state on 15 Nov 2026, 20:00: everything above was rerun from s08 onwards (s09, s10, s11, s16, s13, s14, v01, s15) on the final chains.
changes made that evening
  - slb_common.py: final stellar/orbital values (M1 1.00+-0.04, R1 0.903+-0.014, f(M) 0.08997+-0.00075, R_WD 0.01256) and
    system_scale(): M2 = 0.617, a = 0.4250 AU, a/R1 = 101.24 +- 1.93 (was 99.56 +- 3.9), predicted K.  The *_PROV constants are
    kept only for the nominal templates of the local fits (s05, s07, s11, s12, s16), whose outputs were not remade.
  - slb_joint.py: light-travel term 1.67 min (was 1.48) and R_WD/R1 = 0.01391 (was 0.01381) from the final values.
  - s08/s09/d03: a/R1 prior from slb_common.scale(); s08: configuration d_aR_rvk added (FEROS e sin w prior), pool of 10.
  - s10/s13/s14: BJD columns of epochs_table.csv, detrended_points.csv, predictions.csv are written with fixed decimals
    (the %.8g / %.9g formats cut BJD to 0.1 / 0.01 d).
  - s13: label boxes and axis limits so that labels do not collide with data.
  - s15: light-travel text from the fit, verification block, changes_from_provisional, caveats, predicted K, d_aR_rvk entries.
  - old_1442/: the unconverged chains and joint_fit.json of 14:42 (K sampled, 7000 steps, provisional prior); not used.
logs: <script>.log.txt

diagnostics (not used for numbers): d01_quicklook.py, d02_s87.py, d03_quick_map.py, diag/*.png
read-only inputs outside this folder: QLP and TESS-SPOC light curves, own photometry of the 11 pulse sectors and their cutouts
(harden/refute_A_systematics), Gaia neighbour list; see slb_common.py.
