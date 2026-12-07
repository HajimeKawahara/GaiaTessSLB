TIC 272090787, A SELF-LENSING WHITE-DWARF BINARY: REPRODUCTION ARCHIVE
======================================================================

Version 1.0, prepared 2026-11-24.  Zenodo: https://doi.org/10.5281/zenodo.24505735

Paper   "A Self-lensing White Dwarf 123 pc Away: TESS Pulses and Occultations in the Gaia Astrometric Binary TIC 272090787"
        G. Aryg, prepared for The Astrophysical Journal.
Cite    Aryg, G. 2026, Reproduction archive of "A Self-lensing White Dwarf 123 pc Away" (TIC 272090787), version 1.0,
        Zenodo, doi:10.5281/zenodo.24505735
Object  TIC 272090787 = CPD-76 472 = Gaia DR3 5213080743808714112 (G = 10.5, 123 pc; orbital period 79.6 d).

1. WHAT THIS ARCHIVE IS
-----------------------
The analysis code of the paper with its logs, the result files from which the numbers of the paper are taken, the
re-calibrated FEROS spectra with the per-segment radial velocities, the posterior samples of the adopted solution, the
light-curve chains, the table of predicted event times, the detrended TESS photometry and the seven figure files.
The public archive data on which the analysis rests (TESS, ESO/FEROS, Gaia, catalogues, model grids) are NOT included;
inputs/ identifies them (file by file for the target; by rule for the light curves of the search) and says where they
come from.

Contents: 562 files, 201,761,859 bytes (201.8 MB), listed with sizes and SHA-256 in MANIFEST.txt.
    code/       281 files   scripts, their logs, small hand-made text inputs
    products/   267 files   result files, spectra, samples, chains, figures
    inputs/       4 files   manifest of the public input data
    tools/        5 files   helper scripts of this archive (work tree, checks, exports)

2. LAYOUT
---------
code/slb_paper/<stage>/ and products/slb_paper/<stage>/ are two halves of one folder of the original project: the scripts
and logs are under code/, the files those scripts wrote are under products/, with the same relative paths.
tools/make_worktree.py puts the two halves together again (Section 5).

  stage (folder)             subject
  gaia_tess/                 search of Gaia DR3 astrometric binaries in TESS (Section 2 of the paper); vet2000/ = the run
                             on the 2000 best-ranked systems and the vetting of its candidates; verify/ = independent checks
  slb_paper/lightcurve/      TESS photometry, light-curve model, joint fit, single epochs, significance, figures 1 and 2
  slb_paper/lightcurve_v2/   robustness of the occultation depth (sector 87, sector 11, leave-one-out, concordance)
  slb_paper/check/           independent re-measurements (first principles, QLP fluxes) and consistency checks
  slb_paper/spectra/         FEROS: wavelength re-calibration, radial velocities, co-added spectrum, stellar parameters
  slb_paper/spectra/validation/  the same procedure applied to velocity standards and comparison stars
  slb_paper/star_wd/         primary star (temperature, radius, mass, rotation), white dwarf, figures 4 and 5
  slb_paper/joint_v4/        adopted solution: dynamical and lensing mass, comparison with the Gaia orbit, figure 3
  slb_paper/joint/           only j00_common.py, j01_wdgrid.py and wd_grid.fits, which joint_v4 imports and reads
  slb_paper/apj_data/        construction and checks of the data behind Figure 1
  slb_paper/yam26/           comparison with the velocities and parameters of Yamaguchi et al. (2026) for the same spectra
  upstream/                  pieces of earlier project folders on which the above depend: aperture photometry of the pulse
                             sectors and difference images of the pulse (harden/refute_A_systematics), the conjunction
                             n = -1 in sector 3 (harden/extend_followup_coverage), the Gaia DR3 rows of the target and
                             the Monte Carlo of its Gaia orbit (harden/refute_A_orbit), download of the Gaia orbit table
  products/data_behind_figures/  detrended photometry of the 18 events (AAS machine-readable table), table of epochs,
                             the three radial velocities, with their ReadMe
  products/feros_recalibrated/   re-calibrated spectra of the three epochs and velocity tables (Section 4.1 below)
  products/figures/          the seven figure files of the paper (f1a, f1b, f2, f3a, f3b, f4, f5)
  tools/                     make_worktree.py and verify.py (Section 5); export_feros_spectra.py and
                             make_inputs_manifest.py are the scripts that wrote products/feros_recalibrated/ and the two
                             CSV tables of inputs/ on the original machine (they need the archive data; kept as a record)

3. MAP FROM THE PAPER TO SCRIPTS AND PRODUCTS
---------------------------------------------
Paths are relative to code/ (scripts) and products/ (files); "sp/" stands for slb_paper/.  The section numbers are those
of the manuscript of 2026-11-24.

Section 2.1  Gaia orbits and TESS light curves (the search)
    gaia_tess/s01_select.py (pool), s02_fetch_corr.py, s03_rank.py (ranking with the full covariance), s04_tic.py,
    s05_download.py, s06_search.py (matched filter), s07_vet.py, s10_audit.py, s12_stack.py (stack over the ephemerides);
    vet2000/a1_summary.py, a3_triage.py, b1_epochs.py, c1_fetch.py, d1_stack_null.py, e1_pixels.py, h1_spoc.py
    (summary, triage, pixel and null tests of the candidates)
    -> code/gaia_tess/logs/s01_select_full.log (169,227 orbits; 24,315 on TESS detectors), products/gaia_tess/cache/
       dr3_summary.json (8894 ranked), vet2000/summary.json (2000 targets, 16,616 light curves of 1968 stars, stack
       S/N 16.7), candidates_summary.json (186 candidates on 148 stars), triage_summary.json, verdicts_summary.json
       (counts of the triage and of the inspection), stack_null_272090787_A.json (40 scrambled stacks, largest 10.5).
    Results on the other stars of the search are not in this archive (Section 6).
Section 2.2  TIC 272090787;  Section 3.1  Data and reduction;  Table 1
    upstream/harden/refute_A_systematics/s01_download_cutouts.py, s02_photometry.py (aperture photometry, pulse sectors);
    sp/lightcurve/s01_download.py, s03_ffi_phot.py (occultation sectors), s04_dilution.py, s05_assemble.py,
    s07_epoch_quality.py, s10_epochs.py
    -> sp/lightcurve/dilution.json, epoch_products.csv, assemble.json, epoch_quality.csv, epochs_table.csv (Table 1),
       tab_epochs.tex; conjunction n = -1: upstream/harden/extend_followup_coverage/epoch_coverage.csv, data/s3_nm1_*
Section 3.2  Light-curve model and the pulse
    sp/lightcurve/slb_model.py, slb_joint.py, s02_limbdark.py, s06_model_tests.py, s08_joint_fit.py, s15_results.py
    -> sp/lightcurve/joint_fit.json, lc_results.json ("adopted": pulse height, duration, ephemeris), ld_prior.json,
       model_tests.json, chains_*.fits
    sp/check/c05_beaming_ellipsoidal.py -> c05_beaming_ellipsoidal.json (size of the neglected Doppler beaming and
       ellipsoidal variation; baseline orders of the 17 fitted epochs)
Section 3.3  The occultation
    sp/lightcurve_v2/t1_s87.py ... t6_final.py -> sp/lightcurve_v2/results_v2.json (adopted depth and its error budget,
    sector 87, leave-one-out, concordance of the six depths), t1..t5 json files
Section 3.4  Tests of the signal
    sp/lightcurve/s11_significance.py -> significance.json (S/N, null combinations); v01_independent_checks.py ->
    verify_independent.json (box fit of the TESS-SPOC light curves); sp/check/c03_qlp_remeasure.py ->
    c03_qlp_remeasure.json (QLP fluxes); sp/lightcurve/s12_diffimage.py -> diffimage.json and sp/lightcurve_v2/
    t5_diffimage.json (occultation); upstream/harden/refute_A_systematics/s04_diffimage.py -> test3_*.json (pulse);
    sp/lightcurve/s10_epochs.py -> timing.json (linear ephemeris, period derivative)
Section 3.5  Systematic errors
    sp/lightcurve/s09_systematics.py -> systematics.json, systematics_variants.csv; s16_ingress.py -> ingress.json
Section 4.1  FEROS spectra and wavelength re-calibration
    sp/spectra/s00_headers.py, s03_times_barycorr.py, s06_rv.py, s08_wavemap.py (fault of the archive wavelengths),
    s09_fetch_eso_ancillary.py, s11_dispersion.py, s11b_dispersion_refine.py (dispersion relation of 2024-03-30),
    s12_lamp_drift.py (drift of the lamp fibre), wavecal.py (re-calibrated wavelengths), s14_rv_orders.py (segments),
    s16_rv_final.py (the three velocities), s28_results.py
    -> sp/spectra/spec_results.json, header_summary.json, data/dispersion_recovered.npz, lamp_drift.npz, epochs.json,
       rv_segments*.csv, rv_final.json; products/feros_recalibrated/
Section 4.2  Tests on velocity standards
    sp/spectra/validation/v01 ... v13 (run order in its 00_README.txt)
    -> sp/spectra/validation/validation_results.json, out/standards.json, out/measure_<frame>.json (segment velocities
       of every frame), out/binaries.json, out/telluric_local_drift.json, out/archive_solution.json;
       products/feros_recalibrated/rv_standards.csv
Section 4.3  Radial velocities and orbit;  Figure 3, left
    sp/joint_v4/v00_lib.py, v02_solve.py (items 1, 2), v07_fig_rv.py; sp/spectra/validation/v12_final_orbit.py;
    upstream/harden/refute_A_orbit/fetch_gaia.py, orbit_mc.py (Gaia orbit and its Monte Carlo, drawn in the figure)
    -> sp/joint_v4/v02_results.json, v07_fig_rv.json, fig_rv_orbit.pdf; sp/spectra/validation/out/final_orbit.json;
       upstream/harden/refute_A_orbit/data/orbit_mc_summary.json
    sp/yam26/y01_compare.py (velocities of Yamaguchi et al. 2026 for the same spectra, K1 from them; their parameters
    and abundances quoted in Section 4.4), y02_convention.py -> sp/yam26/y01_compare.json, y01_compare.log.txt
Section 4.4  Spectroscopic parameters
    sp/spectra/s18_lsf_lamp.py, s19_coadd.py, s20_params.py, s26_params_final.py, s21_vsini.py, s27_vsini_final.py,
    s23_lines.py (Li, Ba, Y), s24_activity.py, s24b_balmer_emission.py, s25_second_lines.py, s28_results.py
    -> sp/spectra/spec_results.json, data/coadd_rest.fits, data/params_final.json, vsini.json, lines.json,
       activity.json, second_lines.json
Section 5.1  Temperature, luminosity, radius;  Figure 4
    sp/star_wd/s02_primary.py, s03_nad_extinction.py, s10_figures.py, s11_collect.py
    -> sp/star_wd/star_wd_results.json, data/primary.json, nad_extinction.json, primary_sed_composite_dereddened.csv,
       fig/fig_sed_wd.pdf
Section 5.2  Mass
    sp/star_wd/s04_mass_age.py, s12_solar_feh.py; sp/joint_v4/v09_gaia_m1.py
    -> sp/star_wd/data/mass_age.json, solar_feh_mass.json; sp/joint_v4/v09_gaia_m1.json, v09_macros.tex
Section 5.3  Rotation;  Figure 5
    sp/star_wd/s05_rotation.py -> sp/star_wd/data/rotation.json, fig/fig_rotation.pdf
Section 6    Mass of the white dwarf from dynamics and from lensing;  Table 2;  Figure 3, right
    sp/joint_v4/v02_solve.py, v03_supplement.py, v05_figure.py, v06_numbers.py, v08_macros.py, v09_gaia_m1.py
    -> sp/joint_v4/v02_results.json (configuration C_broad = adopted), v03_supplement.json, v02_samples_C_broad.npz,
       v08_macros.tex and v09_macros.tex (every number of the solution that the manuscript prints is one of these
       macros), fig_mass_comparison.pdf.  Table 2 also takes values from sp/lightcurve/lc_results.json,
       sp/lightcurve_v2/results_v2.json, sp/star_wd/star_wd_results.json and sp/spectra/spec_results.json.
Section 7    The white dwarf
    sp/star_wd/s06_wd.py, s11_collect.py -> sp/star_wd/data/wd.json, wd_spectrum_*_earth_dereddened.csv
Section 8    Discussion
    sp/star_wd/s09_context.py -> data/context.json (known self-lensing binaries); s04_mass_age.py -> mass_age.json
    (progenitor); s08_gyro.py -> gyro.json; sp/lightcurve/s14_predictions.py -> predictions.csv (predicted mid-times
    of pulses and occultations to the end of 2028)
Figures (products/figures/<file> = file of the manuscript, made by the script named with the environment variable
    SLB_STYLE=apj, which sets labels and sizes for ApJ; the output listed is the default run of the same script, with
    the same data)
    f1a.pdf  Figure 1, left   sp/lightcurve/s13_figures.py    -> sp/lightcurve/fig_folded.pdf
    f1b.pdf  Figure 1, right  sp/lightcurve/s13_figures.py    -> sp/lightcurve/fig_occ_omc.pdf
    f2.pdf   Figure 2         sp/lightcurve/s13_figures.py    -> sp/lightcurve/fig_pulse_gallery.pdf
    f3a.pdf  Figure 3, left   sp/joint_v4/v07_fig_rv.py       -> sp/joint_v4/fig_rv_orbit.pdf
    f3b.pdf  Figure 3, right  sp/joint_v4/v05_figure.py       -> sp/joint_v4/fig_mass_comparison.pdf
    f4.pdf   Figure 4         sp/star_wd/s10_figures.py       -> sp/star_wd/fig/fig_sed_wd.pdf
    f5.pdf   Figure 5         sp/star_wd/s05_rotation.py      -> sp/star_wd/fig/fig_rotation.pdf
Data behind Figure 1
    sp/apj_data/a1_build_photometry.py, a2_build_epochs_rv.py, a3_checks.py -> products/data_behind_figures/

4. FORMATS OF THE MAIN PRODUCTS
-------------------------------
4.1 products/feros_recalibrated/   (written by tools/export_feros_spectra.py from the analysis; log beside it)
  feros_recal_epoch1.fits, _epoch2, _epoch3   one file per FEROS spectrum (2023-12-12, 2024-01-28, 2024-03-30).
      The analysis does not store the re-calibrated spectra: spectra/wavecal.py builds them from the pipeline's
      flat-fielded extracted orders (ESO ancillary archives), the dispersion relation of 2024-03-30 and the lamp drift.
      The export calls wavecal.order() for all 39 orders.  Image extensions, each 39 orders x 4096 pixels:
        WAVE      re-calibrated wavelength [Angstrom, air, observatory frame; not barycentric]; NaN in orders 0, 2, 4,
                  for which no reference dispersion relation was recovered (bluest orders, not used)
        FLUX      flat-fielded optimally extracted flux of the object fibre [pipeline counts, relative units]
        ERR       1-sigma error from the extracted counts (photon and read noise); NaN = pixel not usable
        WAVE_DRS  output of wavecal.wave_drs(): the dispersion relation the pipeline used that night, as recovered
                  from the pipeline's own products; includes the pipeline's barycentric shift; for comparison only
        DRIFT_PX  model of the lamp-fibre drift relative to 2024-03-30 [pixel]
      Table extension ORDERS (one row per order): wavelength range, valid pixels, median S/N, flags.  The primary header
      gives the ESO identifiers, times (BJDTDB = mid-exposure, BJD_TDB), barycentric corrections and the velocity.
      Orders 9-30 (411-696 nm) enter the velocities.
      The FLUX extension is the flux extracted by the ESO FEROS pipeline, unchanged: it is the pipeline file named in
      the header keyword DRSFF, from the ancillary archive of each spectrum.  The headers are new and carry selected ESO
      keywords (archive file name, programme); the headers of the pipeline files are not included.  The complete headers
      of the three archive spectra (Phase 3 products) are in products/slb_paper/spectra/headers_dump.txt, and
      inputs/feros_archive_files.csv names the archive files.  The HISTORY cards and the header of rv_segments_target.csv
      name the export script as z10_export_spectra.py, its name in the original project (make_inputs_manifest.py was
      z20_inputs_manifest.py; z30_build.py, named in its text, assembled this archive and is not included).
  rv_segments_target.csv   velocity and error of every 512-pixel segment of every order at the three epochs, with flags
      for the segments that enter the adopted means (109 segments for epoch 3; 106 and 104 for the differences).
  rv_epochs_target.csv     the three velocities of the paper (66.579, 27.947, 49.224 km/s) with errors.
  rv_standards.csv         velocities of the standards tau Cet and HD 72673 (16 frames, ten nights).
  Segment velocities for other templates: products/slb_paper/spectra/data/rv_segments_t*.csv.  Co-added spectrum in the
  stellar rest frame: products/slb_paper/spectra/data/coadd_rest.fits (columns wave_air, flux, err, n, telluric, ...).
4.2 products/slb_paper/joint_v4/v02_samples_C_broad.npz   weighted posterior samples of the adopted solution (NumPy npz;
  float arrays; the weight of each group is the array ending in _w).  Groups:
    D_  600,000 draws, velocities + TESS ephemeris + M1: M1, M2 (dynamical mass), K1 [km/s], fm (mass function), esw,
        ecw, a1sini [au], a [au], gamF (systemic velocity), P [d], e
    L_  192,000 samples of the light-curve chain, lensing route: ML (lensing mass), M1, R1, K (pulse amplitude as a
        fraction, not in ppm), aR (a/R1), b, esw, rwd [Rsun], a [au]
    F_  lens-mass scale s and white-dwarf radius from the amplitude (weights F_w_s, F_w_r, F_w0)
    C0_ combined solution without the Gaia orbit, C1_ with it: M1, M2, R1, K1, fm, K, aR, b, esw, ecw, |cos i| or
        cos i, a, RE, rwd, teff, a1sini, ...
  Masses in Msun, radii in Rsun.  Quantiles must be taken with the weights (see v09_gaia_m1.py for an example).
4.3 products/slb_paper/lightcurve/chains_<config>.fits   posterior samples of the joint light-curve fit (192,000 rows:
  T_ref [BJD_TDB - 2457000 at the reference epoch], P [d], H_ppm (pulse height), u1, u2, G (a/R1, or chord duration in
  hours for a_free), b, D_ppm (occultation depth), ecosw, esinw, lnp).  Configurations (s08_joint_fit.py):
    a_free      photometry only; source of the pulse height, duration, depth and ephemeris quoted in the paper
    b_aRprior   prior on a/R1; its best fit is the model drawn in Figures 1 and 2 and the template of Table 1;
                source of predictions.csv
    c_aR_gaiak  priors on a/R1 and e sin w; the chain re-weighted in joint_v4 (the priors are divided out there)
    b2_aRfixed, d_aR_rvk   variants
4.4 products/slb_paper/lightcurve/predictions.csv   predicted mid-times (BJD_TDB, UTC at the barycentre and at the
  geocentre) and 1-sigma errors of all pulses and occultations from 2026-11-15 to 2028-12-31.
4.5 products/data_behind_figures/   see its ReadMe.txt.

5. HOW TO RUN
-------------
Interpreter and packages with which every result was produced: Python 3.12.2;
    numpy 2.3.3, scipy 1.16.2, astropy 8.0.1, matplotlib 3.10.7, pandas 2.2.2, requests 2.32.5,
    astroquery 0.4.11, pyvo 1.9.1, wotan 2.1, tess-point 0.9.5.post1, nsstools 0.1.12
(requirements.txt; nsstools only for gaia_tess/test_orbits.py; wotan only for one baseline variant).  The sampler, the
lens model, the aperture photometry and the velocity code were written for this work and are in these folders.
Each script is run from its own folder as   python -I <script>.py   (-I: isolated mode).  Run orders:
code/slb_paper/lightcurve/00_README.txt, spectra/validation/00_README.txt, apj_data/00_README.txt; in the other folders
the scripts run in the order of their names (s00, s01, ...; t1 ... t6; v02, v03, v05 ... v09; gaia_tess s01 ... s12,
then vet2000 a1 ... h1; see Section 6 for the pieces of the search that are not included).
Random seeds are fixed in the scripts.

The scripts expect the folder layout of the original project, and some modules hold its absolute root
/PROJECT_ROOT (lightcurve/slb_common.py, lightcurve_v2/v2_common.py, spectra/common.py, joint/j00_common.py,
apj_data/apj_common.py and a few others).  To rerun something:
    python tools/make_worktree.py WORK        builds WORK/discovery/... with code and products side by side and
                                              rewrites the root in the copied scripts
    cd WORK/discovery/slb_paper/joint_v4 && python -I v08_macros.py
    python tools/verify.py                    checks MANIFEST.txt, reruns four scripts from the archive alone
                                              (v08_macros.py, s16_rv_final.py, v09_gaia_m1.py, s14_predictions.py),
                                              recomputes the weighted means of epochs_table.csv, and compares the
                                              results with the stored files
These four scripts need no archive data and were tested in this way.  Other scripts that only collect stored results
should run likewise but were not tested.  All other stages read public archive data, which must
first be downloaded into the cache folders by the fetch scripts
(lightcurve/s01_download.py, s02_limbdark.py; upstream/harden/refute_A_systematics/s01_download_cutouts.py; spectra/
s02_fetch_phoenix.py, s02b_fetch_phoenix_red.py, s05_fetch_skycalc.py, s09_fetch_eso_ancillary.py; spectra/validation/
v01 ... v03; star_wd/s00_fetch.py; gaia_tess/s02_fetch_corr.py, s04_tic.py, s05_download.py; upstream/
fetch_nss_chunks.py, harden/refute_A_orbit/fetch_gaia.py) or by hand as listed in inputs/INPUTS.txt.

6. WHAT IS NOT INCLUDED, AND WHERE TO GET IT
--------------------------------------------
- All public archive data and third-party files: TESS light curves, target pixel files and full-frame-image cutouts
  (MAST), FEROS spectra and pipeline products (ESO archive), Gaia DR3 tables, VizieR tables, PHOENIX spectra, MIST tracks
  (also the compact copy star_wd/data/mist_tracks_compact.npz), white-dwarf cooling sequences and model spectra, filter
  curves, the sky model, the solar atlas, cached papers.  See inputs/INPUTS.txt, inputs/tess_products.csv and
  inputs/feros_archive_files.csv.  The online tables of Yamaguchi et al. (2026), read by yam26/y01_compare.py, are the
  supplementary data of the Corrigendum (PASP 138, 079201, doi 10.1088/1538-3873/ae862b) to that paper.
- The containers of the aperture photometry (lightcurve/phot/phot_s*.fits and the same for the pulse sectors): they embed
  the cutout pixels.  They are rebuilt by s03_ffi_phot.py and upstream/.../s02_photometry.py from the cutouts.  The
  detrended photometry of all 18 events is in products/data_behind_figures/ and lightcurve/detrended_points.csv.
- Results of the search on stars other than TIC 272090787.  The search and its sensitivity are to be described in a
  separate paper, and no file of this archive gives a result of the search for another star (the comparison stars of
  the FEROS validation, targets of ESO programme 112.2650.001, appear only in that role).  Left out: the tables that list all
  targets and candidates (ranking, events, stacks, injections, candidates.csv, triage.csv, triage_epochs.csv,
  verdicts.csv); the figures that show other stars; and the files of gaia_tess/ that name another star, namely
  logs/final_s11.log, vet2000/a2_candidates.py, f1_verdicts.py, g1_commonmode.py, fetch.txt, the two null_*.txt logs of
  another star, and the per-star result files of vet2000/ (pixel checks, stacks and null tests of rejected candidates).
  Five JSON files are copies from which the entries that identify other stars were removed; they are otherwise unchanged:
  code/gaia_tess/manual_vetting.json, products/gaia_tess/cache/dr3_summary.json (key yield_top20_pany emptied) and
  products/gaia_tess/vet2000/triage_summary.json, verdicts_summary.json, nostack_check.json; each says so in its key
  "_removed_for_public_archive".  The counts quoted in Section 2.1 of the paper are in the files listed in Section 3.
  What follows from this for the files that remain: vet2000/a3_triage.py, b1_epochs.py and h1_spoc.py read
  candidates.csv or triage_epochs.csv and cannot be rerun from this archive; candidates_summary.json was written by
  a2_candidates.py and verdicts_summary.json by f1_verdicts.py.  The counts in triage_summary.json and
  verdicts_summary.json include the removed entries (one candidate on another star passed the automatic triage and was
  rejected on inspection).  The statement of Section 2.1 that a pulse smaller than 800 ppm cannot be excluded for one
  rejected star rests on per-star results that are not included.
- Other upstream material of the project (first-look analyses under harden/), except the pieces under upstream/.  Three
  inputs read from there are archive data: the Gaia DR3 nss_two_body_orbit row of the target
  (harden/refute_A_orbit/data/nss_two_body_orbit.csv, read by joint/j00_common.py; fetched by fetch_gaia.py; the row is
  also printed in the log code/slb_paper/spectra/validation/out/v02_query_catalogues.log.txt), the three
  archive spectra (harden/priorart_A_catalogues/cache/feros/) and the SPOC and TESS-SPOC light curves
  (harden/extend_followup_coverage/dl/mast/).  The 400,000 Monte-Carlo draws of the Gaia orbit (mc_draws.fits, 38 MB),
  read by joint_v4/v07_fig_rv.py for the band of Figure 3, are rebuilt by orbit_mc.py from that row (fixed seed).
- Earlier versions of the solution (joint/, joint_v2/, joint_v3/), the samples of the configuration with the formal M1
  error (v02_samples_C_formal.npz), a superseded run of the light-curve chains, superseded versions of the star and
  white-dwarf results (star_wd_results_v1..v3.json, data/wd_v1..v3*.json, fig_sed_wd_v1, _v2), working notes, and
  the manuscript sources (the manuscript goes to the journal).

7. UNITS AND CONVENTIONS
------------------------
Times: BJD_TDB at mid-cadence or mid-exposure; "BTJD" = BJD_TDB - 2457000.  Pulse ephemeris of the paper:
T_n = BJD_TDB 2458488.7591 + 79.60302 n; occultations have half-integral n.  Orbital phase is counted from mid-pulse
(companion in front of the star).
Fluxes: relative flux in parts per million (ppm) of the flux of the target alone (corrected for the light of neighbours
in the aperture); positive = brighter.  For a pulse, "amplitude" is the parameter K = (2 R_E^2 - R_WD^2)/R_1^2 and
"height" (H, peak) is the model value at mid-pulse, which is larger than K by the limb-darkening factor of the chord.
Velocities: km/s, barycentric, on the scale of the synthetic template (PHOENIX, Teff 5600 K, log g 4.5, [M/H] 0.0);
"topo" = observatory frame.  The adopted velocities are those WITHOUT the telluric zero-point correction (key
rv_without_telluric_correction in spec_results.json, rv_bary_no_telluric_corr in rv_final.json).  Wavelengths in
Angstrom, in air.  omega is the argument of periastron of the visible star; e cos w and e sin w follow from it.
Masses in solar masses, radii in solar radii (IAU 2015 nominal values), separations in au, angles in degrees unless a
key says otherwise.  Errors are 68 per cent intervals; "minus"/"plus" are the distances from the median to the 15.9 and
84.1 per cent quantiles.  JSON keys carry units in their names (_ppm, _kms, _min, _h, _d) where they are not obvious.
Some result files were written for an earlier Letter version of the paper; table and section labels inside them (for
example "Table D.2") refer to that version.  The numbers are the same.
In all text files of this archive (scripts, logs, result files) the absolute path of the project folder on the machine
on which the analysis was run is written as /PROJECT_ROOT; nothing else in the logs was changed.  tools/make_worktree.py
replaces /PROJECT_ROOT in the scripts by the path of the work tree.  Some logs name the Python installation of that
machine (/Users/user/miniconda3).

8. INTEGRITY
------------
MANIFEST.txt: SHA-256, size in bytes and path of every file except itself and SHA256SUMS.  SHA256SUMS is the same list in
the format of sha256sum (it also covers MANIFEST.txt):   shasum -a 256 -c SHA256SUMS   or   sha256sum -c SHA256SUMS.

9. LICENCES AND THIRD-PARTY CONTENT
-----------------------------------
Scripts and modules (code/, tools/): MIT License.  The author's data, tables, figures, logs and documents (products/,
inputs/, all other files under code/ and tools/, README.txt, MANIFEST.txt): Creative Commons Attribution 4.0 International
(CC BY 4.0).  See LICENSE.txt.
The public archive data are not redistributed, except the FLUX extension of the three feros_recal_epoch*.fits files
(pipeline flux, unchanged; see below).  The other files below contain third-party data in processed form or as short
excerpts.  All of this content keeps the terms of its provider and is not relicensed.
  ESO Science Archive Facility (CC BY 4.0; ESO data access policy)
      products/feros_recalibrated/feros_recal_epoch1.fits, _epoch2, _epoch3: the extension FLUX is the flux extracted by
      the FEROS pipeline, unchanged; wavelengths, errors and drift are from this work.  products/slb_paper/spectra/data/
      coadd_rest.fits: normalised, resampled and co-added spectra.  products/slb_paper/spectra/headers_dump.txt and
      header_summary.json: archive headers.  The dispersion and drift fits in products/slb_paper/spectra/data/*.npz and
      products/slb_paper/spectra/validation/out/*.npz derive from pipeline and calibration products.
  TESS, MAST (SPOC products: public domain; QLP and TESS-SPOC high-level science products: CC BY 4.0)
      products/slb_paper/lightcurve/lc_windows.csv: fluxes of these products, normalised, corrected for dilution and cut
      to windows around the events.  The detrended photometry (products/data_behind_figures/, lightcurve/
      detrended_points.csv) derives from SPOC 2 minute light curves and from aperture photometry of TESScut cutouts
      made for this work.
  Gaia DR3 (ESA/Gaia/DPAC; Gaia licence, CC BY-NC 3.0 IGO, https://www.cosmos.esa.int/web/gaia-users/license)
      products/slb_paper/star_wd/data/primary_sed_composite_dereddened.csv between 3360 and 10200 Angstrom (XP sampled
      spectrum, dereddened).  Rows of gaia_source and nss_two_body_orbit printed in code/slb_paper/spectra/validation/out/
      v02_query_catalogues.log.txt.  Gaia identifiers and magnitudes of neighbouring stars in products/upstream/harden/
      refute_A_systematics/test3_neighbours_combined.json, test3_neighbours_per_epoch.json and products/slb_paper/
      lightcurve_v2/t5_diffimage.json.  The correlation matrix of the Gaia orbit in code/upstream/harden/refute_A_orbit/
      data/orbit_mc_log.txt.
  Model grids (their providers state no licence and ask for citation)
      products/slb_paper/joint/wd_grid.fits: radius, age and log g interpolated from the Montreal cooling tables
      (https://www.astro.umontreal.ca/~bergeron/CoolingModels/; Bedard et al. 2020, ApJ 901, 93) and band fluxes from the
      model spectra of Tremblay et al. 2011, ApJ 730, 128 and Cukanovaite et al. 2021, MNRAS 501, 5274.
      products/slb_paper/star_wd/data/wd_spectrum_DA_earth_dereddened.csv and wd_spectrum_DB_He_earth_dereddened.csv: one
      interpolated and scaled model spectrum each from those two grids.  primary_sed_composite_dereddened.csv outside
      3360-10200 Angstrom: PHOENIX (Husser et al. 2013, A&A 553, A6), scaled.  products/slb_paper/star_wd/data/
      mass_age.json and context.json: quantities taken from MIST v1.2 tracks (Dotter 2016, ApJS 222, 8; Choi et al. 2016,
      ApJ 823, 102).  Telluric columns of coadd_rest.fits: ESO SkyCalc (Noll et al. 2012, A&A 543, A92; Jones et al. 2013,
      A&A 560, A91).
  Published values
      products/slb_paper/yam26/y01_compare.json and the logs in code/slb_paper/yam26/: three radial velocities, stellar
      parameters and abundances of the target from N. Yamaguchi, K. El-Badry, H. Reggiani, R. Andrae and S. Shahaf,
      "Chemical Signatures of AGB Mass Transfer in Gaia White Dwarf Companions", 2026, PASP 138, 024201
      (doi 10.1088/1538-3873/ae3d65), with its Corrigendum, PASP 138, 079201 (doi 10.1088/1538-3873/ae862b); CC BY 4.0.
      products/slb_paper/star_wd/data/context.json and code/slb_paper/star_wd/data/log_s09.txt: the row of the target from
      Table I of Shahaf et al. 2024, MNRAS 529, 3729.  products/slb_paper/star_wd/data/primary.json: catalogue magnitudes
      (sources in inputs/INPUTS.txt).

10. ACKNOWLEDGMENTS
-------------------
Based on observations collected at the European Southern Observatory under ESO programmes 112.2650.001 and 60.A-9700(A).
Based on data obtained from the ESO Science Archive Facility with DOI https://doi.org/10.18727/archive/24.
This archive includes data collected with the TESS mission, obtained from the MAST data archive at the Space Telescope
Science Institute (STScI).  Funding for US Institutions for the TESS mission is provided by the NASA Explorer Program.
STScI is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS5-26555.
This archive also uses TESS High Level Science Products (HLSP) produced by the Quick-Look Pipeline (QLP) at the TESS
Science Office at MIT (Huang et al. 2020a, 2020b; Kunimoto et al. 2021, 2022; doi 10.17909/t9-r086-e880) and the
TESS-SPOC light curves of the full-frame images (Caldwell et al. 2020; doi 10.17909/t9-wpz1-8s54), which are publicly
available from the Mikulski Archive for Space Telescopes (MAST).  The DOIs of all MAST products are in inputs/INPUTS.txt.
This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia),
processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium).
Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the
Gaia Multilateral Agreement (Gaia Collaboration 2016, A&A 595, A1; Gaia Collaboration 2023, A&A 674, A1).
This work makes use of data products from the Two Micron All Sky Survey, which is a joint project of the University of
Massachusetts and the Infrared Processing and Analysis Center/California Institute of Technology, funded by the National
Aeronautics and Space Administration and the National Science Foundation, and from the Wide-field Infrared Survey
Explorer, which is a joint project of the University of California, Los Angeles, and the Jet Propulsion
Laboratory/California Institute of Technology, funded by the National Aeronautics and Space Administration.  It is based
in part on observations made with the Galaxy Evolution Explorer, obtained from the MAST data archive.  It has made use of
the SIMBAD database and the VizieR catalogue access tool (doi 10.26093/cds/vizier), both operated at CDS, Strasbourg,
France, and of the white-dwarf cooling models of the Montreal group
(https://www.astro.umontreal.ca/~bergeron/CoolingModels/).
