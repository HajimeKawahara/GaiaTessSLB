Independent validation of the FEROS wavelength re-calibration of TIC 272090787 (test of the adopted K1).
All scripts: python -I <script>.py   (run from any directory; fixed random seeds).
Downloads: data/   Outputs: out/   Summary: validation_results.json
Nothing in ../ (the target analysis) is modified; its modules are imported read-only.

frames.py     frame list (ESO Phase-3 identifiers), stars, special cases (frames without lamp light, weak-lamp nights)
vcal.py       frame-generic transcription of the target procedure (lamp drift, re-calibrated wavelengths, segment velocities,
              clipped means, telluric bands, barycentric corrections); imports ../rvfit, ../tellfit, ../templates, ../drs, ../wavecal
vextra.py     sky emission lines; recovery of the dispersion relation the pipeline applied (as ../s11_dispersion.py)
orbit3.py     exact three-point orbit solution and Monte Carlo

v01_query_archive.py       ESO TAP: all FEROS frames of the three nights            -> out/archive_*_night*.csv
v01b_query_standards.py    ESO TAP: nightly velocity standards, Dec 2023 - Apr 2024   -> out/archive_standards.csv
v02_query_catalogues.py    Gaia DR3 (ARI mirror) rows and NSS orbits                   -> data/cat/   (VizieR rows fetched with curl: data/cat/*.tsv)
v03_fetch.py               spectra + ANCILLARY.FEROSTAR archives (22 frames, 1.52 GB)  -> data/adp, data/eso, data/download_log.csv
v04_regression.py          vcal.py reproduces the stored target results exactly        -> out/regression.json
v05_measure.py             drift, segment velocities, tellurics for every frame        -> out/measure_<frame>.json, out/drift_*.npz
v06_weak_lamp.py           bias of the strong-line drift estimator (weak-lamp nights)  -> out/weak_lamp.json
v07_archive_solution.py    pipeline dispersion relation of each frame vs target's / vs re-calibrated -> out/archive_solution.json, .png
v07b_adp_velocities.py     velocities from the archive spectra in 25-A chunks          -> out/adp_velocities.json
v09_standards.py           tau Cet and HD 72673: zero points, tie, scatter, tellurics  -> out/standards.json, .png
v10_binaries.py            two programme binaries on all three nights; tellurics of the faint stars; sky lines; Gaia orbits -> out/binaries.json
v11_telluric_local_drift.py lamp-drift model residuals per order; O2 B band with the local order-30 drift -> out/telluric_local_drift.json
v12_final_orbit.py         K1, e sin w, f(M), M2 for the treatments and calibration systematics; orientation; conjunction time -> out/final_orbit.json
v13_summary.py             compiles validation_results.json
x01_inspect_lamp.py        inspection helper (lamp-fibre count levels)
(no v08: sky lines are part of v10)
