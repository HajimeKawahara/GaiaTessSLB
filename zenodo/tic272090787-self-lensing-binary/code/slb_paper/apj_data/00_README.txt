TIC 272090787 - "data behind the figures" for the ApJ submission.  Made 16 Nov 2026.
Run order (from any folder):  /PROJECT_ROOT/.venv/bin/python -I <script>
The scripts read ../lightcurve, ../lightcurve_v2 and ../joint_v4 and write only here and in /PROJECT_ROOT/ms/slb_apj/data.
They set sys.dont_write_bytecode, block FITS writes and compare sizes and modification times of the analysis folders before and after.

  apj_common.py            paths, the values adopted in the manuscript (ephemeris, pulse height, depth), flags, read-only guards
  a1_build_photometry.py   rebuilds the detrended points exactly as s13_figures.py (J.build(exclude=[]) + detrend()), requires that
                           ../lightcurve/detrended_points.csv is reproduced to its printing precision, then writes
                             dbf_photometry.txt   AAS machine-readable table (astropy.io.ascii, format "mrt"; Title/Authors/Table,
                                                  the file name and the notes are filled in afterwards)
                             dbf_photometry.csv   the same rows, commented header
                           and a1_build_summary.json (per-event quantities)
  a2_build_epochs_rv.py    dbf_epochs.csv (18 rows of the table of epochs as printed in the manuscript, plus the noise and dilution
                           columns of epochs_table.csv) and dbf_rv.csv (3 FEROS velocities); compares every manuscript number with
                           epochs_table.csv, lc_results.json, tab_epochs.tex, lightcurve_v2/results_v2.json, joint_v4/v02_results.json
                           and a recomputation of the amplitudes and mid-times -> a2_differences.json
  a3_checks.py             checks (a)-(e) on the exported files: counts, re-binning against folded_*_binned.csv, in-event minus
                           out-of-event levels, read-back of the machine-readable table, dilution convention -> a3_checks.json
logs: <script>.log.txt

If a number of the manuscript table changes, edit the list MS (epochs) or MS_RV (velocities) at the top of a2_build_epochs_rv.py and
the adopted values in apj_common.py, then rerun a1, a2, a3.
