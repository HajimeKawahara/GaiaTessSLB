"""Anonymous ESO TAP queries: all FEROS frames of the three nights (raw table) and the matching Phase-3 spectra (ivoa.ObsCore).
Night n = local night starting on date n (UT noon to UT noon next day).  Output: out/archive_raw_night{1,2,3}.csv,
out/archive_phase3_night{1,2,3}.csv.   Run with python -I."""
import os, sys, warnings
import numpy as np
import pyvo
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
eso = pyvo.dal.TAPService("https://archive.eso.org/tap_obs")
NIGHTS = {1: (60289.5, 60290.5), 2: (60336.5, 60337.5), 3: (60398.5, 60399.5)}      # MJD ranges (UT noon to noon)
for n, (a, b) in NIGHTS.items():
    q = f"""SELECT dp_id, object, target, ra, dec, exposure, mjd_obs, date_obs, prog_id, dp_cat, dp_type, dp_tech, tpl_id, tel_airm_start, release_date
            FROM dbo.raw WHERE instrument='FEROS' AND mjd_obs BETWEEN {a} AND {b} ORDER BY mjd_obs"""
    t = eso.search(q, maxrec=5000).to_table()
    t.write(os.path.join(OUT, f"archive_raw_night{n}.csv"), format="ascii.csv", overwrite=True)
    sci = t[np.array([str(x) == "SCIENCE" for x in t["dp_cat"]])]
    print(f"=== night {n}: {len(t)} FEROS raw frames, {len(sci)} SCIENCE")
    for r in sci:
        print(f"  {str(r['date_obs'])[:19]} {str(r['object']):34s} {float(r['ra']):9.4f} {float(r['dec']):9.4f} exp {float(r['exposure']):7.1f} {str(r['prog_id']):16s} {str(r['tpl_id']):22s} {str(r['dp_type']):12s} rel {str(r['release_date'])[:10]}")
    q2 = f"""SELECT dp_id, target_name, s_ra, s_dec, t_min, t_exptime, proposal_id, snr, obs_release_date, access_estsize, dataproduct_type
             FROM ivoa.ObsCore WHERE instrument_name='FEROS' AND t_min BETWEEN {a} AND {b} ORDER BY t_min"""
    t2 = eso.search(q2, maxrec=5000).to_table()
    t2.write(os.path.join(OUT, f"archive_phase3_night{n}.csv"), format="ascii.csv", overwrite=True)
    print(f"   phase-3 products: {len(t2)}")
    for r in t2:
        print(f"    {float(r['t_min']):.5f} {str(r['target_name']):34s} {float(r['s_ra']):9.4f} {float(r['s_dec']):9.4f} exp {float(r['t_exptime']):7.1f} {str(r['proposal_id']):16s} snr {float(r['snr']):6.1f} {str(r['dp_id'])} rel {str(r['obs_release_date'])[:10]}")
