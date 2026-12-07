"""Anonymous ESO TAP query: FEROS Phase-3 spectra of the calibration programme 60.A-9700 (nightly velocity standards)
between 2023-12-01 and 2024-04-10, to test the transfer procedure on further nights.  Output: out/archive_standards.csv."""
import os, warnings
import numpy as np, pyvo
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
eso = pyvo.dal.TAPService("https://archive.eso.org/tap_obs")
q = """SELECT dp_id, target_name, s_ra, s_dec, t_min, t_exptime, proposal_id, snr, obs_release_date
       FROM ivoa.ObsCore WHERE instrument_name='FEROS' AND t_min BETWEEN 60279.5 AND 60410.5 AND proposal_id LIKE '60.A-9700%' ORDER BY t_min"""
t = eso.search(q, maxrec=5000).to_table()
t.write(os.path.join(HERE, "out", "archive_standards.csv"), format="ascii.csv", overwrite=True)
print(len(t), "products")
import collections
print(collections.Counter(str(x) for x in t["target_name"]))
for r in t:
    print(f"{float(r['t_min']):.5f} night {int(np.floor(float(r['t_min']) - 0.5))} {str(r['target_name']):14s} exp {float(r['t_exptime']):6.1f} snr {float(r['snr']):6.1f} {str(r['dp_id'])}")
