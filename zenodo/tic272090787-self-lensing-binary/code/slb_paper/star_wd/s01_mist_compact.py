"""s01_mist_compact.py -- reduce the MIST v1.2 EEP tracks (Choi et al. 2016; Dotter 2016), [Fe/H] = 0.00, +0.25,
+0.50, v/vcrit = 0.4, to a compact npz with the columns needed here.  Run with python -I.

Input : cache/mist/MIST_v1.2_feh_pX.XX_afe_p0.0_vvcrit0.4_EEPS.txz  (public tarballs from mist.science; fetched with
        curl, URLs: https://mist.science/data/tarballs_v1.2/<name>).  Members are read straight from the archives
        (nothing is extracted to disk).
Output: data/mist_tracks_compact.npz   (arrays keyed 'feh|mass', masses 0.6-5.0 Msun; row index + 1 = EEP number)
"""
import os, io, tarfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = {'star_age': 0, 'star_mass': 1, 'he_core_mass': 3, 'c_core_mass': 4, 'log_L': 6, 'log_Teff': 11,
        'log_R': 13, 'log_g': 14, 'log_surf_z': 15, 'surface_h1': 26, 'phase': 76}
out = {}
meta = []
for feh in ['p0.00', 'p0.25', 'p0.50']:
    fn = os.path.join(HERE, 'cache/mist', 'MIST_v1.2_feh_%s_afe_p0.0_vvcrit0.4_EEPS.txz' % feh)
    with tarfile.open(fn, 'r:xz') as tf:
        for mem in tf:
            base = os.path.basename(mem.name)
            if not (mem.isfile() and base.endswith('M.track.eep')):
                continue
            m = int(base[:5]) / 100.0
            if m < 0.6 or m > 5.0:
                continue
            txt = tf.extractfile(mem).read().decode('ascii', 'replace')
            head = txt.split('\n', 12)[:12]
            yz = head[4].split()
            fehval = float(yz[3]); names = head[11].replace('#', '').split()
            for k, i in COLS.items():
                assert names[i] == k, (k, names[i])          # header check: column positions as assumed
            eeps = [int(x) for x in head[8].split()[2:]]
            a = np.loadtxt(io.StringIO(txt), usecols=list(COLS.values()))
            key = '%.2f|%.2f' % (fehval, m)
            out[key] = a.astype(np.float64)
            meta.append((fehval, m, a.shape[0], ' '.join(map(str, eeps)), float(yz[1]), float(yz[2])))
            print(key, a.shape, flush=True)
np.savez_compressed(os.path.join(HERE, 'data/mist_tracks_compact.npz'), cols=np.array(list(COLS.keys())),
                    meta=np.array(meta, dtype=object), **{k: out[k] for k in sorted(out)})
print('saved', len(out), 'tracks')
