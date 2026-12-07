"""Check why targets with >= 2 light curves have no row in dr3_stack.fits: rerun s12_stack.one on a random
sample of them and record whether it raised (conj 'E') or simply found no ephemeris with >= 2 covered epochs.
Usage: python -I x_check_nostack.py [N]   -> nostack_check.json"""
import sys, os, json, collections, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.dirname(HERE)
sys.path.append(PIPE); sys.argv = [sys.argv[0]] + sys.argv[1:]
N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
sys.argv = [sys.argv[0], '2000', '1']
import numpy as np
from astropy.table import Table
import config as cfg, qlp, gaia
import s12_stack as st
S = Table.read(cfg.out('stack.fits')); L = Table.read(cfg.out('lcsum.fits')); L = L[L['n'] > 0]
u, c = np.unique(L['tic'], return_counts=True)
have = set(S['tic'].tolist())
miss = [int(t) for t, k in zip(u, c) if k >= 2 and int(t) not in have]
rng = np.random.default_rng(1); pick = rng.choice(miss, N, replace=False)
gaia.load_corr()
res = {}
for t in pick:
    m = L['tic'] == t
    sid = int(L['source_id'][m][0]); secs = sorted(int(s) for s in L['sector'][m])
    o = st.one((sid, int(t), secs))
    res[int(t)] = dict(n_lc=len(secs), n_rows=len(o), error=any(r[2] == 'E' for r in o))
    print(t, res[int(t)], flush=True)
json.dump(dict(n_missing=len(miss), sample=res), open(os.path.join(HERE, 'nostack_check.json'), 'w'), indent=1)
