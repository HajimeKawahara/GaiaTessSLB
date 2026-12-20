"""Freeze 64 draws per chain for a phase prediction without reading SAP fluxes."""
import numpy as np
from pathlib import Path
import json
KEYS=['period','lambda0','h','k','cosi','m1','m2','r1','t1','t2','third_light','f_tess','epoch_btjd','K_kms','a_au']
def freeze(out,values,tref,mode):
    n=len(values['period'])//4
    seed=52869351
    rng=np.random.default_rng(seed)
    supported=(values['t1']>=5000)&(values['t1']<=7250)
    use=np.concatenate([i*n+rng.choice(np.flatnonzero(supported[i*n:(i+1)*n]),64,replace=False) for i in range(4)])
    selected={k:values[k][use] for k in KEYS}
    np.savez_compressed(out/'phase_draws.npz',**selected,period_median=np.median(values['period']),
        t0_median=np.median(values['epoch_btjd']),tref=tref,seed=seed,mode=mode,indices=use,total=4*n,supported=supported.sum())
if __name__=='__main__':
    with np.load('wd_samples.npz') as d:
        vals={k:d[k].reshape(600,2,4,16).transpose(2,0,1,3).reshape(-1) for k in KEYS}
    tref=json.loads(Path('fig12/nuts/definition.json').read_text())['reference_btjd']
    freeze(Path('fig3'),vals,tref,'pilot')
