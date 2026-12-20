"""Calibrate only the local shape contrast, conditional on a fixed clock and covariance."""
import sys,json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.linalg import solve_triangular
from shape import photometry,integrate,widths
forms=['limb','gaussian']
seed=52869346
N=32768
def run(out):
    data=pd.read_csv(out/'shape.csv')
    setup=json.load(open(out/'shape.json'))
    noise=setup['representative']
    events=[r for r in photometry() if r['kind']=='primary']
    output={}
    rng=np.random.default_rng(seed)
    for clock in ['joint','published','pre2026']:
        p,t0=setup['clocks'][clock]
        K=len(widths)
        G=np.zeros((2*K,2*K))
        S=np.zeros(2*K)
        for ev in events:
            t,err,y,ex=[np.asarray(ev[k]) for k in ('time','error','flux','exposure')]
            x=t-ev['center']
            D=.02*np.column_stack([np.ones_like(x),x,x*x])
            noise_cov=np.diag(err**2+np.exp(2*noise['log_phot_jitter']))
            noise_cov+=np.exp(2*noise['log_red_amp']-abs(t[:,None]-t[None,:])/np.exp(noise['log_red_tau']))
            # Hold the baseline design fixed at the flat prediction for both data and simulations.
            L=np.linalg.cholesky(noise_cov+D@D.T)
            offsets=(t-t0-p*ev['cycle'])*24
            V=np.column_stack([integrate(form,h,offsets,ex*24) for form in forms for h in widths])*.001
            Q=solve_triangular(L,V,lower=True)
            S+=Q.T@solve_triangular(L,y,lower=True)
            G+=Q.T@Q
        idx=np.diag(G)
        score=lambda X:np.maximum(0.,X)**2*(.5/idx)
        gains=score(S)
        best=[i*K+np.argmax(section) for i,section in enumerate(np.split(gains,2))]
        delta=gains[best[0]]-gains[best[1]]
        ref=data.query("clock==@clock and noise=='representative'").iloc[0]
        assert abs(delta-ref.limb_minus_gaussian)<.05,(clock,delta,ref.limb_minus_gaussian)
        val,vec=np.linalg.eigh(G)
        keep=val>1e-12*val[-1]
        A=vec[:,keep]*np.sqrt(val[keep])
        gram_err=float(abs(A@A.T-G).max())
        assert gram_err<1.e-7
        record=dict(additive_delta=delta,multiplicative_delta=ref.limb_minus_gaussian,rank=int(keep.sum()),max_gram_error=gram_err)
        sims=[[],[]]
        for draw in range(0,N,1024):
            eps=rng.normal(size=(1024,A.shape[1]))@A.T
            for sim,j in zip(sims,best):
                m=score(eps+G[j]*S[j]/idx[j])
                sim.append(m[:,:K].max(axis=1)-m[:,K:].max(axis=1))
        for form,j,sim in zip(forms,best,sims):
            dev=np.concatenate(sim)
            record[form]=dict(injection_ppm=1000*S[j]/idx[j],injection_width_h=widths[j%K],
                              upper_count=int(np.sum(dev>=delta)),upper_fraction=float(np.mean(dev>=delta)),
                              limb_preferred=float(np.mean(dev>0.)),delta_percentiles=np.percentile(dev,[5,16,50,84,95]).tolist())
        print(clock,delta,record['gaussian']['upper_fraction'],record['limb']['upper_fraction'],flush=True)
        output[clock]=record
    result=dict(seed=seed,draws_per_model=N,limits='Conditional on clock, selected sample, fitted shape and a fixed additive baseline covariance. No selection probabilities or object odds.',results=output)
    (out/'shape_check.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
