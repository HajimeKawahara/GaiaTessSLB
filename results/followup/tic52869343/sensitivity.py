"""Local changes of prior on retained draws, with weight concentration reported."""
import numpy as np,pandas as pd
from scipy.special import logsumexp
rows=[]
for case in ['wd','dark']:
    d=dict(np.load(case+'_samples.npz'))
    m=d['m1'];r=d['r1']
    def gaussian(x,mu,s):return -.5*((x-mu)/s)**2
    std=gaussian(m,.993451,.15*.993451)+gaussian(r,.9751562,.15*.9751562)
    tests={'base':np.zeros_like(m),
           'TIC_centers_15pct':gaussian(m,1.046,.15*1.046)+gaussian(r,.999469,.15*.999469)-std,
           'FLAME_centers_5pct':gaussian(m,.993451,.05*.993451)+gaussian(r,.9751562,.05*.9751562)-std}
    if case=='wd':tests['uniform_T']=np.log(d['t2'])
    for test,logw in tests.items():
        w=np.exp(logw-logsumexp(logw))
        for key in ['m2','period','r1','peak_ppm']+(['t2','cooling_Gyr','secondary_depth_ppm'] if case=='wd' else []):
            x=d[key];i=np.argsort(x)
            rows.append([case,test,key,*np.interp([.16,.5,.84,.95],np.cumsum(w[i]),x[i]),1/(w@w),w.max()])
pd.DataFrame(rows,columns=['case','test','parameter','q16','median','q84','q95','weight_ess','max_weight']).to_csv('priors.csv',index=False)
