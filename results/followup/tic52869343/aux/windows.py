"""Translate the orbit ensemble into timing risk for a short ultraviolet visit."""
import json,sys
from pathlib import Path
import pandas as pd
import numpy as np
from uvflux import model_grid,smag,RS,PC

def run(out):
    u=json.load(open(out/'uv.json'))
    w=np.load('../wd_samples.npz')
    start=pd.read_csv(out/'secondary.csv').iloc[0]
    c=w['secondary_btjd']+start.cycle*w['period']
    centers=24*(c-start['median'])
    t=w['t2']
    f=np.exp(model_grid('DA')(np.column_stack([np.full_like(t,u['primary']['Av']),w['logg_wd'],t])))[:,0]
    f*=(w['rwd_solar']*RS/PC*w['parallax']/1000.)**2
    primary=3631*10**(-.4*u['primary']['ck04_AB'][0])
    detectable=smag(primary+f)<24
    frac=f/(primary+f)
    ratio=w['rwd_solar']/w['r1']
    half=w['duration_hours']/2*(1+w['k'])/(1-w['k'])/np.sqrt(1-w['impact']**2)
    def width(k):
        return half*np.sqrt(np.maximum(0.,(1+k)**2-w['secondary_impact']**2))
    h1,h2=width(ratio),width(-ratio)
    offsets=np.arange(-12.,12.001,1./12)
    def cdf(data,weight):
        index=np.argsort(data)
        return np.r_[0,np.cumsum(weight[index])][np.searchsorted(data[index],offsets,side='right')]
    rows={'offset_hour':offsets}
    summary={'secondary_center_utc':start.median_utc,'grid_min':5,'unit':'hours relative to median DA center',
             'ingress_sec_q16_50_84':np.percentile((h1-h2)*3600,[16,50,84]).tolist(),
             'fraction_fully_occultable':float(np.mean(h2>0))}
    for name,weight in [('logT',np.ones_like(t)),('uniformT',t.copy()),('bright',detectable.astype(float))]:
        weight=weight/weight.sum()
        def folded(a,v):
            return np.clip(cdf(centers-a,v)-cdf(centers+a,v),0,1)
        rows['full_'+name]=p=folded(h2,weight)
        rows['any_'+name]=folded(h1,weight)
        rows['average_depth_lower_'+name]=folded(h2,weight*frac)
        summary[name]=dict(full_at_median=float(p[len(p)//2]),peak_full=float(p.max()),
                peak_offset_h=float(offsets[np.argmax(p)]),
                window_h95=[float(np.quantile(centers-h1,.025)),float(np.quantile(centers+h1,.975))] if name=='logT' else None)
    stamp=pd.DataFrame(rows)
    stamp.to_csv(out/'timing.csv',index=False,float_format='%.8g')
    (out/'timing.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
