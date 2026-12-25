"""A second velocity difference from the three repeated LAMOST DR12 LRS pairs.

Register the flux arrays on their original heliocentric log-wavelength axis.
The sign is always later minus earlier. Pair quality is inherited even where
the peaks are sharp. The interval comes from resampling wavelength bands,
not independent epochs or draws from a calibrated radial-velocity posterior.
"""
import argparse
from itertools import combinations
import math

from astropy.io import fits
import numpy as np
from scipy.ndimage import gaussian_filter1d,minimum_filter1d
from scipy.interpolate import CubicSpline

from . import CAT,OUT,dump,sha
from .catalog import write
from .census import source
from .epoch_checks import pin
from .external_visits import DATA
from .external_times import C,group

STEP=C*math.log(10.)*1.e-4
VELOCITY=np.arange(-360.,361.,2.)
# Vacuum Angstroms. Exclude the camera seam, strong night sky features,
# Na D and the large telluric bands. Keep a fixed mask for every lag.
BANDS=[(3940,4130),(4130,4350),(4350,4560),(4560,4780),(4780,5000),
       (5000,5200),(5200,5430),(5430,5540),(5620,5830),(5970,6230),
       (6390,6640),(6640,6820),(7020,7140),(8400,8720)]
SEED=47659


def extract(q,pins):
    path=DATA/('dr12_lrs_'+q['visit']+'.fits')
    pin(pins,path)
    with fits.open(path) as h:
        assert h[0].header['HELIO'] and h[0].header['VACUUM']
        assert h[0].header['COEFF1']==.0001 and h[0].header['COEFF0']==3.5682
        wave,v,w,m=[h[1].data[k].ravel().astype(float) for k in ('WAVELENGTH','FLUX','IVAR','ORMASK')]
    pixels=np.arange(len(wave))
    assert np.max(abs(np.log10(wave)-3.5682-pixels*.0001))<1.e-6
    ok=np.isfinite(v+w)&(m==0)&(w>0)&(v>0)
    clean=lambda x:np.interp(pixels,pixels[ok],x[ok])
    continuum=gaussian_filter1d(clean(v),22.)
    snr=continuum*np.sqrt(clean(w))
    good=ok&(snr>4.)&(v<continuum*1.7)
    z=clean(v)/continuum-1.
    z=gaussian_filter1d(z,.8)-gaussian_filter1d(z,9.)
    return wave,z,snr,minimum_filter1d(good.astype(int),19).astype(bool)


def bands(a,b):
    n=min(len(a[0]),len(b[0]))
    valid=a[3][:n]&b[3][:n]
    w=np.minimum(1./(a[2][:n]**-2+b[2][:n]**-2),100.**2)
    out=[]
    for i,(low,high) in enumerate(BANDS):
        part=np.where(valid&(a[0][:n]>=low)&(a[0][:n]<high))[0]
        if len(part)<40:
            continue
        x=w[part]
        x=x/x.sum()
        out.append((i,part,x))
    return out


def correlations(a,b,parts):
    # Evaluate both directions on the same wavelength intervals and
    # average. The two amplitudes and local zero points are nuisance terms.
    def normalized(v,x):
        y=(v-np.sum(v*x,axis=-1,keepdims=True))*np.sqrt(x)
        return y/np.linalg.norm(y,axis=-1,keepdims=True)
    points=np.arange(len(a[0]))
    left=CubicSpline(points,a[1])
    right=CubicSpline(np.arange(len(b[0])),b[1])
    lags=VELOCITY[:,None]/STEP
    curves=[]
    for i,p,x in parts:
        t=normalized(left(p-lags),x)@normalized(b[1][p],x)
        u=normalized(right(p+lags),x)@normalized(a[1][p],x)
        curves.append((t+u)*.5)
    return np.array(curves)


def peak(curves):
    k=np.argmax(curves,axis=-1)
    p=np.clip(k,1,len(VELOCITY)-2)
    a,b,c=[np.take_along_axis(curves,(p+i)[...,None],axis=-1)[...,0] for i in (-1,0,1)]
    dx=np.clip((c-a)/np.maximum(2*b-a-c,1.e-15),-1.,1.)
    return VELOCITY[k]+np.where(k==p,dx,0.)


def injection(a,parts,shift):
    x=np.arange(len(a[0]))
    b=list(a)
    b[1]=CubicSpline(x,a[1])(x-shift/STEP)
    curves=correlations(a,b,parts)
    return peak(curves.mean(0))


def pair(q,r,pins,rng,trials):
    a=extract(q,pins)
    b=extract(r,pins)
    parts=bands(a,b)
    assert len(parts)>=8 and q['source_id']==r['source_id']
    coeff=correlations(a,b,parts)
    average=coeff.mean(0)
    corr=peak(average)
    n=len(parts)
    counts=rng.multinomial(n,[1./n]*n,size=trials)
    boots=peak(counts@coeff/n)
    lo,median,hi=np.quantile(boots,[.025,.5,.975])
    peak_omit=peak((coeff.sum(0)-coeff)/(n-1))
    injected=[injection(a,parts,x) for x in [-125.,125.]]
    assert all(abs(f-x)<3. for f,x in zip(injected,[-125.,125.]))
    fixed=dict(source_id=q['source_id'],tic_id=q['tic_id'],first=q['visit'],second=r['visit'])
    entry=dict(fixed,clean=q['clean']=='True' and r['clean']=='True',flags_first=q['flags'],flags_second=r['flags'],
               days=float(r['btjd'])-float(q['btjd']),pipeline=float(r['velocity'])-float(q['velocity']),
               pipeline_err=math.hypot(float(r['error']),float(q['error'])),
               bands=n,pixels=sum(len(x[1]) for x in parts),shift=corr,peak=average.max(),
               band025=lo,band500=median,band975=hi,omit_min=peak_omit.min(),omit_max=peak_omit.max(),
               inject_m125=injected[0],inject_p125=injected[1])
    regions=[]
    for (i,p,x),u,t in zip(parts,coeff,peak_omit):
        regions.append(dict(fixed,band=i,low=BANDS[i][0],high=BANDS[i][1],pixels=len(p),
                            shift=peak(u),peak=u.max(),without=t))
    grid=[dict(fixed,lag=v,correlation=y,**{'band_'+str(z[0]):x for z,x in zip(parts,col)})
          for v,y,col in zip(VELOCITY,average,coeff.T)]
    return entry,regions,grid


def run(smoke,trials):
    assert smoke or trials==4096
    pins={}
    data=group([r for r in source(CAT/'external_times.csv',pins)
                if r['associated']=='True' and r['survey']=='LAMOST LRS'],'source_id')
    summary=[]
    detail=[]
    functions=[]
    rng=np.random.default_rng(SEED)
    for group_rows in data.values():
        for q,r in combinations(group_rows,2):
            row,bands,grid=pair(q,r,pins,rng,trials)
            summary.append(row)
            detail.extend(bands)
            functions.extend(grid)
            print(q['tic_id'],row['pipeline'],row['shift'],row['band025'],row['band975'],row['bands'],flush=True)
    assert len(summary)==3
    root=(OUT/'smoke' if smoke else OUT)/'external_lrs'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,records in [('external_lrs.csv',summary),('external_bands.csv',detail),
                         ('external_ccf.csv.gz',functions)]:
        path=(root if smoke else CAT)/name
        write(path,records)
        files[name]=sha(path)
    stats=dict(pairs=len(summary),bands=len(detail),clean=sum(x['clean'] for x in summary),
               trials=trials,seed=SEED)
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=4096)
    run(**vars(cli.parse_args()))
