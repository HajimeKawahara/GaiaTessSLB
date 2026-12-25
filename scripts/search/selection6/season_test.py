"""Hold out TESS observing seasons at fixed Gaia constraints for TIC 274625582.

The source was chosen from the entire survey. This is an internal predictive
check conditional on that choice. Use only other seasons' image photometry
to estimate a timing correction and pulse height. Give the different
reductions of a given exposure the same training/test assignments, grid
parameters and phase rotations. Do not average over reductions.
"""
import argparse

import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,dump,load,sha
from .catalog import write
from .clock_scan import ellipse, gather, statistics, LABELS
from .repeat_test import images, reductions
from .roster import records

SID = '1419782601691058304'
KEY = SID + '_periodic'
GAP = 180.
PRIMARY = 'PRF_mask'
GRID = 28


def prepare_series():
    """Repeat every image calibration with Gaia-only epoch, period and width."""
    r = load(OUT/'prf'/KEY/'result.json')
    gaia = load(OUT/'gaia_checks'/(KEY+'.json'))['valid']['fits']['free']
    c,p,w = gaia['t0_btjd'],gaia['theta'][0],gaia['duration_days']
    assert 35 < p and .1 < w < .5
    data = {label:{} for label in LABELS}
    def collect(curve):
        sector,product = curve[:2]
        if product not in data:
            return
        m = statistics(curve,c,p,w)
        if m:
            assert sector not in data[product]
            data[product][sector] = m
    calibration = dict(r, center=c, period=p, width=w)
    for curve in images(OUT/'imaging'/SID,calibration):
        collect(curve)
    folder=OUT/'variants'/SID
    listing = folder/'products.csv'
    assert sha(listing) == load(folder/'receipt.json')['sha256']
    for row in records(listing):
        if row['provenance'] in ('QLP','TESS-SPOC'):
            for curve in reductions(row):
                collect(curve)
    times = {}
    for curves in data.values():
        for sector,m in curves.items():
            t=m['t']
            times[sector]=(min(times.get(sector,(np.inf,0))[0],t[0]),
                           max(times.get(sector,(0,-np.inf))[1],t[-1]))
    return data, times, gaia


def seasons(times):
    """Partition by gaps in actual usable time intervals without looking at peaks."""
    spans=[]
    for s,(start,end) in sorted(times.items(),key=lambda v:v[1]):
        if not spans or start-spans[-1]['end']>GAP:
            spans.append(dict(start=start,end=end,sectors=[s]))
        else:
            spans[-1]['end']=max(end,spans[-1]['end'])
            spans[-1]['sectors'].append(s)
    return spans


def choose(a,b,n,penalty,sign):
    """Return the regularized optimum on training photometry only."""
    signal = np.maximum(0,sign*a)
    statistic = np.divide(signal*signal,b,out=np.zeros_like(b),where=b>0)-penalty
    statistic = np.where(n>=4,statistic,-np.inf)
    j = np.argmax(statistic,axis=1)
    valid = np.isfinite(np.max(statistic,axis=1))
    ix = (np.arange(len(j)),j)
    amplitude = np.divide(sign*signal[ix],b[ix],out=np.zeros(len(j)),where=valid&(b[ix]>0))
    return j,amplitude,valid


def predict(d,p,t,shifts):
    """Gather one held-out contrast per shifted prediction, with no refitting."""
    ref = (d['t'][0]+d['t'][-1])/2
    phase=(t-ref)/p+shifts
    ctr=ref+(phase-np.rint(phase))*p
    idx=np.rint((ctr-d['t'][0])/d['step']).astype(int)
    ok=(idx>=0)&(idx<len(d['t']))
    take=np.where(ok,idx,0)
    return np.where(ok,d['weighted'][take],0.),np.where(ok,d['weight'][take],0.),ctr


def crossfit(curves,spans,grid,shifts,save=False):
    p,t,penalty=grid
    z=np.zeros((len(shifts),len(p)))
    parts=[]
    for block in spans:
        a,b,n=z.copy(),z.copy(),z.copy()
        for s in block['sectors']:
            if s not in curves[PRIMARY]:
                continue
            v,w,_=gather(curves[PRIMARY][s],p,t,shifts)
            a+=v
            b+=w
            n+=w>0
        parts.append((a,b,n))
    visits=[]
    trained=[]
    outcomes={}
    for direction,sign in [('positive',1),('negative',-1)]:
        totals={k:np.zeros((7,len(shifts))) for k in curves}
        for i,block in enumerate(spans):
            # Sum only the other blocks. Subtracting the held-out data from
            # a grand total can leak their values when scores tie.
            a,b,n=[sum(q[index] for h,q in enumerate(parts) if h!=i) for index in range(3)]
            ids,height,valid=choose(a,b,n,penalty,sign)
            if save:
                j=ids[0]
                trained.append(dict(direction=direction,season=i+1,n_training=n[0,j],
                               period=p[j],epoch=t[j],penalty=penalty[j],prediction=height[0],valid=valid[0]))
            for product,series in curves.items():
                cnt,agree,wgt,num,score,groups,nonzero=totals[product]
                measured=np.zeros(len(shifts),bool)
                for sector in block['sectors']:
                    if sector not in series:
                        continue
                    v,w,c=predict(series[sector],p[ids],t[ids],shifts)
                    use=valid & (w>0)
                    measured |= use
                    # Improvement in weighted squares with a frozen amplitude.
                    improvement=2*height*v-height*height*w
                    cnt+=use
                    nonzero+=use & (height!=0)
                    agree+=use & (sign*v>0)
                    score+=np.where(use,improvement,0.)
                    num+=np.where(use,v,0.)
                    wgt+=np.where(use,w,0.)
                    if save and use[0]:
                        visits.append(dict(direction=direction,season=i+1,product=product,sector=sector,
                                center_btjd=c[0],prediction_ppm=height[0],held_ppm=v[0]/w[0],
                                error_ppm=w[0]**-.5,improvement=improvement[0]))
                groups+=measured
        outcomes[direction]=totals
    return outcomes,trained,visits


def run(draws=4000,smoke=False):
    curves,times,gaia=prepare_series()
    cov=np.array(gaia['epoch_period_covariance'])
    grid=ellipse(gaia['t0_btjd'],gaia['theta'][0],cov,GRID)
    spans=seasons(times)
    assert len(spans)>=3
    print('Seasons',clean(spans),flush=True)
    rng=np.random.default_rng([int(SID),20261223,681])
    shifts=np.r_[0,rng.random(draws)]
    blocks=[]
    for start in range(0,len(shifts),48):
        part,estimates,records_out=crossfit(curves,spans,grid,shifts[start:start+48],start==0)
        if start==0:
            visits=records_out
            fitted=estimates
        blocks.append(part)
    result=[]
    aux={'phase':shifts}
    for sign in part:
        for product in curves:
            all_data=np.hstack([b[sign][product] for b in blocks])
            aux[f'{sign}_{product}']=all_data
            n,agree,w,a,score,groups,nz=all_data
            ok=(n>=4)&(groups>=2)&(np.arange(len(shifts))!=0)
            summary=dict(tic_id='274625582',source_id=SID,direction=sign,product=product,
                         visits=int(n[0]),signed_visits=int(agree[0]),seasons=int(groups[0]),
                         nonzero_predictions=int(nz[0]),height_ppm=a[0]/w[0] if w[0]>0 else None,
                         height_error=w[0]**-.5 if w[0]>0 else None,improvement=score[0],
                         controls=int(ok.sum()),eligible=bool(n[0]>=4 and groups[0]>=2),
                         controls_ge=int(np.count_nonzero(score[ok]>=score[0])))
            result.append(summary)
            print(sign,product,n[0],agree[0],groups[0],round(score[0],3),summary['controls_ge'],ok.sum(),flush=True)
    path=OUT/('smoke/season' if smoke else 'season')
    dest=path if smoke else CAT
    path.mkdir(parents=True,exist_ok=True)
    write(dest/'season_test.csv',clean(result))
    write(dest/'season_visits.csv',clean(visits))
    np.savez_compressed(path/'rotations.npz',**aux)
    dump(path/'predictions.json',clean(dict(draws=draws,source_id=SID,period=gaia['theta'][0],
         center=gaia['t0_btjd'],width=gaia['duration_days'],seasons=spans,fits=fitted,
         rotations_sha256=sha(path/'rotations.npz'),preliminary=smoke)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws',type=int,default=4000)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
