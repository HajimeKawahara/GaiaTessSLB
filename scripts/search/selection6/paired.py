"""Compare pipeline and image contrasts using exactly matched TESS exposures.

A PRF reduction uses the target position, sky and pointing terms. A direct
aperture uses a background annulus. The public pipelines use their own
masks and detrending. Match all series within one quarter of the image
cadence and evaluate identical time weights in each comparison. Measure
the scatter of paired differences off the conjunctions.
"""
import argparse
from collections import defaultdict

import numpy as np

from scripts.pixels.tic52869343 import contrast,mad
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,load,sha
from .catalog import write
from .roster import records
from .prf import calibrate
from .repeat_test import reductions
from .season_test import SID,KEY
from .rv import wrap

PIPELINES = {'QLP':('QLP_SAP','QLP_corrected'),
             'TESS-SPOC':('TESS-SPOC_SAP','TESS-SPOC_PDC')}


def pair(master,times,cadence):
    indices = np.searchsorted(times,master).clip(1,len(times)-1)
    indices -= (abs(times[indices-1]-master) < abs(times[indices]-master)).astype(int)
    match = abs(times[indices]-master) < cadence/4
    assert len(set(indices[match]))==int(match.sum())
    return indices, match


def aligned(a, products, names):
    mask=np.ones(len(a.t),bool)
    series=[a.lcs['prf'],a.lcs['plain'],a.lcs['ap1.6']]
    offsets=[]
    for name in names:
        _,_,t,f,_,_=products[name]
        indices,good=pair(a.t,t,a.cad)
        mask &= good
        series.append(f[indices])
        offsets.append(abs(a.t-t[indices]))
    t=a.t[mask]
    if len(t)<50:
        return
    x=np.column_stack(series)[mask]
    lag=np.max(np.array(offsets)[:,mask])
    return t,np.column_stack((x,x[:,4]-x[:,0],x[:,4]-x[:,3])),lag


def clocks(season,measured,gaia,scan):
    yield 'gaia',gaia['t0_btjd'],gaia['theta'][0]
    yield 'bls',measured['center'],measured['period']
    yield 'shared',scan['center'],scan['period']
    if season['valid']:
        yield 'withheld',season['epoch'],season['period']


def contrasts(t,x,cad,phases,width):
    tests={}
    half=max(.75,2.5*width)
    for label,epoch,p in phases:
        tc=epoch+np.round((.5*(t[0]+t[-1])-epoch)/p)*p
        u,n=contrast(t,tc,cad,width,half)
        if u:
            tests[label]=(u,n,tc)
    if not tests:
        return
    values=[]
    for c in np.arange(t[0],t[-1],max(.04,width/5)):
        if any(abs(wrap(c-c0,p))<half+width/2 for _,c0,p in phases):
            continue
        u,_=contrast(t,c,cad,width,half)
        if u is not None:
            values.append(u.w@x[u.sl]/u.norm)
    if len(values)<50:
        return
    sigma=np.array([mad(v) for v in np.asarray(values).T])
    for label,(u,n,tc) in tests.items():
        fit=u.w@x[u.sl]
        assert np.isclose(fit[4]-fit[0],fit[5],atol=1.e-6)
        assert np.isclose(fit[4]-fit[3],fit[6],atol=1.e-6)
        yield label,tc,n['core'],len(values),fit,sigma*u.norm


def measure():
    root=OUT/'variants'/SID
    listing=root/'products.csv'
    assert load(root/'receipt.json')['sha256']==sha(listing)
    products=defaultdict(dict)
    for r in records(listing):
        if r['provenance'] in PIPELINES:
            for series in reductions(r):
                sector,k=series[:2]
                if k in PIPELINES[r['provenance']]:
                    assert k not in products[sector]
                    products[sector][k]=series
    measured=load(OUT/'prf'/KEY/'result.json')
    gaia=load(OUT/'gaia_checks'/(KEY+'.json'))['valid']['fits']['free']
    scan=load(OUT/'clock_scan'/SID/'results.json')['shared']['positive']
    d=OUT/'imaging'/SID
    members=sorted(records(d/'field.csv'),key=lambda r:r['source_id']!=SID)
    assert members[0]['source_id']==SID and sha(d/'field.csv')==measured['field']
    predictions=load(OUT/'season/predictions.json')
    assert not predictions['preliminary']
    schedule={s:i+1 for i,span in enumerate(predictions['seasons']) for s in span['sectors']}
    fitted={v['season']:v for v in predictions['fits'] if v['direction']=='positive'}
    width=gaia['duration_days']
    names=('prf','plain','aperture','sap','corrected','minus_prf','minus_sap')
    for meta in measured['calibrations']:
        sector=meta['sector']
        a=calibrate(d/f's{sector:04d}.json',members,gaia['t0_btjd'],gaia['theta'][0],width)
        assert a.cal['inputs']==meta['inputs'] and np.isclose(a.op['prf'][0]@a.prf,1)
        assert np.isclose(a.op['plain'][0]@a.prf,1)
        hypotheses=list(clocks(fitted[schedule[sector]],measured,gaia,scan))
        for pipe,fields in PIPELINES.items():
            if not set(fields)<=products[sector].keys():
                continue
            data=aligned(a,products[sector],fields)
            if not data:
                continue
            t,x,lag=data
            for label,tc,n,references,values,err in contrasts(t,x,a.cad,hypotheses,width):
                r=dict(source_id=SID,tic_id=measured['tic_id'],clock=label,comparison=pipe,
                       sector=sector,season=schedule[sector],btjd=tc,width=width,core=n,
                       max_dt_seconds=lag*86400,cadence_seconds=a.cad*86400,controls=references)
                for i,name in enumerate(names):
                    r[name],r[name+'_error']=values[i],err[i]
                yield r


def summarize(terms):
    for clock in ('gaia','bls','shared','withheld'):
        for pipe in PIPELINES:
            rows=[x for x in terms if x['clock']==clock and x['comparison']==pipe]
            if not rows:
                continue
            assert len(rows)==len({r['sector'] for r in rows})
            v=np.array([r['prf_error']**-2 for r in rows])
            w=v/v.sum()
            info=dict(source_id=SID,tic_id='274625582',clock=clock,comparison=pipe,visits=len(rows),
                      sectors=' '.join(str(r['sector']) for r in rows))
            # Use common, image-based weights. The reductions are correlated.
            for k in ['prf','plain','aperture','sap','corrected','minus_prf','minus_sap']:
                info[k]=np.sum(w*np.array([r[k] for r in rows]))
                info[k+'_error']=np.linalg.norm(w*np.array([r[k+'_error'] for r in rows]))
            yield info


def run(smoke):
    data=list(measure())
    summary=list(summarize(data))
    dest=OUT/'smoke/paired' if smoke else CAT
    dest.mkdir(exist_ok=True,parents=True)
    write(dest/'paired_visits.csv',clean(data))
    write(dest/'paired.csv',clean(summary))
    for r in summary:
        print(r['clock'],r['comparison'],r['sectors'],
              *(f"{r[k]:.0f}/{r[k+'_error']:.0f}" for k in
                ['prf','plain','aperture','sap','corrected','minus_prf','minus_sap']),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
