"""Test whether nonorbital variations predict selected pulses out of sample.

The periodogram and all linear regressions exclude the pulse windows. A
matched local fit to the resulting predictions estimates the contribution
from variability. Different TESS data products reuse the same exposures.
"""
import argparse
from collections import defaultdict

from astropy.timeseries import LombScargle
import numpy as np
from scipy.optimize import minimize_scalar
from scripts.common.pulse_search import robust_sigma
from scripts.pixels.tic52869343 import contrast
from scripts.search.selection3_review import clean
from . import OUT,ROOT,CAT,CONTROL,dump,load,sha
from .catalog import write
from .coherent import ASTEROID
from .diagnose import sectors
from .prf import calibrate
from .repeat_test import reductions,ephemerides,fixed,combine
from .roster import BATCHES,records
from .rv import wrap

MODES=(0,2,4,8)
HOLD='1419782601691058304'


def basis(t,frequencies):
    col=[np.ones(len(t)),t/10.]
    for frequency in frequencies:
        phase=2*np.pi*frequency*t
        col.extend([np.cos(phase),np.sin(phase)])
    return np.column_stack(col)


def predict(t,y,dt,epoch,p,w):
    """Select sinusoids separately for each sector using only the training mask."""
    away=abs(wrap(t-epoch,p))>max(.80*w,w*.5+dt)
    if away.sum()<130 or np.ptp(t[away])<6.:
        return None
    med=np.median(y[away])
    scatter=robust_sigma(y[away])
    train=away&(abs(y-med)<7.*scatter)
    if train.sum()<120:
        return None
    time=t-np.median(t[train])
    u=time[train]
    v=y[train]-med
    lower,upper=.12,min(8.,.45/dt)
    step=.1/np.ptp(u)
    freq=np.arange(lower,upper,step)
    frequencies=[]
    models={}
    for k in range(max(MODES)+1):
        a=basis(time,frequencies)
        beta=np.linalg.lstsq(a[train],v,rcond=None)[0]
        fitted=a@beta
        residual=v-fitted[train]
        if k in MODES:
            models[k]=fitted+med
        if k==max(MODES):
            break
        if not robust_sigma(residual)>0.:
            return None
        ls=LombScargle(u,residual)
        power=ls.power(freq,method='fast',assume_regular_frequency=True)
        for old in frequencies:
            power[abs(freq-old)<.75/np.ptp(u)]=-np.inf
        best=freq[np.argmax(power)]
        f=minimize_scalar(lambda x:-ls.power(x),method='bounded',bounds=(
             max(lower,best-step),min(upper,best+step))).x
        frequencies.append(float(f))
    return dict(training=int(train.sum()),withheld=int(sum(~away)),frequencies=frequencies),models


def activity(t,y,dt,s,plans):
    rows=[]
    spectra=[]
    for name,c,p,w,box in plans:
        if box:
            continue
        keep=[r for r in (fixed((s,'primary',t,y,dt,np.zeros(len(t),int)),[(name,c,p,w,box)]))
              if r['passed']]
        if not keep:
            continue
        computed=predict(t,y,dt,c,p,w)
        if not computed:
            continue
        trace,models=computed
        spectra.append(dict(sector=s,epoch=name,**trace))
        half=min(.39*p,max(.75,2.5*w))
        for measurement in keep:
            m,_=contrast(t,measurement['btjd'],dt,w,half,2)
            assert np.isclose(measurement['height'],m.w@y[m.sl])
            for k,b in models.items():
                predicted=m.w@b[m.sl]
                if k==0:
                    assert abs(predicted)<1.e-5
                row=dict(measurement,terms=k,original=measurement['height'],model=predicted)
                row['height']-=predicted
                row['snr']=row['height']/row['error']
                rows.append(row)
    return rows,spectra


def variants(sid,base,result,plans):
    """Recheck the photometric, Gaia and opposite phases. Include native pixels."""
    products=base/'variants'/sid/'products.csv'
    assert sha(products)==load(products.with_name('receipt.json'))['sha256']
    output=[]
    for row in records(products):
        for series in reductions(row):
            output.extend(fixed(series,plans))
    dest=base/'imaging'/sid
    rows=sorted(records(dest/'field.csv'),key=lambda r:r['source_id']!=sid)
    assert rows[0]['source_id']==sid and sha(dest/'field.csv')==result['field']
    inputs={}
    for path in sorted(dest.glob('s????.json')):
        a=calibrate(path,rows,result['center'],result['period'],result['width'])
        inputs.update(a.cal['inputs'])
        if len(a.t):
            output.extend(fixed((a.s,'PRF_mask',a.t,a.lcs['prf'],a.cad,np.zeros(len(a.t),int)),plans))
        t,y=a.raw
        unmasked=(y-a.ref)@a.op['prf'][0]*a.units
        output.extend(fixed((a.s,'PRF_q0',t,unmasked,a.cad,np.zeros(len(t),int)),plans))
    return output,inputs


def process(sid,base,row,smoke):
    reference=int(sid) in CONTROL
    paths={}
    native=[]
    if reference:
        c,p,w=map(float,(row[k] for k in ('center_btjd','period_days','duration_days')))
        plans=[('pulse',c,p,w,False)]
    else:
        key=sid+('_periodic' if sid==HOLD else '_coherent')
        folder=OUT/('smoke/coherent_orbits' if smoke else 'coherent_orbits')
        orbit=OUT/'gaia_checks'/(key+'.json') if sid==HOLD else folder/(key+'.json')
        photo=(OUT if sid==HOLD else folder/key)/'prf'/key/'result.json'
        result=load(photo)
        assert result['source_id']==sid
        plans=list(ephemerides(result,load(orbit)))
        native,paths=variants(sid,base,result,plans)
        for f in (orbit,photo):
            paths[str(f.relative_to(ROOT))]=sha(f)
    source=base/'targets'/(sid+'.json')
    data=load(source)
    tic=data['match']['tic_id']
    sample=[]
    frequencies=[]
    for rec,z in sectors(data,base):
        m=rec['sector']
        t=z['time']
        y=z['flux']*1.e6
        if tic=='63082902' and m['sector']==46:
            mask=abs(t-load(ASTEROID)['center_btjd'])>.35
            t,y=t[mask],y[mask]
        entries,fits=activity(t,y,m['search_bin_days'],m['sector'],plans)
        sample.extend(entries)
        frequencies.extend(fits)
    got=defaultdict(list)
    for r in sample+native:
        got[r['product'],r['epoch'],r.get('terms')].append(r)
    output=[]
    for (name,phase,k),items in got.items():
        r=combine(items)
        output.append(dict(source_id=sid,tic_id=tic,reference=reference,
                           product=name,phase=phase,terms=k,**r))
        if name=='primary' and phase=='pulse':
            print(tic,name,k,r['n'],r.get('height'),r.get('error'))
    return output,dict(inputs=paths,source=sha(source),ephemerides=plans,
                       products=native,primary=sample,prediction=frequencies)


def run(stars,smoke):
    catalog=OUT/'smoke/catalog' if smoke else CAT
    dest=OUT/('smoke/variability' if smoke else 'variability')
    controls={r['source_id']:r for r in records(catalog/'controls.csv')}
    all_rows=[]
    details={}
    for sid in [*controls,HOLD,*stars]:
        assert sid not in details
        summary,details[sid]=process(sid,BATCHES['primary'],controls.get(sid),smoke)
        all_rows.extend(summary)
    dest.mkdir(parents=True,exist_ok=True)
    write((dest if smoke else CAT)/'variability.csv',clean(all_rows))
    dump(dest/'fits.json',clean(details))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stars',nargs='+')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
