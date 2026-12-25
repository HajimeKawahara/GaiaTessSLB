"""Bidirectional pulse tests on copies of actual TESS pixels.

These are local response checks at a known position and epoch. They are
separate from the survey trigger recovery test on binned light curves.
Keep the sky, noise, pointing, crowding and sampling of the real sector.
Re-estimate the reference, noise and nuisance components after injection.
"""
import argparse
from collections import Counter, defaultdict
from copy import copy
import hashlib

import numpy as np

from scripts.pixels.tic52869343 import pulse
from scripts.search.selection3_review import clean
from . import OUT, CAT, dump, sha
from . import differential, six_visits
from .aperture_levels import levels
from .catalog import write
from .census import BATCH, source

WIDTH=.18
HALF=.75
PERIOD=80.
FACTOR=6.
SEED=20261224
SPECIAL='5853242149032200704'


def sample(pins,preview):
    directory=OUT/'smoke/aperture_levels' if preview else CAT
    stars={r['source_id']:r for cat,base,_ in BATCH.values() for r in source(cat/'targets.csv',pins)}
    groups=defaultdict(list)
    cap=1 if preview else 8
    def order(r):
        s=f"{SEED}.{r['source_id']}.{r['sector']}"
        return hashlib.sha256(s.encode()).digest()
    for r in source(directory/'aperture_levels.csv.gz',pins):
        sid=r['source_id']
        sector=int(r['sector'])
        if sid==SPECIAL:
            if sector==38:
                groups[('special',)].append(r)
            continue
        period=0 if sector<27 else 1 if sector<56 else 2
        groups[(r['negative'],stars[sid]['no_nss_solution'],period)].append(r)
    cases={}
    for key,values in sorted(groups.items()):
        count=0
        for r in sorted(values,key=order):
            sid=r['source_id']
            if sid in cases:
                continue
            cases[sid]=r
            count+=1
            if count>=cap:
                break
    assert cases[SPECIAL]['negative']=='True'
    todo=[]
    for cat,base,_ in BATCH.values():
        for item in source(base/'ledger/sectors.csv.gz',pins):
            sid=item['source_id']
            if sid not in cases:
                continue
            if item['sector']==cases[sid]['sector']:
                assert item['usable']=='True' and item['provenance']=='TESScut aperture'
                todo.append((stars[sid],cases[sid],item))
    assert len(todo)==len({t[0]['source_id'] for t in todo})==len(cases)
    return todo


def rebuild(a,pixels):
    """Re-estimate the image reference, noise and component subspace."""
    b=copy(a)
    b.pixels=pixels
    b.ref=np.median(pixels,axis=0)
    noise=np.median(abs(np.diff(pixels,axis=0)),axis=0)*1.4826/np.sqrt(2)
    b.noise=np.maximum(noise,np.median(noise)*.05)
    b.proj=differential.projector(b.ref.reshape(b.shape),b.noise,b.center)
    return differential.fit_target(b)


def observe(a,m,c):
    x,y=a.center
    ref,t,arrays=levels(a.times,a.pixels.reshape(-1,*a.shape),x,y,1/86400)
    np.testing.assert_array_equal(t,a.times)
    ctrl=differential.stats(a,c,PERIOD,WIDTH,HALF)
    fit=differential.photo(a,c,WIDTH,HALF,ctrl)
    if fit['status']!='measured':
        raise ValueError(fit['status'])
    # Multiplying the dimensionless contrast by the absolute reference
    # retains the old apparent sign. The signed level restores sky counts.
    state=dict(reference=ref['reference'],raw=ref['raw'],pc4_err=fit['pc4_err'])
    for key in ('native','pc4','pc8'):
        state[key]=fit[key+'_eps']
    for label,scale in [('flux','reference'),('sap','raw')]:
        down=m.w@arrays[label][m.sl]
        state[label]=ref[scale]*down
        state['apparent_'+label]=abs(ref[scale])*down
    return state


def evaluate(star,r,item,pins):
    label=dict(source_id=r['source_id'],tic_id=r['tic_id'],sector=int(r['sector']),sample=r['sample'],
               no_nss_solution=star['no_nss_solution'],negative=r['negative'],raw_negative=r['raw_negative'],
               raw_sha256=item['raw_sha256'],duration_days=WIDTH)
    try:
        a=differential.fit_target(differential.detector(star,item,pins))
        middle=np.median(a.times)
        for offset in sorted(range(-48,49),key=abs):
            c=middle+offset/4.
            m=six_visits.fit(a.times,c,a.cad,WIDTH,HALF)
            if m is not None:
                break
        if m is None:
            raise ValueError('insufficient exposures')
        initial=observe(a,m,c)
        for key in ('reference','raw'):
            np.testing.assert_allclose(initial[key],float(r[key]),rtol=1.e-9,atol=1.e-9)
        label.update(cadence=a.cad,center_btjd=c,reference=initial['reference'],base_pc4=initial['pc4'],
                     pc4_err=initial['pc4_err'],base_flux=initial['flux'])
        stamp=np.outer(pulse(a.times-c,WIDTH,a.cad),a.profile(a.center))
        output=[]
        for sign in (-1,1):
            height=sign*FACTOR*initial['pc4_err']
            b=rebuild(a,a.pixels+height*stamp)
            obs=observe(b,m,c)
            result=dict(label,sign=sign,height=height,status='measured',new_reference=obs['reference'],
                        new_pc4_err=obs['pc4_err'],new_pc4=obs['pc4'],new_flux=obs['flux'])
            for k in ('native','pc4','pc8','flux','sap','apparent_flux','apparent_sap'):
                result[k+'_ratio']=(obs[k]-initial[k])/height
            output.append(result)
        return output
    except (ValueError,np.linalg.LinAlgError) as exc:
        return [dict(label,status=str(exc),sign=s) for s in (-1,1)]


def run(smoke,preview):
    assert smoke or not preview
    dest=OUT/('smoke/pixel_injections' if smoke else 'pixel_injections')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=sample(pins,preview)
    results=[]
    print('Selected',len(tasks),flush=True)
    for i,(star,reference,item) in enumerate(tasks,1):
        results.extend(evaluate(star,reference,item,pins))
        if i%10==0:
            print('Checked',i,flush=True)
    assert len(results)==2*len(tasks)
    summary=dict(stars=len(tasks),test_count=len(results),statuses=Counter(r['status'] for r in results))
    for negative in ('False','True'):
        subset=[r for r in results if r['status']=='measured' and r['negative']==negative]
        if not subset:
            assert preview
            continue
        label='negative_reference' if negative=='True' else 'positive_reference'
        metrics=summary[label]=dict(measured=len(subset),flips=sum(r['new_reference']*r['reference']<0 for r in subset))
        for key in ('apparent_flux','flux','native','pc4','pc8'):
            q=np.array([r[key+'_ratio'] for r in subset])
            assert np.all(np.isfinite(q))
            metrics[key]=dict(correct=int(sum(q>0.)),q05=np.quantile(q,.05),median=np.median(q),q95=np.quantile(q,.95))
        print(label,len(subset),metrics['apparent_flux'],metrics['flux'],metrics['pc4'],flush=True)
    print(summary['statuses'],flush=True)
    path=(dest if smoke else CAT)/'pixel_injections.csv'
    write(path,clean(results))
    dump(dest/'checks.json',clean(dict(inputs=pins,files={path.name:sha(path)},summary=summary)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
