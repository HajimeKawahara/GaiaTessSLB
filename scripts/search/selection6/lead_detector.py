"""Contemporaneous image controls for TIC 274625582.

Keep the original target filter. For other TESS stamps use the same
precision model, PRF projection and four time components, protecting
the comparison star itself. Match the same FFI exposures on one CCD.
Re-evaluate at other epochs in the sector, omitting the candidate region.
Save the scores for zero correction, median subtraction and regression
trained only at comparison epochs. Scores at other epochs are correlated.
Use the original search error as a lower limit on the noise for each
visit. Show separately the result of dropping all visits at which the
simultaneous median differs from zero by three offset MADs or more.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import re

import numpy as np

from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,dump,sha
from . import ccd,detector_inputs,image_ensemble as ens,lens_curve as lc,lead_grid
from .catalog import write
from .census import source
from .epoch_checks import pin
from .lead_map import TIC,SID


def detector(r):
    tag=re.search(r'tess-s(\d+)-(\d)-(\d)_',r['file'])
    if tag:
        assert int(tag[1])==int(r['sector'])
        return tuple(map(int,tag.groups()))


def clocks(preview,pins):
    folder=OUT/'smoke/lead_grid' if preview else CAT
    lookup={}
    for c in source(folder/'lead_grid_choices.csv.gz',pins):
        if c['method'] in ('search grid','union'):
            lookup[c['test_id']]=c
    by_sector=defaultdict(list)
    for v in source(folder/'lead_grid_visits.csv.gz',pins):
        q=lookup.get(v['test_id'])
        if not q or v['status']!='measured':
            continue
        held=q['held']!='all'
        if held and v['training']=='True':
            continue
        prefix=('held_' if held else '')+('dense' if q['method']=='union' else 'lens')
        sign=int(q['sign'])
        by_sector[int(v['sector'])].append(dict(test_id=v['test_id'],clock=prefix,sign=sign,
              period=float(q['period_days']),center=float(v['center_btjd']),width=float(q['duration_days']),
              mu=np.sqrt(1.-float(q['impact'])**2),ppm=float(v['ppm']),error=float(v['error'])))
    return by_sector


def tasks(preview,pins):
    detector_inputs.grid(pins)
    _,curves,_,_=lead_grid.setup(preview,pins)
    times=clocks(preview,pins)
    assert curves.keys()==times.keys()
    folder=OUT/'smoke/arc_frames' if preview else CAT
    stamps=[v for v in source(folder/'arc_frames.csv.gz',pins)
            if v['source_id']==SID and v['requested']=='True']
    keys={detector(r):r for r in stamps}
    assert len(keys)==len(stamps)==len(curves)==12 and None not in keys
    group=defaultdict(list)
    ids={SID}
    for r in source(CAT/'detector_sectors.csv.gz',pins):
        if r['status']=='measured' and detector(r) in keys:
            group[detector(r)].append(r)
            ids.add(r['source_id'])
    stars={r['source_id']:dict(source_id=r['source_id'],tic_id=r['tic_id'],ra=r['ra'],
            dec=r['dec'],xyz=ccd.vector(r)) for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in ids}
    assert stars.keys()==ids
    for k in sorted(keys):
        s=k[0]
        refs=[dict(stars[r['source_id']],group=k,record=r) for r in group[k]]
        others=ccd.choose(stars[SID],refs,np.asarray([r['xyz'] for r in refs]))
        # 9x9 cutouts can overlap diagonally for separations below ~267 arcsec.
        nearby=[(r,d) for r,d in others if d>=300.][:ens.MAX]
        for r,d in nearby:
            pin(pins,ROOT/r['record']['file'],r['record']['raw_sha256'])
        yield k,curves[s],times[s],nearby


def comparison(curve,q,t):
    vals=lc.parts(curve,t,q['width'],q['mu'])
    z=vals[:,0]/vals[:,1]
    good=vals[:,3].astype(bool)
    return z,good,vals[:,1]


def one(task):
    k,target,clocks,neighbors=task
    s,cam,chip=k
    info=dict(source_id=SID,tic_id=TIC,sector=s,camera=cam,ccd=chip)
    pins={}
    chosen=[]
    attempts=[]
    for other,dist in neighbors:
        item=dict(info,other=other['source_id'],other_tic=other['tic_id'],arcsec=dist)
        try:
            a=ens.image(other,pins)
            if not np.array_equal(a.times,target.t):
                attempts.append(dict(item,status='frame subset'))
                continue
            assert a.cad==target.cad
            series=np.column_stack((a.times,a.flux,a.flux,a.components[:,:4]))
            model,noise=lc.make(series,a.cad)
        except (ValueError,np.linalg.LinAlgError) as exc:
            attempts.append(dict(item,status=str(exc)))
            continue
        attempts.append(dict(item,status='paired',**noise))
        chosen.append((item,model))
    epochs=[]
    offsets=[]
    comps=[]
    for q in clocks:
        base=dict(info,**q)
        c,w=q['center'],q['width']
        # Non-overlapping offset windows, separated from all tested centers.
        t=np.arange(target.t[0]+w/2,target.t[-1]-w/2,w+target.cad)
        safe=np.min(abs(t[:,None]-np.array([e['center'] for e in clocks])),axis=1)>1.
        when=np.r_[c,t[safe]]
        raw,good,formal=comparison(target,q,when)
        assert good[0] and good.sum()>20
        grid=lc.map_times(target,s,w,q['mu'],q['period'])
        np.testing.assert_allclose([q['ppm'],q['error']],[(raw[0]-grid.bias)*formal[0],formal[0]*grid.scatter],
                                   atol=1.e-6)
        own=raw[good]
        paired=[]
        for star,b in chosen:
            z,valid,_=comparison(b,q,when)
            if not valid[good].all():
                continue
            x=z[good]
            noise=ens.mad(x[1:])
            if not noise>0.:
                continue
            y=(x-np.median(x[1:]))/noise
            paired.append(y)
            comps.append(dict(base,other=star['other'],arcsec=star['arcsec'],
                         score=x[0],normalized=y[0],spread=noise))
        base.update(controls=len(own)-1,paired=len(paired),nearby=len(neighbors),formal=formal[0])
        if len(paired)<ens.MIN:
            epochs.append(dict(base,status='few'))
            continue
        stats,med=ens.compare(own,np.stack(paired))
        # Compare the target and references on the same normalized scale.
        self_z=stats['raw_snr']
        stats['ge']=int((np.stack(paired)[:,0]*q['sign']>=self_z*q['sign']).sum())
        epochs.append(dict(base,status='measured',**stats))
        for j,t in enumerate(when[good]):
            offsets.append(dict(test_id=q['test_id'],sector=s,offset=j,btjd=t,
                                formal=own[j],common=med[j]))
    return clean((epochs,offsets,attempts,comps,pins))


def combine(rows,quiet=False):
    by=defaultdict(list)
    for r in rows:
        by[r['clock'],r['sign']].append(r)
    for (clock,sign),vs in sorted(by.items()):
        use=[r for r in vs if r['status']=='measured' and (not quiet or abs(r['common'])<3.*r['common_sigma'])]
        if not use:
            continue
        common=np.array([q['common'] for q in use])
        for reg in ('original','raw','median','trained'):
            if reg=='original':
                h=np.array([r['ppm'] for r in use])
                e=np.array([r['error'] for r in use])
            else:
                h=np.array([r[reg+'_score']*r['formal'] for r in use])
                e=np.maximum([r['error'] for r in use],[r[reg+'_noise']*r['formal'] for r in use])
            u=e**-2
            m=np.average(h,weights=u)
            err=u.sum()**-.5
            peak=np.argmax(sign*h/e)
            drop=np.arange(len(h))!=peak
            yield dict(source_id=SID,tic_id=TIC,clock=clock,sign=sign,regression=reg,subset='quiet' if quiet else 'all',available=len(vs),
                       visits=len(use),positive=int(np.sum(h>0)),paired=sum(r['paired'] for r in use),
                       common_mean=np.mean(common),common_peak=np.max(abs(common)),common_up=np.sum(common>0),
                       ppm=m,error=err,z=m/err,chi2=u@((h-m)**2),peak_sector=use[peak]['sector'],
                       drop=(h[drop]@u[drop])/np.sqrt(u[drop].sum()) if drop.any() else None)


def run(smoke,preview,workers):
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/'lead_detector'
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=list(tasks(preview,pins))
    print('Detectors',len(jobs),sum(len(j[-1]) for j in jobs),flush=True)
    epochs=[]
    offsets=[]
    choices=[]
    others=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(a,b,c,d,inputs) in enumerate(pool.map(one,jobs)):
            for f,v in inputs.items():
                assert pins.setdefault(f,v)==v
            epochs+=a
            offsets+=b
            choices+=c
            others+=d
            print('Sector',jobs[j][0][0],len(a),len(c),len(d),flush=True)
    summary=list(combine(epochs))+list(combine(epochs,True))
    assert len(epochs)==len({(r['test_id'],r['sector']) for r in epochs})
    assert sum(v['paired'] for v in epochs)==len(others)
    files={}
    for key,rows in [('summary',summary),('visits',epochs),('offsets',offsets),('stars',choices),('peers',others)]:
        path=(root if smoke else CAT)/('lead_detector_'+key+'.csv.gz')
        write(path,clean(rows))
        files[path.name]=sha(path)
    counts=dict(rows=len(summary),epochs=len(epochs),offsets=len(offsets),comparisons=len(choices),
            fits=len(others),detectors=len(jobs),attempts=Counter(q['status'] for q in choices),
            measured=Counter(q['status'] for q in epochs))
    dump(root/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
