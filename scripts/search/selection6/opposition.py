"""Visit-level robustness and secondary eclipses in the recurrent queue.

A geometric transit at the two conjunctions must occur on the same
OpenOrbit draw. The rear-conjunction search never adjusts the orbit to
a dip. Both signs are kept. Extreme single visits have bounded leverage.
This is a conditional diagnostic, not a survey false alarm probability.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT, ROOT, OUT, CONTROL, load, dump, sha
from .catalog import write
from .diagnose import sectors
from .roster import BATCHES, records
from .windows import observations

DEST=OUT/'opposition'
ASTEROID=ROOT/'mceg/evidence/20261220/tic63082902/pixels/asteroid.json'
MASKED_TIC='63082902'


def masked(r,tic,epoch):
    return (tic==MASKED_TIC and r['sector']==46
            and abs(r['center_btjd']-epoch)<r['duration_days']/2)


def summaries(fits,tic,epoch):
    # On overlapping sectors, one measurement per independent conjunction.
    unique={}
    for f in sorted(fits,key=lambda r:(r['error_ppm'],r['sector'])):
        unique.setdefault(f['cycle'],f)
    visits=sorted(unique.values(),key=lambda f:f['cycle'])
    retained=[r for r in visits if not masked(r,tic,epoch)]
    before=summary(visits)
    after=summary(retained)
    fields=('cycles','positive','sectors','ppm','err','snr','other_snr',
            'min_sector_snr','odd_snr','even_snr','chi2dof')
    stats={k:after.get(k) for k in fields}
    stats.update(n_rows=len(fits),removed=len(visits)-len(retained),
                 all_snr=before.get('snr'),all_cycles=before['cycles'])
    if tic==MASKED_TIC:
        no46=summary([r for r in visits if r['sector']!=46])
        stats.update({'omit_s46_'+k:no46.get(k) for k in fields})
    return visits,retained,clean(stats)


def common(z,visits,stats):
    """Return possible transiting front draws and matched size tests."""
    w=visits[0]['duration_days']
    p=z['period']
    d=z['duration']
    dt=np.zeros(len(d))
    for f in visits:
        assert abs(f['duration_days']-w)<1.e-9
        dt=np.maximum(dt,abs((f['center_btjd']-z['t0']+p/2)%p-p/2))
    front=(z['impact']<1)&z['detached']&(d>0)
    timing=front & (dt<.5*(max(.02,w)+np.maximum(.02,d)))
    shape=timing & (d>w/2.2) & (d<w/.4)
    count=shape & (1.5e6*z['amplitude_point']>stats['ppm']-2*stats['err'])
    return timing,shape,count


def opposite(z):
    n=len(z['period'])//2
    ii=np.r_[n:2*n,0:n]
    assert len(ii)==len(z['period']) and np.all(z['branch'][:n]==0) and np.all(z['branch'][n:]==1)
    assert np.array_equal(z['period'][ii],z['period'])
    return ii


def signed(z,series,mask,epoch=None):
    """Empirical scatter in independent aligned windows, including nulls."""
    q=dict(z,usable=mask,amplitude=z['amplitude_point'])
    a=observations(q,series)
    if a is None:
        return {}
    k,n,y,err,sec=a
    if epoch is not None:
        c=z['t0'][k]+n*z['period'][k]
        keep=(sec!=46)|(abs(c-epoch)>=.5*z['duration'][k])
        k,n,y,err,sec=(x[keep] for x in (k,n,y,err,sec))
    if not len(k):
        return {}
    out={}
    ids,starts,count=np.unique(k,return_index=True,return_counts=True)
    for j,lo,size in zip(ids,starts,count):
        sl=slice(lo,lo+size)
        ratios=np.clip(y[sl]/err[sl],-8.,8.)
        inv=err[sl]**-2
        out[int(j)]=dict(n=int(size),z=float(np.sum(ratios)/np.sqrt(size)),
            after_positive=float((np.sum(ratios)-max(ratios))/np.sqrt(max(1,size-1))),
            after_negative=float((-np.sum(ratios)+min(ratios))/np.sqrt(max(1,size-1))),
            positive=int(np.sum(y[sl]>0)),negative=int(np.sum(y[sl]<0)),
            ppm=float(1.e6*np.average(y[sl],weights=inv)),err=float(1.e6/np.sqrt(inv.sum())),
            sectors=sec[sl].tolist(),cycle=n[sl].tolist(),
            btjd=(z['t0'][j]+n[sl]*z['period'][j]).tolist(),
            heights_ppm=(1.e6*y[sl]).tolist(),errors_ppm=(1.e6*err[sl]).tolist())
    return out


def join(front,back,ii,z,mask):
    """Keep the maximum with support from more than one cycle per sign."""
    both=[]
    for i,a in front.items():
        b=back.get(ii[i])
        if not b or min(a['n'],b['n'])<2:
            continue
        both.append((i,a,b))
    info=dict(both_measured=len(both))
    detail={}
    for name,sign in [('rear_dip',-1),('rear_bump',1)]:
        options=[]
        for i,a,b in both:
            secondary=b['positive' if sign>0 else 'negative']
            if a['positive']<.6*a['n'] or secondary<.6*b['n']:
                continue
            other=b['after_positive' if sign>0 else 'after_negative']
            strength=min(a['z']/4,a['after_positive']/2.5,sign*b['z']/4,other/2.5)
            options.append((strength,int(mask[i]),i,a,b,other))
        info[name+'_supported']=sum(opt[0]>=1. for opt in options)
        if not options:
            continue
        strength,scale,i,a,b,other=max(options)
        values=dict(draw=i,point_ok=bool(scale),compact=bool(z['usable'][i]),strength=strength,
                 period=z['period'][i],front_n=a['n'],front_z=a['z'],front_other=a['after_positive'],
                 front_ppm=a['ppm'],front_err=a['err'],front_width=z['duration'][i],
                 rear_n=b['n'],rear_z=sign*b['z'],rear_other=other,rear_ppm=b['ppm'],rear_err=b['err'],
                 rear_width=z['duration'][ii[i]],rear_phase=((z['t0'][ii[i]]-z['t0'][i])/z['period'][i])%1)
        info.update({name+'_'+k:v for k,v in values.items()})
        detail[name]=dict(front=a,rear=b)
    return info,detail


def compare(z,series,visits,stats,tic,epoch):
    timing,shape,broad=common(z,visits,stats)
    ii=opposite(z)
    rear=(z['impact'][ii]<1)&(z['duration'][ii]>0)
    gate=shape & rear & z['detached'] & (z['duration']<.3*z['period'])
    gate&=z['duration'][ii]<.3*z['period']
    info=dict(front_possible=timing.sum(),width_ok=shape.sum(),point_ok=broad.sum(),
              paired=gate.sum(),paired_scale=(gate&broad).sum(),paired_compact=(gate&z['usable']).sum())
    if not gate.any():
        return dict(info,both_measured=0),{}
    cut=epoch if tic==MASKED_TIC else None
    a=signed(z,series,gate,cut)
    b=signed(z,series,gate[ii],cut)
    info.update(front_measured=len(a),rear_measured=len(b))
    joined,detail=join(a,b,ii,z,broad)
    return {**info,**joined},detail


def job(args):
    sid,cases,epoch=args
    base=BATCHES[cases[0]['sample']]
    target=base/'targets'/(sid+'.json')
    before=base/'screen/targets'/(sid+'.json')
    window=OUT/'windows/targets'/(sid+'.json')
    data=load(before)
    t=load(target)
    assert data['signature']==sha(target)
    details={e['key']:e for e in data['detail']}
    zfile=ROOT/t['match']['orbit_sample_path']
    sources={str(p.relative_to(ROOT)):sha(p) for p in [target,before,zfile]}
    if any(r['kind']=='window' for r in cases):
        a=load(window)
        assert a['signature']==data['signature']
        details[a['event']['event_id']]=a['detail']
        sources[str(window.relative_to(ROOT))]=sha(window)
    with np.load(zfile) as f:
        z=dict(f)
    series=[]
    for s,lc in sectors(t,base):
        series.append((s['sector'],lc))
        path=base/'processed'/(s['sector']['label']+'.npz')
        sources[str(path.relative_to(ROOT))]=sha(path)
    rows=[]
    visits=[]
    pairs={}
    for r in cases:
        key=r['event_id']
        tic=r['tic_id']
        details_for_key=details[key]
        prefix=dict(event_id=key,source_id=sid,tic_id=tic,kind=r['kind'],prior=r['prior'],
                    no_nss_solution=r['no_nss_solution'],priority=r['priority'],
                    negative_flag=r['negative_flag'],rv_outcome=r['rv_outcome'])
        for label in ('measured','expected'):
            fits=details_for_key[label]['fits']
            original,good,stats=summaries(fits,tic,epoch)
            mode='detected' if label=='measured' else 'pred'
            out=dict(**prefix,width=mode,preferred=mode==r['preferred_width'],**stats)
            if not out['removed']:
                assert len(original)==len(fits) or len(original)==int(details_for_key[label]['raw']['cycles'])
                assert stats['cycles']==int(r['cycles' if mode=='detected' else 'pred_cycles'])
            for f in original:
                visits.append(dict(event_id=key,source_id=sid,tic_id=tic,width=mode,
                          omitted_asteroid=masked(f,tic,epoch),**f))
            if good and t['match']['primary_scale']=='FLAME':
                match,selection=compare(z,series,good,stats,tic,epoch)
                out.update(match)
                if selection:
                    pairs.setdefault(key,{})[mode]=selection
            rows.append(out)
    record=dict(source_id=sid,sources=sources,profiles=pairs,rows=rows,visits=visits)
    dump(DEST/'targets'/(sid+'.json'),clean(record))
    return sid


def run(workers,smoke,include):
    global DEST
    root=CAT
    if smoke:
        root=OUT/'smoke/catalog'
        DEST=OUT/'smoke/opposition'
    (DEST/'targets').mkdir(parents=True,exist_ok=True)
    table=list(records(root/'repeated.csv'))
    if include:
        table=[r for r in table if int(r['source_id']) in CONTROL or r['source_id'] in include]
    assert all(r['kind']!='single' for r in table)
    assert len({r['event_id'] for r in table})==len(table)
    by_source={}
    for r in table:
        by_source.setdefault(r['source_id'],[]).append(r)
    epoch=load(ASTEROID)['center_btjd']
    args=[(sid,block,epoch) for sid,block in by_source.items()]
    visits,rows,pins=[],[],{}
    with ProcessPoolExecutor(workers) as pool:
        for i,sid in enumerate(pool.map(job,args)):
            path=DEST/'targets'/(sid+'.json')
            record=load(path)
            assert record['source_id']==sid
            pins[sid]=sha(path)
            visits.extend(record['visits'])
            rows.extend(record['rows'])
            if (i+1)%100==0:
                print('Read',i+1,'sources',flush=True)
    assert len(rows)==2*len(table)
    assert {r['event_id'] for r in rows if r['preferred']}=={r['event_id'] for r in table}
    controls={r['event_id'] for r in records(root/'controls.csv')}
    known=[r for r in rows if r['event_id'] in controls]
    assert len(known)==8 and len(controls)==4
    assert all(r['removed']==(r['tic_id']==MASKED_TIC) for r in known)
    assert all(r['cycles']>=3 and r['snr']>=4 and r['other_snr']>=3
               for r in known if r['width']=='detected')
    counts=dict(events=len(table),sources=len(by_source),both_tests=len(rows),visits=len(visits))
    for k in ('point_ok','paired','paired_scale','both_measured','rear_dip_supported','rear_bump_supported'):
        keep=[r for r in rows if r.get(k,0)>0]
        counts[k+'_events']=len({r['event_id'] for r in keep})
        counts[k+'_stars']=len({r['source_id'] for r in keep})
    write(root/'opposition.csv',rows)
    write(root/'visits.csv.gz',visits)
    dump(DEST/'signatures.json',pins)
    dump(DEST/'summary.json',dict(counts=counts,asteroid=sha(ASTEROID),epoch_btjd=epoch,controls=known,
           signatures=sha(DEST/'signatures.json'),tables={name:sha(root/name) for name in
             ('repeated.csv','opposition.csv','visits.csv.gz')}))
    print(counts,flush=True)
    for r in known:
        print(r['tic_id'],r['width'],r['positive'],r['cycles'],
              round(r['ppm']),round(r['err']),'after',round(r['other_snr'],2),
              'paired',r.get('paired'),round(r.get('rear_dip_strength',-1.),2),
              'rear ppm',round(r.get('rear_dip_rear_ppm',0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('include',nargs='*')
    args=parser.parse_args()
    if args.include and not args.smoke:
        parser.error('Only use subsets with --smoke')
    run(**vars(args))
