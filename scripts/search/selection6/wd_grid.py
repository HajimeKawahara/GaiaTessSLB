"""Complete the timing coverage of repeated WD crossings by adaptive sampling.

Use the high-sensitivity sample and the references. Keep every repeated
WD template in the larger timing grid. For stars with few accessible
models, independently resample the original covariance until reaching
the target number of clocks and of strong crossings or the fixed limit.
No observed sign, phase statistic, simulated pulse or timing residual
enters the stopping condition. This is a search grid, not a posterior.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.lib import recfunctions as rfn
from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump,orbits
from . import wd_panel as panel,draw_search as ds,draw_injections as di
from . import draw_kernel as dk,dense_grid as dg,opportunity_lens as ol
from .catalog import write
from .epoch_checks import pin

SEED=640972
WANTED=2048
STRONG=128
MAX_BATCHES=256
CAP=4096


class RandomStream(di.SeparateDraws):
    def __init__(self,j):
        self.random=SimpleNamespace(default_rng=lambda seed:np.random.default_rng([*seed,SEED,j]))


def original(packed):
    return packed[(packed['model']==0)&(packed['count']>=2)]


def augment(data,batch):
    return rfn.append_fields(data,'batch',np.full(len(data),batch,np.int32),usemask=False)


def reduced(data,sid):
    old=data['batch']==0
    if np.count_nonzero(~old)<=CAP:
        return data
    # Retain all old clocks. If the reserve is oversubscribed, first
    # preserve the high-sensitivity crossings. Uniform within each class.
    rng=np.random.default_rng([SEED,int(sid),479])
    new=np.flatnonzero(~old)
    rng.shuffle(new)
    weak=data['nominal'][new]<panel.MINIMUM
    new=new[np.argsort(weak,kind='stable')[:CAP]]
    indices=old.copy()
    indices[new]=True
    return data[indices]


def proposal(record,star,rates,j):
    with patch.object(orbits,'np',RandomStream(j)):
        z=orbits.sample(record,star,dg.DRAWS)
    z['usable_nsbh']=np.zeros_like(z['usable_nsbh'])
    bank=dk.bank(z)
    n,snr=dg.visibility(bank,rates)
    keep=(n>=2)&(snr>=dg.MINIMUM)
    stats=dict(batch=j,physical=len(z['period']),positive=len(bank.draw),n_selected=int(sum(keep)),
               strong=int(sum(keep&(snr>=panel.MINIMUM))),best=float(snr[n>=2].max(initial=0.)))
    if not keep.any():
        return stats,None
    return stats,augment(dg.pack(z,bank,n,snr,keep),j)


def measure(item):
    job,record,stellar,reference,limit=item
    meta,_,_,curves=ds.read(job)
    sid=meta['source_id']
    rates,_=ol.rates_for(curves,{},job[2])
    clock=original(reference)
    total=len(clock)
    bright=int(sum(clock['nominal']>=panel.MINIMUM))
    assert bright and total
    blocks=[augment(clock,0)]
    batches=[]
    # Width and cadence determine the sector grid. For all retained
    # shapes the minimum period already passes the support test.
    base=dk.lc.map_times
    cached={}
    def grid(v,s,w,mu,p):
        assert w<.12*p
        key=(s,w,mu)
        if key not in cached:
            cached[key]=base(v,s,w,mu,p)
        return cached[key]
    with patch.object(dk.lc,'map_times',grid):
        for j in range(1,limit+1):
            if total>=WANTED and bright>=STRONG:
                break
            a,piece=proposal(record,stellar,rates,j)
            batches.append(dict(source_id=sid,tic_id=meta['tic_id'],**a))
            if piece is not None:
                blocks.append(piece)
                total+=a['n_selected']
                bright+=a['strong']
    full=np.concatenate(blocks)
    x=reduced(full,sid)
    assert len(full)==total and np.array_equal(x[:len(clock)]['draw'],clock['draw'])
    assert np.all(x['count']>=2) and np.all(x['model']==0) and np.all(x['nominal']>=dg.MINIMUM)
    info={k:meta[k] for k in ('source_id','tic_id','g_mag','sample','control_tic','flag_bits',
                               'window_repeat6_draws','series')}
    info.update(earlier=len(clock),earlier_strong=int(sum(clock['nominal']>=panel.MINIMUM)),
                batches=len(batches),proposed=total,proposed_strong=bright,selected=len(x),
                strong=int(sum(x['nominal']>=panel.MINIMUM)),best=max(x['nominal']),
                max_epochs=int(max(x['count'])),grid_visits=int(x['count'].sum()),
                reached=total>=WANTED and bright>=STRONG)
    return clean((info,batches)),x


def jobs(pins,limit):
    stars,selected=panel.inputs(pins)
    records,stellar=di.star_inputs(pins,stars)
    path=OUT/'dense_grid/models.npz'
    pin(pins,path)
    # Process sparsely sampled targets first.
    work=sorted(dg.jobs(pins,stars),key=lambda job:(
        int(selected[job[0]['source_id']]['wd_strong']),int(selected[job[0]['source_id']]['wd_repeat'])))
    with np.load(path) as data:
        for job in work:
            sid=job[0]['source_id']
            yield job,records[sid],stellar[sid],data[sid],limit


def unpack(x):
    # Each independent batch restarts draw numbering. Use the row index
    # internally. Report the pair (batch,draw) in the output tables.
    bank=SimpleNamespace(**{k:x[k] for k in x.dtype.names})
    bank.draw=np.arange(len(x))
    z=dict(branch=x['branch'],impact=x['impact'],m2=x['mass'])
    return bank,z


def run(smoke,limit,workers,batches):
    assert 1<=batches<=MAX_BATCHES and (smoke or (not limit and batches==MAX_BATCHES))
    dest=(OUT/'smoke' if smoke else OUT)/'wd_grid'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(pins,batches))
    if limit:
        tasks=tasks[:limit]+tasks[-4:]
    print('Targets',len(tasks),'inputs',len(pins),'batch limit',batches,flush=True)
    rows=[]
    history=[]
    banks={}
    with ProcessPoolExecutor(workers) as pool:
        for j,((q,attempts),x) in enumerate(pool.map(measure,tasks),1):
            sid=q['source_id']
            assert sid not in banks
            banks[sid]=x
            rows.append(q)
            history.extend(attempts)
            if j<=5 or j%5==0:
                print(j,q['tic_id'],q['selected'],q['strong'],q['batches'],len(history),flush=True)
    path=dest/'models.npz'
    np.savez_compressed(path,**banks)
    files={path.name:sha(path)}
    for tag,data in [('grid',rows),('batches',history)]:
        file=(dest if smoke else CAT)/('wd_'+tag+'.csv.gz')
        write(file,data)
        files[file.name]=sha(file)
    stats=dict(stars=len(rows),added_batches=len(history),extra_draws=len(history)*dg.DRAWS,
               augmented=sum(q['batches']>0 for q in rows),reached=sum(q['reached'] for q in rows),
               models=sum(q['selected'] for q in rows),visits=sum(q['grid_visits'] for q in rows),
               strong=sum(q['strong'] for q in rows))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=6)
    cli.add_argument('--batches',type=int,default=MAX_BATCHES)
    run(**vars(cli.parse_args()))
