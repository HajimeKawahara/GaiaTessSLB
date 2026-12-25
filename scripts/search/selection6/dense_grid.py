"""A denser OpenOrbit timing test for the stars without checked NSS solutions.

Retain every positively predicted WD or point-lens draw with quadrature
S/N at least three in the filtered sectors. The filter variances come
from the data, without a sign or observed amplitude requirement.
Resample even the stars without a positive crossing in the smaller set.
Use both possible nodes and a separate seed from the injections.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump,orbits
from . import draw_kernel as dk,draw_search as ds,draw_injections as di,opportunity_lens as ol
from .census import source
from .catalog import write

DRAWS=65536
SEED=843614
MINIMUM=3.


def sample(pins):
    x=[q for q in source(CAT/'census.csv.gz',pins) if (q['control_tic'] or q['no_nss_solution']=='True')
       and int(q['total_sectors']) and q['primary_scale']=='FLAME']
    assert len(x)==len({r['source_id'] for r in x})==9776 and sum(int(q['total_sectors']) for q in x)==53710
    assert sum(bool(q['control_tic']) for q in x)==4
    return sorted(x,key=lambda r:(not r['control_tic'],int(r['source_id'])))


def jobs(pins,stars):
    with patch.object(ds,'population',lambda _:stars):
        tasks=ds.tasks(pins)
    assert [q[0]['source_id'] for q in tasks]==[q['source_id'] for q in stars]
    return tasks


class LargerDraws(di.SeparateDraws):
    random=SimpleNamespace(default_rng=lambda seed:np.random.default_rng([*seed,SEED]))


def resample(record,star):
    with patch.object(orbits,'np',LargerDraws()):
        z=orbits.sample(record,star,DRAWS)
    bank=dk.bank(z)
    return z,bank


def visibility(bank,rates):
    """At most one supported sector per orbit cycle for each model."""
    n=np.zeros(len(bank.draw),int)
    sn=np.zeros(len(n))
    for g in dk.prepare(bank,rates):
        j=g.idx[g.entries[:,0]]
        inv=1./np.concatenate([m.error for m in g.grids])
        h=bank.amp[j]*inv[g.entries[:,2]+g.entries[:,5]]
        n+=np.bincount(j,minlength=len(n))
        sn+=np.bincount(j,weights=h*h,minlength=len(n))
    return n,np.sqrt(sn)


def pack(z,bank,n,snr,keep):
    i=bank.draw[keep]
    values=dict(draw=i,branch=z['branch'][i],mass=z['m2'][i],impact=z['impact'][i],
                count=n[keep],nominal=snr[keep])
    for k in ('width','shape','amp','mu','model','period','center'):
        values[k]=getattr(bank,k)[keep]
    return np.rec.fromarrays(list(values.values()),names=','.join(values))


def unpack(rows):
    bank=SimpleNamespace(**{k:rows[k] for k in rows.dtype.names})
    # draw_search.view indexes shape and mass by the original draw number.
    # Keep that index even when the same draw supported both models.
    z={}
    for src,k in [('mass','m2'),('branch','branch'),('impact','impact')]:
        x=np.zeros(int(rows['draw'].max())+1,dtype=rows[src].dtype)
        x[rows['draw']]=rows[src]
        assert np.array_equal(x[rows['draw']],rows[src])
        z[k]=x
    return bank,z


def measure(task):
    job,record,star=task
    meta,previous,_,curves=ds.read(job)
    assert all(np.array_equal(v,previous[k]) for k,v in orbits.sample(record,star).items() if k in previous)
    z,bank=resample(record,star)
    assert not np.array_equal(z['period'][:len(previous['period'])],previous['period'])
    rates,status=ol.rates_for(curves,{},job[2])
    n,snr=visibility(bank,rates)
    keep=snr>=MINIMUM
    rep=keep&(n>=2)
    first=int(meta['window_positive_draws'])
    if not first:
        meta['group']='no_original_draw'
    raw=dict(meta,sectors=len(status),curves=len(rates),physical_draws=len(z['period']),
             positive_draws=int(z['usable'].sum()),models=bank.all,width_ok=len(n),
             covered_models=int(sum(n>0)),repeated_models=int(sum(n>=2)),
             selected=int(sum(keep)),repeat_selected=int(sum(rep)),
             wd=int(sum(keep&(bank.model==0))),point=int(sum(keep&(bank.model==1))),
             grid_visits=int(n[keep].sum()),unique_draws=len(np.unique(bank.draw[keep])),
             best=float(snr.max(initial=0.)),best_repeat=float(snr[n>=2].max(initial=0.)))
    if not keep.any():
        return clean(raw),None
    return clean(raw),pack(z,bank,n,snr,keep)


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    folder=(OUT/'smoke' if smoke else OUT)/'dense_grid'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    stars=sample(pins)
    if preview:
        stars=stars[:4]+[stars[i] for i in np.linspace(4,len(stars)-1,preview,dtype=int)]
    fits,stellar=di.star_inputs(pins,stars)
    items=jobs(pins,stars)
    work=[(a,fits[a[0]['source_id']],stellar[a[0]['source_id']]) for a in items[:limit]]
    print('Ready',len(work),len(pins),'inputs',flush=True)
    rows=[]
    banks={}
    total=0
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,b) in enumerate(pool.map(measure,work),1):
            rows.append(r)
            if b is not None:
                total+=len(b)
                banks[r['source_id']]=b
            if i%100==0 or i<=5:
                print(i,r['tic_id'],len(banks),total,flush=True)
    path=folder/'models.npz'
    np.savez_compressed(path,**banks)
    table=(folder if smoke else CAT)/'dense_grid.csv.gz'
    write(table,rows)
    files={k.name:sha(k) for k in (table,path)}
    stats=dict(stars=len(rows),sectors=sum(q['sectors'] for q in rows),selected=len(banks),
               repeated=sum(q['repeat_selected']>0 for q in rows),positive=sum(q['positive_draws']>0 for q in rows),
               selected_groups=Counter(q['group'] for q in rows if q['selected']),
               repeat_groups=Counter(q['group'] for q in rows if q['repeat_selected']),
               draws=DRAWS,models=total,visits=sum(q['grid_visits'] for q in rows))
    dump(folder/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',type=int,default=0)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))
