"""Examine the OpenOrbit uncertainty range outside the single-event sector.

Fix the selected time and duration. Compute one score map per sector
from the simultaneous bright-neighbor fit. Select periods on those
other sectors. Re-select for correlated control shifts with one shift
per sector shared across events and widths, separately for both signs.
"""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,ROOT,OUT,dump,sha
from . import anchor_frames,detector_inputs,differential,scene_fit as scene,detector_series
from . import anchor_stats as calc
from .catalog import write
from .epoch_checks import pin
from .census import source

SEED=260435
TRIALS=4095


def fields(pins,preview,tic):
    detector_inputs.grid(pins)
    pin(pins,OUT/'local_snr.so')
    seeds=defaultdict(list)
    folder=OUT/'smoke/anchor_clocks' if preview else CAT
    for r in source(folder/'anchor_clocks.csv',pins):
        if r['label']=='catalog' and (not tic or r['tic_id'] in tic):
            seeds[r['source_id']].append(r)
    stamps=defaultdict(dict)
    path=OUT/'smoke/anchor_frames/anchor_assets.csv.gz' if preview else CAT/'anchor_assets.csv.gz'
    if preview and not path.exists():
        for star,s,stamp in anchor_frames.inventory(pins):
            stamps[star['source_id']][s]=stamp
    else:
        for v in source(path,pins):
            stamps[v['source_id']][int(v['sector'])]=v
    for r in source(CAT/'census.csv.gz',pins):
        sid=r['source_id']
        if sid not in seeds:
            continue
        group=stamps[sid]
        if preview and not all(group.values()):
            continue
        try:
            pos=scene.fields.read(r,pins)
        except FileNotFoundError:
            if preview:
                continue
            raise
        assert group and len(group)==int(r['total_sectors'])
        for q in group.values():
            pin(pins,ROOT/q['file'],q['raw_sha256'])
        yield r,pos,seeds[sid],group


def prepare(star,pos,stamps):
    refs={}
    curves={}
    meta=[]
    for s,v in sorted(stamps.items()):
        row=dict(sector=s,source_id=star['source_id'],tic_id=star['tic_id'])
        if star['tic_id']=='63082902' and s==46:
            meta.append(dict(row,status='known moving object'))
            continue
        try:
            a=differential.detector(star,v,refs)
            design,members,radii=scene.design(a,pos,'bright')
            x,_,_,leverage,_=scene.fit(a,design)
            y,_=detector_series.decorrelate(x.flux,x.components)
        except (ValueError,np.linalg.LinAlgError) as exc:
            meta.append(dict(row,status=str(exc)))
            continue
        curves[s]=(x.times,y,x.cad)
        meta.append(dict(row,status='measured',cadence=x.cad,size=len(y),first=x.times[0],last=x.times[-1],
                         leverage=leverage,members=len(members),nearest=min(radii[1:],default=999.)))
    return refs,curves,meta


def compare(job):
    (star,positions,seeds,stamps),trials=job
    sid=star['source_id']
    refs,curves,measurements=prepare(star,positions,stamps)
    rng=np.random.default_rng([int(sid),SEED])
    rolls={s:np.r_[0.,rng.random(trials)] for s in curves}
    tested=[]
    rows=[]
    visits=[]
    nulls={}
    cache={}
    for seed in seeds:
        c,w,p=map(float,[seed[v] for v in ('center_btjd','duration_days','period_days')])
        drop=int(seed['seed_sector'])
        info={k:seed[k] for k in ['source_id','tic_id','seed_id','seed_sector','sample','control_tic',
                                  'new_source','no_nss_solution','flag_bits','kind','branch','openorbit_days',
                                  'duration_days','center_btjd']}
        info.update(frames=len(stamps),others=sum(s!=drop for s in curves))
        baseline=max((max(abs(t[0]-c),abs(t[-1]-c)) for s,(t,y,cad) in curves.items() if s!=drop),default=0.)
        dp=float(star['period_error_days'])
        ps=calc.period_grid(p,dp,w,baseline)
        part=[]
        for s,obs in curves.items():
            if s==drop:
                continue
            if (s,w) not in cache:
                cache[s,w]=calc.filtered(obs,w)
            part.extend(calc.pieces(s,c,ps,cache[s,w]))
        blocks=list(calc.unique(part,len(ps)))
        chosen,top,tally=calc.maxima(blocks,len(ps),rolls,trials+1)
        info.update(baseline=baseline,dp=dp,start=ps[0],stop=ps[-1],grid=len(ps),
                    tested=np.count_nonzero(tally),multiple=np.sum(tally>=2),largest=tally.max())
        tested.append(info)
        for label,index in chosen.items():
            best=calc.at_peak(blocks,index,c,ps[index])
            assert len(best)==tally[index] and not any(v['sector']==drop or v['cycle']==0 for v in best)
            record=calc.describe(label,best)
            val=top[label][0]
            assert np.isclose(record['merit'],val)
            controls=top[label][1:]
            nulls[label]=np.maximum(nulls.get(label,-np.inf),controls)
            ge=np.sum(controls>=val-1.e-9)
            rows.append(dict(info,statistic=label,period_days=ps[index],period_index=index,
                             trials=trials,ge=ge,tail=(ge+1.)/(1.+trials),median=np.median(controls),
                             p99=np.quantile(controls,.99),**record))
            visits.extend(dict(v,statistic=label,seed_id=seed['seed_id'],source_id=sid,tic_id=star['tic_id'])
                          for v in best)
    for q in rows:
        family=nulls[q['statistic']]
        q['star_ge']=np.sum(family>=q['merit']-1.e-9)
        assert q['star_ge']>=q['ge']
        q['star_tail']=(q['star_ge']+1.)/(1.+trials)
    table=[]
    if rows:
        table=[dict(source_id=sid,tic_id=star['tic_id'],trial=j+1,**{k:z[j] for k,z in nulls.items()})
               for j in range(trials)]
    return clean((tested,rows,visits,table,measurements,refs))


def run(smoke,preview,tic,workers,trials):
    assert smoke or not (preview or tic or trials!=TRIALS)
    dest=(OUT/'smoke' if smoke else OUT)/'anchor_scan'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    tasks=[(job,trials) for job in fields(pins,preview,tic)]
    print('Fields',len(tasks),'trials',trials,flush=True)
    assert tasks and trials>0
    ledger=[]
    tests=[]
    visits=[]
    maxima=[]
    sectors=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(a,b,c,d,e,refs) in enumerate(pool.map(compare,tasks),1):
            assert all(pins[k]==h for k,h in refs.items())
            ledger.extend(a)
            tests.extend(b)
            visits.extend(c)
            maxima.extend(d)
            sectors.extend(e)
            if j<=3 or j%10==0:
                print('Finished',j,len(ledger),len(tests),len(visits),len(maxima),flush=True)
    assert len(ledger)==len({v['seed_id'] for v in ledger})
    assert sum(q['measured'] for q in tests)==len(visits)
    assert len(maxima)==trials*len({q['source_id'] for q in tests})
    files={}
    for label,items in [('coverage',ledger),('peaks',tests),('visits',visits),
                        ('rotations',maxima),('sectors',sectors)]:
        path=(dest if smoke else CAT)/('anchor_scan_'+label+'.csv.gz')
        write(path,items)
        files[path.name]=sha(path)
    report=dict(stars=len(tasks),seeds=len(ledger),sectors=len(sectors),seed=SEED,rolls=trials,
                testable=sum(q['tested']>0 for q in ledger),repeated=sum(q['multiple']>0 for q in ledger),
                hypotheses=sum(q['grid'] for q in ledger),available=sum(q['tested'] for q in ledger),
                peaks=len(tests),visits=len(visits),maxima=len(maxima),
                status=Counter(q['status'] for q in sectors),
                below_one_percent=Counter(q['statistic'] for q in tests if q['star_tail']<.01))
    dump(dest/'checks.json',dict(summary=report,inputs=pins,files=files))
    print(report,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
