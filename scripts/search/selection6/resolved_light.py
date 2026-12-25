"""Look for an independent change in each resolved Gaia neighbour.

Keep all available G, BP and RP epochs, including flagged measurements.
The target TIC and the resolved DR4 source are separate identifiers. A
flux ratio based on mean RP is an illustrative scale only, ignoring the
TESS passband, colour changes, pixel weights and changes in source
position. It is not a TESS deblending correction.
"""
import argparse
from collections import Counter,defaultdict
import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import gaia_light as light,gaia_windows,resolved_sources as rs
from .catalog import write
from .census import source


def links(preview,pins):
    schedule=defaultdict(dict)
    entries=[]
    def add(parent,tic,origin,key,sign,p,t,w):
        if tic not in rs.FIELDS:
            return
        x=tuple(map(float,[p,t,w]))
        plans=schedule[parent]
        if x not in plans:
            plans[x]=parent+'.phase.'+str(len(plans))
        entries.append(dict(parent=parent,target_tic=tic,origin=origin,key=key,sign=sign,
                            phase=plans[x],period_days=x[0],center_btjd=x[1],width_days=x[2]))
    for r in gaia_windows.clocks(preview,pins):
        add(r['source_id'],r['tic_id'],r['origin'],r['key'],r['sign'],r['period_days'],r['center_btjd'],r['width_days'])
    for name in ['follow_review.csv.gz','dispositions.csv','faint/dispositions.csv','edge/dispositions.csv']:
        for r in source(CAT/name,pins):
            add(r['source_id'],r['tic_id'],r.get('stage') or name,r.get('test_id') or r.get('event_id'),
                r.get('sign',1),r['period_days'],r['center_btjd'],r.get('duration_days') or r.get('fit_duration_days'))
    assert len(set((r['parent'],r['origin'],r['key']) for r in entries))==len(entries)
    return entries,schedule


def summarize(meta,records):
    row=dict(meta)
    for b in light.BANDS:
        for mask in ('use','strict'):
            part=[r for r in records if r['band']==b and r[mask]]
            key=b+'_'+mask+'_'
            row[key+'count']=len(part)
            if not part:
                continue
            y=np.array([r['flux'] for r in part])
            m=np.median(y)
            if m<=0.:
                continue
            d=y/m-1.
            row[key+'median']=m
            row[key+'mad']=1.482602218505602*np.median(abs(d))
            row[key+'rise']=d.max()
            row[key+'fall']=d.min()
            row[key+'bright_btjd']=part[np.argmax(d)]['btjd']
            if 'rp_ratio' in meta:
                row[key+'rise_rp_ppm']=d.max()*1.e6*meta['rp_ratio']
    return row


def run(preview,smoke):
    assert smoke or not preview
    pins={}
    stars=rs.selected(pins)
    data=rs.bundles(pins)
    available={r['source_id'] for r in stars if r['has_epoch_photometry'].lower()=='true'}
    assert data.keys()<=available and (preview or data.keys()==available)
    refs,clocks=links(preview,pins)
    tests=[]
    epochs=[]
    measures=[]
    targets=[]
    for row in stars:
        tic=row.pop('tic_id')
        sid=row['source_id']
        target=row['parent']
        if sid not in data:
            if preview:
                continue
            assert sid not in available
        row.update(target_tic=tic)
        sample=light.samples(sid,'',data.get(sid,[])) if sid in data else []
        targets.append(summarize(row,sample))
        for v in sample:
            v.update(target_tic=tic,parent=target)
        if not preview:
            assert clocks[target]
        for (p,t,w),phase in clocks[target].items():
            event=dict(clock=sid+'.'+phase,source_id=sid,phase=phase,target_tic=tic,parent=target,
                       period_days=p,center_btjd=t,width_days=w)
            for b in light.BANDS:
                for mask in ('use','strict'):
                    result,near=light.measure(event,b,sample,mask)
                    if 'ppm' in result and 'rp_ratio' in row:
                        result['nominal_rp_ppm']=result['ppm']*row['rp_ratio']
                        result['nominal_rp_error']=result['error_ppm']*row['rp_ratio']
                    for win in near:
                        assert not win.pop('tic_id')
                        win.update(target_tic=tic,parent=target,phase=phase)
                    measures.append(result)
                    epochs+=near
        for r in sample:
            assert not r.pop('tic_id')
        tests.extend(sample)
    assert tests and measures and epochs
    dest=(OUT/'smoke' if smoke else OUT)/'resolved_light'
    dest.mkdir(exist_ok=True,parents=True)
    files={}
    for key,items in [('sources',targets),('samples',tests),('links',refs),('tests',measures),('epochs',epochs)]:
        path=(dest if smoke else CAT)/('resolved_'+key+'.csv.gz')
        write(path,clean(items))
        files[path.name]=sha(path)
    counts=dict(fields=len({r['parent'] for r in targets}),members=len(targets),
                samples=len(tests),tests=len(measures),links=len(refs),epochs=len(epochs),
                covered=Counter(v['band'] for v in measures if v['mask']=='use' and v['inside']),
                g_stars=len({v['source_id'] for v in measures if v['mask']=='use' and v['inside'] and v['band']=='g'}))
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
