"""Reconstruct the disjoint mission clock transfers from signed visit tables."""
from collections import Counter,defaultdict
import math

import numpy as np

from . import CAT,OUT
from .rechecks import by_columns
from .validate import rows,table,yes,close
from .check_pulse import amplitude


def proposals(stars,get):
    for stage,file,kind,bands in [
        ('pair_kepler_review','pair_kepler_review','pair',['tess']),
        ('pair_archive_review','pair_archive_review','pair',['pdc','sap']),
        ('pair_kepler_review','kepler_single_review','single',['tess']),
        ('kepler_orbits','kepler_winners','orbit',['tess'])]:
        for q in rows(get(stage,file+'.csv.gz')):
            if q['source_id'] not in stars:
                continue
            if kind=='single':
                if not yes(q['direct']):
                    continue
                case=q['event']
                p,c=q['p'],float(q['center_btjd'])+float(q['dt_a'])
                support=review=True
            else:
                case=q['test_id']
                p,c=q['period_days'],q['center_btjd']
                if kind=='orbit':
                    support,review=map(yes,(q['shape_review'],q['review']))
                    if not (yes(q['reference']) or support or int(q['measured']) and float(q['z'])>=4):
                        continue
                else:
                    support,review=map(yes,(q['shape'],q['strict']))
            for band in bands:
                yield (case,band),q,kind,p,c,support,review


def check_visits(r,values):
    s=int(r['sign'])
    p,c,w=map(float,(r['period_days'],r['center_btjd'],r['duration_days']))
    span=int(r['separation'])
    cycles=defaultdict(list)
    assert len(values)==int(r['sections'])
    for v in values:
        assert all(r[k]==v[k] for k in ('source_id','tic_id','sign','direction','band'))
        n=int(v['cycle'])
        close(c+n*p,v['center_btjd'])
        if span:
            close(.25*math.hypot(n/span,1.-n/span),v['anchor_scale'])
        if r['band']=='tess':
            assert v['product'] in ('supplied','added') and int(v['sector'])>0
        else:
            assert v['product']==r['band']
        cycles[n].append(v)
    assert len(cycles)==int(r['attempts'])
    selected=[]
    for entries in cycles.values():
        best=min(entries,key=lambda v:(v['status']!='measured',float(v['cadence']),int(v['sector'])))
        assert sum(yes(v['used']) for v in entries)==1 and yes(best['used'])
        selected.append(best)
    measured=[v for v in selected if v['status']=='measured']
    assert len(measured)==int(r['measured'])
    if not measured:
        assert not r['z'] and r['status']==('no measurement' if selected else 'outside')
        return False
    h,e,z=amplitude(measured)
    close(h,r['ppm'])
    close(e,r['error'])
    close(s*z,r['z'])
    assert sum(s*float(v['ppm'])>0 for v in measured)==int(r['positive'])
    pivot=max(measured,key=lambda q:s*float(q['z']))
    if len(measured)>1:
        close(s*amplitude([v for v in measured if v is not pivot])[2],r['drop1'])
    for label in ['','far_']:
        sub=[v for v in selected if v['local_status']=='measured' and v['local_'+label+'ppm']]
        if sub:
            x=amplitude(sub,'local_'+label+'ppm','local_'+label+'error')
            close(x[2],r['local_'+('remote_snr' if label else 'snr')])
    if span:
        scales=[float(v['anchor_scale']) for v in measured]
        close(min(scales),r['min_scale'])
        close(max(scales),r['max_scale'])
    grid=[v for v in measured if v['grid_ppm']]
    if len(grid)!=len(measured):
        assert r['status']=='outside grid'
        return False
    assert r['status']=='ranked'
    for q in grid:
        assert abs(float(q['grid_center'])-float(q['center_btjd']))<=float(q['step'])+1.e-8
    close(s*amplitude(measured,'grid_ppm','grid_error')[2],r['grid_z'])
    return (yes(r['train_support']) and float(r['z'])>=3. and float(r['grid_z'])>=2.5 and
            all(s*float(r[k] or 0.)>=2. for k in ('local_snr','local_remote_snr')) and float(r['tail'])<=.01)


def transfer(preview=False):
    def get(stage,name):
        return (OUT/'smoke'/stage if preview else CAT)/name
    stage='mission_transfer'
    stars=table(get(stage,'mission_stars.csv.gz'))
    goals=table(get('kepler_light','kepler_coverage.csv'))
    both={s for s,r in goals.items() if int(r['total_sectors']) and int(r['usable'])}
    assert stars.keys()<=both and (preview or stars.keys()==both)
    tests=by_columns(get(stage,'mission_clocks.csv.gz'),'test_id band')
    unique=set()
    monitored=defaultdict(list)
    for k,q,kind,p,c,support,review in proposals(stars,get):
        assert k not in unique
        unique.add(k)
        r=tests[k]
        monitored[r['source_id']].append(r)
        assert all(q[col]==r[col] for col in ('source_id','reference','tic_id','sign','number','new_source','no_nss_solution'))
        close(q['duration_days'],r['duration_days'])
        close(p,r['period_days'])
        close(c,r['center_btjd'])
        assert r['train_z']==q['z'] and r['train_ppm']==q['amplitude_ppm' if kind=='single' else 'ppm']
        assert r['kind']==kind and support==yes(r['train_support']) and review==yes(r['train_review'])
        assert r['direction']==('to_tess' if k[1]=='tess' else 'to_earlier')
        close(q['impact'] if kind=='orbit' else .5,r['impact'])
        assert int(r['separation'])==(int(q['separation']) if kind=='pair' else 0)
    assert tests.keys()==unique
    visits=defaultdict(list)
    for q in rows(get(stage,'mission_visits.csv.gz')):
        visits[q['test_id'],q['band']].append(q)
    assert visits.keys()<=unique
    statistics=Counter()
    for s,q in stars.items():
        values=monitored[s]
        assert len(values)==int(q['tested']) and len({v['test_id'] for v in values})==int(q['plans'])
        assert sum(bool(int(v['measured'])) for v in values)==int(q['measured'])
        assert sum(v['status']=='ranked' for v in values)==int(q['ranked'])
        assert sum(int(v['sections']) for v in values)==int(q['visits'])
    samples={}
    with np.load((OUT/'smoke' if preview else OUT)/stage/'shifts.npz') as archive:
        for key,r in tests.items():
            assert check_visits(r,visits[key])==yes(r['repeat'])
            statistics[r['status']]+=1
            if r['status']=='ranked':
                name='.'.join(key)
                z=archive[name]
                close(z[0],r['grid_z'])
                n=len(z)-1
                assert int(r['trials'])==n and (preview or n==2047) and np.isfinite(z).all()
                k=np.count_nonzero(z[1:]>=z[0]-1.e-9)
                assert k==int(r['ge'])
                close((1.+k)/(n+1.),r['tail'])
                samples[name]=z
        assert set(archive.files)==samples.keys()
    counts=by_columns(get(stage,'mission_counts.csv'),'band group sign')
    assert len(counts)==24
    for (band,g,sign),r in counts.items():
        def member(q):
            if q['sign']!=sign or q['band']!=band:
                return False
            return yes(q['reference']) if g=='reference' else (
                not yes(q['reference']) and (g=='all' or yes(q[g])))
        group=[v for v in tests.values() if member(v)]
        ranked=[v for v in group if v['status']=='ranked']
        assert len(group)==int(r['clocks']) and len({q['source_id'] for q in group})==int(r['stars'])
        assert len(ranked)==int(r['ranked'])
        assert sum(bool(int(q['measured'])) for q in group)==int(r['measured'])
        assert sum(yes(q['train_support']) for q in group)==int(r['support'])
        assert sum(yes(q['train_support']) and bool(int(q['measured'])) for q in group)==int(r['supported'])
        assert sum(yes(q['repeat']) for q in group)==int(r['repeat'])
        assert len({q['source_id'] for q in group if yes(q['repeat'])})==int(r['repeated'])
        if ranked:
            maximum=np.maximum.reduce([samples[v['test_id']+'.'+band] for v in ranked])
            close(maximum[0],r['high'])
            close(maximum[0],tests[r['test_id'],band]['grid_z'])
            for v in ranked:
                n=int(np.count_nonzero(maximum[1:]>=float(v['grid_z'])-1.e-9))
                assert int(v[g+'_ge'])==n
                close((1.+n)/len(maximum),v[g+'_tail'])
    return dict(stars=len(stars),tests=len(tests),visits=sum(map(len,visits.values())),status=dict(statistics),
                repeats=sum(yes(q['repeat']) for q in tests.values()))
