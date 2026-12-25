"""Independent bookkeeping for the denser missing-NSS clock and pulse grids."""
from collections import Counter,defaultdict
import math

import numpy as np
from . import CAT,OUT
from .check_draws import category,values
from .check_review import archive
from .rechecks import by_columns
from .validate import rows,table,yes,close


def grid(preview=False):
    base=archive(preview,'dense_grid')
    path=(OUT/'smoke' if preview else OUT)/'dense_grid'
    stars=table(base/'dense_grid.csv.gz')
    census={r['source_id']:r for r in rows(CAT/'census.csv.gz') if (r['control_tic'] or
            yes(r['no_nss_solution'])) and r['primary_scale']=='FLAME' and int(r['total_sectors'])}
    assert len(census)==9776 and (stars.keys()<=census.keys() if preview else stars.keys()==census.keys())
    total=0
    repeats=0
    allvisits=0
    with np.load(path/'models.npz') as data:
        selected={sid for sid,q in stars.items() if int(q['selected'])}
        assert len(data.files)==len(selected) and set(data.files)==selected
        for sid,q in stars.items():
            r=census[sid]
            assert q['group']==(category(r) if int(r['window_positive_draws']) else 'no_original_draw')
            assert all(q[k]==r[k] for k in ('tic_id','g_mag','flag_bits','sample','no_nss_solution','control_tic'))
            assert int(q['curves'])<=int(q['sectors'])==int(r['total_sectors'])
            assert int(q['positive_draws'])<=int(q['physical_draws'])<=131072
            assert int(q['physical_draws'])%2==0
            assert 0<=int(q['repeat_selected'])<=int(q['repeated_models'])<=int(q['covered_models'])
            assert 0<=int(q['selected'])<=int(q['covered_models'])<=int(q['width_ok'])<=int(q['models'])
            assert int(q['unique_draws'])<=int(q['positive_draws'])<=int(q['models'])<=2*int(q['positive_draws'])
            assert float(q['best'])>=float(q['best_repeat'])>=0.
            assert bool(int(q['selected']))==(float(q['best'])>=3.)
            assert bool(int(q['repeat_selected']))==(float(q['best_repeat'])>=3.)
            if sid not in selected:
                assert all(int(q[k])==0 for k in ('point','wd','grid_visits','unique_draws'))
                continue
            x=data[sid]
            assert len(x)==int(q['selected'])==int(q['point'])+int(q['wd'])
            assert int(q['wd'])==np.count_nonzero(x['model']==0)
            assert np.all(np.isin(x['model'],(0,1)))
            assert len(np.unique(x['draw']))==int(q['unique_draws'])
            assert len(np.unique(x['draw']*2+x['model']))==len(x)
            assert x['draw'].min()>=0 and x['draw'].max()<int(q['physical_draws'])
            assert np.array_equal(x['branch'],x['draw']//(int(q['physical_draws'])//2))
            mass=x['mass']
            assert np.all((mass>=np.where(x['model']==0,.3,1.2))&(mass<=np.where(x['model']==0,1.4,100.)))
            assert np.all((x['impact']>=0)&(x['impact']<1.)&(x['mu']>0.))
            assert np.allclose(x['impact']**2+x['mu']**2,1.,rtol=0.,atol=1.e-12)
            w=x['width']
            assert np.all((w>0.)&(np.maximum(w,x['shape'])<.12*x['period']))
            assert np.allclose(x['shape'],.2*1.2**np.rint(np.log(w/.2)/math.log(1.2)))
            assert np.all((x['amp']>0.)&(x['nominal']>=3.)&(x['count']>0))
            close(max(x['nominal']),q['best'])
            mask=x['count']>=2
            assert sum(mask)==int(q['repeat_selected'])
            if mask.any():
                close(max(x['nominal'][mask]),q['best_repeat'])
                repeats+=1
            assert x['count'].sum()==int(q['grid_visits'])
            total+=len(x)
            allvisits+=int(q['grid_visits'])
    return dict(stars=len(stars),selected=len(selected),repeated=repeats,models=total,visits=allvisits)


def chosen(p,v):
    assert p['model']==('wd','point')[v['model']]
    for field,k in [('draw','draw'),('period_days','period'),('center_btjd','center'),
                     ('duration_days','width'),('expected','amp')]:
        close(p[field],v[k])
    if 'grid_width' in p:
        for field,k in [('branch','branch'),('impact','impact'),('m2','mass'),('selected','count'),
                         ('grid_width','shape'),('nominal_grid','nominal')]:
            close(p[field],v[k])


def search(preview=False):
    base=archive(preview,'dense_search')
    root=OUT/'smoke' if preview else OUT
    stars=table(archive(preview,'dense_grid')/'dense_grid.csv.gz')
    tests=by_columns(base/'dense_winners.csv.gz','source_id rule sign')
    inventory=by_columns(base/'dense_noise.csv.gz','source_id sector')
    sectors=Counter(k[0] for k in inventory)
    used=Counter(k[0] for k,r in inventory.items() if r['status']=='measured')
    grouped=defaultdict(list)
    for r in rows(base/'dense_visits.csv.gz'):
        grouped[r['test_id']].append(r)
    assert len(tests)==len(grouped)
    expected=set()
    with np.load(root/'dense_grid/models.npz') as f:
        for sid,r in stars.items():
            if not int(r['selected']) or (preview and sid not in sectors):
                continue
            assert sectors[sid]==int(r['sectors']) and used[sid]==int(r['curves'])
            x=f[sid]
            for rule in (('all','repeat','free') if int(r['repeat_selected']) else ('all',)):
                for sign in ('1','-1'):
                    key=(sid,rule,sign)
                    p=tests[key]
                    expected.add(key)
                    assert p['group']==r['group'] and p['tic_id']==r['tic_id']
                    j=int(p['slot'])
                    assert 0<=j<len(x)
                    chosen(p,x[j])
                    visit=grouped[p['test_id']]
                    assert all(inventory[sid,v['sector']]['product']==v['product'] for v in visit)
                    close(p['nominal_grid'],math.sqrt(sum((float(p['expected'])/float(v['grid_error']))**2
                                                         for v in visit)))
                    values(p,visit)
    assert expected==tests.keys() and sectors.keys()=={k[0] for k in tests}
    for rule in ('all','repeat','free'):
        with np.load(root/'dense_search'/(rule+'.npz')) as data:
            ids=list(map(str,data['source_id']))
            scores=data['scores']
            assert len(ids)==len(set(ids)) and set(ids)=={k[0] for k in tests if k[1]==rule}
            assert scores.shape==(len(ids),int(next(iter(tests.values()))['trials'])+1,2)
            assert preview or scores.shape[1]==1024
            assert np.isfinite(scores).all()
            for j,sid in enumerate(ids):
                for i,sign in enumerate(('1','-1')):
                    p=tests[sid,rule,sign]
                    s=scores[j,:,i]
                    close(p['score'],s[0])
                    assert np.count_nonzero(s[1:]>=s[0]-1.e-10)==int(p['ge'])
                    close(p['tail'],(1.+int(p['ge']))/len(s))
    return dict(stars=len(sectors),sectors=len(inventory),tests=len(tests),
                visits=sum(map(len,grouped.values())),trials=scores.shape[1]-1)


def injections(preview=False):
    base=archive(preview,'dense_injections')
    cases=table(base/'dense_injection_cases.csv')
    truth={q['source_id']:q for q in rows(CAT/'draw_injection_cases.csv') if q['status']=='injected'}
    norm=table(CAT/'draw_sensitivity.csv')
    previous=by_columns(CAT/'draw_injection_results.csv','source_id scale')
    fits=by_columns(base/'dense_injection_results.csv','source_id rule scale')
    selected=table(CAT/'dense_grid.csv.gz')
    totals=by_columns(base/'dense_injection_summary.csv','approach group scale snr_bin')
    detections=defaultdict(list)
    events=defaultdict(list)
    for v in rows(CAT/'draw_injection_events.csv'):
        events[v['source_id']].append(float(v['center_btjd']))
    for v in rows(base/'dense_injection_times.csv'):
        detections[v['source_id'],v['rule'],v['scale']].append(v)
    assert cases.keys()<=truth.keys() and (preview or len(truth)==len(cases)==550)
    reference={}
    if not preview:
        for q in rows(CAT/'dense_winners.csv.gz'):
            if q['source_id'] in cases and q['sign']=='1':
                reference[q['source_id'],q['rule']]=q
    expected=set()
    with np.load(OUT/'dense_grid/models.npz') as f:
        for sid,info in cases.items():
            source=truth[sid]
            g=info['group']
            assert g==source['group'] and info['events']==source['events']
            assert info['ideal_snr']==norm[sid]['ideal_snr']
            assert info['earlier_matched']==norm[sid]['matched']
            assert 0<=int(info['similar'])<=int(info['matched'])<=int(info['available'])
            assert int(info['available'])==int(selected[sid]['selected' if g=='one' else 'repeat_selected'])
            bank=f[sid] if sid in f else None
            if int(info['available']):
                assert int(info['best_visits'])==bank[int(info['best_slot'])]['count']
                n=max(int(info['best_visits']),int(info['events']))
                close(info['best_share'],int(info['best_hits'])/n)
                assert bool(int(info['matched']))==(int(info['best_hits'])*5>=4*n)
            for rule in (('all',) if g=='one' else ('repeat','free')):
                for scale in ('0.0','0.5','1.0','2.0'):
                    key=sid,rule,scale
                    expected.add(key)
                    p=fits[key]
                    assert all(p[k]==v for k,v in info.items())
                    assert p['preexisting']==fits[sid,rule,'0.0']['recovered']
                    assert p['earlier']==previous[sid,scale]['recovered']
                    assert p['earlier_zero']==previous[sid,'0.0']['recovered']
                    measured=p['status']=='tested'
                    assert measured==(key in detections)
                    if scale=='0.0':
                        assert measured==bool(int(info['available']))
                        if not preview:
                            assert measured==((sid,rule) in reference)
                            if measured:
                                raw=reference[sid,rule]
                                for field in ('score','slot','draw','tail','ge','period_days','center_btjd'):
                                    close(raw[field],p[field])
                    if not measured:
                        assert not any(yes(p[k]) for k in ('match','trigger','recovered'))
                        assert int(p['found'])==int(p['hits'])==0
                        assert (p['status']=='below sensitivity cut')==(bank is None)
                        continue
                    chosen(p,bank[int(p['slot'])])
                    times=detections[key]
                    assert len(times)==int(p['found'])==len({q['cycle'] for q in times})
                    assert len(times)>=int(p['need'])==int(source['need'])
                    for t in times:
                        close(float(p['center_btjd'])+float(p['period_days'])*int(t['cycle']),t['center_btjd'])
                    mask=np.abs(np.subtract.outer([float(q['center_btjd']) for q in times],
                                                  events[sid]))<=.5*float(source['duration_days'])
                    assert np.max(mask.sum(axis=1))<=1 and np.max(mask.sum(axis=0))<=1
                    assert int(p['hits'])==mask.sum()
                    assert yes(p['match'])==(5*mask.sum()>=4*max(mask.shape))
                    assert preview or int(p['trials'])==1023
                    close(p['tail'],(1.+int(p['ge']))/(1.+int(p['trials'])))
                    trigger=float(p['score'])>0 and float(p['tail'])<=(.01 if g=='one' else .05)
                    assert trigger==yes(p['trigger'])
                    assert yes(p['recovered'])==(yes(p['match']) and trigger)
    assert expected==fits.keys() and detections.keys()<=fits.keys() and len(totals)==112
    for (method,group,m,b),r in totals.items():
        def band(q):
            z=float(q['ideal_snr'])*float(m)
            return 'low' if z<3. else ('mid' if z<6. else 'high')
        eligible=[p for (sid,rule,k),p in fits.items() if k==m and (rule=='free')==(method=='free')
                  and (group=='all' or group==p['group']) and (b=='all' or b==band(p))]
        paired=[p for p in eligible if not yes(p['preexisting']) and not yes(p['earlier_zero'])]
        assert len(eligible)==int(r['injections']) and len(paired)==int(r['trials'])
        assert sum(p['status']=='tested' for p in paired)==int(r['tested'])
        for k,out in [('earlier_matched','earlier_possible'),('matched','possible'),('similar','similar')]:
            assert sum(int(p[k])>0 for p in paired)==int(r[out])
        for k,out in [('match','matches'),('earlier','earlier'),('trigger','triggers'),('recovered','recovered')]:
            assert sum(yes(p[k]) for p in paired)==int(r[out])
        assert sum(yes(p['recovered']) and not yes(p['earlier']) for p in paired)==int(r['gained'])
        assert sum(yes(p['earlier']) and not yes(p['recovered']) for p in paired)==int(r['lost'])
    high=totals['physical','all','1.0','high']
    return dict(stars=len(cases),fits=len(fits),visits=sum(map(len,detections.values())),bins=len(totals),
                strong=int(high['trials']),reachable=int(high['possible']),recovered=int(high['recovered']))

def gravity(preview=False,extra=False):
    """Recover selecting cuts, gravity scales and signed control ranks from the rows."""
    from .check_draws import review_flag
    stage='gravity_extra' if extra else 'gravity_grid'
    stem='gravity_extra_' if extra else 'gravity_'
    base=archive(preview,stage)
    path=(OUT/'smoke' if preview else OUT)/stage
    def relevant(r):
        if r['control_tic']:
            return not extra
        return yes(r['no_nss_solution'])!=extra and int(r['total_sectors']) and r['primary_scale']!='FLAME'
    census={r['source_id']:r for r in rows(CAT/'census.csv.gz') if relevant(r)}
    stars=table(base/(stem+'stars.csv.gz'))
    scales=by_columns(base/(stem+'scales.csv.gz'),'source_id scale')
    tests=by_columns(base/(stem+'winners.csv.gz'),'source_id rule sign')
    visits=defaultdict(list)
    for r in rows(base/(stem+'visits.csv.gz')):
        visits[r['test_id']].append(r)
    assert stars.keys()==census.keys() and len(stars)==(43 if extra else 27) and len(scales)==9*len(stars)
    assert len(visits)==len(tests)
    sectors=sum(int(v['sectors']) for v in stars.values() if not v['control_tic'])
    assert sectors==(280 if extra else 125)
    cases=['solar']+['g'+str(i) for i in range(8)]
    expect=set()
    for sid,q in stars.items():
        c=census[sid]
        assert c['tic_id']==q['tic_id'] and q['star_scale']==c['primary_scale']
        assert int(c['total_sectors'])==int(q['sectors'])
        assert q['control_tic'] or (c['primary_scale']=='solar_filter_only' and not c['primary_mass_msun'])
        block=[scales[sid,k] for k in cases]
        for name,key in [('visits','visits'),('selected','covered'),('repeat_selected','repeat')]:
            assert sum(int(x[key]) for x in block)==int(q[name])
        for i,r in enumerate(block):
            assert r['draws']==q['draws']
            assert int(r['wd'])+int(r['point'])==int(r['covered'])
            assert int(r['repeat'])<=int(r['covered'])<=int(r['width_ok'])<=int(r['models'])
            close(r['mass_grid'],1. if not i else 2.**(i-2))
            if i:
                close(r['logg_used'],q['logg_catalog'])
            else:
                assert float(r['radius_grid'])==1.
            # Recover surface acceleration in cgs from nominal solar constants.
            g=1.3271244e26/6.957e10**2*float(r['mass_grid'])/float(r['radius_grid'])**2
            close(math.log10(g),r['logg_used'])
        if not int(q['selected']):
            continue
        for rule in (('all','repeat','free') if int(q['repeat_selected']) else ('all',)):
            for sign in ('1','-1'):
                key=sid,rule,sign
                expect.add(key)
                r=tests[key]
                label,draw=divmod(int(r['draw']),2*int(q['draws']))
                assert int(r['draw_origin'])==draw and int(r['branch'])==draw//int(q['draws'])
                for k in ('mass_grid','radius_grid','logg_used'):
                    close(r[k],block[label][k])
                ev=visits[r['test_id']]
                values(r,ev)
                assert review_flag(r)==yes(r['review'])
                assert yes(r['scale'])==(int(r['selected'])==int(r['measured'])
                    and .33<=float(r['ratio'])<=3. and float(r['sum_gain'])>0.)
                close(r['nominal_grid'],float(r['expected'])*math.sqrt(sum(float(x['grid_error'])**-2 for x in ev)))
    assert tests.keys()==expect
    with np.load(path/'rotations.npz') as data:
        assert set(data.files)=={k[1]+'.'+k[0] for k in tests}
        for rule in ('all','repeat','free'):
            bank={s:data[rule+'.'+s] for s in stars if (s,rule,'1') in tests}
            controls=np.stack([a for s,a in bank.items() if not stars[s]['control_tic']])
            assert np.isfinite(controls).all()
            for s,x in bank.items():
                for i,sign in enumerate(('1','-1')):
                    r=tests[s,rule,sign]
                    trials=int(r['trials'])
                    assert trials==4095 or preview
                    assert x.shape==(trials+1,2)
                    z=x[0,i]
                    close(z,r['score'])
                    assert int(r['ge'])==int((x[1:,i]>=z-1.e-10).sum())
                    close(r['tail'],(1+int(r['ge']))/(1+trials))
                    if r['control_tic']:
                        assert not r['family_tail']
                        continue
                    assert int(r['family_stars'])==len(controls)
                    ge=np.any(controls[:,1:,i]>=z,axis=0).sum()
                    both=np.any(controls[:,1:]>=z,axis=(0,2)).sum()
                    assert ge==int(r['family_ge'])
                    close(r['family_tail'],(ge+1)/(trials+1))
                    close(r['either_tail'],(both+1)/(trials+1))
    eligible=[s for s,r in stars.items() if not r['control_tic'] and int(r['selected'])]
    return dict(stars=len(stars),scales=len(scales),eligible=len(eligible),sectors=sectors,
                repeated=sum(int(stars[s]['repeat_selected'])>0 for s in eligible),
                tests=len(tests),trials=trials,visits=sum(map(len,visits.values())),
                rises=sum(yes(r['review']) for r in tests.values() if r['sign']=='1' and not r['control_tic']))
