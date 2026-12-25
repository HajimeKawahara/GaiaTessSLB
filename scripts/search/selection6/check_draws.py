"""Reconstruct the orbit-sample comparisons from the delivered measurements."""
from collections import Counter,defaultdict
import math

import numpy as np

from . import CAT,OUT,ROOT,load
from .census import BATCH
from .roster import BATCHES
from .check_review import archive
from .check_lens import verify_maxima
from .rechecks import by_columns
from .validate import rows,table,yes,close


def gain(z,height):
    tail=.01/(5.*math.pi*(1.+(z/5.)**2))
    norm=.99/math.sqrt(2.*math.pi)
    return math.log((tail+norm*math.exp(-.5*(z-height)**2))/(tail+norm*math.exp(-.5*z*z)))


def category(r):
    if r['control_tic']:
        return 'control'
    if int(r['window_repeat6_draws']):
        return 'repeat6'
    if int(r['window_repeat_draws']):
        return 'fainter_repeat'
    return 'one' if int(r['window_observable_draws']) else 'uncovered'


def physical(a,r):
    d=int(r['draw'])
    assert int(r['branch'])==a['branch'][d]
    for field,variable in [('m2','m2'),('impact','impact'),('period_days','period'),
                           ('center_btjd','t0'),('duration_days','duration')]:
        close(r[field],a[variable][d])
    model=r['model']
    assert model in ('wd','point') and a['usable_wd' if model=='wd' else 'usable_nsbh'][d]
    b=float(r['impact'])
    assert 0.<=b<1.
    close(r['expected'],1.e6*a['amplitude_'+model][d]*(.4+.6*math.sqrt(1.-b*b))/.8)
    w=float(r['duration_days'])
    grid=.2*1.2**round(math.log(w/.2,1.2))
    close(grid,r['grid_width'])
    assert 0.<max(w,grid)<.12*float(r['period_days'])


def sample(path):
    target=load(path)['match']
    keys=('period','t0','impact','duration','m2','branch','usable_wd','usable_nsbh',
          'amplitude_wd','amplitude_point')
    with np.load(ROOT/target['orbit_sample_path']) as z:
        return {k:z[k] for k in keys}


def values(q,visits):
    assert len(visits)==int(q['selected'])==len({v['cycle'] for v in visits})
    sign=int(q['sign'])
    height=float(q['expected'])
    scores=[]
    valid=[]
    for v in visits:
        assert v['source_id']==q['source_id'] and v['tic_id']==q['tic_id']
        close(float(q['center_btjd'])+float(q['period_days'])*int(v['cycle']),v['center_btjd'])
        assert abs(float(v['center_btjd'])-float(v['grid_btjd']))<=.50001*float(v['step'])
        err=float(v['grid_error'])
        scores.append(gain(sign*float(v['grid_ppm'])/err,height/err))
        close(v['grid_gain'],scores[-1])
        if v['status']=='measured':
            valid.append(v)
            a,e,h,d=[float(v[k]) for k in ('raw_ppm','formal_ppm','shift','scale')]
            close(v['ppm'],a-h*e)
            close(v['error'],e*d)
            assert d>=1. and .78<=float(v['continuous_coverage'])<=1.22
            close(v['z'],float(v['ppm'])/float(v['error']))
            close(v['gain'],gain(sign*float(v['z']),height/float(v['error'])))
        else:
            assert v['status'] in ('gap','exact template unavailable') and not v['ppm']
    expected=sum(scores)
    if q['rule']=='repeat':
        assert len(visits)>=2
        expected=min(expected,math.sqrt(2.)*(expected-max(scores)))
    if q['rule']=='free':
        terms=[max(-7.,min(7.,sign*float(r['grid_ppm'])/float(r['grid_error']))) for r in visits]
        assert len(terms)>=2
        expected=min(sum(terms)/math.sqrt(len(terms)),
                     (sum(terms)-max(terms))*math.sqrt(2./(len(terms)-1)))
    close(q['score'],expected)
    assert len(valid)==int(q['measured'])
    if valid:
        peak=max(valid,key=lambda v:sign*float(v['z']))
        for label,picked in [('z',valid),('drop1',[v for v in valid if v is not peak]),
                             ('away',[v for v in valid if v['sector']!=peak['sector']])]:
            if not picked:
                assert not q[label]
                continue
            weight=sum(1./float(v['error'])**2 for v in picked)
            f=sum(float(v['ppm'])/float(v['error'])**2 for v in picked)
            close(q[label],sign*f/math.sqrt(weight))
            if label=='z':
                close(q['ppm'],f/weight)
                close(q['error'],weight**-.5)
                close(q['ratio'],sign*f/weight/height)
                close(q['nominal'],height*math.sqrt(weight))
                close(q['sum_gain'],sum(float(v['gain']) for v in valid))
    else:
        assert not q['ppm'] and not q['sum_gain']
    for name,prefix in [('near',''),('far','far_')]:
        local=[v for v in visits if v['local_status']=='measured' and (name=='near' or v['local_far_ppm'])]
        keys=['local_'+prefix+side+'_snr' for side in ('left','right')]
        if local and all(v[k] for v in local for k in keys):
            z=min(sign*sum(float(v[k]) for v in local)/math.sqrt(len(local)) for k in keys)
            close(z,q[name+'_min'])
        else:
            assert not q[name+'_min']


def search(preview=False):
    base=archive(preview,'draw_search')
    root=(OUT/'smoke' if preview else OUT)/'draw_search'
    stars=table(base/'draw_sources.csv.gz')
    tests=by_columns(base/'draw_winners.csv.gz','source_id rule sign')
    visits=defaultdict(list)
    for v in rows(base/'draw_visits.csv.gz'):
        visits[v['test_id']].append(v)
    assert len(tests)==len(visits)
    assert len(tests)==2*sum(yes(q['tested'])+yes(q['repeated']) for q in stars.values())
    inventory=by_columns(base/'draw_noise.csv.gz','source_id sector')
    sectors=Counter(k[0] for k in inventory)
    rates=Counter(k[0] for k,q in inventory.items() if q['status']=='measured')
    assert sectors.keys()==stars.keys()
    selected=0
    for r in rows(CAT/'census.csv.gz'):
        sid=r['source_id']
        if not ((r['control_tic'] or yes(r['no_nss_solution'])) and int(r['window_positive_draws'] or 0)
                and int(r['total_sectors'])):
            assert sid not in stars
            continue
        selected+=1
        if preview and sid not in stars:
            continue
        star=stars[sid]
        assert sectors[sid]==int(star['sectors'])==int(r['total_sectors'])
        assert rates[sid]==int(star['curves'])
        assert category(r)==star['group'] and r['primary_scale']=='FLAME'
        assert all(r[k]==star[k] for k in 'sample tic_id flag_bits control_tic window_positive_draws'.split())
        part=r['sample']
        folder=BATCHES[part] if part in BATCHES else BATCH[part][1]
        a=sample(folder/'targets'/(sid+'.json'))
        positive=a['usable_wd']|a['usable_nsbh']
        assert int(sum(positive))==int(r['window_positive_draws'])
        assert int(a['usable_wd'].sum()+a['usable_nsbh'].sum())==int(star['all_models'])
        assert 0<=int(star['repeat_draws'])<=int(star['covered_draws'])<=int(positive.sum())
        assert 0<=int(star['repeat_models'])<=int(star['covered_models'])<=int(star['supported_widths'])
        for rule,field in [('all','covered'),('repeat','repeat')]:
            use=bool(int(star[field+'_models']))
            assert use==bool(int(star[field+'_draws']))==yes(star['tested' if rule=='all' else 'repeated'])
            if use:
                for sign in ('1','-1'):
                    q=tests[sid,rule,sign]
                    physical(a,q)
                    for v in visits[q['test_id']]:
                        assert inventory[sid,v['sector']]['product']==v['product']
                    values(q,visits[q['test_id']])
    assert selected==7482 and (preview or selected==len(stars))
    for rule in ('all','repeat'):
        with np.load(root/(rule+'.npz')) as f:
            ids=list(map(str,f['source_id']))
            scores=f['scores']
            assert scores.shape==(len(ids),int(next(iter(tests.values()))['trials'])+1,2)
            assert np.isfinite(scores).all()
        assert len(ids)==len(set(ids))==sum(k[1]==rule for k in tests)//2
        for j,sid in enumerate(ids):
            for i,sign in enumerate(('1','-1')):
                x=scores[j,:,i]
                best=tests[sid,rule,sign]
                close(best['score'],x[0])
                ge=np.count_nonzero(x[1:]>=x[0]-1.e-10)
                assert ge==int(best['ge'])
                close(best['tail'],(ge+1.)/len(x))
    return dict(stars=len(stars),sectors=len(inventory),tests=len(tests),
                visits=sum(map(len,visits.values())),trials=scores.shape[1]-1)


def review_flag(q):
    sign=int(q['sign'])
    isrepeat=q['rule'] in ('repeat','free')
    def passes(name,cut):
        return bool(q[name]) and float(q[name])>=cut
    def sides():
        if not passes('near_min',1) or not passes('far_min',1):
            return False
        return min(sign*float(q[k]) for k in ('local_snr','local_remote_snr'))>=2
    return (q['selected']==q['measured'] and .33<=float(q['ratio'])<=3 and float(q['sum_gain'])>0.
            and passes('z',3.5 if isrepeat else 4.) and float(q['tail'])<=(.05 if isrepeat else .01)
            and float(q['score'])>0. and sides()
            and (not isrepeat or (passes('drop1',2.) and passes('away',2.))))


def review(preview=False,dense=False):
    stem='dense_' if dense else 'draw_'
    base=archive(preview,(stem+'review'))
    folder=OUT/'smoke' if preview else OUT
    previous=archive(preview,(stem+'search'))
    source=(table(archive(preview,'dense_grid')/'dense_grid.csv.gz') if dense else
            table(previous/'draw_sources.csv.gz'))
    winners=table(previous/(stem+'winners.csv.gz'),'test_id')
    data=table(base/(stem+'review.csv.gz'),'test_id')
    assert winners.keys()==data.keys()
    seen={r['source_id'] for r in rows(CAT/'gaia_predictions.csv.gz')}
    selected=Counter()
    checks=Counter()
    def subsets(q):
        if q['control_tic']:
            return ['control']
        return ['missing_nss']+(['unflagged'] if q['flag_bits']=='0' else [])+[
            q['group'] if q['group'] in ('repeat6','fainter_repeat') else 'remaining']+(
                ['no_original_draw'] if dense and q['group']=='no_original_draw' else [])
    for label,r in data.items():
        raw=winners[label]
        assert all(r[k]==v for k,v in raw.items())
        opp=winners[r['opposite_test']]
        assert r['source_id']==opp['source_id'] and opp['rule']==r['rule'] and opp['sign']!=r['sign']
        for name in ('score','z','tail'):
            assert r['opposite_'+name]==opp[name]
        assert yes(r['opposite_stronger'])==(float(opp['score'])>float(r['score']))
        assert yes(r['tested_before'])==(r['source_id'] in seen)
        assert yes(r['review'])==review_flag(raw)
        if dense:
            relaxed=review_flag(dict(raw,ratio='1',sum_gain='1'))
            assert yes(r['shape_review'])==relaxed
        for sub in subsets(r):
            key=(sub,r['rule'],r['sign'])
            checks[key]+=1
            if yes(r['review']):
                selected[key]+=1
    counts=by_columns(base/(stem+'counts.csv'),'sample rule sign')
    assert checks.keys()<=counts.keys()
    for key,row in counts.items():
        assert checks[key]==int(row['stars']) and selected[key]==int(row['review'])
    summary=by_columns(base/(stem+'extremes.csv'),'sample metric polarity')
    entries=defaultdict(dict)
    for r in rows(base/(stem+'population.csv.gz')):
        key=(r['sample'],r['metric'],r['polarity'])
        assert r['source_id'] not in entries[key]
        entries[key][r['source_id']]=r
    assert summary.keys()==entries.keys()
    with np.load(folder/(stem+'review/maxima.npz')) as f:
        groups={k:f[k] for k in f.files}
    for method in (('all','repeat','free') if dense else ('all','repeat')):
        with np.load(folder/(stem+'search')/(method+'.npz')) as f:
            ids=list(map(str,f['source_id']))
            scores=f['scores'].transpose(0,2,1)
        for key,r in summary.items():
            sample,metric,sign=key
            if metric!=method:
                continue
            index=[i for i,s in enumerate(ids) if sample in subsets(source[s])]
            verify_maxima(key,r,groups,[ids[i] for i in index],scores[index],entries)
    for r in data.values():
        if r['control_tic']:
            continue
        direction='rise' if r['sign']=='1' else 'dip'
        label=('missing_nss',r['rule'])
        p=entries[label+(direction,)][r['source_id']]
        b=entries[label+('either',)][r['source_id']]
        for q,k,h in [(p,'rank','family_rank'),(p,'local_ge','ge'),(p,'group_ge','family_ge'),
                      (p,'group_tail','family_tail'),(b,'group_tail','either_tail')]:
            close(q[k],r[h])
    return dict(sources=len(source),winners=len(data),comparisons=len(summary),
                review={'.'.join(k):v for k,v in selected.items() if k[0] in ('control','missing_nss')})


def injections(preview=False):
    base=archive(preview,'draw_injections')
    selected=table(base/'draw_injection_cases.csv')
    event=defaultdict(list)
    pred=defaultdict(list)
    for v in rows(base/'draw_injection_events.csv'):
        event[v['source_id']].append(v)
    for v in rows(base/'draw_injection_times.csv'):
        pred[v['source_id'],v['scale']].append(v)
    results=by_columns(base/'draw_injection_results.csv','source_id scale')
    counts=by_columns(base/'draw_injection_summary.csv','group scale')
    group=Counter(r['group'] for r in selected.values())
    assert len(group)==3 and (preview or set(group.values())=={192})
    members={r['source_id']:r for r in rows(CAT/'census.csv.gz') if r['source_id'] in selected}
    nominal={}
    if not preview:
        for r in rows(CAT/'draw_winners.csv.gz'):
            if r['source_id'] in selected and r['sign']=='1':
                nominal[r['source_id'],r['rule']]=r
        strata={k:[] for k in group}
        for r in rows(CAT/'census.csv.gz'):
            if not yes(r['no_nss_solution']) or not int(r['window_positive_draws'] or 0) or not int(r['total_sectors']):
                continue
            g=category(r)
            if g in strata:
                strata[g].append(int(r['source_id']))
        for i,k in enumerate(('repeat6','fainter_repeat','one')):
            index=np.random.default_rng([2017843,i]).permutation(len(strata[k]))[:192]
            expected=set(np.array(sorted(strata[k]),np.int64)[index])
            assert expected=={int(v) for v,r in selected.items() if r['group']==k}
    scales=('0.0','0.5','1.0','2.0')
    for sid,a in selected.items():
        assert category(members[sid])==a['group'] and yes(members[sid]['no_nss_solution'])
        hit=a['status']=='injected'
        assert hit==(sid in event)
        assert all(((sid,m) in results)==hit for m in scales)
        if not hit:
            continue
        period=float(a['period_days'])
        center=float(a['center_btjd'])
        width=float(a['duration_days'])
        true=event[sid]
        close(float(a['impact'])**2+float(a['mu'])**2,1.)
        assert 0.<width<period*.12 and float(a['peak'])>0.
        assert int(a['events'])==len(true)==len({e['cycle'] for e in true})
        assert len(true)>=int(a['need']) and int(a['need'])==(1 if a['group']=='one' else 2)
        for t in true:
            close(t['center_btjd'],center+int(t['cycle'])*period)
            assert int(t['bins'])>=2 and .78<=float(t['coverage'])<=1.22
        for m in scales:
            q=results[sid,m]
            assert q['group']==a['group'] and q['rule']==('all' if q['group']=='one' else 'repeat')
            assert q['preexisting']==results[sid,'0.0']['recovered']
            close(q['height'],float(a['peak'])*float(m))
            fitted=q['status']=='tested'
            if not preview and m=='0.0':
                raw=nominal.get((sid,q['rule']))
                assert fitted==bool(raw)
                if raw:
                    close(q['score'],raw['score'])
                    assert raw['model']==q['model'] and raw['draw']==q['draw']
                    close(q['center_btjd'],raw['center_btjd'])
            assert fitted==((sid,m) in pred)
            if not fitted:
                assert not any(yes(q[k]) for k in ('match','trigger','recovered'))
                continue
            inferred=pred[sid,m]
            assert len(inferred)==len({t['cycle'] for t in inferred})==int(q['found'])
            assert int(q['trials'])==1023 or preview
            close(q['tail'],(int(q['ge'])+1.)/(int(q['trials'])+1.))
            for t in inferred:
                close(t['center_btjd'],float(q['center_btjd'])+float(q['period_days'])*int(t['cycle']))
            # Each true pulse spans less than one eighth of its own period.
            # Confirm that the shorter predicted period also precludes ties.
            mask=np.abs(np.subtract.outer([float(t['center_btjd']) for t in inferred],
                                          [float(t['center_btjd']) for t in true]))<=width*.5
            assert np.max(mask.sum(axis=1))<=1 and np.max(mask.sum(axis=0))<=1
            assert int(q['hits'])==mask.sum()
            ok=mask.sum()>=.8*max(mask.shape)
            trigger=float(q['tail'])<=(.05 if q['rule']=='repeat' else .01) and float(q['score'])>0.
            assert yes(q['match'])==ok and yes(q['trigger'])==trigger
            assert yes(q['recovered'])==(ok and trigger)
    assert len(counts)==12 and len(results)==4*len(event)
    for (g,m),q in counts.items():
        pool=[r for (sid,s),r in results.items() if s==m and r['group']==g]
        new=[r for r in pool if not yes(r['preexisting'])]
        assert group[g]==int(q['selected']) and len(pool)==int(q['injectable'])
        assert int(q['preexisting'])==len(pool)-len(new) and int(q['trials'])==len(new)
        for k,j in [('trigger','triggers'),('match','matches'),('recovered','recovered')]:
            assert int(q[j])==sum(yes(r[k]) for r in new)
        assert int(q['searched'])==sum(r['status']=='tested' for r in new)
    return dict(selected=len(selected),injected=len(event),events=sum(map(len,event.values())),
                fits=len(results),predicted=sum(map(len,pred.values())),
                nominal={k:int(counts[k,'1.0']['recovered']) for k in group})


def efficiency(preview=False):
    base=archive(preview,'draw_efficiency')
    path=archive(preview,'draw_injections')
    cases={s:r for s,r in table(path/'draw_injection_cases.csv').items() if r['status']=='injected'}
    trials=by_columns(path/'draw_injection_results.csv','source_id scale')
    detail=table(base/'draw_sensitivity.csv')
    assert detail.keys()<=cases.keys() and (preview or detail.keys()==cases.keys())
    meas=by_columns(base/'draw_information.csv','source_id sector')
    values=defaultdict(list)
    for (sid,s),r in meas.items():
        values[sid].append(r)
        assert sid in detail and int(r['positive'])<=int(r['samples'])
        raw=float(r['raw'])
        close(r['information'],max(0.,raw-float(r['removed'])))
        assert float(r['information'])<=raw+1.e-4<=float(r['apparent'])+2.e-4
    for sid,row in detail.items():
        case=cases[sid]
        nominal=trials[sid,'0.0']
        assert int(row['sectors'])==len(values[sid])
        assert all(row[k]==case[k] for k in ('tic_id','group','model','peak','need','events','period_days'))
        assert row['recovered0']==nominal['recovered'] and row['available']==nominal['covered_models']
        for key,k in [('ideal_snr','information'),('before_trends','raw'),('white_snr','apparent')]:
            close(row[key],math.sqrt(sum(float(v[k]) for v in values[sid])))
        close(row['data_numerator'],sum(float(v['cross']) for v in values[sid]))
        assert 0<=int(row['matched_scales'])<=int(row['matched'])<=int(row['available'])
        assert 0<=int(row['matched_models'])<=int(row['matched'])
        if int(row['available']):
            n=max(int(row['offered']),int(row['events']))
            close(int(row['hits'])/n,row['best_share'])
            assert bool(int(row['matched']))==(5*int(row['hits'])>=4*n)
        else:
            assert not row['best_share'] and not row['draw']
    counts=by_columns(base/'draw_efficiency.csv','group scale snr_bin')
    assert len(counts)==64
    for (g,m,b),r in counts.items():
        def band(row):
            norm=float(m)*float(row['ideal_snr'])
            return 'low' if norm<3. else ('mid' if norm<6. else 'high')
        keep=[(q,trials[sid,m]) for sid,q in detail.items() if (g=='all' or q['group']==g)
              and not yes(q['recovered0']) and (b=='all' or band(q)==b)]
        assert len(keep)==int(r['trials'])
        assert int(r['same_bank_possible'])==sum(int(q['matched'])>0 for q,t in keep)
        assert int(r['matching_scale'])==sum(int(q['matched_scales'])>0 for q,t in keep)
        assert int(r['found_times'])==sum(yes(t['match']) for q,t in keep)
        assert int(r['recovered'])==sum(yes(t['recovered']) for q,t in keep)
        assert int(r['recovered_reachable'])==sum(yes(t['recovered']) and int(q['matched'])>0 for q,t in keep)
    return dict(stars=len(detail),sectors=len(meas),bins=len(counts),
                nominal_high=int(counts['all','1.0','high']['trials']),
                nominal_recovered=int(counts['all','1.0','all']['recovered']))
