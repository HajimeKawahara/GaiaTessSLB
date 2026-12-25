"""Recount the WD-selected grids, injections, peaks and conditional recoveries."""
from collections import Counter,defaultdict
import math

import numpy as np

from . import CAT,OUT
from .check_review import archive
from .check_dense import chosen
from .check_draws import values,review_flag
from .check_lens import verify_maxima
from .rechecks import by_columns
from .validate import rows,table,yes,close


def grouped(path,field='source_id'):
    data=defaultdict(list)
    for x in rows(path):
        data[x[field]].append(x)
    return data


def panel():
    source=table(CAT/'dense_grid.csv.gz')
    sample=table(CAT/'wd_panel.csv.gz')
    signed={q['source_id'] for q in rows(CAT/'pulse_panel.csv')}
    assert sample.keys()==source.keys() and len(sample)==9776
    counts=Counter()
    with np.load(OUT/'dense_grid/models.npz') as grid:
        for s,q in sample.items():
            g=source[s]
            assert all(q[k]==g[k] for k in ('tic_id','flag_bits','control_tic','no_nss_solution','sectors'))
            x=grid[s] if int(g['selected']) else None
            for k,key in enumerate(('wd','point')):
                repeat=x[(x['model']==k)&(x['count']>=2)] if x is not None else []
                assert len(repeat)==int(q[key+'_repeat'])
                if len(repeat):
                    close(max(repeat['nominal']),q[key+'_best'])
                    strong=repeat[repeat['nominal']>=6.]
                    assert len(strong)==int(q[key+'_strong'])
                    if len(strong):
                        assert max(strong['count'])==int(q[key+'_max_epochs'])
                else:
                    assert not q[key+'_best'] and not int(q[key+'_strong'])
            included=bool(g['control_tic'] or (int(g['flag_bits'])==0 and int(q['wd_strong'])))
            prior=bool(g['control_tic'] or int(g['window_repeat6_draws']))
            assert yes(q['selected'])==included and yes(q['opportunity'])==prior
            assert yes(q['pulse'])==(s in signed)
            assert yes(q['added'])==(included and not prior)
            assert yes(q['extra'])==(included and not prior and s not in signed)
            if included:
                assert g['control_tic'] or yes(g['no_nss_solution'])
                counts['stars']+=1
                counts['references']+=int(bool(g['control_tic']))
                counts['added']+=yes(q['added'])
                counts['extra']+=yes(q['extra'])
                counts['sectors']+=int(g['sectors'])
    assert counts==dict(stars=282,added=167,extra=160,references=4,sectors=3140)
    return dict(counts)


def grid(preview=False):
    base=archive(preview,'wd_grid')
    out=OUT/'smoke' if preview else OUT
    stars=table(base/'wd_grid.csv.gz')
    sample={s:q for s,q in table(CAT/'wd_panel.csv.gz').items() if yes(q['selected'])}
    assert stars.keys()<=sample.keys() and (preview or stars.keys()==sample.keys())
    batches=grouped(base/'wd_batches.csv.gz')
    retained=cycles=strong=0
    with np.load(OUT/'dense_grid/models.npz') as earlier,np.load(out/'wd_grid/models.npz') as data:
        assert set(data.files)==stars.keys()
        for s,q in stars.items():
            x=data[s]
            y=earlier[s]
            old=y[(y['model']==0)&(y['count']>=2)]
            assert len(old)==int(q['earlier'])==int(sample[s]['wd_repeat'])
            assert sum(old['nominal']>=6.)==int(q['earlier_strong'])
            for k in y.dtype.names:
                assert np.array_equal(x[k][:len(old)],old[k])
            n,hi=len(old),int(q['earlier_strong'])
            a=batches[s]
            assert len(a)==int(q['batches'])<=256
            for j,b in enumerate(a,1):
                assert n<2048 or hi<128
                assert int(b['batch'])==j and int(b['physical'])<=131072
                assert 0<=int(b['strong'])<=int(b['n_selected'])<=int(b['positive'])
                mask=x['batch']==j
                assert mask.sum()<=int(b['n_selected'])
                if mask.any():
                    assert x['draw'][mask].max()<int(b['physical'])
                n+=int(b['n_selected'])
                hi+=int(b['strong'])
            assert n==int(q['proposed']) and hi==int(q['proposed_strong'])
            assert yes(q['reached'])==(n>=2048 and hi>=128)
            assert preview or yes(q['reached']) or len(a)==256
            assert int(q['selected'])==len(x)==min(n,len(old)+4096)
            assert int(q['strong'])==sum(x['nominal']>=6.)==min(hi,int(q['earlier_strong'])+4096)
            assert (x['count']>=2).all() and (x['model']==0).all() and (x['nominal']>=3.).all()
            assert (x['batch'][:len(old)]==0).all() and (x['batch'][len(old):]>=1).all()
            assert np.max(x['batch'])<=len(a)
            assert len(np.unique(x['batch'].astype(np.int64)*200000+x['draw']))==len(x)
            assert np.allclose(x['impact']**2+x['mu']**2,1.,rtol=0,atol=1.e-12)
            assert np.all((x['mass']>=.3)&(x['mass']<=1.4)&(x['amp']>0))
            assert np.max(x['count'])==int(q['max_epochs'])
            assert int(x['count'].sum())==int(q['grid_visits'])
            close(max(x['nominal']),q['best'])
            retained+=len(x)
            cycles+=int(q['grid_visits'])
            strong+=int(q['strong'])
    return dict(stars=len(stars),templates=retained,cycles=cycles,strong=strong,
                reached=sum(yes(q['reached']) for q in stars.values()))


def reach(q,n,prefix=''):
    def count(k):
        return int(q[prefix+k])
    assert 0<=count('aligned_scale')<=count('aligned_wd')<=count('aligned')<=count('available')
    assert count('aligned_wd')<=count('offered_wd')<=count('available')
    if count('available'):
        d=max(n,count('visits'))
        close(count('matches')/d,q[prefix+'best_share'])
        assert bool(count('aligned'))==(5*count('matches')>=4*d)
    else:
        assert not q[prefix+'best_share']


def injections():
    selected={s for s,q in table(CAT/'wd_panel.csv.gz').items() if yes(q['selected']) and not q['control_tic']}
    cases=table(CAT/'wd_injection_cases.csv')
    visits=grouped(CAT/'wd_injection_epochs.csv')
    attempts=grouped(CAT/'wd_injection_batches.csv')
    info=grouped(CAT/'wd_injection_information.csv')
    assert selected==cases.keys()==attempts.keys() and len(cases)==278
    assert visits.keys()==info.keys()=={s for s,q in cases.items() if q['status']=='ready'}
    for s,q in cases.items():
        batch=attempts[s]
        assert 1<=len(batch)<=4 and len(batch)==int(batch[-1]['batch'])+1
        assert int(q['total'])==sum(int(a['checked']) for a in batch)
        for i,r in enumerate(batch):
            assert int(r['batch'])==i
            assert 0<=int(r['continuous'])<=int(r['checked'])<=min(32,int(r['eligible']))
            assert int(r['eligible'])<=int(r['detached_wd'])<=int(r['draws'])<=131072
        if s not in visits:
            assert q['status']=='no independent profile' and len(batch)==4
            assert not q['events'] and not q['peak']
            continue
        assert int(q['batch'])==len(batch)-1 and int(batch[-1]['continuous'])>=1
        assert 0<=int(q['draw'])<int(batch[-1]['draws'])
        assert int(q['branch'])==int(q['draw'])//(int(batch[-1]['draws'])//2)
        close(float(q['mu'])**2+float(q['impact'])**2,1.)
        assert .3<=float(q['m2'])<=1.4 and float(q['peak'])>0
        assert min(float(q['nominal']),float(q['ideal_snr']))>=6.
        assert len(visits[s])==int(q['events'])==len({v['cycle'] for v in visits[s]})>=2
        for v in visits[s]:
            close(float(q['center_btjd'])+float(q['period_days'])*int(v['cycle']),v['center_btjd'])
            assert .78<=float(v['coverage'])<=1.22 and int(v['bins'])>=2
        for r in info[s]:
            assert 0<=int(r['positive'])<=int(r['samples'])
            close(r['information'],max(0.,float(r['raw'])-float(r['removed'])))
        for key,k in [('ideal_snr','information'),('white_snr','apparent')]:
            close(q[key],math.sqrt(sum(float(v[k]) for v in info[s])))
        for method in ['small','dense']:
            reach(q,len(visits[s]),method+'_')
    return dict(targets=len(cases),injected=len(visits),epochs=sum(map(len,visits.values())),
                small=sum(int(cases[s]['small_aligned'])>0 for s in visits),
                dense=sum(int(cases[s]['dense_aligned'])>0 for s in visits))


def comparison(result,actual,epochs,truth,events,prefix=''):
    f=lambda name:result[prefix+name]
    n=len(epochs)
    assert n==int(f('found'))
    if actual is None:
        assert n==0 and int(f('hits'))==0
        assert not any(yes(f(k)) for k in ('match','trigger','review','wd'))
        return
    assert n==int(actual['selected'])>=2
    delta=np.subtract.outer([float(q['center_btjd']) for q in epochs],[float(q['center_btjd']) for q in events])
    mask=np.abs(delta)<=float(truth['duration_days'])*.5
    assert mask.sum(axis=1).max()<=1 and mask.sum(axis=0).max()<=1
    assert int(f('hits'))==int(mask.sum())
    assert yes(f('match'))==(5*int(mask.sum())>=4*max(mask.shape))
    assert yes(f('trigger'))==(float(actual['score'])>0 and float(actual['tail'])<=.05)
    assert yes(f('wd'))==(actual['model']=='wd') and f('review')==actual['review']
    assert yes(actual['review'])==review_flag(actual)


def recovery():
    truth=table(CAT/'wd_injection_cases.csv')
    events=grouped(CAT/'wd_injection_epochs.csv')
    fits=by_columns(CAT/'wd_recovery_results.csv.gz','source_id method')
    visits=grouped(CAT/'wd_recovery_visits.csv.gz','test_id')
    stats=by_columns(CAT/'wd_recovery_summary.csv.gz','method group')
    before={}
    initial=defaultdict(list)
    for stem in ('draw','dense'):
        for q in rows(CAT/(stem+'_review.csv.gz')):
            if q['source_id'] in events and q['sign']=='1' and q['rule']!='all':
                before[stem,q['test_id']]=q
        for q in rows(CAT/(stem+'_visits.csv.gz')):
            if (stem,q['test_id']) in before:
                initial[stem,q['test_id']].append(q)
    counts=defaultdict(Counter)
    for s in events:
        for method in ('small','dense','free'):
            r=fits[s,method]
            assert r['events']==truth[s]['events'] and r['ideal_snr']==truth[s]['ideal_snr']
            assert yes(r['reachable'])==bool(int(truth[s][('small' if method=='small' else 'dense')+'_aligned']))
            key='draw' if method=='small' else 'dense',r['old_id']
            old=before.get(key)
            assert (old is not None)==bool(r['old_id'])
            comparison(r,old,initial[key],truth[s],events[s],'old_')
            q=None
            if r['status']=='tested':
                q=dict(r,rule='free' if method=='free' else 'repeat',sign='1')
                assert int(q['trials'])==(4095 if method=='small' else 1023)
                close(q['tail'],(int(q['ge'])+1)/(int(q['trials'])+1))
                v=visits[q['test_id']]
                if q['ppm']:
                    q['nominal']=float(q['expected'])/float(q['error'])
                values(q,v)
            else:
                assert r['status']=='no tested repeat' and method=='small'
            comparison(r,q,visits[r['test_id']],truth[s],events[s])
            matched=yes(r['match'])
            assert not matched or yes(r['reachable'])
            for group,take in [('all',True),('two',len(events[s])==2),('three_plus',len(events[s])>2),
                               ('strong',float(r['ideal_snr'])>=10),('added',r['group']!='repeat6')]:
                if not take:
                    continue
                c=counts[method,group]
                c['total']+=1
                if yes(r['old_match']) and yes(r['old_trigger']):
                    continue
                c.update(trials=1,possible=yes(r['reachable']),tested=q is not None,triggers=yes(r['trigger']),
                         review=yes(r['review']),matches=matched,recovered=matched and yes(r['trigger']),
                         reviewed=matched and yes(r['review']),
                         reviewed_wd=matched and yes(r['review']) and yes(r['wd']))
    assert len(fits)==len(events)*3 and counts.keys()==stats.keys()
    for k,c in counts.items():
        assert all(int(stats[k][a])==n for a,n in c.items())
    return {m:dict(c) for (m,g),c in counts.items() if g=='all'}


def scan(preview=False):
    base=archive(preview,'wd_scan')
    folder=(OUT/'smoke' if preview else OUT)/'wd_scan'
    grid=table(archive(preview,'wd_grid')/'wd_grid.csv.gz')
    truth=table(CAT/'wd_injection_cases.csv')
    events=grouped(CAT/'wd_injection_epochs.csv')
    data=table(base/'wd_scan_winners.csv.gz','test_id')
    actual=grouped(base/'wd_scan_visits.csv.gz','test_id')
    after=table(base/'wd_scan_synthetic.csv.gz','test_id')
    synthetic=grouped(base/'wd_scan_synthetic_visits.csv.gz','test_id')
    by_star=defaultdict(list)
    keyed={}
    for rows_out,epochs in [(data,actual),(after,synthetic)]:
        assert rows_out.keys()==epochs.keys()
        for name,q in rows_out.items():
            sid=q['source_id']
            opposite=rows_out[q['opposite_test']]
            assert q['rule']==opposite['rule'] and int(q['sign'])==-int(opposite['sign'])
            assert q['opposite_score']==opposite['score'] and q['opposite_tail']==opposite['tail']
            assert q['model']=='wd' and q['tic_id']==grid[sid]['tic_id']
            assert q['rule'] in ('repeat','free') and q['sign'] in ('1','-1')
            assert yes(q['review'])==review_flag(q)
            assert yes(q['shape_review'])==review_flag(dict(q,ratio='1',sum_gain='1'))
            close(q['tail'],(1+int(q['ge']))/(1+int(q['trials'])))
            assert preview or q['trials']=='1023'
            values(q,epochs[name])
            by_star[sid].append(q)
            if rows_out is data:
                key=sid,q['rule'],q['sign']
                assert key not in keyed
                keyed[key]=q
            else:
                assert sid in events
    assert len(keyed)==4*len(by_star)
    assert preview or by_star.keys()==grid.keys()
    with np.load(folder.parent/'wd_grid/models.npz') as models:
        for s,checks in by_star.items():
            a=models[s]
            if s in events:
                assert not np.any((a['period']==float(truth[s]['period_days']))&
                                  (a['center']==float(truth[s]['center_btjd'])))
            for q in checks:
                item=a[int(q['slot'])]
                chosen(dict(q,nominal_grid=q['forecast_snr']),item)
                assert int(q['batch'])==item['batch']
    entries=defaultdict(dict)
    for q in rows(base/'wd_scan_population.csv.gz'):
        key=q['sample'],q['metric'],q['polarity']
        assert q['source_id'] not in entries[key]
        entries[key][q['source_id']]=q
    extreme=by_columns(base/'wd_scan_extremes.csv.gz','sample metric polarity')
    assert extreme.keys()==entries.keys()
    with np.load(folder/'maxima.npz') as f:
        groups={k:f[k] for k in f.files}
    checks=Counter()
    for rule in ['repeat','free']:
        with np.load(folder/(rule+'.npz')) as f:
            source_ids=list(map(str,f['source_id']))
            scores=f['scores']
        assert len(source_ids)==len(by_star) and set(source_ids)==by_star.keys()
        assert np.isfinite(scores).all() and scores.shape[2]==2
        for i,s in enumerate(source_ids):
            for j,(sign,label) in enumerate([('1','rise'),('-1','dip')]):
                q=keyed[s,rule,sign]
                x=scores[i,:,j]
                assert len(x)==int(q['trials'])+1
                close(q['score'],x[0])
                assert int(q['ge'])==int(sum(x[1:]>=x[0]-1.e-10))
                if not q['control_tic']:
                    row=entries['wd',rule,label][s]
                    for a,b in [('ge','local_ge'),('family_tail','group_tail'),
                                ('family_ge','group_ge'),('family_rank','rank')]:
                        close(q[a],row[b])
                    close(q['either_tail'],entries['wd',rule,'either'][s]['group_tail'])
                    checks[rule+'_'+label]+=yes(q['review'])
        ids=[j for j,s in enumerate(source_ids) if not grid[s]['control_tic']]
        for pol in ('rise','dip','either'):
            if ids:
                key='wd',rule,pol
                verify_maxima(key,extreme[key],groups,[source_ids[i] for i in ids],
                              scores[ids].transpose(0,2,1),entries)
    fits=by_columns(base/'wd_scan_comparison.csv.gz','source_id method')
    assert {s for s,m in fits}==events.keys()&by_star.keys() and len(fits)==2*len(events.keys()&by_star.keys())
    summary=table(base/'wd_scan_efficiency.csv.gz','method')
    counts=defaultdict(Counter)
    for (s,m),r in fits.items():
        a,b=r['actual'],r['simulation']
        assert data[a]==keyed[s,m,'1']
        if b:
            assert after[b]['rule']==m and after[b]['sign']=='1' and after[b]['source_id']==s
        comparison(r,data[a],actual[a],truth[s],events[s],'old_')
        comparison(r,after.get(b),synthetic[b],truth[s],events[s])
        assert int(r['events'])==len(events[s])
        assert int(r['available'])==int(r['offered_wd'])==int(grid[s]['selected'])
        reach(r,len(events[s]))
        assert yes(r['excluded'])==(yes(r['old_match']) and yes(r['old_trigger']))
        assert yes(r['recovered'])==(yes(r['match']) and yes(r['trigger']))
        assert yes(r['selected'])==(yes(r['match']) and yes(r['review']))
        if not yes(r['excluded']):
            counts[m].update(trials=1,possible=bool(int(r['aligned'])),same_scale=bool(int(r['aligned_scale'])),
                             matches=yes(r['match']),triggers=yes(r['trigger']),reviewed=yes(r['review']),
                             recovered=yes(r['recovered']),selected=yes(r['selected']))
    for m,c in counts.items():
        assert all(int(summary[m][k])==n for k,n in c.items())
    return dict(stars=len(by_star),clocks=len(data),visits=sum(map(len,actual.values())),
                reviews=dict(checks),comparisons=len(fits),efficiency={k:dict(v) for k,v in counts.items()})


def overlap(preview=False):
    """Shared exposures should reproduce the same Gaussian and empirical tests."""
    out=OUT/'smoke' if preview else OUT
    common={s for s,x in table(CAT/'wd_panel.csv.gz').items() if yes(x['selected']) and yes(x['opportunity'])}
    assert len(common)==115
    result={}
    for stage,tag,keys in [('epochs','predictions','prediction'),('native','native_sources','source_id'),
                           ('native','native_noise','source_id sector'),('native','native_fits','test_id'),
                           ('native','native_visits','test_id sector cycle'),
                           ('forecast','forecasts','test_id'),('forecast','splits','split'),
                           ('forecast','held','test_id sector cycle')]:
        def subset(stem):
            path=archive(preview,stem+stage)/(stem+tag+'.csv.gz')
            take={}
            for x in rows(path):
                sid=x.get('source_id') or x['test_id'].split('.')[0]
                if sid not in common:
                    continue
                item={k:v.replace('.wdnative.','.native.') for k,v in x.items() if k!='groups' and v}
                key=tuple(item[k] for k in keys.split())
                assert key not in take
                take[key]=item
            return take
        x=subset('opportunity_')
        y=subset('wd_')
        if preview and stage!='epochs':
            # Preview rotation counts need not agree.
            continue
        assert x.keys()==y.keys()
        for key,v in x.items():
            if v!=y[key]:
                for field in v.keys()|y[key].keys():
                    if v.get(field)!=y[key].get(field):
                        close(v[field],y[key][field])
        result[tag]=len(x)
    if not preview:
        assert result['native_sources']==len(common)
        trials={}
        for step in ['native','forecast']:
            def read(prefix):
                with np.load(out/(prefix+step)/'controls.npz') as f:
                    if step=='native':
                        data=f['maxima']
                        return {str(s):data[i] for i,s in enumerate(f['source_id']) if str(s) in common}
                    return {s:f[s] for s in common if s in f}
            x=read('opportunity_')
            y=read('wd_')
            assert x.keys()==y.keys()
            assert all(np.array_equal(q,y[s],equal_nan=True) for s,q in x.items())
            trials[step]=len(x)
        result['rotations']=trials
    return result


def review(preview=False):
    final=by_columns(archive(preview,'wd_review')/'wd_review.csv.gz','source_id sign')
    entries={s:q for s,q in table(CAT/'wd_panel.csv.gz').items() if yes(q['selected'])}
    raw=by_columns(archive(preview,'wd_scan')/'wd_scan_winners.csv.gz','source_id sign rule')
    peak=by_columns(archive(preview,'wd_population')/'wd_population.csv.gz','sample source_id metric polarity')
    assert preview or final.keys()=={(s,d) for s in entries for d in ('1','-1')}
    shared=clean=0
    for (s,d),r in final.items():
        x=entries[s]
        assert r['prior_epoch_search']==x['prior']
        assert all(r[k]==x[k] for k in ('tic_id','window_repeat6_draws','wd_repeat','wd_strong','wd_best',
                                        'opportunity','added'))
        for name,rule in [('sampled','repeat'),('free','free')]:
            if (s,d,rule) not in raw:
                assert preview
                continue
            q=raw[s,d,rule]
            assert all(q[k]==r[name+'_'+k] for k in ('test_id','period_days','center_btjd','duration_days',
                                                        'score','ge','review','expected','z'))
            if not r['control_tic']:
                aux=peak['missing_nss',s,name,'rise' if d=='1' else 'dip']
                assert aux['group_ge']==r[name+'_group_ge']==q['family_ge']
                close(aux['group_tail'],r[name+'_group_tail'])
            if not yes(r['available']):
                continue
            p,t,w=[float(r[k]) for k in ('period_days','center_btjd','duration_days')]
            a,b,h=[float(q[k]) for k in ('period_days','center_btjd','duration_days')]
            offsets=[(t+p*int(n)-b)%a for n in r['cycles'].split()]
            distance=[min(v,a-v) for v in offsets]
            close(max(distance),r[name+'_largest_offset'])
            n=sum(v<=(w+h)*.25 for v in distance)
            assert n==int(r[name+'_matching'])
            assert yes(r['shared' if name=='sampled' else 'shared_free'])==(n==len(distance))
        if not yes(r['available']):
            continue
        def value(k):
            return float(r[k]) if r[k] else -math.inf
        double=(int(r['measured'])==2 and yes(r['clock9']) and value('z')>=3.5 and
                min(value('away'),value('drop1'))>=2)
        scaled=double and yes(r['tail05']) and .33<=value('signed_peak_ratio')<=3.
        keep=scaled and yes(r['sides1']) and yes(r['stable_pair']) and not yes(r['deep_reverse']) and value('separated_z')>=2
        assert (double,scaled,keep)==tuple(yes(r[k]) for k in ('two_events','double_scale','double_clean'))
        shared+=yes(r['shared'])
        clean+=keep
    return dict(rows=len(final),matched=shared,clean_two=clean)
