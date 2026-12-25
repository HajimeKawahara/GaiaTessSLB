"""Verify the complementary clock groups with independent score arithmetic."""
import gzip
import json
import math
from collections import defaultdict,Counter

import numpy as np

from . import CAT,OUT,load
from . import check_dense as dense,check_pairs as pair,check_draws as draws
from .validate import table,rows,yes,close


def row(values):
    return defaultdict(str,{k:str(v) for k,v in values.items() if v is not None})


def grouped(data):
    visits=defaultdict(list)
    for v in data.get('visits',[]):
        visits[v['test_id']].append(row(v))
    assert visits.keys()=={v['test_id'] for v in data.get('tests',[])}
    return visits


def grid(g,r,models,info,spins,trials):
    same='source_id tic_id g_mag flag_bits sample no_nss_solution control_tic'
    assert all(g[k]==r[k] for k in same.split())
    sid=r['source_id']
    assert g['group']==(draws.category(r) if int(r['window_positive_draws']) else 'no_original_draw')
    assert g['curves']<=g['sectors']==int(r['total_sectors'])
    assert 0<=g['positive_draws']<=g['physical_draws']<=131072 and g['physical_draws']%2==0
    assert 0<=g['repeat_selected']<=g['repeated_models']<=g['covered_models']
    assert 0<=g['selected']<=g['covered_models']<=g['width_ok']<=g['models']
    assert 0<=g['unique_draws']<=g['positive_draws']<=g['models']<=2*g['positive_draws']
    assert g['best']>=g['best_repeat']>=0
    assert (g['best']>=3)==(g['selected']>0)==(sid in models)
    assert (g['best_repeat']>=3)==(g['repeat_selected']>0)
    if not g['selected']:
        assert not info.get('tests') and g['grid_visits']==0
        return set()
    x=models[sid]
    assert len(x)==g['selected']==g['wd']+g['point']
    assert sum(x['model']==0)==g['wd'] and sum(x['model']==1)==g['point']
    assert len(set(x['draw']))==g['unique_draws']
    assert len(np.unique(x['draw']*2+x['model']))==len(x)
    assert x['draw'].min()>=0 and x['draw'].max()<g['physical_draws']
    assert np.array_equal(x['branch'],x['draw']//(g['physical_draws']//2))
    wd=x['model']==0
    assert np.all((x['mass']>=np.where(wd,.3,1.2))&(x['mass']<=np.where(wd,1.4,100.)))
    assert np.all((x['impact']>=0)&(x['impact']<1)&(x['mu']>0))
    assert np.allclose(x['impact']**2+x['mu']**2,1.,rtol=0.,atol=1.e-12)
    w=x['width']
    assert np.all((w>0)&(np.maximum(w,x['shape'])<.12*x['period']))
    assert np.allclose(x['shape'],.2*1.2**np.rint(np.log(w/.2)/math.log(1.2)))
    assert np.all((x['amp']>0)&(x['nominal']>=3)&(x['count']>0))
    close(max(x['nominal']),g['best'])
    multi=x['count']>=2
    assert multi.sum()==g['repeat_selected'] and x['count'].sum()==g['grid_visits']
    if multi.any():
        close(max(x['nominal'][multi]),g['best_repeat'])
    methods={'all','repeat','free'} if multi.any() else {'all'}
    tests={(q['rule'],q['sign']):row(q) for q in info['tests']}
    assert len(tests)==len(info['tests'])==2*len(methods)
    visits=grouped(info)
    observed={str(u['sector']):u['product'] for u in info['noise']}
    assert len(observed)==len(info['noise'])==g['sectors']
    assert sum(u['status']=='measured' for u in info['noise'])==g['curves']
    for rule in methods:
        scores=spins[sid+'.'+rule]
        assert scores.shape==(trials+1,2) and np.isfinite(scores).all()
        for j,sign in enumerate((1,-1)):
            q=tests[rule,sign]
            assert all(r[k]==q[k] for k in ('source_id','tic_id','flag_bits','sample'))
            h=int(q['slot'])
            assert 0<=h<len(x)
            dense.chosen(q,x[h])
            values=visits[q['test_id']]
            assert all(observed[v['sector']]==v['product'] for v in values)
            draws.values(q,values)
            close(q['nominal_grid'],math.sqrt(sum((float(q['expected'])/float(v['grid_error']))**2 for v in values)))
            close(q['score'],scores[0,j])
            ge=np.count_nonzero(scores[1:,j]>=scores[0,j]-1.e-10)
            assert ge==int(q['ge'])
            close(q['tail'],(1+ge)/(1+trials))
            assert draws.review_flag(q)==yes(q['review'])
            other=tests[rule,-sign]
            assert other['test_id']==q['opposite_test']
            close(other['score'],q['opposite_score'])
    return methods


def pairs(data,r,scores,trials):
    star=data['info']
    assert star['source_id']==r['source_id'] and star['tic_id']==r['tic_id']
    assert not star['reference'] and star['mission']=='TESS' and star['trials']==trials
    assert int(r['total_sectors'])==star['sections']==len(data['noise'])
    assert star['used']==sum(x['status']=='measured' for x in data['noise'])
    assert scores.shape==(trials+1,2) and np.isfinite(scores).all()
    filters={v['test_id']:v for v in data['filters']}
    tests={q['test_id']:row(q) for q in data['tests']}
    reviews={q['test_id']:row(q) for q in data['review']}
    visits=grouped(data)
    assert tests.keys()==reviews.keys()=={k for k,v in filters.items() if v['retained']}
    assert len(tests)==len(data['tests'])==star['tests']==len(reviews)
    assert len(filters)==2*star['widths'] and star['pairs']==sum(v['pairs'] for v in filters.values())
    for k,v in filters.items():
        assert v['seeds']==min(32,v['available']) and v['available']<=6*v['sections']
        assert v['retained']==(v['pairs']>0)
        if v['retained']:
            q=tests[k]
            close(v['score'],q['score'])
            close(v['width'],q['duration_days'])
            pair.heights(q,visits[k])
            pair.labels(q,reviews[k],False)
    for j,(sign,label) in enumerate([('1','rise'),('-1','dip')]):
        chosen=[q for q in tests.values() if q['sign']==sign]
        s=scores[:,j]
        close(s[0],max((float(q['score']) for q in chosen),default=-10000.))
        feasible=np.count_nonzero(s[1:]>-10000.)
        assert star[label+'_support']==feasible
        if chosen:
            winner,=[q for q in chosen if yes(q['winner'])]
            assert star[label+'_test_id']==winner['test_id']
            close(s[0],winner['score'])
        for q in chosen:
            assert q['source_id']==r['source_id']
            ge=np.count_nonzero(s[1:]>=float(q['score'])-1.e-9)
            assert int(q['ge'])==ge
            close(q['tail'],(1+ge)/(trials+1))
            close(q['supported_tail'],(1+ge)/(feasible+1))


def part(number,preview=False,census=None):
    root=(OUT/'smoke' if preview else OUT)/('wide_'+str(number))
    if census is None:
        census=table(CAT/'census.csv.gz')
    subjects=sorted([s for s,v in census.items() if int(v['total_sectors']) and
                     not v['control_tic'] and not yes(v['no_nss_solution'])],key=int)
    assert len(subjects)==63768
    expected=subjects[number::8]
    report=load(root/'checks.json')['summary']
    trials=report['trials']
    assert preview or trials==1023
    packed=set()
    rotated=set()
    seen=[]
    tally=Counter()
    with (np.load(root/'models.npz') as models,np.load(root/'rotations.npz') as spins,
          gzip.open(root/'measurements.jsonl.gz','rt') as stream):
        for line in stream:
            entry=json.loads(line)
            sid=entry['source_id']
            r=census[sid]
            assert entry['tic_id']==r['tic_id']
            seen.append(sid)
            assert ('grid' in entry)==(r['primary_scale']=='FLAME')
            assert ('pair' in entry)==(r['tic_id'] not in ('232617745','274625582','425703690'))
            if 'grid' in entry:
                g=entry['grid']
                methods=grid(g,r,models,entry,spins,trials)
                if methods:
                    packed.add(sid)
                    rotated.update(sid+'.'+m for m in methods)
                tally.update(dict(physical=1,clocks=len(entry.get('tests',[])),visits=len(entry.get('visits',[])),
                                  selected=int(bool(methods)),models=g['selected'],repeat=int('repeat' in methods),
                                  grid_hits=sum(v['sign']==1 and v['review'] for v in entry.get('tests',[]))))
            if 'pair' in entry:
                data=entry['pair']
                rotated.add(sid+'.pair')
                pairs(data,r,spins[sid+'.pair'],trials)
                tally.update(dict(paired=1,pair_tests=len(data['tests']),pair_visits=len(data['visits']),
                                  pair_hits=sum(v['sign']=='1' and v['strict'] for v in data['review'])))
            tally.update(dict(stars=1,sectors=int(r['total_sectors'])))
        assert len(models.files)==len(packed) and set(models.files)==packed
        assert len(spins.files)==len(rotated) and set(spins.files)==rotated
    assert len(set(seen))==len(seen)
    assert set(seen)<=set(expected) if preview else seen==expected
    assert dict(tally,trials=trials)==report
    return report


def scans():
    roster=table(CAT/'census.csv.gz')
    overall=Counter()
    for i in range(8):
        print('Recomputing group',i,flush=True)
        record=part(i,census=roster)
        overall.update({k:v for k,v in record.items() if k!='trials'})
    assert overall['physical']==63725 and overall['paired']==63765 and overall['stars']==63768
    return dict(overall)


def slices(r):
    if r['control_tic']:
        return ('reference',)
    names=['all','new' if yes(r['new_source']) else 'previous']
    if yes(r['no_astro_two_body']):
        names+=['no_astrometry','no_nss' if yes(r['no_nss_solution']) else 'other_nss']
        if yes(r['no_nss_solution_or_multiplicity']):
            assert yes(r['no_nss_solution'])
            names.append('no_multiplicity')
    else:
        names.append('astrometry')
    return names


def assembled(preview=False,*,smoke=False):
    """Recover maxima across all blocks, or the smaller trial grid in a preview."""
    from .rechecks import by_columns
    base=(OUT/'smoke' if preview or smoke else OUT)/'wide_review'
    path=base if preview or smoke else CAT
    census={q['source_id']:q for q in rows(CAT/'census.csv.gz') if int(q['total_sectors'])}
    targets=table(path/'wide_targets.csv.gz')
    winners=table(path/'wide_clocks.csv.gz','test_id')
    counts=by_columns(path/'wide_counts.csv','group statistic sign')
    peaks=by_columns(path/'wide_extremes.csv','group statistic sign')
    assert counts.keys()==peaks.keys()
    assert targets.keys()<=census.keys() if preview else targets.keys()==census.keys()
    expected=defaultdict(set)
    verified=Counter()
    blocks={s:'wide_'+str(i%8) for i,s in enumerate(sorted(
        [s for s,q in census.items() if not (q['control_tic'] or yes(q['no_nss_solution']))],key=int))}
    for sid,r in targets.items():
        c=census[sid]
        assert all(c[f]==r[f] for f in ('tic_id','control_tic','new_source','sample','total_sectors',
                   'primary_scale','no_astro_two_body','no_nss_solution','no_nss_solution_or_multiplicity'))
        if r['pair_origin']:
            new=sid in blocks and c['tic_id'] not in ('274625582','232617745','425703690')
            assert r['pair_origin']==(blocks[sid] if new else 'pair_tess')
            assert r['pair_sections']==c['total_sectors']
            expected['pair'].add(sid)
            verified['pairs']+=int(r['pair_pairs'])
            verified['tests']+=int(r['pair_tests'])
        if r['grid_origin']:
            normal=c['primary_scale']=='FLAME'
            origin=blocks.get(sid,'dense_grid') if normal else ('gravity_extra' if sid in blocks else 'gravity_grid')
            assert r['grid_origin']==origin and r['grid_sectors']==c['total_sectors']
            assert 0<=int(r['grid_repeat_selected'])<=int(r['grid_selected'])
            prefix='' if normal else 'gravity_'
            if int(r['grid_selected']):
                expected[prefix+'all'].add(sid)
            if int(r['grid_repeat_selected']):
                expected[prefix+'repeat'].add(sid)
                expected[prefix+'free'].add(sid)
            verified['grid']+=1
    if not preview:
        assert len(expected['pair'])==verified['grid']==73567
        assert sum(int(v['total_sectors']) for v in targets.values())==455353
    n=32 if preview else 1024
    maxima={}
    seen=defaultdict(set)
    members=Counter()
    def observe(sid,method,mat):
        assert sid in expected[method] and sid not in seen[method]
        seen[method].add(sid)
        for group in slices(targets[sid]):
            key=group,method
            members[key]+=1
            if key not in maxima:
                maxima[key]=np.full((n,2),-np.inf)
            maxima[key]=np.maximum(maxima[key],mat[:n])
    for method in ('pair','all','repeat','free'):
        file=OUT/'pair_tess/scores.npz' if method=='pair' else OUT/'dense_search'/(method+'.npz')
        with np.load(file) as data:
            for s,mat in zip(data['source_id'],data['scores'],strict=True):
                observe(str(s),method,mat)
    for name in ('gravity_grid','gravity_extra'):
        with np.load(OUT/name/'rotations.npz') as data:
            for k in data.files:
                rule,sid=k.split('.')
                if not census[sid]['control_tic']:
                    observe(sid,'gravity_'+rule,data[k])
    collected={q['grid_origin'] for q in targets.values()}|{q['pair_origin'] for q in targets.values()}
    for part_id in sorted(k for k in collected if k.startswith('wide_')):
        root=(OUT/'smoke' if preview else OUT)/part_id
        with np.load(root/'rotations.npz') as data:
            for k in data.files:
                sid,rule=k.split('.')
                observe(sid,rule,data[k])
    assert seen==expected
    nretained=Counter()
    passed=Counter()
    bystar=defaultdict(set)
    for key,r in winners.items():
        s=r['source_id']
        stars=targets[s]
        method=r['statistic']
        assert s in expected[method] and stars['tic_id']==r['tic_id']
        assert yes(r['retained'])
        if method=='pair':
            assert yes(r['ranked']) or yes(r['matched']) and yes(r['shape'])
            assert yes(r['sampled'])==yes(r['direct'])
            assert yes(r['pass_cuts'])==yes(r['strict']) and yes(r['away_pass'])==yes(r['elsewhere'])
        else:
            assert yes(r['ranked']) and yes(r['shape_review'])
            assert yes(r['pass_cuts'])==yes(r['review']) and yes(r['away_pass'])==(yes(r['review']) and yes(r['other_sectors']))
        for g in slices(stars):
            j=0 if r['sign']=='1' else 1
            compare=maxima[g,method][1:]>=float(r['score'])-(1.e-9 if method=='pair' else 1.e-10)
            for label,comp in [(g+'_',compare[:,j]),(g+'_either_',compare.any(axis=1))]:
                assert int(r[label+'ge'])==comp.sum()
                close((comp.sum()+1.)/n,r[label+'tail'])
            a=g,method,r['sign']
            nretained[a]+=1
            if yes(r['pass_cuts']):
                passed[a]+=1
                bystar[a].add(s)
    assert len(peaks)==2*len(maxima)
    with np.load(base/'maxima.npz') as cache:
        assert set(cache.files)=={g+'.'+m for g,m in maxima}
        for k,record in peaks.items():
            g,m,sign=k
            arr=maxima[g,m]
            assert np.array_equal(cache[g+'.'+m],arr)
            j=int(sign=='-1')
            assert int(record['trials'])==n-1 and int(record['sources'])==members[g,m]
            c=counts[k]
            assert int(c['retained'])==nretained[k] and int(c['pass_cuts'])==passed[k]
            assert int(c['pass_cuts_stars'])==len(bystar[k])
            if not record['test_id']:
                assert m=='pair' and arr[0,j]==-10000.
                continue
            row0=targets[record['source_id']]
            prefix=m+('_rise_' if j==0 else '_dip_')
            assert row0[prefix+'test_id']==record['test_id']
            close(record['score'],row0[prefix+'score'])
            close(arr[0,j],record['score'])
            threshold=arr[0,j]-(1.e-9 if m=='pair' else 1.e-10)
            close(record['tail'],(1.+sum(arr[1:,j]>=threshold))/n)
            close(record['either_tail'],(1.+sum(arr[1:].max(axis=1)>=threshold))/n)
    events=defaultdict(set)
    for v in rows(path/'wide_visits.csv.gz'):
        key=v['test_id']
        r=winners[key]
        assert r['source_id']==v['source_id'] and r['tic_id']==v['tic_id']
        assert int(v['cycle']) not in events[key]
        events[key].add(int(v['cycle']))
        close(v['center_btjd'],float(r['center_btjd'])+int(v['cycle'])*float(r['period_days']))
    assert events.keys()==winners.keys() and all(len(events[k])==int(q['selected']) for k,q in winners.items())
    return dict(stars=len(targets),**verified,methods=len(maxima),retained=len(winners),
                visits=sum(map(len,events.values())),passed=sum(v for k,v in passed.items() if k[0]=='all' and k[2]=='1'))


def panel(preview=False):
    base=OUT/'smoke' if preview else OUT
    data=base/'wide_review' if preview else CAT
    path=base/'wide_panel' if preview else CAT
    items=table(path/'wide_panel.csv','test_id')
    selected={}
    for k,q in table(data/'wide_clocks.csv.gz','test_id').items():
        if yes(q['no_nss_solution']):
            continue
        strong=yes(q['ranked']) and float(q['z'])>=6. and float(q['tail'])<=.005
        direct=(q['statistic']=='pair' and yes(q['matched']) and yes(q['shape'])
                and float(q['z'])>=5. and float(q['away'] or '-inf')>=3.)
        if strong or direct or yes(q['pass_cuts']):
            selected[k]=q
    positive={q['source_id'] for q in selected.values() if q['sign']=='1'}
    cycles=defaultdict(set)
    for v in rows(data/'wide_visits.csv.gz'):
        cycles[v['test_id']].add(int(v['cycle']))
    expect={k for k,r in selected.items() if r['source_id'] in positive}
    reconstructed=set()
    for k,r in items.items():
        aliases=r['clocks'].split()
        assert k in aliases and not reconstructed.intersection(aliases)
        reconstructed.update(aliases)
        for label in aliases:
            q=selected[label]
            assert r['source_id']==q['source_id'] and r['sign']==q['sign']
            for name in ('period_days','center_btjd','duration_days','ppm'):
                close(q[name],r[name])
            close(q['impact'] or .5,r['impact'])
            assert set(map(int,r['cycles'].split()))==cycles[label] and len(cycles[label])==int(r['n_epochs'])
    assert reconstructed==expect
    assert {q['source_id'] for q in items.values()}==positive
    return dict(clocks=len(items),original=len(expect),stars=len(positive))


def bias(preview=False):
    original=OUT/'smoke/wide_review' if preview else CAT
    path=OUT/'smoke/wide_bias' if preview else CAT
    clocks=table(original/'wide_clocks.csv.gz','test_id')
    tests=table(path/'wide_bias_tests.csv.gz','test_id')
    assert set(tests)==set(clocks)
    pairs={}
    for r in rows(original/'wide_visits.csv.gz'):
        k=(r['test_id'],int(r['cycle']))
        assert k not in pairs and k[0] in clocks
        pairs[k]=r
    visits=defaultdict(list)
    status=Counter()
    for r in rows(path/'wide_bias_visits.csv.gz'):
        key=r['test_id']
        prior=pairs.pop((key,int(r['cycle'])))
        q=clocks[key]
        assert all(prior[k]==r[k] for k in ('source_id','tic_id','sector','product'))
        assert r['sign']==q['sign']
        close(r['search_z'],prior['z'])
        close(r['center_btjd'],prior['center_btjd'])
        close(r['half'],min(.39*float(q['period_days']),max(.9,3.5*float(q['duration_days']))))
        visits[key].append(r)
        status[r['status']]+=1
        if r['status']=='sampling':
            assert not r['plain'] and not r['clipped']
            continue
        assert 0<=int(r['iterations'])<=6 and int(r['points'])>=24
        masked=int(r['low'])+int(r['high'])
        assert 0<=masked<=int(r['points'])-12
        assert (masked==0)==(int(r['iterations'])==0)
        assert .85<=float(r['coverage'])<=1.15
        assert float(r['white'])>0 and float(r['maximum'])>=float(r['minimum'])
        if masked==0:
            for suffix in ('','_norm'):
                close(r['plain'+suffix],r['clipped'+suffix])
        else:
            assert float(r['clipped_norm'])<=float(r['plain_norm'])+1.e-9
        n=int(r['probes'])
        if r['status']=='controls':
            assert 0<=n<16 and not r['clipped_ppm'] and not r['plain_ppm']
            continue
        assert r['status']=='measured' and 16<=n<=96
        for f in ('plain','clipped'):
            h=f+'_'
            norm=float(r[h+'norm'])
            assert norm>0.
            close(float(r[f])-float(r[h+'bias']),norm*float(r[h+'ppm']))
            close(float(r[h+'error'])*norm,max(float(r['white']),float(r[h+'dispersion'])))
            close(r[h+'z'],int(q['sign'])*float(r[h+'ppm'])/float(r[h+'error']))
            assert 0<=int(r[h+'ge'])<=n
            close(r[h+'tail'],(int(r[h+'ge'])+1.)/(n+1.))
    assert not pairs and set(visits)==set(clocks)
    persistent=sensitive=0
    for key,r in tests.items():
        q=clocks[key]
        for k in ('source_id','tic_id','statistic','sign','pass_cuts','no_nss_solution','control_tic','new_source','no_astro_two_body'):
            assert q[k]==r[k]
        for k in ('z','ppm','error','tail'):
            close(q[k],r['search_'+k])
        for k in ('period_days','center_btjd','duration_days'):
            close(q[k],r[k])
        use=[v for v in visits[key] if v['status']=='measured']
        n=len(use)
        assert int(r['epochs'])==len(visits[key])==int(q['selected']) and int(r['measured'])==n
        assert int(r['sectors'])==len({v['sector'] for v in use})
        assert int(r['clipped'])==sum(int(v['iterations'])>0 for v in use)
        for k in ('high','low'):
            assert int(r[k])==sum(int(v[k]) for v in use)
        if not n:
            assert not any(r[k] for k in ('persistent','sensitive','clipped_z','plain_z'))
            continue
        close(r['minimum'],min(float(v['minimum']) for v in use))
        close(r['maximum'],max(float(v['maximum']) for v in use))
        for h in ('plain_','clipped_'):
            best=max(use,key=lambda v:float(v[h+'z']))
            assert r[h+'peak_sector']==best['sector']
            assert int(r[h+'positive'])==sum(float(v[h+'z'])>0 for v in use)
            for m,group in [('z',use),('drop1',[v for v in use if v is not best]),
                            ('away',[v for v in use if v['sector']!=best['sector']])]:
                if not group:
                    assert not r[h+m]
                    continue
                denom=math.sqrt(math.fsum(float(v[h+'error'])**-2 for v in group))
                value=math.fsum(float(v[h+'z'])/float(v[h+'error']) for v in group)/denom
                close(value,r[h+m])
                if m=='z':
                    mean=int(r['sign'])*value/denom
                    close(mean,r[h+'ppm'])
                    close(r[h+'error'],1./denom)
                    close(r[h+'chi2'],sum(((float(v[h+'ppm'])-mean)/float(v[h+'error']))**2 for v in group))
        passed=(int(r['clipped_positive'])>=max(2,math.ceil(3*n/5)) and float(r['clipped_z'])>=3.
                and float(r['clipped_drop1'] or 0)>=2. and float(r['clipped_away'] or 0)>=2.)
        changed=int(r['clipped'])>0 and float(r['plain_z'])>=3. and float(r['clipped_z'])<2.
        assert yes(r['persistent'])==passed and yes(r['sensitive'])==changed
        persistent+=passed
        sensitive+=changed
    return dict(stars=len({r['source_id'] for r in clocks.values()}),tests=len(tests),visits=sum(status.values()),
                measured=status['measured'],persistent=persistent,sensitive=sensitive)
