"""Independent numerical checks of period, field and timing diagnostics.

Use the exported measurements and standard-library arithmetic. Reconcile
row identities before forming statistics. Only the validation stage writes
the results into the exploratory record.
"""
from collections import defaultdict,Counter
import math
from statistics import median

from . import ROOT,OUT,CAT,sha,load
from .crosscheck import statistics
from .rechecks import by_columns,weights
from .validate import rows,table,yes,close,REFERENCE


def holdouts():
    cuts='source_id subset partition'
    full=by_columns(CAT/'direct_null.csv.gz','source_id subset')
    folds=by_columns(CAT/'stack_holdout_trials.csv.gz',cuts+' index')
    summary=by_columns(CAT/'stack_holdout_summary.csv',cuts)
    held=defaultdict(list)
    tests=defaultdict(list)
    for v in rows(CAT/'stack_holdout_visits.csv.gz'):
        k=tuple(v[q] for q in (cuts+' index').split())
        test=folds[k]
        assert test['held_sectors']==v['held_sectors'] and v['sector'] in test['held_sectors'].split()
        assert v['draw']==test['draw'] and v['width']==test['width']
        assert abs(float(v['test_score']))<=8.
        held[k].append(float(v['test_score']))
    for k,q in folds.items():
        label=k[:3]
        if k[2]=='full':
            assert not q['held_sectors'] and not held[k] and k[-1]=='0'
            assert (k[:2] in full)==(q['status']=='fitted')
        else:
            assert label in summary
            tests[label].append(k)
        if q['status']!='fitted':
            assert not q['draw'] and not held[k]
            continue
        n=int(q['observed'])
        assert n>=2 and int(q['positive'])>=math.ceil(n*.6)
        ratio=min(float(q['score'])/6.,float(q['other'])/(4.5 if n==2 else 3.))
        close(q['strength'],ratio)
        assert yes(q['passed'])==(float(q['strength'])>=1.)
        if k[2]=='full':
            close(full[k[:2]]['strength'],ratio)
            close(full[k[:2]]['score'],q['score'])
        v=held[k]
        assert len(v)==int(q['n_tested']) and sum(a>0 for a in v)==int(q['n_positive'])
        close(sum(v),q['held_sum'])
        if v:
            close(q['held_score'],math.fsum(v)/math.sqrt(len(v)))
    assert set(tests)==set(summary)
    for key,item in summary.items():
        all_keys=tests[key]
        assert len(all_keys)==int(item['folds'])
        active=[folds[k] for k in all_keys if folds[k]['status']=='fitted']
        assert len(active)==int(item['fitted']) and sum(yes(r['passed']) for r in active)==int(item['above'])
        sectors=[s for k in all_keys for s in folds[k]['held_sectors'].split()]
        assert len(set(sectors))==len(sectors)
        values=[v for k in all_keys for v in held[k]]
        assert len(values)==int(item['tested']) and sum(t>0 for t in values)==int(item['positive'])
        if values:
            close(item['score'],math.fsum(values)/math.sqrt(len(values)))
    return dict(stars=len({r[0] for r in summary}),cases=len(folds),held=sum(map(len,held.values())))


def tidal():
    summary=by_columns(CAT/'tidal_summary.csv','half_days pc model set')
    visits=defaultdict(list)
    for q in rows(CAT/'tidal_visits.csv'):
        tag='all' if q['holdout']=='-1' else 'by_sector'
        assert tag=='all' or q['holdout']==q['sector']
        base=tuple(q[k] for k in ['half_days','pc','model'])+(tag,)
        visits[base].append(q)
        assert float(q['additional_ppm'])>=0.
        close(float(q['gain'])/float(q['weighted_ss']),1.-(float(q['final_rms'])/float(q['rms']))**2)
    assert visits.keys()==summary.keys()
    for k,d in summary.items():
        vs=visits[k]
        assert len(vs)==int(d['visits'])==5 and len({q['sector'] for q in vs})==int(d['sectors'])==4
        assert len({q['cycle'] for q in vs})==5
        total=math.fsum(float(r['gain']) for r in vs)
        base=math.fsum(float(r['weighted_ss']) for r in vs)
        close(d['gain'],total)
        close(d['weighted_ss'],base)
        close(d['fraction'],total/base)
        close(d['extra_median'],median(float(r['additional_ppm']) for r in vs))
        assert sum(float(r['gain'])>0 for r in vs)==int(d['improved'])
        for col in ('apparent_ppm','after_ppm'):
            use=[q for q in vs if q['after_ppm']]
            w=[float(q['information']) for q in use]
            close(d[col],math.fsum(float(r[col])*weight for r,weight in zip(use,w))/math.fsum(w))
    traces=0
    for v in rows(CAT/'tidal_profiles.csv.gz'):
        for a,b in [('projected_ppm','projected_tide'),('scene_ppm','tide')]:
            close(v['residual_ppm'],float(v[a])-float(v[b]))
        traces+=1
    return dict(aggregates=len(summary),epochs=sum(map(len,visits.values())),bins=traces)


def sky_models(preview=False):
    base=OUT/'smoke/scan_tests' if preview else CAT
    keys='stage test_id clock nuisance'
    records=by_columns(base/'scan_models.csv.gz',keys)
    visits=defaultdict(list)
    for v in rows(base/'scan_transits.csv.gz'):
        k=v['stage'],v['test_id'],'central',v['nuisance']
        assert k in records and v['nuisance'] in ('base','odd')
        assert v['source_id']==records[k]['source_id'] and float(v['sigma'])>0.
        visits[k].append(v)
    cases=set()
    for k,q in records.items():
        cases.add(k[:2])
        assert yes(q['window'])==bool(int(q['flag_bits'])&8)
        close(q['orbit_gain'],float(q['nuisance_chi2'])-float(q['plus_orbit_chi2']))
        if q['tested']!='0':
            close(q['held_gain'],float(q['held_nuisance'])-float(q['held_orbit']))
            assert 0<=int(q['held_improve'])<=int(q['omissions'])<=int(q['blocks'])
        if q['nuisance']=='base':
            assert math.isclose(float(q['chi2']),float(q['plus_orbit_chi2']),rel_tol=1.e-5,abs_tol=1.e-4)
        assert not q['identifiable'] or 0.<=float(q['identifiable'])<=1.+1.e-7
        if k[2]!='central' or k[3] not in ('base','odd'):
            assert k not in visits
            continue
        obs=visits[k]
        n=int(q['tested'])
        assert len(obs)==len({v['index'] for v in obs})==n<=int(q['transits'])
        if n>0:
            def square(col):
                return math.fsum((float(v[col])/float(v['sigma']))**2 for v in obs)
            close(q['held_nuisance'],square('test_before'))
            close(q['held_orbit'],square('test_after'))
            if n==int(q['transits']):
                close(q['nuisance_chi2'],square('resid_before'))
                close(q['plus_orbit_chi2'],square('resid_after'))
    assert len(records)==8*len(cases)
    if not preview:
        assert cases=={(stage,v['test_id']) for stage in ['direct','lia']
                       for v in rows(CAT/(stage+'_orbits.csv')) if v['status']=='measured'}
    return dict(tests=len(cases),models=len(records),transits=sum(map(len,visits.values())))


def forecast(r,visits):
    assert int(r['available'])==len(visits)
    if not visits:
        assert not r['snr']
        return
    a=[float(v['ppm']) for v in visits]
    e=[float(v['error']) for v in visits]
    initial=statistics(a,e)
    for col,key in [('amplitude','ppm'),('uncertainty','err'),('snr','snr'),('positive','positive')]:
        close(r[col],initial[key])
    close(r['chi2'],math.fsum(((y-initial['ppm'])/u)**2 for y,u in zip(a,e)))
    assert int(r['sectors'])==len({v['sector'] for v in visits})
    assert len({v['cycle'] for v in visits})==len(visits)
    for mode in ['cycle','sector']:
        verify=mode+'_gain' in visits[0]
        gain=[]
        z=[]
        for j,v in enumerate(visits):
            close(v['snr'],a[j]/e[j])
            take=[i for i,q in enumerate(visits) if q[mode]!=v[mode]]
            if not take:
                assert not r[mode+'_gain']
                continue
            result=statistics([a[i] for i in take],[e[i] for i in take])
            mu,se=result['ppm'],result['err']
            estimate=max(mu,0.)
            diff=(a[j]-mu)/math.hypot(e[j],se)
            contribution=estimate*(2*a[j]-estimate)/e[j]**2
            gain.append(contribution)
            z.append(diff)
            if verify:
                for name,target in [('train',len(take)),('expect',mu),('uncertainty',se),
                                    ('difference',diff),('gain',contribution)]:
                    close(v[mode+'_'+name],target)
        if gain:
            close(r[mode+'_gain'],math.fsum(gain))
            close(r[mode+'_lowest'],min(z))
            close(r[mode+'_highest'],max(z))
            assert int(r[mode+'_inconsistent'])==sum(abs(x)>3. for x in z)
    for n in (1,2):
        if len(a)>n:
            kept=sorted(range(len(a)),key=lambda i:-a[i]/e[i])[n:]
            num=math.fsum(a[i]/e[i]**2 for i in kept)
            close(r['drop'+str(n)],num/math.sqrt(math.fsum(1./e[i]**2 for i in kept)))


def profiles(stage,preview=False):
    shape=OUT/'smoke'/(stage+'_profiles') if preview else CAT
    red=OUT/'smoke'/(stage+'_red') if preview else CAT
    summary=by_columns(shape/(stage+'_shape_summary.csv.gz'),'test_id mode')
    gp=table(red/(stage+'_red_summary.csv.gz'),'test_id')
    assert {(k,v) for k in gp for v in ('original','mask','ramp')}==summary.keys()
    if not preview and stage!='stack':
        files={'direct':'direct_clocks.csv','lia':'lia_follow.csv','anchor':'anchor_clocks.csv','rank':'rank_clocks.csv'}
        assert gp.keys()==table(CAT/files[stage],'test_id').keys()
    sets=defaultdict(list)
    flanks=defaultdict(list)
    link={}
    for v in rows(shape/(stage+'_shape_visits.csv.gz')):
        key=v['test_id'],v['mode']
        sets[key].append(v)
        model=summary[key]
        assert int(v['sign'])==int(model['sign']) in (-1,1)
        close(v['center_btjd'],float(model['center_btjd'])+int(v['cycle'])*float(model['period_days']))
        if v['mode']=='mask':
            j=v['test_id'],v['sector'],v['cycle']
            assert j not in link
            link[j]=v
        if v['status']=='measured':
            assert int(v['comparisons'])>=16
            for h in ('pc4','native'):
                close(v[h+'_snr'],float(v[h+'_eps'])/float(v[h+'_err']))
                assert 0<=int(v[h+'_ge'])<=int(v['comparisons'])
    for v in rows(shape/(stage+'_shape_sides.csv.gz')):
        flanks[v['test_id'],v['mode']].append(v)
    assert sets.keys()==summary.keys() and {(k,m) for k in gp for m in ['near','far']}==flanks.keys()
    for (k,label),r in summary.items():
        items=sets[k,label]
        assert len(items)==int(r['visits'])
        chosen=weights(items,'pc4_err')
        assert len(chosen)==int(r['measured']) and int(r['masked'])==sum(yes(q['masked']) for q in chosen)
        scale=1.e6/float(r['nominal_eps'])
        for col in ('pc4','native'):
            if not chosen:
                assert not r[col+'_snr']
                continue
            y=[float(v[col+'_eps'])*scale for v in chosen]
            err=[float(v[col+'_err'])*scale for v in chosen]
            meta=statistics(y,err)
            for suffix,v in meta.items():
                if suffix=='chi2dof':
                    close(r[col+'_chi2'],v*(len(y)-1))
                else:
                    suffix={'err':'error','other_snr':'other'}.get(suffix,suffix)
                    close(r[col+'_'+suffix],v)
        if label!='mask':
            continue
        for tag in ('near','far'):
            f=flanks[k,tag]
            assert len(f)==len(items)
            chosen=weights(f,'pc4_mean_err')
            assert len(chosen)==int(r[tag+'_measured'])
            if not chosen:
                continue
            for side in ('left','right','mean'):
                a='pc4_'+side
                z=statistics([float(q[a+'_ppm']) for q in chosen],[float(q[a+'_err']) for q in chosen])
                close(r[tag+'_'+a+'_snr'],z['snr'])
            close(r[tag+'_pc4_lower_snr'],min(float(r[tag+'_pc4_'+s+'_snr']) for s in ('left','right')))
    visits=defaultdict(list)
    for q in rows(red/(stage+'_red_visits.csv.gz')):
        k=q['test_id']
        visits[k].append(q)
        v=link.pop((k,q['sector'],q['cycle']))
        assert q['center_btjd']==v['center_btjd'] and q['sign']==v['sign'] and q['masked']==v['masked']
        if q['status']=='measured':
            offset=float(q['score'])-float(q['bias'])
            close(q['snr'],offset/max(1.,float(q['scatter'])))
            close(q['snr'],float(q['ppm'])/float(q['error_ppm']))
            close(q['ppm'],1.e6*float(q['eps'])/float(summary[k,'mask']['nominal_eps']))
    assert not link and visits.keys()==gp.keys()
    for k,v in visits.items():
        selected=weights(v,'uncertainty')
        assert len(v)==int(gp[k]['visits'])
        forecast(gp[k],[dict(q,error=q['error_ppm']) for q in selected])
    return dict(tests=len(gp),comparisons=len(summary),attempts=sum(map(len,visits.values())),
                measured=sum(int(r['available']) for r in gp.values()))


def amplitudes(preview=False):
    base=OUT/'smoke/amplitude_tests' if preview else CAT
    result=by_columns(base/'amplitude_summary.csv.gz','stage test_id mode')
    data=defaultdict(list)
    for v in rows(base/'amplitude_visits.csv.gz'):
        k=v['stage'],v['test_id'],v['mode']
        r=result[k]
        assert r['source_id']==v['source_id'] and r['sign']==v['sign']
        close(v['center_btjd'],float(r['center_btjd'])+int(v['cycle'])*float(r['period_days']))
        data[k].append(v)
    if not preview:
        for stage in ('stack','direct','lia'):
            index=by_columns(CAT/(stage+'_shape_summary.csv.gz'),'test_id mode')
            assert {(k,m) for h,k,m in result if h==stage}==index.keys()
            for (k,m),q in index.items():
                r=result[stage,k,m]
                assert r['available']==q['measured']
                if q['pc4_ppm']:
                    close(q['pc4_ppm'],r['amplitude'])
                    close(q['pc4_snr'],r['snr'])
    for key,r in result.items():
        forecast(r,data[key])
    return dict(tests=len(result),visits=sum(map(len,data.values())))
