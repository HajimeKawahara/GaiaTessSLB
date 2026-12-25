"""Reconstruct the visibility-period holdouts and test the master source keys."""
from collections import Counter,defaultdict

import numpy as np

from . import CAT,OUT
from .validate import table,rows,close,yes


def stability(preview=False):
    path=OUT/'smoke/sky_stability' if preview else CAT
    summary=table(path/'sky_stability.csv','test_id')
    assert len({v['source_id'] for v in summary.values()})==len(summary)==39
    assert Counter(v['family'] for v in summary.values())==dict(detail=3,held=17,rise=19)
    for grp,name,key in [('held','held_aperture_tests','test_id'),('rise','rise_detector_links','clock')]:
        keys={r[key] for r in rows(CAT/(name+'.csv.gz'))}
        assert keys=={k for k,v in summary.items() if v['family']==grp}
    assert {r['tic_id'] for r in summary.values() if r['family']=='detail'}=={'274625582','382302753','232617745'}
    predictions=defaultdict(list)
    folds={}
    for f in rows(path/'sky_folds.csv.gz'):
        k=f['test_id'],int(f['omit']),f['model']
        assert k not in folds and f['source_id']==summary[k[0]]['source_id']
        folds[k]=f
    count=0
    for r in rows(path/'sky_predictions.csv.gz'):
        primary=summary[r['test_id']]
        for key in ['source_id','tic_id']:
            assert r[key]==primary[key]
        predictions[r['test_id']].append(r)
        count+=1
    total=0
    for key,r in summary.items():
        if r['status']!='measured':
            assert key not in predictions and r['status'] in ('absent','insufficient retained transits')
            continue
        seq=sorted(predictions.pop(key),key=lambda x:float(x['btjd']))
        assert sorted(int(q['index']) for q in seq)==list(range(len(seq)))
        assert len(seq)==int(r['transits'])
        g=0
        previous=None
        blocks=defaultdict(list)
        for row in seq:
            t=float(row['btjd'])
            if previous is not None and t-previous>=4:
                g+=1
            assert g==int(row['group'])
            previous=t
            blocks[g].append(row)
        assert len(blocks)==int(r['groups'])
        assert max(map(len,blocks.values()))==int(r['largest'])
        cycles=list(map(int,r['cycles'].split()))
        assert len(cycles)==int(r['epochs']) and max(cycles)-min(cycles)==int(r['span'])
        close(float(r['drift_widths'])*float(r['duration_days']),
              (float(r['free_period_hi'])-float(r['free_period_lo']))*int(r['span']))
        total+=len(blocks)
        warning=boundary=rank=refined=0
        scores={}
        for name,n in [('line',5),('free',9),('fixed',7)]:
            original=folds.pop((key,-1,name))
            assert original['held']=='0'
            close(original['train_chi2'],sum(float(x[name+'_in'])**2 for x in seq))
            close(original['train_chi2'],r[name+'_train_chi2'])
            tests=[]
            scores[name]=[]
            for ix,sub in blocks.items():
                f=folds.pop((key,ix,name))
                assert int(f['held'])==len(sub)
                for v in sub:
                    close(float(v['al'])+float(v[name+'_out'])*float(v['sigma']),v[name+'_prediction'])
                score=sum(float(x[name+'_out'])**2 for x in sub)
                close(score,f['held_chi2'])
                tests.append(f)
                scores[name].append(score)
            scores[name]=np.asarray(scores[name])
            for z in [original,*tests]:
                assert int(z['columns'])==n and int(z['rank'])<=n
                warning+=not yes(z['converged'])
                refined+=yes(z['refined'])
                boundary+=yes(z['on_bound'])
                rank+=int(z['rank'])<n
                if name=='line':
                    continue
                assert 0<float(z['e'])<=.985 and 0<=float(z['abs_cos_i'])<=1
                close(float(z['worst'])/float(r['duration_days']),z['widths'])
                if name=='fixed':
                    close(z['period'],r['period_days'])
                    close(z['worst'],0)
                    close(z['abs_cos_i'],0)
            close(scores[name].sum(),r[name+'_held'])
            gains=scores['line']-scores[name]
            assert sum(gains>0)==int(r[name+'_improved'])
            close(gains.sum(),r[name+'_gain'])
            close(gains.sum()-max(gains),r[name+'_gain_drop1'])
            if name!='line':
                for field in ('axis','period','e','parallax','abs_cos_i'):
                    values=[float(v[field]) for v in tests]
                    close(min(values),r[name+'_'+field+'_lo'])
                    close(max(values),r[name+'_'+field+'_hi'])
                assert sum(float(v['widths'])<.5 for v in tests)==int(r[name+'_within'])
        assert refined==int(r['refined'])
        assert (warning,boundary,rank)==tuple(int(r[k]) for k in ('convergence_failures','bound_hits','rank_failures'))
        close(scores['fixed'].sum()-scores['free'].sum(),r['held_delta'])
        close(float(r['fixed_train_chi2'])-float(r['free_train_chi2']),r['delta'])
    assert not folds and not predictions
    return dict(stars=len(summary),blocks=total,epochs=count,
                measured=sum(r['status']=='measured' for r in summary.values()))


def final():
    # Reconcile the frozen release. Partial acquisitions are deliberately
    # absent: only clocks with a saved result may enter the source ledger.
    held=table(CAT/'held_location_clocks.csv.gz','test_id')
    links=table(CAT/'ztf_held_links.csv.gz','key')
    ground=table(CAT/'ztf_held_tests.csv.gz','clock')
    assert len(held)==274 and held.keys()==links.keys()
    seasonal=set()
    count={}
    for sign,fn in [('1','nss_followup'),('-1','nss_reversals')]:
        part=table(CAT/(fn+'.csv'),'test_id')
        assert len(part)==137 and set(part)=={k for k,v in held.items() if v['sign']==sign}
        ids={r['source_id'] for r in part.values()}
        assert len(ids)==137 and (not seasonal or seasonal==ids)
        seasonal=ids
        for tid,r in part.items():
            b=held[tid]
            assert all(r[k]==b[k] for k in ('source_id','tic_id','sign','period_days','center_btjd',
                         'duration_days','held_z','z','ppm','error','no_nss_solution','held_away'))
            assert yes(r['no_nss_solution'])!=bool(r['control_tic'])
            assert r['ztf_clock']==links[tid]['clock']
            z=ground[r['ztf_clock']]
            assert z['source_id']==r['source_id']
            for name in ('raw_n','peers_n','objects','usable','inside','visits','nearest_days',
                         'raw_scaled_ppm','raw_scaled_error','peers_scaled_ppm','peers_scaled_error'):
                assert r['ztf_'+name]==z[name]
            for name in ('period_days','center_btjd','width_days'):
                close(z[name],r['duration_days' if name=='width_days' else name])
        assert sum(yes(q['forecast']) for q in part.values() if q['control_tic'])==(3 if sign=='1' else 0)
        count[sign]=[sum(yes(q[k]) for q in part.values() if not q['control_tic']) for k in
                     ('scaled','double_scale','forecast','double_clean')]
    assert count=={'1':[9,2,0,0],'-1':[19,1,1,0]}

    triggers=table(CAT/'rise_checks.csv','test_id')
    sources=table(CAT/'rise_sources.csv')
    linked=table(CAT/'rise_detector_links.csv.gz','trigger')
    tests={k:v for k,v in table(CAT/'wide_clocks.csv.gz','test_id').items()
           if yes(v['pass_cuts']) and not v['control_tic']}
    ref_rules=defaultdict(set)
    for item in rows(CAT/'wide_clocks.csv.gz'):
        if item['control_tic'] and item['sign']=='1' and yes(item['pass_cuts']):
            ref_rules[item['source_id']].add(item['statistic'])
    wide={(sid,s):set() for sid in [q['source_id'] for q in tests.values()] for s in ('1','-1')}
    for k,q in tests.items():
        wide[q['source_id'],q['sign']].add(q['statistic'])
    positive={s for (s,h),items in wide.items() if items and h=='1'}
    assert len(positive)==135 and sum(bool(t) and s=='-1' for (_,s),t in wide.items())==190
    assert triggers.keys()==linked.keys()=={k for k,r in tests.items()
               if r['sign']=='1' and yes(r['no_nss_solution'])}
    assert len(triggers)==28 and len(sources)==19
    events=Counter(r['clock'] for r in rows(CAT/'rise_detector_visits.csv.gz'))
    assert len(events)==19 and sum(events.values())==83
    ccd={r['clock']:r for r in rows(CAT/'rise_detector_summary.csv.gz')
         if r['regression']=='trained' and r['subset']=='quiet'}
    for k,r in triggers.items():
        ref=linked[k]
        sid=r['source_id']
        assert r['clock']==ref['clock'] and r['statistic']==ref['method']
        assert all(r[q]==tests[k][q] for q in ('source_id','tic_id','sign','statistic','center_btjd','period_days','duration_days'))
        assert r['projection_measured']==r['moving_tests']
        v=lambda n:float(r[n]) if r[n] else -np.inf
        def repeat(prefix):
            z=lambda n:v(prefix+n)
            return (z('measured')>=2 and z('positive')>=max(2,z('measured')*.6)
                    and z('z')>=3 and min(z('drop1'),z('away'))>=2)
        assert yes(r['image'])==repeat('projection_') and yes(r['red'])==repeat('projection_local_')
        assert yes(r['deblended'])==repeat('deblended_')
        assert yes(r['persistent'])==all(yes(r[u]) for u in ('image','red','flanks'))
        assert yes(r['stable_image'])==(not yes(r['lost']) and all(yes(r[u]) for u in
                                                    ('persistent','spatial','exterior','deblended')))
        assert yes(r['with_scale'])==all(yes(r[u]) for u in ('stable_image','central','scale'))
        if r['clock'] in ccd:
            for n in ('visits','positive','ppm','error','z','drop'):
                assert r['quiet_'+n]==ccd[r['clock']][n]
        assert yes(r['quiet_scale'])==(yes(r['with_scale']) and yes(r['ccd_repeat']))
        assert yes(r['quiet_clean'])==(yes(r['quiet_scale']) and not int(r['flag_bits']))
        assert int(sources[sid]['clocks'])==1
        assert all(r[q]==sources[sid][q] for q in ('tic_id','image','red','persistent','stable_image',
                                                    'with_scale','quiet_scale','quiet_clean'))
    assert {r['source_id'] for r in triggers.values()}==set(sources)
    passed=[sum(yes(q[k]) for q in sources.values()) for k in
             ('image','red','persistent','stable_image','with_scale','quiet_scale','quiet_clean')]
    assert passed==[11,5,4,1,1,1,0]
    assert [v['tic_id'] for v in sources.values() if yes(v['quiet_scale'])]==['56033923']

    status=table(CAT/'nss_status.csv.gz')
    cases=table(CAT/'final_candidates.csv')
    assert len(status)==9920 and len(cases)==1750 and positive|seasonal<=cases.keys()
    assert Counter(v['tess_status'] for v in status.values())==dict(searched=9795,no_sector=72,no_usable_photometry=53)
    assert {s for s,r in status.items() if r['passing_rise']}==sources.keys()
    assert sum(bool(v['passing_dip']) for v in status.values())==21
    assert sum(bool(v['mission']) for v in status.values())==168
    assert {k for k,r in cases.items() if r['wide_status']=='follow_up_incomplete'}==positive-set(sources)
    assert {k for k,r in cases.items() if r['wide_status']=='reviewed'}==sources.keys()
    assert {q['tic_id'] for q in cases.values() if q['assessment']=='priority'}=={'274625582'}
    assert {q['tic_id'] for q in cases.values() if q['assessment']=='reference'}=={
            '272090787','382044802','52869343','63082902'}
    seen=set()
    for star in rows(CAT/'census.csv.gz'):
        sid=star['source_id']
        assert (sid in status)==yes(star['no_nss_solution'])
        for indices in (cases,status):
            if sid in indices:
                assert all(indices[sid][k]==star[k] for k in
                           ('tic_id','sample','new_source','flag_bits','total_sectors','no_nss_solution'))
        if sid in status:
            u=status[sid]
            assert yes(u['candidate_index'])==(sid in cases)
            assert (u['tess_status']=='searched')==bool(int(star['total_sectors']))
            for test,sign in [('rise','1'),('dip','-1')]:
                assert set(u['passing_'+test].split())==wide.get((sid,sign),set())
        if sid in cases:
            assert all(cases[sid][k] for k in ('label_ja','reason_ja','panels'))
            assert set(cases[sid]['wide_rules'].split())==wide.get((sid,'1'),ref_rules.get(sid,set()))
            assert str(int(sid))==sid
            seen.add(sid)
    assert seen==cases.keys()
    return dict(stars=len(cases),missing=len(status),exposures=sum(events.values()),rise_rules=len(triggers),
                rise_stars=len(sources),remaining=len(positive)-len(sources),stages=passed,
                paired_checks=len(held),forecast=count['1'][2],reverse=count['-1'][2])
