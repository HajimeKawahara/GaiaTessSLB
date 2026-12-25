"""Check rank selection, propagated timing cost, rotation tails and image joins."""
from collections import Counter,defaultdict
import math

import numpy as np
from . import CAT,OUT,ROOT,sha
from .validate import table,rows,yes,close
from .rechecks import by_columns,orbit_tests
from .verify_followup import profiles
from .check_review import archive


def signed_checks(preview=False,opportunity=False):
    stage='opportunity_ranks' if opportunity else 'clock_ranks'
    path=archive(preview,stage)
    folder=path if preview else OUT/stage
    prefix='opportunity_' if opportunity else ''
    predictions=(archive(preview,'opportunity_epochs')/'opportunity_predictions.csv.gz' if opportunity
                 else archive(preview,'predict_epochs')/'gaia_predictions.csv.gz')
    gaia=table(predictions,'prediction')
    stars=table(path/(prefix+'rank_sources.csv.gz'))
    peaks=table(path/(prefix+'rank_peaks.csv.gz'),'test_id')
    epochs=defaultdict(list)
    seen=set()
    for r in rows(path/(prefix+'rank_visits.csv.gz')):
        k=r['test_id']
        peak=peaks[k]
        n=int(r['cycle'])
        assert (k,n) not in seen
        seen.add((k,n))
        close(float(peak['center_btjd'])+n*float(peak['period_days']),r['center_btjd'])
        assert 0<=int(r['index'])<int(r['samples']) and float(r['coverage'])>=.7-1.e-9
        assert int(r['samples'])>=80
        if r['fit_status']=='measured':
            close(float(r['fit_ppm'])/float(r['fit_error']),r['fit_snr'])
        epochs[k].append(r)
    assert epochs.keys()==peaks.keys()
    wanted=Counter()
    eligible=Counter()
    for v in gaia.values():
        if v['velocity_mask']=='valid' and v['geometry']=='central' and v['node']!='opposite':
            sid=v['source_id']
            wanted[sid]+=1
            eligible[sid]+=yes(v['eligible']) and float(v['delta'])<=16.
    assert wanted.keys()==stars.keys()
    for sid,r in stars.items():
        assert int(r['nodes'])==wanted[sid] and int(r['eligible'])==eligible[sid]
        if eligible[sid]:
            assert sum(int(r[k]) for k in ('tested','too_wide','missing'))==2*eligible[sid]*int(r['sets'])
    with np.load(folder/'rotations.npz',allow_pickle=False) as a:
        ids,maxima=a['source_id'],a['maxima']
    grouped=defaultdict(list)
    for k,q in peaks.items():
        v=gaia[q['prediction']]
        sid=stars[q['source_id']]['source_id']
        assert sid==v['source_id'] and v['velocity_mask']=='valid' and v['geometry']=='central'
        assert v['node']==q['node']!='opposite' and yes(v['eligible']) and float(v['delta'])<=16.
        close(q['gaia_tc'],v['center_btjd'])
        close(q['gaia_p'],v['period_days'])
        scale=float(q['width_scale'])
        assert scale in (1.,.65)
        close(float(v['central_width_days'])*scale,q['duration_days'])
        assert 2<=int(q['cycles'])<=int(q['fit_attempted']) and int(q['attempted'])<=int(q['points'])
        d=float(q['period_days'])-float(v['period_days'])
        e=float(q['center_btjd'])-float(v['center_btjd'])
        assert abs(d)<=.06*float(q['gaia_p'])+1.e-10
        a,b,rho=[float(v[f]) for f in ('sigma_period','sigma_tc','covariance_pt')]
        z=(b*b*d*d+a*a*e*e-2.*rho*d*e)/((a*a*b*b-rho*rho)*max(1.,float(v['chi2dof'])))
        assert 0.<=z<=9.000001
        assert math.isclose(z,float(q['mahalanobis2']),rel_tol=1.e-6,abs_tol=1.e-7)
        items=epochs[k]
        assert len(items)==int(q['cycles'])
        score=[float(r['rank_z']) for r in items]
        best=score.index(max(score))
        assert items[best]['sector']==q['dominant']
        assert int(q['positive'])==sum(x>0 for x in score)
        assert int(q['both'])==sum(float(v['side_floor'])>0 for v in items)
        total=sum(score)/math.sqrt(len(items))
        other=(sum(score)-max(score))/math.sqrt(len(items)-1)
        close(q['full'],total)
        close(q['leave'],other)
        close(q['score'],min(total,math.sqrt(2.)*other)-float(q['mahalanobis2'])/8.)
        if len(score)>2:
            close(q['drop2'],sum(sorted(score)[:-2])/math.sqrt(len(score)-2))
        rest=[float(v['rank_z']) for v in items if v['sector']!=q['dominant']]
        if rest:
            close(q['elsewhere'],sum(rest)/math.sqrt(len(rest)))
        else:
            assert not q['elsewhere']
        assert int(q['trials'])==maxima.shape[2]-1
        close((int(q['ge'])+1)/maxima.shape[2],q['tail'])
        measured=[v for v in items if v['fit_status']=='measured']
        assert len(measured)==int(q['fit_tested'])
        if measured:
            w=[float(v['fit_error'])**-2 for v in measured]
            avg=sum(float(v['fit_ppm'])*j for v,j in zip(measured,w,strict=True))/sum(w)
            close(avg,q['fit_amplitude'])
            close(avg*math.sqrt(sum(w)),q['fit_snr'])
        grouped[sid,int(q['sign'])].append(q)
    assert maxima.shape[:2]==(len(ids),2)
    assert len(ids)==len(set(ids))==len(grouped)//2
    assert set(map(str,ids))=={sid for sid,x in stars.items() if x['rise_score']}
    if not preview:
        assert maxima.shape[-1]==1024 and len(stars)==(636 if opportunity else 1080)
    for sid,a in zip(map(str,ids),maxima,strict=True):
        u=stars[sid]
        for sign,tail,row in zip((1,-1),('rise','dip'),a,strict=True):
            sub=grouped[sid,sign]
            assert int(u['tested'])==len(sub)
            single=[v for v in sub if yes(v['chosen'])]
            assert len(single)==1
            peak=single[0]
            close(max(float(v['score']) for v in sub),row[0])
            close(peak['score'],row[0])
            close(u[tail+'_score'],row[0])
            assert u[tail+'_test_id']==peak['test_id']
            ge=int(np.count_nonzero(row[1:]>=row[0]-1.e-10))
            assert ge==int(u[tail+'_ge'])==int(peak['family_ge'])
            for name,val in [('tail',(ge+1)/len(row)),('median',np.median(row[1:])),
                             ('q95',np.quantile(row[1:],.95)),('q99',np.quantile(row[1:],.99))]:
                close(val,u[tail+'_'+name])
                close(val,peak['family_'+name])
    return dict(stars=len(stars),measured=len(ids),tests=len(peaks),visits=len(seen),
                trials=maxima.shape[2]-1,
                rise=sum(1 for v in stars.values() if v['rise_tail'] and float(v['rise_tail'])<=.01),
                dip=sum(1 for v in stars.values() if v['dip_tail'] and float(v['dip_tail'])<=.01))


def remeasurement(preview=False):
    frames=archive(preview,'rank_frames')
    ranks=archive(preview,'clock_ranks')
    assets=by_columns(frames/'rank_assets.csv.gz','source_id sector')
    source=table(frames/'rank_clocks.csv','test_id')
    tests=table(ranks/'rank_peaks.csv.gz','test_id')
    withheld={v['original']:v for v in rows(archive(preview,'transfer_seasons')/'transfer_tests.csv.gz')}
    required=set()
    shortlist=set()
    named=set('382302753 274625582 232617745 193869596 408388950 440909981 154370509 288430645 142269053 425703690 7415956'.split())
    for k,r in tests.items():
        if r['sign']!='1' or not yes(r['chosen']):
            continue
        missing=yes(r['no_nss_solution'])
        prob=float(r['family_tail'])
        held=float(withheld[k]['score_tail'] or 'inf')
        if (r['control_tic'] or r['tic_id'] in named or min(prob,held)<=.01 or
             (missing and (min(prob,held)<=.05 or float(r['score'])>=4.))):
            shortlist.add(r['source_id'])
        required.add(r['source_id'])
    for entry in source.values():
        assert (entry['reason']!='coverage')==(entry['source_id'] in shortlist)
    measured={r['source_id'] for r in source.values()}
    assert measured<=required
    if not preview:
        assert measured==required
    assert source.keys()=={k for k,q in tests.items() if q['source_id'] in measured and yes(q['chosen'])}
    hits=by_columns(frames/'rank_coverage.csv.gz','test_id sector cycle')
    ranked={(v['test_id'],v['sector'],v['cycle']) for v in rows(ranks/'rank_visits.csv.gz')
            if v['test_id'] in source}
    assert ranked=={k for k,h in hits.items() if yes(h['ranked'])}
    expected=set()
    for (k,s,n),v in hits.items():
        q=source[k]
        assert q['source_id']==v['source_id']==tests[k]['source_id']
        expected.add((q['source_id'],s))
        for a in ['period_days','duration_days','center_btjd','sign']:
            assert tests[k][a]==q[a]
        close(float(q['center_btjd'])+float(q['period_days'])*int(n),v['center_btjd'])
    assert expected==assets.keys()
    for r in assets.values():
        assert r['raw_sha256']==sha(ROOT/r['file'])
    shape=archive(preview,'rank_profiles')
    assert source.keys()=={v['test_id'] for v in rows(shape/'rank_shape_summary.csv.gz')}
    assert hits.keys()=={(v['test_id'],v['sector'],v['cycle']) for v in rows(shape/'rank_shape_visits.csv.gz')}
    return dict(stars=len(measured),clocks=len(source),sectors=len(assets),attempts=len(hits),
                ranked=len(ranked),profiles=profiles('rank',preview),
                gaia=orbit_tests(rank=True,preview=preview))


def transfer(preview=False):
    where=archive(preview,'transfer_seasons')
    folder=where if preview else OUT/'transfer_seasons'
    ranks=archive(preview,'clock_ranks')
    finalists={k:r for k,r in table(ranks/'rank_peaks.csv.gz','test_id').items() if yes(r['chosen'])}
    source=by_columns(where/'transfer_tests.csv.gz','source_id sign')
    split=table(where/'transfer_splits.csv.gz','test_id')
    if not preview:
        assert {v['original'] for v in source.values()}==finalists.keys()
    grouped=defaultdict(list)
    for k,q in split.items():
        label=q['source_id'],q['sign']
        assert source[label]['original']==q['original']
        assert set(q['training'].split()).isdisjoint(q['held'].split())
        grouped[label].append(k)
    assert grouped.keys()==source.keys()
    ranks_at=defaultdict(list)
    for v in rows(where/'transfer_ranks.csv.gz'):
        k=v['test_id']
        q=split[k]
        assert v['sector'] in q['held'].split()
        close(float(q['center_btjd'])+int(v['cycle'])*float(q['period_days']),v['center_btjd'])
        ranks_at[k].append(float(v['rank_z']))
    flux=defaultdict(list)
    selected=defaultdict(dict)
    for v in rows(where/'transfer_flux.csv.gz'):
        k=v['test_id']
        q=split[k]
        clock=finalists[q['original']]
        assert v['sector'] in q['held'].split()
        close(float(q['center_btjd'])+int(v['cycle'])*float(q['period_days']),v['center_btjd'])
        phase=math.remainder(float(v['center_btjd'])-float(clock['center_btjd']),float(clock['period_days']))
        close(phase,v['full_offset'])
        width=max(float(q['duration_days']),float(clock['duration_days']))
        assert yes(v['matching'])==(abs(phase)<=width*.5)
        flux[k].append(v)
        if yes(v['used']):
            assert v['status']=='measured' and v['cycle'] not in selected[k]
            selected[k][v['cycle']]=v
            close(float(v['ppm'])/float(v['error']),v['snr'])
    for k,q in split.items():
        if q['status']=='insufficient training':
            assert not q['period_days'] and not ranks_at[k] and not flux[k]
            continue
        assert len(q['training'].split())>0 and q['status'] in ('rank gaps','covered')
        assert len(ranks_at[k])==int(q['held_visits'])
        assert (q['status']=='covered')==bool(ranks_at[k])
        close(sum(ranks_at[k]),q['held_sum'])
        if ranks_at[k]:
            close(max(ranks_at[k]),q['held_top'])
        assert len(flux[k])==int(q['fit_attempted'])
        assert len(selected[k])==int(q['fit_tested'])
        assert sum(yes(v['matching']) for v in selected[k].values())==int(q['matching'])
        for v in flux[k]:
            if v['status']=='measured':
                other=selected[k][v['cycle']]
                assert float(other['error'])<=float(v['error'])
    with np.load(folder/'controls.npz',allow_pickle=False) as a:
        ids,metrics=a['source_id'],a['metrics']
    assert len(ids)*2==len(source) and metrics.shape[:2]==(len(ids),2)
    assert {str(v) for v in ids}=={k for k,s in source}
    for sid,pair in zip(map(str,ids),metrics,strict=True):
        for sign,sims in zip(('1','-1'),pair,strict=True):
            r=source[sid,sign]
            assert r['original'] in finalists
            assert finalists[r['original']]['source_id']==sid and finalists[r['original']]['sign']==sign
            keys=grouped[sid,sign]
            assert len(keys)==int(r['seasons'])
            assert sum(split[k]['status']!='insufficient training' for k in keys)==int(r['trained'])
            hits=Counter(s for k in keys for s in split[k]['held'].split())
            assert all(n==1 for n in hits.values())
            assert all(set(split[k]['held'].split()+split[k]['training'].split())==hits.keys() for k in keys)
            events=[z for k in keys for z in ranks_at[k]]
            held=[v for k in keys for v in selected[k].values()]
            assert len(held)==int(r['fit_measured'])
            assert sum(yes(v['matching']) for v in held)==int(r['aligned'])
            assert sum(float(v['ppm'])*int(sign)>0. for v in held)==int(r['signed_flux'])
            if held:
                s=int(sign)
                x=[s*float(v['ppm']) for v in held]
                w=[float(v['error'])**-2 for v in held]
                score=sum(z*t for z,t in zip(x,w,strict=True))
                close(s*score/sum(w),r['fit_ppm'])
                close(sum(w)**-.5,r['fit_error'])
                close(score/math.sqrt(sum(w)),r['fit_z'])
                if len(x)>1:
                    j=max(range(len(held)),key=lambda i:x[i]*math.sqrt(w[i]))
                    close((score-x[j]*w[j])/math.sqrt(sum(w)-w[j]),r['fit_drop'])
            total,n,top,parts=sims.T
            assert len(total)==int(r['trials'])+1
            close(total[0],sum(events))
            close(top[0],max(events,default=0.))
            assert len(events)==int(r['held_visits'])==n[0]
            assert parts[0]==int(r['held_seasons'])==sum(bool(ranks_at[k]) for k in keys)
            valid=parts>=2
            assert np.all(parts<=n)
            assert bool(valid[0])==yes(r['eligible']) and int(valid[1:].sum())==int(r['comparison'])
            if events:
                close(sum(events)/math.sqrt(len(events)),r['held_z'])
            if len(events)>1:
                close((sum(events)-max(events))/math.sqrt(len(events)-1),r['held_other'])
            if valid[0]:
                for label,score in [('score',total[valid]/np.sqrt(n[valid])),
                                    ('other',(total[valid]-top[valid])/np.sqrt(n[valid]-1))]:
                    ge=int((score[1:]>=score[0]-1.e-10).sum())
                    assert ge==int(r[label+'_ge'])
                    close((ge+1)/len(score),r[label+'_tail'])
            else:
                assert not r['score_tail']
    return dict(stars=len(ids),tests=len(source),splits=len(split),flux=sum(map(len,flux.values())),
                ranked=sum(map(len,ranks_at.values())),eligible=sum(yes(v['eligible']) for v in source.values()))


def reviewed(preview=False):
    base=archive(preview,'rank_review')
    review=table(base/'rank_review.csv','test_id')
    peaks=table(archive(preview,'rank_frames')/'rank_clocks.csv','test_id')
    folds={v['original']:v for v in rows(archive(preview,'transfer_seasons')/'transfer_tests.csv.gz')}
    summary=by_columns(base/'rank_summary.csv.gz','test_id model part')
    records=by_columns(base/'rank_response.csv.gz','test_id model sector cycle')
    assert review.keys()==peaks.keys() and len(summary)==len(review)*48
    per=defaultdict(list)
    rank={(r['test_id'],r['cycle']) for r in rows(archive(preview,'rank_frames')/'rank_coverage.csv.gz')
          if yes(r['ranked'])}
    for (k,h,s,n),r in records.items():
        src=review[k]
        assert yes(r['ranked'])==((k,n) in rank)
        assert yes(r['exclude'])==(s=='46' and src['tic_id']=='63082902')
        close(float(src['center_btjd'])+int(n)*float(src['period_days']),r['center_btjd'])
        close(float(r['ppm'])/float(r['error']),r['z'])
        per[k,h].append(r)
    assert set(per)<=set(k[:2] for k in summary)
    for (k,h,part),q in summary.items():
        a=[v for v in per[k,h] if part=='all' or not yes(v['exclude']) and
           (part=='clean' or yes(v['ranked'])==(part=='ranked'))]
        n=len(a)
        assert n==int(q['n'])==len({r['cycle'] for r in a})
        if part=='clean' or h in ('solo_pc4','red') and part in ('ranked','additional'):
            stem=h+'_'+('' if part=='clean' else part+'_')
            for key in ('n','positive','amplitude','error','snr','drop1'):
                assert review[k][stem+key]==q[key]
        if not n:
            continue
        m=sum(float(v['error'])**-2 for v in a)
        y=sum(float(v['ppm'])*float(v['error'])**-2 for v in a)/m
        close(m**-.5,q['error'])
        close(y,q['amplitude'])
        close(y*math.sqrt(m),q['snr'])
        assert int(q['positive'])==sum(float(v['ppm'])>0. for v in a)
        top=sorted(a,key=lambda r:-float(r['z']))
        for col,keep in [('drop1',top[1:]),('drop2',top[2:]),
                         ('elsewhere',[v for v in a if v['sector']!=top[0]['sector']])]:
            if not keep:
                assert not q[col]
                continue
            close(sum(float(v['z'])/float(v['error']) for v in keep)/
                  math.sqrt(sum(float(v['error'])**-2 for v in keep)),q[col])
    counts=Counter()
    for k,q in review.items():
        for name in peaks[k]:
            assert q[name]==peaks[k][name]
        assert q['other_test_id']==review[q['other_test_id']]['test_id']
        assert review[q['other_test_id']]['other_test_id']==k
        assert q['source_id']==review[q['other_test_id']]['source_id']
        assert q['sign']!=review[q['other_test_id']]['sign']
        close((int(q['ge'])+1)/(int(q['rotations'])+1),q['rank_family_tail'])
        for h in ('held_visits','held_z','held_other','score_tail','other_tail','fit_z','aligned'):
            assert q['season_'+h]==folds[k][h]
        ok=yes(q['timing_checked']) and q['constraint']=='fixed_clock' and -.0001<=float(q['fixed_delta'])<=9.
        assert yes(q['clock9'])==ok
        assert yes(q['central9'])==(ok and -.0001<=float(q['central_delta'])<=9.)
        def count(names):
            return all(float(q[name+'_snr'] or '-inf')>=3. and float(q[name+'_drop1'] or '-inf')>=2.
                       for name in names)
        assert yes(q['solo_repeat'])==count(['solo_native','solo_pc4','solo_pc8'])
        assert yes(q['red_repeat'])==count(['mask','red'])
        assert yes(q['red_sides'])==(yes(q['red_repeat']) and all(float(q[l+'_pc4_lower_snr'] or '-inf')>=2.
                                      for l in ('near','far')))
        if ok and q['sign']=='1':
            for col in ('solo_repeat','red_repeat','red_sides'):
                counts[col]+=yes(q[col])
    return dict(tests=len(review),visits=len(records),groups=len(summary),repeat=counts)
