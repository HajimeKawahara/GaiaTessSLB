"""Independent checks for the coverage-selected follow-up.

Rebuild membership and group maxima from the per-source products. Recheck
both signs and all visits of the overlapping TESS and Gaia searches by
their integer source, transit and event identifiers.
"""
from collections import Counter,defaultdict
import math
import numpy as np

from . import ROOT,CAT,OUT,sha,load
from .validate import table,rows,yes,close
from .check_review import archive
from .check_lens import verify_maxima
from .rechecks import by_columns


def sample(preview=False):
    stars=table(archive(preview,'opportunity_input')/'opportunity_input.csv')
    old={r['source_id'] for r in rows(CAT/'gaia_predictions.csv.gz')}
    ready=Counter()
    need=Counter()
    new=Counter()
    names=set()
    data=(OUT/'smoke' if preview else OUT)/'opportunity_input'
    log=load(data/'checks.json')
    for r in rows(CAT/'census.csv.gz'):
        expected=bool(r['control_tic']) or (yes(r['no_nss_solution']) and int(r['window_repeat6_draws'] or 0)>0)
        sid=r['source_id']
        assert (sid in stars)==expected
        if not expected:
            continue
        names.add(sid)
        q=stars[sid]
        assert all(q[k]==r[k] for k in ('source_id','tic_id','sample','flag_bits','control_tic',
                   'window_repeat6_draws','no_nss_solution','total_sectors'))
        assert yes(q['prior_epoch_search'])==(sid in old)
        assert 0<=int(q['window_repeat6_draws'])<=8192
        assert r['primary_scale']=='FLAME'
        success=True
        for key in ('epoch_astrometry','epoch_rv'):
            if r[key+'_flag'].lower()!='true':
                assert not q[key] and not q[key+'_new']
                continue
            need[key]+=1
            if not q[key]:
                assert preview
                success=False
                continue
            ready[key]+=1
            assert int(q[key])>0
            if not yes(q[key+'_new']):
                continue
            new[key]+=1
            job=data/sid/(key+'.request.json')
            assert sha(job)==log['files'][str(job.relative_to(data))]
            request=load(job)
            assert request['source_id']==sid==request['parameters']['ID']
            assert request['complete'] and request['rows']==int(q[key])
            f=ROOT/request['path']
            assert f.parent==data/sid and sha(f)==request['sha256']==log['files'][str(f.relative_to(data))]
            pool=load(ROOT/request['original_request'])
            assert pool['sha256']==request['source_sha256']==log['inputs'][request['derived_from']]
            assert pool['complete'] and pool['parameters']['RELEASE']=='Gaia DR4'
            assert sid in pool['parameters']['ID'].split(',')
        assert success==yes(q['ready'])
    assert names==stars.keys() and len(stars)==636 and len(names & old)==137
    assert sum(bool(r['control_tic']) for r in stars.values())==4
    if not preview:
        assert need==ready and new==Counter(epoch_astrometry=467,epoch_rv=441)
    return dict(stars=len(stars),prior=len(names & old),additional=len(names-old),products=ready,added=new)


def overlap(preview=False):
    base=OUT/'smoke' if preview else OUT
    sample=table(archive(preview,'opportunity_input')/'opportunity_input.csv')
    subset={s for s,r in sample.items() if yes(r['ready']) and yes(r['prior_epoch_search'])}
    assert len(subset)==137
    stats=dict(stars=len(subset))
    todo=[
        ('epochs','predictions','gaia_predictions','prediction'),
        ('flux','fixed','predicted_summary','test_id'),
        ('flux','visits','predicted_visits','test_id cycle sector'),
        ('ranks','rank_sources','rank_sources','source_id'),
        ('ranks','rank_peaks','rank_peaks','test_id'),
        ('ranks','rank_visits','rank_visits','test_id cycle')]
    for stage,tag,old,keys in todo:
        def block(path):
            records={}
            for r in rows(path):
                sid=r.get('source_id') or r['test_id'].split('.')[0]
                if sid not in subset:
                    continue
                key=tuple(r[k] for k in keys.split())
                assert key not in records
                # The group label is expected to be different.
                records[key]={k:x for k,x in r.items() if k!='groups' and x!=''}
            return records
        new=block(archive(preview,'opportunity_'+stage)/('opportunity_'+tag+'.csv.gz'))
        reference=block(CAT/(old+'.csv.gz'))
        assert new.keys()==reference.keys()
        for key,r in new.items():
            assert r==reference[key],(key,tag,[k for k in r if reference[key].get(k)!=r[k]])
        stats[tag]=len(new)
    def rotations(path):
        with np.load(path,allow_pickle=False) as f:
            a=f['maxima']
            return {str(sid):a[i] for i,sid in enumerate(f['source_id']) if str(sid) in subset}
    x=rotations(OUT/'clock_ranks/rotations.npz')
    y=rotations(base/'opportunity_ranks/rotations.npz')
    assert x.keys()==y.keys() and all(np.array_equal(x[k],y[k]) for k in x)
    stats['identical_rotations']=len(x)
    return stats


def population(preview=False,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    folder=OUT/'smoke' if preview else OUT
    base=archive(preview,prefix+'population')
    counts=by_columns(base/(prefix+'extremes.csv'),'sample metric polarity')
    rows_by_key=defaultdict(dict)
    for v in rows(base/(prefix+'population.csv.gz')):
        key=tuple(v[k] for k in ('sample','metric','polarity'))
        assert key in counts and v['source_id'] not in rows_by_key[key]
        rows_by_key[key][v['source_id']]=v
    if wd:
        entries={s:r for s,r in table(CAT/'wd_panel.csv.gz').items() if yes(r['selected'])}
        ref={s for s,r in entries.items() if not r['control_tic']}
        assert len(ref)==278
        groups={'missing_nss':ref,'prior_epoch':{s for s in ref if yes(entries[s]['prior'])},
                'overlap':{s for s in ref if yes(entries[s]['opportunity'])}}
        groups['additional']=ref-groups['overlap']
        assert len(groups['additional'])==167
        other={}
        for label,name in [('free','free'),('sampled','repeat')]:
            with np.load(folder/'wd_scan'/(name+'.npz')) as z:
                v=z['scores']
                other[label]={str(k):v[i].T for i,k in enumerate(z['source_id'])}
    else:
        entries=table(archive(preview,'opportunity_input')/'opportunity_input.csv')
        ref={sid for sid,r in entries.items() if not r['control_tic']}
        assert len(ref)==632
        groups={'missing_nss':ref,'unflagged':{s for s in ref if int(entries[s]['flag_bits'])==0},
                'overlap':{s for s in ref if yes(entries[s]['prior_epoch_search'])}}
        groups['additional']=ref-groups['overlap']
        assert len(groups['additional'])==499
        with np.load(folder/'opportunity_ranks/rotations.npz') as z:
            v=z['maxima']
            rank={str(k):v[i] for i,k in enumerate(z['source_id'])}
        with np.load(folder/'opportunity_lens/controls.npz') as z:
            v=z['maxima']
            binned={str(k):v[i,:,:,1].T for i,k in enumerate(z['source_id'])}
        other={'rank':rank,'binned':binned}
    with np.load(folder/(prefix+'forecast/controls.npz')) as z:
        native={k:z[k] for k in z.files}
    seen=set()
    with np.load(folder/(prefix+'population/maxima.npz')) as z:
        for metric in (*other,'repeat','forecast','remaining','joint'):
            data=other.get(metric,native)
            for name,ids in groups.items():
                keys=sorted(ids & data.keys(),key=int)
                if not keys:
                    continue
                assert keys==list(map(str,z[name+'.'+metric+'_ids']))
                values=np.stack([data[k] for k in keys])
                if data is native:
                    score,gain,n,highest,parts=values.transpose(3,0,1,2)
                    if metric=='repeat':
                        values=score
                    else:
                        diff=gain-highest
                        joint=np.minimum(np.minimum(score,gain),diff*math.sqrt(2.))
                        alt={'forecast':gain,'remaining':diff,'joint':joint}[metric]
                        values=np.where(parts>=2,alt,-np.inf)
                for side in ('rise','dip','either'):
                    current=values.max(axis=1) if side=='either' else values[:,int(side=='dip')]
                    if not np.any(np.isfinite(current[:,0])) or not np.any(np.isfinite(current[:,1:])):
                        continue
                    key=(name,metric,side)
                    assert len(keys)==int(counts[key]['stars'])
                    verify_maxima(key,counts[key],z,keys,values,rows_by_key)
                    seen.add(key)
    assert seen==counts.keys()==rows_by_key.keys()
    return dict(extremes=len(counts),members=sum(map(len,rows_by_key.values())))


def review(preview=False):
    status=by_columns(archive(preview,'opportunity_review')/'opportunity_review.csv.gz','source_id sign')
    selected=table(archive(preview,'opportunity_input')/'opportunity_input.csv')
    stars=table(archive(preview,'opportunity_native')/'opportunity_native_sources.csv.gz')
    assert status.keys()=={(s,k) for s in stars for k in ('1','-1')}
    assert preview or stars.keys()==selected.keys()
    ranks={(r['source_id'],r['sign']):r for r in rows(archive(preview,'opportunity_ranks')/
            'opportunity_rank_peaks.csv.gz') if yes(r['chosen'])}
    binned={(r['source_id'],r['sign']):r for r in rows(archive(preview,'opportunity_lens')/
             'opportunity_lens_fits.csv.gz') if r['rule']=='repeat'}
    fixed=defaultdict(list)
    for r in rows(archive(preview,'opportunity_flux')/'opportunity_fixed.csv.gz'):
        if (r['node']!='opposite' and r['geometry']=='central' and r['velocity_mask']=='valid'
                and float(r['delta'])<=16. and int(r['tested'])>=2):
            fixed[r['source_id']].append(r)
    doubles=matched=0
    for (sid,sign),r in status.items():
        q=selected[sid]
        assert all(r[k]==q[k] for k in ('window_repeat6_draws','prior_epoch_search','tic_id','flag_bits'))
        opt=fixed[sid]
        assert int(r['fixed_options'])==len(opt)
        if opt:
            d=int(sign)
            label='rise_drop' if d==1 else 'dip_drop'
            merit=[min(d*float(u['snr']),math.sqrt(2.)*d*float(u[label])) for u in opt]
            pick=opt[merit.index(max(merit))]
            assert r['fixed_id']==pick['test_id'] and r['fixed_observed']==pick['tested']
            close(d*float(pick['snr']),r['fixed_snr'])
            close(d*float(pick[label]),r['fixed_drop'])
            close(max(merit),r['fixed_score'])
            assert yes(r['fixed_repeat'])==(max(merit)>=3 and int(pick['tested'])>=3)
        else:
            assert not r['fixed_id'] and not yes(r['fixed_repeat'])
        for name,source,flag in [('rank',ranks,'ranked'),('binned',binned,'binned')]:
            assert yes(r[flag])==((sid,sign) in source)
            if not yes(r[flag]):
                assert not r[name+'_test_id']
                continue
            data=source[sid,sign]
            assert all(data[k]==r[name+'_'+k] for k in ('test_id','series','period_days','center_btjd',
                       'duration_days','score'))
            if not yes(r['available']):
                continue
            p,c,w=[float(r[k]) for k in ('period_days','center_btjd','duration_days')]
            a,t,h=[float(data[k]) for k in ('period_days','center_btjd','duration_days')]
            dt=[c+p*int(n)-t for n in r['cycles'].split()]
            offsets=[abs(u-a*round(u/a)) for u in dt]
            close(max(offsets),r[name+'_largest_offset'])
            assert sum(x<=(h+w)*.25 for x in offsets)==int(r[name+'_matching'])
        if not yes(r['available']):
            continue
        def num(k):
            return float(r[k]) if r[k] else -math.inf
        assert yes(r['shared'])==(yes(r['binned']) and int(r['binned_matching'])==int(r['visits']))
        two=(int(r['measured'])==2 and yes(r['clock9']) and num('z')>=3.5 and min(num('away'),num('drop1'))>=2.)
        scaled=two and yes(r['tail05']) and .33<=num('signed_peak_ratio')<=3.
        clean=(scaled and yes(r['sides1']) and yes(r['stable_pair']) and not yes(r['deep_reverse'])
               and num('separated_z')>=2.)
        for k,x in [('two_events',two),('double_scale',scaled),('double_clean',clean)]:
            assert yes(r[k])==x
        doubles+=clean
        matched+=yes(r['shared'])
    return dict(rows=len(status),two_clean=doubles,matched_times=matched)
