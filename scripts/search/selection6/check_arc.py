"""Independent numerical checks for native-image timing and paired clocks."""
from collections import Counter,defaultdict
import math

import numpy as np

from . import ROOT,OUT,load
from .check_review import archive
from .epoch_checks import ASTEROID
from .validate import rows,table,close,yes
from .rechecks import by_columns


def frames(preview=False,opportunity=False):
    if opportunity:
        from . import CAT
        log=by_columns(archive(preview,'opportunity_images')/'opportunity_images.csv.gz','source_id sector')
        old={(q['source_id'],q['sector']):q for q in rows(CAT/'detector_sectors.csv.gz')
             if (q['source_id'],q['sector']) in log and q['status']=='measured'}
        curves=by_columns(archive(preview,'opportunity_rates')/'opportunity_rates.csv.gz','source_id sector')
        assert log.keys()==curves.keys()
        assert preview or len(log)==5172
    else:
        data=archive(preview,'arc_frames')
        old=by_columns(archive(preview,'rank_frames')/'rank_assets.csv.gz','source_id sector')
        log=by_columns(data/'arc_frames.csv.gz','source_id sector')
        curves=by_columns(archive(preview,'arc_rates')/'arc_rates.csv.gz','source_id sector')
        assert curves.keys()=={k for k,v in log.items() if yes(v['requested'])}
    spans=defaultdict(set)
    assert old.keys()=={k for k,v in log.items() if yes(v['original'])}
    for k,r in log.items():
        assert float(r['first'])<float(r['last'])
        if opportunity:
            assert int(r['field'])>=1 and r['scale'] in ('G','T')
            close(10.**(.4*(20.44-float(r['magnitude']))),r['nominal_eps'])
            close(curves[k]['nominal_eps'],r['nominal_eps'])
        else:
            assert yes(r['requested'])==(yes(r['original']) or bool(r['possible']))
        if k in old:
            assert r['file']==old[k]['file'] and r['raw_sha256']==old[k]['raw_sha256']
        if k in curves:
            v=curves[k]
            assert v['original']==r['original'] and r['tic_id']==v['tic_id']
            assert r['file'] and len(r['raw_sha256'])==64
            if v['status']=='measured':
                spans[k[0]].add(k[1])
        else:
            assert not r['file'] and not r['raw_sha256']
    ep=float(load(ASTEROID)['center_btjd'])
    mask=exposures=cropped=0
    from astropy.io import fits
    folder=(OUT/'smoke' if preview else OUT)/('opportunity_rates' if opportunity else 'arc_rates')/'series'
    for sid,keys in spans.items():
        with np.load(folder/(sid+'.npz'),allow_pickle=False) as bundle:
            assert set(bundle.files)==keys
            for s in keys:
                r=curves[sid,s]
                a=bundle[s]
                assert a.shape==(int(r['n']),7) and np.isfinite(a).all()
                assert (np.diff(a[:,0])>0.).all()
                close(a[0,0],r['first_btjd'])
                close(a[-1,0],r['last_btjd'])
                members=r['members'].split()
                assert members[0]==sid and len(set(members))==len(members)==int(r['n_stars'])<=9
                assert abs(float(r['identity']))<1.e-7 and float(r['nominal_eps'])>0.
                if yes(r['cropped']):
                    with fits.open(ROOT/log[sid,s]['file']) as hd:
                        d=hd[1].data
                        m=(d['QUALITY']==0)&np.isfinite(d['TIME'])
                        support=np.isfinite(d['FLUX'][m])
                        assert np.array_equal(a[:,0],d['TIME'][m])
                        assert np.all(support==support[0])
                        recorded=support[0]
                        assert recorded.sum()==int(r['pixels'])<recorded.size
                        y,x=map(np.unique,np.where(recorded))
                        assert len(y)*len(x)==recorded.sum() and min(len(x),len(y))>=5
                        assert all(np.all(np.diff(k)==1) for k in (x,y))
                    cropped+=1
                assert (int(r['masked'])>0)==(s=='46' and r['tic_id']=='63082902')
                if int(r['masked']):
                    assert (abs(a[:,0]-ep)>.35).all()
                    mask+=int(r['masked'])
                exposures+=len(a)
    return dict(stars=len(spans),sectors=len(log),original=len(old),requested=len(curves),
                usable=sum(map(len,spans.values())),cropped=cropped,masked=mask,exposures=exposures)


def combined(r,data,sign,prefix='',paired=False):
    values=[v for v in data if v['status']=='measured']
    assert len(values)==int(r[prefix+'measured'])
    if not values:
        return
    names=('plain','raw_joint','adjusted','adj_joint') if paired else ('target','native','joint')
    for name in names:
        f=prefix+name+'_'
        h=name+'_'
        for v in values:
            assert float(v[h+'error'])>0.
            close(float(v[h+'ppm'])/float(v[h+'error']),v[h+'z'])
        ranked=sorted(values,key=lambda v:-sign*float(v[h+'z']))
        weights=[float(v[h+'error'])**-2 for v in ranked]
        ys=[float(v[h+'ppm']) for v in ranked]
        def part(indices):
            return sum(ys[i]*weights[i] for i in indices)/sum(weights[i] for i in indices)
        height=part(range(len(ranked)))
        se=1./math.sqrt(sum(weights))
        close(height,r[f+'ppm'])
        close(se,r[f+'error'])
        close(sign*height/se,r[f+'z'])
        close(max(sign*float(v[h+'z']) for v in ranked),r[f+'peak'])
        close(sum(w*(y-height)**2 for w,y in zip(weights,ys,strict=True)),r[f+'chi2'])
        assert int(r[f+('valid' if paired else 'agree')])==sum(sign*y>0. for y in ys)
        other=[i for i,v in enumerate(ranked) if v['sector']!=ranked[0]['sector']]
        if paired:
            assert r[f+'sector']==ranked[0]['sector']
        labels=('drop','twice','away') if paired else ('drop1','drop2','elsewhere')
        for label,idx in zip(labels,(range(1,len(ys)),range(2,len(ys)),other),strict=True):
            if idx:
                close(sign*part(idx)*math.sqrt(sum(weights[i] for i in idx)),r[f+label])
            else:
                assert not r.get(f+label)


def timing(row,gaia):
    p,c=float(row['period_days']),float(row['center_btjd'])
    assert row['source_id']==gaia['source_id'] and gaia['velocity_mask']=='valid'
    assert gaia['node']==row['node']!='opposite' and gaia['geometry']=='central'
    assert yes(gaia['eligible']) and float(gaia['delta'])<=16.
    a,b,rho=[float(gaia[k]) for k in ('sigma_period','sigma_tc','covariance_pt')]
    d,e=p-float(gaia['period_days']),c-float(gaia['center_btjd'])
    z=(b*b*d*d+a*a*e*e-2.*rho*d*e)/((a*a*b*b-rho*rho)*max(1.,float(gaia['chi2dof'])))
    assert abs(d)<=.06*float(gaia['period_days'])+1.e-10 and 0.<=z<=9.000001
    assert math.isclose(z,float(row['mahalanobis2']),abs_tol=1.e-7,rel_tol=1.e-6)
    assert float(row['width_factor']) in (1.,.65)
    close(float(gaia['central_width_days'])*float(row['width_factor']),row['duration_days'])
    assert row['expected_point']==gaia['uniform_point_ppm'] and row['expected_wd']==gaia['uniform_wd_ppm']


def tails(r,controls,held):
    full,total,count,peak,parts=controls.T
    assert np.isfinite(controls).all() and (count>=parts).all() and (parts>=0).all()
    assert (np.floor(count)==count).all() and (np.floor(parts)==parts).all()
    assert int(r['trials'])==len(full)-1
    close(full[0],r['score'])
    n=np.count_nonzero(full[1:]>=full[0]-1.e-10)
    assert n==int(r['ge'])
    close((1+n)/len(full),r['tail'])
    for q,key in [(.5,'median'),(.95,'q95'),(.99,'q99')]:
        close(np.quantile(full[1:],q),r[key])
    zs=[float(v['rank_z']) for v in held]
    assert int(r['held_visits'])==count[0]==len(held)
    assert int(r['held_seasons'])==parts[0]==len({r['test_id'] for r in held})
    close(total[0],sum(zs))
    close(peak[0],max(zs,default=0.))
    if zs:
        close(peak[0],r['held_peak'])
        close(total[0]/math.sqrt(count[0]),r['held_z'])
    if len(zs)>1:
        close((sum(zs)-max(zs))/math.sqrt(len(zs)-1),r['held_other'])
    assert yes(r['eligible'])==(parts[0]>=2)
    keep=parts[1:]>=2
    assert keep.sum()==int(r['comparison'])
    for key,d in [('score',total/np.sqrt(np.maximum(count,1.))),
                  ('other',(total-peak)/np.sqrt(np.maximum(count-1.,1.)))]:
        if yes(r['eligible']):
            ge=np.count_nonzero(d[1:][keep]>=d[0]-1.e-10)
            assert ge==int(r[key+'_ge'])
            close((ge+1.)/(keep.sum()+1.),r[key+'_tail'])
        else:
            assert not r[key+'_ge'] and not r[key+'_tail']


def scan(preview=False):
    folder=archive(preview,'arc_scan')
    old=table(archive(preview,'rank_frames')/'rank_clocks.csv','test_id')
    gaia=table(archive(preview,'predict_epochs')/'gaia_predictions.csv.gz','prediction')
    stars=table(folder/'arc_stars.csv')
    tests=table(folder/'arc_clocks.csv','test_id')
    parts=table(folder/'arc_splits.csv.gz','test_id')
    groups=defaultdict(set)
    ledger=Counter()
    for q in rows(archive(preview,'arc_rates')/'arc_rates.csv.gz'):
        sid=q['source_id']
        ledger[sid]+=1
        if q['status']=='measured':
            groups[sid].add(q['sector'])
    assert stars.keys()==ledger.keys()
    for sid,r in stars.items():
        assert len(groups[sid])==int(r['sectors']) and ledger[sid]==int(r['files'])
    members=defaultdict(list)
    visits=by_columns(folder/'arc_visits.csv.gz','test_id cycle')
    for (k,n),v in visits.items():
        r=tests.get(k) or parts[k]
        assert r['sample']==v['sample'] and v['sector'] in groups[r['source_id']]
        t=float(v['center_btjd'])
        close(float(r['center_btjd'])+int(n)*float(r['period_days']),t)
        close(v['duration_days'],r['duration_days'])
        assert abs(t-float(v['trial_btjd']))<=.50001*float(v['step']) and int(v['windows'])>=80
        assert v['status'] in ('measured','gap')
        if v['status']=='measured':
            close(t,v['at_btjd'])
            assert int(v['core'])>0 and float(v['coverage'])>0.
        members[k].append(v)
    folds=defaultdict(list)
    for k,r in parts.items():
        sid=r['source_id']
        key=k.rsplit('.',1)[0]
        assert r['sign']==tests[key]['sign'] and tests[key]['source_id']==sid
        a=set(r['held'].split())
        b=set(r['training'].split())
        assert a and not a&b and (a|b)==groups[sid]
        assert all(v['sector'] in a for v in members[k])
        folds[key].append(r)
        if r['status']=='insufficient training':
            assert not members[k] and not r['prediction']
        else:
            assert r['status']==('measured' if members[k] else 'gap')
            close(r['held_sum'],sum(float(v['rank_z']) for v in members[k]))
    for k,r in list(tests.items())+list(parts.items()):
        if not r['prediction']:
            continue
        assert int(r['visits'])==len(members[k])
        original=old[r['original']]
        assert original['source_id']==r['source_id'] and original['sign']==r['sign']
        timing(r,gaia[r['prediction']])
        combined(r,members[k],int(r['sign']))
    path=(OUT/'smoke' if preview else OUT)/'arc_scan/controls.npz'
    with np.load(path,allow_pickle=False) as f:
        ids=list(map(str,f['source_id']))
        controls=f['values']
    assert len(tests)==2*len(ids) and len(ids)==len(set(ids))
    assert set(ids)=={sid for sid,r in stars.items() if yes(r['eligible'])}
    assert controls.shape==(len(ids),2,4096,5)
    for sid,array in zip(ids,controls,strict=True):
        for sign,name,vals in zip((1,-1),('up','down'),array,strict=True):
            key=sid+'.'+name
            r=tests[key]
            assert int(r['sign'])==sign and r['source_id']==sid
            assert len(folds[key])==int(stars[sid]['seasons'])
            sectors=[s for f in folds[key] for s in f['held'].split()]
            assert len(sectors)==len(set(sectors)) and set(sectors)==groups[sid]
            zs=[float(v['rank_z']) for v in members[key]]
            assert len(zs)==int(r['n_epochs'])>=2
            assert set(r['cycles'].split())=={v['cycle'] for v in members[key]}
            z=sum(zs)/math.sqrt(len(zs))
            leave=(sum(zs)-max(zs))/math.sqrt(len(zs)-1)
            close(z,r['z'])
            close(leave,r['leave'])
            close(min(z,math.sqrt(2.)*leave)-float(r['mahalanobis2'])/8.,r['score'])
            prev=old[r['original']]
            shift=[abs(math.remainder(float(v['center_btjd'])-float(prev['center_btjd']),
                       float(prev['period_days']))) for v in members[key]]
            close(np.median(shift),r['median_shift'])
            assert int(r['old_cover'])==sum(d<.5*float(prev['duration_days']) for d in shift)
            held=[v for f in folds[key] for v in members[f['test_id']]]
            combined(r,held,sign,'held_')
            tails(r,vals,held)
    return dict(stars=len(stars),tested=len(ids),tests=len(tests),splits=len(parts),visits=len(visits),
                held=sum(yes(v['eligible']) for v in tests.values()),rotations=controls.shape[2]-1)


def pairs(preview=False,lens=False,opportunity=False,wd=False):
    opportunity=opportunity or wd
    assert not (lens and opportunity)
    prefix='wd_' if wd else 'opportunity_' if opportunity else 'lens_' if lens else 'arc_'
    main=prefix+'native_' if opportunity else prefix
    scan=archive(preview,prefix+'native' if opportunity else 'lens_search' if lens else 'arc_scan')
    folder=archive(preview,prefix+'shapes' if lens or opportunity else 'arc_pairs')
    tests=({r['test_id']:r for r in rows(scan/(main+'fits.csv.gz')) if r['rule']=='repeat'}
           if lens or opportunity else table(scan/'arc_clocks.csv','test_id'))
    pair=table(folder/(prefix+'pairs.csv.gz' if lens or opportunity else 'arc_pairs.csv'),'test_id')
    assert tests.keys()==pair.keys()
    entries=by_columns(folder/(prefix+'pair_visits.csv.gz'),'test_id cycle')
    data={(v['test_id'],v['cycle']):v for v in rows(scan/(main+'visits.csv.gz'))
          if v['test_id'] in tests and v.get('sample','full')=='full'}
    assert entries.keys()==data.keys()
    events=defaultdict(list)
    for (k,n),v in entries.items():
        r=pair[k]
        other=tests[r['reverse']]
        assert other['source_id']==v['source_id']==r['source_id']==tests[k]['source_id']
        assert v['sector']==data[k,n]['sector'] and v['sign']==r['sign']==tests[k]['sign']
        assert int(other['sign'])==-int(r['sign']) and pair[r['reverse']]['reverse']==k
        close(v['btjd'],data[k,n]['center_btjd'])
        close(v['duration_days'],tests[k]['duration_days'])
        close(v['reverse_width'],other['duration_days'])
        delta=math.remainder(float(other['center_btjd'])-float(v['btjd']),float(other['period_days']))
        close(v['delta'],delta)
        assert yes(v['touches'])==(abs(delta)<.5*(float(v['duration_days'])+float(v['reverse_width'])))
        if v['status']=='measured':
            assert int(v['controls'])>=20 and 0.<float(v['surviving'])<=1.+1.e-7
        events[k].append(v)
    for k,r in pair.items():
        all_rows=events[k]
        assert int(r['visits'])==len(all_rows)==int(tests[k]['visits'])
        combined(r,all_rows,int(r['sign']),paired=True)
        valid=[v for v in all_rows if v['status']=='measured']
        assert sum(yes(v['touches']) for v in valid)==int(r['touches'])
        leak=[float(v['leak']) for v in valid]
        assert sum(abs(x)>.1 for x in leak)==int(r['coupled'])
        if valid:
            close(max(map(abs,leak)),r['worst_leak'])
            close(sum(leak)/len(leak),r['mean_leak'])
            close(min(float(v['surviving']) for v in valid),r['minimum_power'])
    return dict(tests=len(pair),visits=len(entries),measured=sum(int(v['measured']) for v in pair.values()))


def shapes(preview=False,lens=False,opportunity=False,wd=False):
    opportunity=opportunity or wd
    assert not (lens and opportunity)
    prefix='wd_' if wd else 'opportunity_' if opportunity else 'lens_' if lens else 'arc_'
    folder=archive(preview,prefix+'shapes')
    if lens or opportunity:
        main=prefix+'native_' if opportunity else 'lens_'
        data=archive(preview,prefix+'native' if opportunity else 'lens_search')
        forecast=archive(preview,prefix+'forecast')
        tests={r['test_id']:r for r in rows(data/(main+'fits.csv.gz')) if r['rule']=='repeat'}
        holds=table(forecast/(prefix+'forecasts.csv.gz'),'test_id')
        assert holds.keys()==tests.keys()
        for k,row in tests.items():
            row['held_visits']=holds[k]['tested']
        folds=table(forecast/(prefix+'splits.csv.gz'),'split')
        pred={}
        held=forecast/(prefix+'held.csv.gz' if opportunity else 'lens_predictions.csv.gz')
        for label,path in [('full',data/(main+'visits.csv.gz')),('held',held)]:
            for v in rows(path):
                key=v['test_id']
                if label=='full' and key not in tests:
                    continue
                clock=tests[key] if label=='full' else folds[key]
                assert (key,v['cycle']) not in pred
                pred[key,v['cycle']]=dict(v,sample=label,duration_days=clock['duration_days'])
    else:
        data=archive(preview,'arc_scan')
        tests=table(data/'arc_clocks.csv','test_id')
        pred=by_columns(data/'arc_visits.csv.gz','test_id cycle')
    stats=by_columns(folder/(prefix+'shapes.csv.gz'),'test_id sample mode')
    keep=by_columns(folder/(prefix+'shape_visits.csv.gz'),'test_id cycle mode')
    sides=by_columns(folder/(prefix+'sides.csv.gz'),'test_id cycle mode flank')
    assert len(keep)==2*len(pred) and len(sides)==2*len(keep)
    assert len(stats)==4*len(tests)
    events=defaultdict(list)
    flanks=defaultdict(list)
    for (k,n,m),r in keep.items():
        v=pred[k,n]
        key=k.rsplit('.',1)[0] if v['sample']=='held' else k
        assert key==r['key'] and v['sample']==r['sample'] and v['sector']==r['sector']
        assert tests[key]['source_id']==r['source_id'] and tests[key]['sign']==r['sign']
        close(r['center_btjd'],v['center_btjd'])
        close(r['duration_days'],v['duration_days'])
        if yes(r['masked']):
            assert yes(r['checked']) and float(r['depth_snr'])>=6.
        if r['status']=='measured':
            assert int(r['comparisons'])>=16
            close(r['score'],float(r['rate'])/float(r['err']))
            close(r['eps'],(float(r['score'])-float(r['bias']))*float(r['err']))
            close(r['uncertainty'],max(1.,float(r['scatter']))*float(r['err']))
            close(r['snr'],float(r['eps'])/float(r['uncertainty']))
        events[key,r['sample'],m].append(r)
        for tag in ('near','far'):
            w=sides[k,n,m,tag]
            assert w['sector']==v['sector'] and w['sample']==r['sample']
            close(w['center_btjd'],v['center_btjd'])
            if w['status']=='measured':
                assert int(w['controls'])>=16
                for label in ('left','right','mean'):
                    h='pc4_'+label
                    close(w[h+'_snr'],float(w[h+'_ppm'])/float(w[h+'_err']))
                flanks[key,r['sample'],m,tag].append(w)
    for (k,s,m),r in stats.items():
        assert m in ('projection','deblended') and s in ('full','held')
        vs=events[k,s,m]
        assert len(vs)==int(tests[k]['visits' if s=='full' else 'held_visits'])==int(r['attempts'])
        take=[v for v in vs if v['status']=='measured']
        assert len(take)==int(r['measured']) and int(r['masked'])==sum(yes(v['masked']) for v in take)
        take.sort(key=lambda v:-float(v['snr']))
        if take:
            def result(values):
                a=sum(float(v['eps'])/float(v['uncertainty'])**2 for v in values)
                b=sum(float(v['uncertainty'])**-2 for v in values)
                return a/b,b**-.5,a/math.sqrt(b)
            for val,field in zip(result(take),['amplitude','error','z'],strict=True):
                close(val,r[field])
            assert sum(float(v['eps'])>0. for v in take)==int(r['positive'])
            assert take[0]['sector']==r['dominant_sector']
            rest=[v for v in take if v['sector']!=r['dominant_sector']]
            for field,remaining in [('drop1',take[1:]),('drop2',take[2:]),('away',rest)]:
                if remaining:
                    close(result(remaining)[2],r[field])
                else:
                    assert not r[field]
        for tag in ('near','far'):
            parts=flanks[k,s,m,tag]
            assert len(parts)==int(r[tag+'_measured'])
            if not parts:
                continue
            strongest=max(parts,key=lambda v:float(v['pc4_mean_snr']))
            for extra,values in [('snr',parts),('other',[v for v in parts if v is not strongest])]:
                if not values:
                    continue
                z=[]
                for name in ('left','right'):
                    col='pc4_'+name
                    amp=sum(float(v[col+'_ppm'])/float(v[col+'_err'])**2 for v in values)
                    inv=sum(float(v[col+'_err'])**-2 for v in values)
                    z.append(amp/math.sqrt(inv))
                    if extra=='snr':
                        close(z[-1],r[tag+'_'+col+'_snr'])
                close(min(z),r[tag+'_pc4_lower_'+extra])
    return dict(clocks=len(tests),summaries=len(stats),visits=len(keep),flanks=len(sides),
                measured=sum(int(v['measured']) for v in stats.values()))


def review(preview=False):
    folder=archive(preview,'arc_review')
    tests=by_columns(folder/'arc_review.csv','source_id sign')
    ranks=by_columns(archive(preview,'rank_review')/'rank_review.csv','source_id sign')
    peaks=table(archive(preview,'arc_scan')/'arc_clocks.csv','test_id')
    images=by_columns(archive(preview,'arc_shapes')/'arc_shapes.csv.gz','test_id sample mode')
    pairs=table(archive(preview,'arc_pairs')/'arc_pairs.csv','test_id')
    fits=table(archive(preview,'arc_orbits')/'arc_orbits.csv','test_id')
    assert tests.keys()==ranks.keys() and peaks.keys()==pairs.keys()==fits.keys()
    assert set(peaks)=={r['test_id'] for r in tests.values() if yes(r['available'])}
    def gt(q,key,value):
        return bool(q[key] and float(q[key])>=value)
    def within(q,key,limit):
        return bool(q[key] and -1.e-4<=float(q[key])<=limit)
    for key,r in tests.items():
        assert ranks[key]['test_id']==r['rank_test_id']
        if not yes(r['available']):
            assert not r['test_id']
            continue
        k=r['test_id']
        assert r['reverse_test_id']==tests[key[0],str(-int(key[1]))]['test_id']
        assert r['rank_test_id']==peaks[k]['original']
        assert all(peaks[k][i]==r[i] for i in ('sign','period_days','duration_days','center_btjd','tail','score_tail'))
        assert all(r[i]==fits[k][i] for i in ('fixed_delta','central_delta','constraint','timing_checked'))
        assert all(r[i]==pairs[k][i] for i in ('adjusted_z','adjusted_drop','adjusted_away','adjusted_ppm'))
        for name,m in [('projected_','projection'),('separated_','deblended')]:
            for start,s in [('','full'),('held_','held')]:
                v=images[k,s,m]
                assert all(r[start+name+i]==v[i] for i in ('amplitude','error','z','measured','positive',
                            'drop1','drop2','away','near_pc4_lower_snr','far_pc4_lower_snr'))
            q=images[k,'full',m]
            good=(gt(q,'z',3) and gt(q,'measured',3) and gt(q,'drop1',2) and gt(q,'away',2))
            assert yes(r['red_repeat' if m=='projection' else 'joint_repeat'])==good
        assert yes(r['clock9'])==(r['constraint']=='fixed_clock' and yes(r['timing_checked']) and within(r,'fixed_delta',9))
        assert yes(r['central9'])==(yes(r['clock9']) and within(r,'central_delta',9))
        assert yes(r['stable_pair'])==(gt(r,'adjusted_z',3) and gt(r,'adjusted_drop',2) and gt(r,'adjusted_away',2))
        assert yes(r['consistent'])==all(yes(r[k]) for k in ('clock9','red_repeat','stable_pair'))
        for x in (1,2):
            assert yes(r['sides'+str(x)])==all(gt(r,'projected_'+t+'_pc4_lower_snr',x) for t in ('near','far'))
    counts=by_columns(folder/'arc_counts.csv','group sign maximum_tail')
    assert len(counts)==40
    for (g,d,t),r in counts.items():
        def member(v):
            return {'all':True,'reference':bool(v['control_tic']),'no_nss':yes(v['no_nss_solution']),
                    'new':yes(v['new_source']),'other':not v['control_tic']}[g]
        subset=[v for (sid,sign),v in tests.items() if sign==d and member(v)]
        assert len(subset)==int(r['stars'])
        valid=[v for v in subset if yes(v['available']) and (not t or float(v['tail'])<=float(t))]
        assert int(r['tested'])==len(valid)
        for key in r:
            if key in ('group','sign','maximum_tail','stars','tested'):
                continue
            assert int(r[key])==sum(yes(v[key.removeprefix('also_')]) and
                                    (not key.startswith('also_') or yes(v['consistent'])) for v in valid)
    return dict(stars=len(tests)//2,signs=len(tests),measured=len(peaks),groups=len(counts))
