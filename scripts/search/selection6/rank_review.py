"""Tabulate sensitivity of the Gaia-timed maxima at the same exact clocks.

Re-summarize the two physical directions using sign-adjusted heights.
Separate the visits that entered the four-flank maximum and any other
cycle. Unranked cycles are not a separate experiment. A different trial
on the original data may have used these observations.
"""
import argparse
from collections import Counter,defaultdict
import math
import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from .catalog import write
from .census import source

SETS=('all','clean','ranked','additional')
SCENES=('solo','bright','close')
FILTERS=('native','pc4','pc8')
PROFILE=('mask','ramp')


def amplitude(records,section):
    keep=[v for v in records if (section=='all' or not v['exclude']) and
          (section not in ('ranked','additional') or (section=='ranked')==v['ranked'])]
    a=dict(n=len(keep))
    if not keep:
        return a
    assert len(set(x['cycle'] for x in keep))==len(keep)
    y,e,z=(np.asarray([x[k] for x in keep]) for k in ('ppm','error','z'))
    w=e**-2
    avg=np.average(y,weights=w)
    se=w.sum()**-.5
    sector=np.array([v['sector'] for v in keep])
    a.update(positive=int(sum(y>0.)),amplitude=avg,error=se,snr=avg/se,chi2=np.sum(((y-avg)/e)**2),
             maximum=float(max(z)),sectors=len(set(sector)))
    best=np.argsort(-z,kind='stable')
    a['dominant_sector']=int(sector[best[0]])
    for label,j in [('drop1',best[1:]),('drop2',best[2:]),('elsewhere',np.flatnonzero(sector!=sector[best[0]]))]:
        if len(j):
            a[label]=np.dot(y[j],w[j])/np.sqrt(sum(w[j]))
    return a


def shift_between(p,q,visits):
    near=[]
    distance=[]
    w=.5*(float(p['duration_days'])+float(q['duration_days']))
    c,d=map(float,(q['center_btjd'],q['period_days']))
    for v in visits:
        t=float(v['center_btjd'])
        sep=abs(math.remainder(t-c,d))/w
        near.append(sep<=3.)
        distance.append(sep)
    return dict(other_min=min(distance),other_median=float(np.median(distance)),nearby=sum(near),checked=len(near))


def build(preview,pins):
    def read(step,name):
        root=OUT/'smoke'/step if preview else CAT
        return source(root/name,pins)
    clocks={v['test_id']:v for v in read('rank_frames','rank_clocks.csv')}
    geometry={v['test_id']:v for v in read('rank_orbits','rank_orbits.csv')}
    scenes={(v['test_id'],v['model']):v for v in read('rank_scene','rank_scene_models.csv.gz')}
    masks={v['test_id']:v for v in read('rank_profiles','rank_shape_summary.csv.gz') if v['mode']=='mask'}
    red={v['test_id']:v for v in read('rank_red','rank_red_summary.csv.gz')}
    peaks={v['test_id']:v for v in read('clock_ranks','rank_peaks.csv.gz') if v['test_id'] in clocks}
    held={v['original']:v for v in read('transfer_seasons','transfer_tests.csv.gz') if v['original'] in clocks}
    wanted={x['source_id'] for x in clocks.values()}
    positions={q['source_id']:q for q in source(CAT/'census.csv.gz',pins)
               if q['source_id'] in wanted}
    assert clocks.keys()==red.keys()==masks.keys()==geometry.keys()==peaks.keys()
    assert preview or held.keys()==clocks.keys()
    reverse={(q['source_id'],int(q['sign'])):q for q in clocks.values()}
    saved=defaultdict(list)
    chosen=set()
    for q in read('rank_frames','rank_coverage.csv.gz'):
        if q['ranked']=='True':
            saved[q['test_id']].append(q)
            chosen.add((q['test_id'],int(q['cycle'])))
    detail=[]
    by_key=defaultdict(list)
    def add(v,model,h,e,mul):
        k=v['test_id']
        star=clocks[k]
        s,n=int(v['sector']),int(v['cycle'])
        t=float(v['center_btjd'])
        assert abs(t-float(star['center_btjd'])-n*float(star['period_days']))<1.e-7
        y=float(v[h])*mul
        se=float(v[e])*abs(mul)
        q=dict(test_id=k,model=model,sector=s,cycle=n,center_btjd=t,ranked=(k,n) in chosen,
               exclude=star['tic_id']=='63082902' and s==46,ppm=y,error=se,z=y/se)
        by_key[k,model].append(q)
        detail.append(q)
    for v in read('rank_scene','rank_scene_visits.csv.gz'):
        if v['selected']!='True':
            continue
        q=clocks[v['test_id']]
        for method in FILTERS:
            add(v,v['model']+'_'+method,method+'_eps',method+'_err',int(q['sign'])*1.e6/float(q['nominal_eps']))
    for v in read('rank_profiles','rank_shape_visits.csv.gz'):
        if v['mode'] in PROFILE and v['selected']=='True':
            q=clocks[v['test_id']]
            add(v,v['mode'],'pc4_eps','pc4_err',1.e6/float(q['nominal_eps']))
    for v in read('rank_red','rank_red_visits.csv.gz'):
        if v['selected']=='True':
            add(v,'red','ppm','error_ppm',1.)
    models=[h+'_'+a for h in SCENES for a in FILTERS]+list(PROFILE)+['red']
    rows=[]
    tests=[]
    for k,q in clocks.items():
        sid=q['source_id']
        sign=int(q['sign'])
        other=reverse[sid,-sign]
        result=dict(q)
        result.update(previous_selection=positions[sid]['previous_selection'],g_mag=positions[sid]['g_mag'],
                      flag_bits=positions[sid]['flag_bits'],other_test_id=other['test_id'],
                      other_score=other['rank_score'],other_tail=other['rank_family_tail'],
                      **shift_between(q,other,saved[k]))
        assert len(saved[k])==int(q['n_epochs'])
        for r in (red[k],masks[k],geometry[k],peaks[k],*[scenes[k,h] for h in SCENES]):
            assert all(q[h]==r[h] for h in ('test_id','source_id','period_days','center_btjd','duration_days'))
        for h in SCENES:
            z=scenes[k,h]
            result.update({h+'_'+v:z[v] for v in ('leverage','nearest','mean_leak_ppm')})
        result.update({v:geometry[k][v] for v in ('status','constraint','timing_checked','valid_rv','free_chi2dof',
                      'fixed_delta','central_delta','central_mass','central_point_ppm','central_wd_ppm',
                      'central_width','fixed_b','strict_delta','strict_converged')})
        result.update({h:masks[k][h] for h in ('masked','near_pc4_lower_snr','far_pc4_lower_snr')})
        result.update({'season_'+h:held.get(k,{}).get(h) for h in ('seasons','held_seasons','held_visits',
                      'held_z','held_other','score_tail','other_tail','fit_measured','aligned','fit_z')})
        stats={}
        for model in models:
            for part in SETS:
                inputs=by_key[k,model]
                stats[model,part]=a=amplitude(inputs,part)
                rows.append(dict(test_id=k,source_id=sid,model=model,part=part,**a))
                if part=='clean' or (model in ('solo_pc4','red') and part in ('ranked','additional')):
                    label=(model if part=='clean' else model+'_'+part)+'_'
                    for h in ('n','positive','amplitude','error','snr','drop1'):
                        result[label+h]=a.get(h)
        if stats['red','all']['n']:
            assert np.isclose(stats['red','all']['snr'],float(red[k]['snr']))
        result.update(ge=peaks[k]['family_ge'],rotations=peaks[k]['trials'])
        good=result['timing_checked']=='True' and result['constraint']=='fixed_clock'
        result['clock9']=good and -1.e-4<=float(result['fixed_delta'])<=9.
        result['central9']=result['clock9'] and -1.e-4<=float(result['central_delta'])<=9.
        def level(*keys):
            return min(float(result[h]) if result[h] not in ('',None) else -math.inf for h in keys)
        result['red_repeat']=(level('red_snr','mask_snr')>=3. and level('red_drop1','mask_drop1')>=2.)
        result['red_sides']=(result['red_repeat'] and level('near_pc4_lower_snr','far_pc4_lower_snr')>=2.)
        result['solo_repeat']=(level('solo_native_snr','solo_pc4_snr','solo_pc8_snr')>=3. and
                               level('solo_native_drop1','solo_pc4_drop1','solo_pc8_drop1')>=2.)
        tests.append(result)
    return clean((tests,rows,detail))


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'rank_review'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    tests,summary,epochs=build(preview,pins)
    assert len(summary)==48*len(tests) and len(epochs)==sum(r['n'] for r in summary if r['part']=='all')
    files={}
    for name,data in [('review.csv',tests),('summary.csv.gz',summary),('response.csv.gz',epochs)]:
        path=(dest if smoke else CAT)/('rank_'+name)
        write(path,data)
        files[path.name]=sha(path)
    stars=[q for q in tests if q['sign']=='1']
    assert len(stars)*2==len(tests)
    stats=dict(stars=len(stars),tests=len(tests),records=len(summary),epochs=len(epochs),
               missing=sum(q['no_nss_solution']=='True' for q in stars),
               passes={k:sum(bool(q[k] and q['clock9']) for q in stars) for k in ('red_repeat','red_sides','solo_repeat')})
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
