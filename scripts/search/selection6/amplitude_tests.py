"""Out-of-epoch amplitude predictions for the image follow-up.

A targeted check of how consistent the measured amplitudes are, at a
frozen trial ephemeris. All points may have contributed to the clock
selection. No clock significance or independent confirmation is implied.
The local dispersions are per visit. Epochs in one sector may be correlated.
"""
import argparse
from collections import Counter,defaultdict

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from .census import BATCH,source
from .catalog import write

STAGES=('direct','lia','stack')
MODES=('original','mask','ramp')


def calculate(entries,scale):
    """Hold out each cycle and each entire sector to predict the measured sign."""
    assert len(entries)==len({int(e['cycle']) for e in entries})
    v=np.asarray([float(e['pc4_eps'])*scale for e in entries])
    d=np.asarray([float(e['pc4_err'])*scale for e in entries])
    s=np.asarray([int(e['sector']) for e in entries])
    z=v/d
    np.testing.assert_allclose(z,[float(e['pc4_snr']) for e in entries],atol=1.e-8)
    assert np.all(np.isfinite(v+d)) and np.all(d>0.)
    n=len(entries)
    detail=[dict(cycle=int(q['cycle']),sector=int(q['sector']),center_btjd=float(q['center_btjd']),
                 ppm=v[j],error=d[j],snr=z[j],coverage=float(q['coverage']),masked=q['masked'])
            for j,q in enumerate(entries)]
    result=dict(available=n,sectors=len(set(s)),positive=sum(v>0))
    if n==0:
        return result,detail
    w=d**-2
    a=np.average(v,weights=w)
    se=w.sum()**-.5
    chi=np.sum(((v-a)/d)**2)
    result.update(amplitude=a,uncertainty=se,snr=a/se,chi2=chi,peak=z.max(),floor=z.min(),
                  best=max(detail,key=lambda r:r['snr'])['cycle'],max_weight=w.max()/w.sum())
    ordered=np.argsort(-z,kind='stable')
    for i in [1,2]:
        rest=ordered[i:]
        if len(rest):
            result['drop'+str(i)]=np.sum((v*w)[rest])/np.sqrt(w[rest].sum())
    if n<2:
        return result,detail
    result.update(reduced=chi/(n-1),median_z=np.median(z))
    for key,keep in [('cycle',~np.eye(n,dtype=bool)),('sector',s[:,None]!=s)]:
        if not np.any(keep):
            continue
        weights=keep*w
        sumw=weights.sum(axis=1)
        mean=(weights@v)/sumw
        error=1./np.sqrt(sumw)
        predicted=np.maximum(0.,mean)
        # Include uncertainty of the other visits in the discrepancy.
        # Keep the unrestricted difference as a two-sided consistency check.
        delta=(v-mean)/np.hypot(d,error)
        gain=predicted*(2*v-predicted)*w
        result.update({key+'_gain':gain.sum(),key+'_positive':sum(gain>0),
            key+'_lowest':delta.min(),key+'_highest':delta.max(),key+'_inconsistent':sum(abs(delta)>3.),
            key+'_worst':detail[int(np.argmin(delta))]['cycle'],key+'_others_min':min(mean/error)})
        for j,r in enumerate(detail):
            r.update({key+'_train':sum(keep[j]),key+'_expect':mean[j],key+'_uncertainty':error[j],
                      key+'_difference':delta[j],key+'_gain':gain[j]})
    return result,detail


def survey(folder,stage,pins):
    data=defaultdict(list)
    levels={}
    for r in source(folder/(stage+'_shape_visits.csv.gz'),pins):
        if r['selected']=='True':
            assert r['status']=='measured'
            data[r['test_id'],r['mode']].append(r)
    for q in source(folder/(stage+'_shape_summary.csv.gz'),pins):
        test=q['test_id']
        level=float(q['nominal_eps'])
        assert level==levels.setdefault(q['source_id'],level) and level>0.
        group=data.pop((test,q['mode']),[])
        pred,detail=calculate(group,1.e6/level)
        assert pred['available']==int(q['measured'])
        if group:
            for name,k in [('amplitude','ppm'),('uncertainty','error'),('chi2','chi2'),
                           ('snr','snr'),('positive','positive'),('drop1','other')]:
                if name in pred:
                    assert np.isclose(pred[name],float(q['pc4_'+k]),atol=1.e-8)
        yield q,pred,detail
    assert not data


def gather(pins,preview,stages):
    raw={}
    for branch,(folder,_,_) in BATCH.items():
        for r in source(folder/'targets.csv',pins):
            assert r['source_id'] not in raw
            raw[r['source_id']]=r
    assert len(raw)==sum(x[2] for x in BATCH.values())
    extra=('flag_bits','g_mag','primary_scale','m2_dark','variability_flag','variability_class',
           'no_astro_two_body','epoch_astrometry_flag','epoch_rv_flag')
    for stage in stages:
        root=OUT/'smoke'/(stage+'_profiles') if preview else CAT
        tests=defaultdict(set)
        for q,pred,detail in survey(root,stage,pins):
            star=raw[q['source_id']]
            meta={k:q[k] for k in ('source_id','tic_id','sample','control_tic','new_source',
                    'no_nss_solution','test_id','sign','mode')}
            assert q['mode'] in MODES and q['mode'] not in tests[q['test_id']]
            tests[q['test_id']].add(q['mode'])
            meta['stage']=stage
            info={k:star[k] for k in extra}
            for k in ('no_nss_solution','new_source'):
                assert q[k]==star[k]
            for k in ('period_days','center_btjd','duration_days','visits','masked','near_measured',
                      'near_pc4_lower_snr','far_measured','far_pc4_lower_snr','native_snr'):
                info[k]=q[k]
            yield dict(meta,**info,**pred),[dict(meta,**v) for v in detail]
        assert tests and all(len(v)==len(MODES) for v in tests.values())


def run(smoke,preview):
    assert smoke or not preview
    stages=preview or STAGES
    dest=(OUT/'smoke' if smoke else OUT)/'amplitude_tests'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    output=[]
    visits=[]
    for r,detail in gather(pins,preview,stages):
        output.append(r)
        visits+=detail
    assert sum(r['available'] for r in output)==len(visits)
    files={}
    for suffix,table in [('summary',output),('visits',visits)]:
        path=(dest if smoke else CAT)/('amplitude_'+suffix+'.csv.gz')
        write(path,clean(table))
        files[path.name]=sha(path)
    selected=[q for q in output if q['mode']=='mask']
    counts=dict(tests=Counter(q['stage'] for q in selected),stars=len({q['source_id'] for q in selected}),
                visits=len(visits),cycle=sum(q['available']>1 for q in selected),
                sector=sum(q['sectors']>1 for q in selected),
                discrepant=sum(1 for q in selected if q.get('cycle_inconsistent',0)>0))
    print(counts,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,summary=counts,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',nargs='+',choices=STAGES)
    run(**vars(cli.parse_args()))
