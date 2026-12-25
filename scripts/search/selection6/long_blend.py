"""Deblend the nominal long-period pulses from catalogued neighbours.

Use one or two rivals per line of sight. Analyze a common photometric
amplitude in ppm of the primary's flux. Do not infer a rival's intrinsic
amplitude from its G magnitude. Compare the fits to artificial signals
on the archived off-visit difference images in the same sky geometry.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import mad
from . import CAT, OUT, dump, sha
from .roster import records
from .catalog import write
from .long_timing import pin, sources, load_visit
from .long_stability import remote, check

PLACE = OUT/'long_blend'
RANGE = 36.
NREP = 8000
SEED = 957239


def decompose(a,ref,indices):
    """Simultaneous spatial fit after removing plane and jitter directions."""
    design = np.column_stack([a.model(a.xyz[j]) for j in indices])
    proj = a.proj['prf']
    op = np.linalg.pinv(proj@design,rcond=1.e-8)@proj
    assert np.allclose(op@design,np.eye(len(indices)),atol=1.e-7)
    raw = ref['noise']@op.T
    bias = np.median(raw,axis=0)
    samples = raw-bias
    value = op@ref['delta']-bias
    spread = np.array([mad(x) for x in samples.T])
    assert np.all(spread>0)
    # Match each control MAD. Use clipped standardized controls for correlation.
    corr = np.corrcoef(np.clip(samples/spread,-3.,3.),rowvar=False)
    cov = corr*spread[:,None]*spread[None,:]
    assert np.linalg.eigvalsh(cov).min()>0
    return dict(value=value,cov=cov,weight=np.linalg.inv(cov),samples=samples,
                cross=a.op['prf'][0]@design,condition=np.linalg.cond(proj@design))


def combine(data,n,seed):
    rng = np.random.default_rng(seed)
    total = sum(obj['weight'] for obj in data)
    cov = np.linalg.inv(total)
    sigma = np.sqrt(np.diag(cov))
    rhs = sum(obj['weight']@obj['value'] for obj in data)
    amp = cov@rhs
    value = rhs/np.diag(total)
    score = rhs/np.sqrt(np.diag(total))
    cost = sum((obj['value']-amp)@obj['weight']@(obj['value']-amp) for obj in data)
    rv = []
    for obj in data:
        q = obj['samples']
        rv.append(q[rng.integers(len(q),size=n)]@obj['weight'])
    simulated = sum(rv)
    null = simulated/np.sqrt(np.diag(total))
    # If all components are negative, label the least negative as the
    # larger signed score but assign no improvement over a flat light curve.
    baselines = np.maximum(0.,score)**2
    favoured = int(np.argmax(score))
    alternative = []
    for j in range(len(value)):
        true = max(0.,value[j])
        sims = null+true*total[j]/np.sqrt(np.diag(total))
        ts = np.maximum(0.,sims)**2
        penalty = np.max(baselines)-baselines[j]
        loss = np.max(ts,axis=1)-ts[:,j]
        alternative.append(dict(j=j,conditional_amp=true,observed_difference=penalty,
                                mocked_loss_ge=int(sum(loss>=penalty-1.e-9)),
                                wins=int(sum(sims.argmax(axis=1)==j)),
                                wins_target=int(sum(sims.argmax(axis=1)==0)),
                                null_ge=int(sum(null[:,j]>=score[j]))))
    return dict(joint=amp,error=sigma,correlation=cov/(sigma[:,None]*sigma[None,:]),
                separate=value,separate_error=np.diag(total)**-.5,scores=score,
                cost=cost,winner=favoured,diagnostics=alternative,conditional_dof=(len(data)-1)*len(amp))


def process(arg):
    (star,measurements),nr = arg
    key = star['event_id']
    selected = next(r for r in records(CAT/'long_timing.csv') if r['event_id']==key and r['pc']=='4')
    images,files = [],{}
    for v in measurements:
        a,members,paths = load_visit(v)
        remote(a)
        images.append(a)
        files.update(paths)
    k = [i for i,r in enumerate(members) if float(r['separation_deg'])*3600<=RANGE]
    assert k[0]==0 and 2<=len(k)<=4
    w = float(star['width'])
    data,metadata = [],{}
    for method,pc,phase in [('full',4,'nominal'),('remote',4,'nominal'),('remote',4,'local')]:
        spec = w,2.5*w,2,pc,method,False,True
        maps = []
        for a,r in zip(images,measurements,strict=True):
            if phase=='local':
                t = float(selected['center_btjd'])+int(r['cycle'])*float(selected['period'])
                r = dict(r,visit_btjd=t)
            _,ref = check(a,r,spec)
            assert ref is not None
            maps.append(decompose(a,ref,k))
        z = combine(maps,nr,SEED+int(star['tic_id']))
        label = f'{method}{pc}_{phase}'
        for j,index in enumerate(k):
            row = members[index]
            info = dict(event_id=key,source_id=star['source_id'],tic_id=star['tic_id'],case=label,
                        member=row['source_id'],g=row['phot_g_mean_mag'],rp=row['phot_rp_mean_mag'],
                        separation=3600*float(row['separation_deg']),primary=j==0,
                        best=j==z['winner'],ppm=z['joint'][j],error=z['error'][j],snr=z['joint'][j]/z['error'][j],
                        primary_corr=z['correlation'][j,0],isolated_ppm=z['separate'][j],
                        isolated_error=z['separate_error'][j],isolated_snr=z['scores'][j],
                        trials=nr,**z['diagnostics'][j])
            data.append(info)
            print(star['tic_id'],label,j,*[round(float(info[x]),2) for x in
                  ['ppm','error','snr','isolated_snr','observed_difference','mocked_loss_ge']],flush=True)
        metadata[label] = dict(correlation=z['correlation'].tolist(),cost=z['cost'],dof=z['conditional_dof'],
            visits=[dict(sector=a.s,value=obj['value'].tolist(),covariance=obj['cov'].tolist(),
                         contamination=obj['cross'].tolist(),condition=obj['condition'],
                         controls=len(obj['samples'])) for a,obj in zip(images,maps)])
    return clean(dict(inputs=files,table=data,key=key,models=metadata))


def run(smoke,workers,trials):
    assert trials>0 and (smoke or trials==NREP)
    work = OUT/'smoke/long_blend' if smoke else PLACE
    work.mkdir(exist_ok=True,parents=True)
    dest = (work if smoke else CAT)/'long_blend.csv'
    inputs = pin([CAT/'long_timing.csv',CAT/'long_profiles.csv',CAT/'long_visits.csv',OUT/'long_profiles/checks.json'])
    data,models = [],{}
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(process,[(s,trials) for s in sources()]):
            for key,h in result['inputs'].items():
                assert inputs.setdefault(key,h)==h
            models[result['key']] = result['models']
            data.extend(result['table'])
    write(dest,data)
    dump(work/'checks.json',dict(inputs=inputs,sha256=sha(dest),results=models,seed=SEED))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--trials',type=int,default=NREP)
    run(**vars(cli.parse_args()))
