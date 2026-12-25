"""Stack Gaia transit spectra under the selected orbital hypotheses.

The task is to compare pulse ephemerides and their implied velocity scales,
not to assign individual velocities in the faint regime. Compare the
triplet contrast in both node choices, constant velocity and floating K.
The fixed-pulse and free solutions may have used these same Gaia transits.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.search.selection3_review import clean
from . import OUT,CAT,dump,sha
from . import ca_panel as cp,gaia_rvs as sp,rvs_score as sc
from .catalog import write
from .gaia_light import btjd
from .epoch_checks import pin

SEED=442993
TRIALS=1023


def pack(row,curves,z):
    full=dict(row)
    for tag,(k,offset,peak) in curves.items():
        full[tag+'_k']=k
        full[tag+'_gamma']=offset
        full[tag+'_score']=peak
    full.update(line_850=z[0],line_854=z[1],line_866=z[2])
    return full


def coadd(ab,curve,velocity):
    """Sample the individual profiles at one common velocity solution."""
    v=velocity[0]*curve+velocity[1]
    parts=sc.values(ab.sum(axis=1),v)
    depth=parts[0].sum()/parts[1].sum()
    return parts,depth,v


def folds(t,strict):
    n=len(t)
    blocks=sc.groups(t)
    middle=(int(blocks.max())+1)//2
    return [('full',np.ones(n,bool)),('clean',strict),('early',blocks<middle),('late',blocks>=middle)]


def analyze(job):
    star,models,t,nsim=job
    sid=star['source_id']
    tic=star['tic_id']
    labels=dict(source_id=sid,tic_id=tic)
    t.sort('obs_time_rv')
    raw=btjd(t['obs_time_rv'])
    y,err=[np.ma.filled(np.ma.asarray(t[k],dtype=float),np.nan) for k in ('flux','flux_error')]
    assert np.allclose(sp.WAVE,sc.LAM)
    good=np.sum(np.isfinite(y)&np.isfinite(err)&(err>0.),axis=1)
    use=(np.asarray(t['normalisation_method'])==3)&~np.asarray(t['is_contaminated'],bool)&(good>850)&np.isfinite(raw)
    clean_data=use&(np.asarray(t['deblended_ccds'])==0)&(np.asarray(t['combined_ccds'])>=2)
    epochs=[dict(labels,transit_id=str(row['transit_id']),btjd=raw[j],usable=use[j],clean=clean_data[j],
           combined=int(row['combined_ccds']),deblended=int(row['deblended_ccds']),
           contaminated=bool(row['is_contaminated']),normalization=int(row['normalisation_method']),finite=good[j])
           for j,row in enumerate(t)]
    pairs,cases,grids,bs,contrib=[],[],[],[],[]
    parts=dict(epochs=epochs,orbits=pairs,comparisons=cases,grid=grids,bootstrap=bs,contributions=contrib)
    tr=raw[use]
    idx=np.flatnonzero(use)
    for m in models:
        pairs.append(dict(m,transits=len(t),used=len(tr),n_clean=int(clean_data.sum()),status='insufficient spectra'))
    if len(tr)<6:
        return parts
    ab,n,n2=sc.prepare(y[use],err[use])
    for j,i in enumerate(idx):
        epochs[i].update(masked_outliers=int(np.sum(n[:,j]-n2[:,j])))
    weight=sc.block_weights(tr,nsim,int(sid)%2**32+SEED)
    for row in pairs:
        curve=cp.waveform(row,tr)
        expected=row['expected_k']
        if expected is None or not np.isfinite(expected) or expected<=0.:
            row.update(status='no amplitude')
            continue
        if expected*np.max(abs(curve))+310>=sc.MAXV:
            row.update(status='outside velocity grid')
            continue
        base=dict(labels,model=row['model'])
        row.update(status='measured',sampling_blocks=int(sc.groups(tr).max())+1)
        subsets=[(name,sel,ab) for name,sel in folds(tr,clean_data[use])]
        subsets.extend(('line_'+str(j),np.ones(len(tr),bool),ab[:,j:j+1])
                       for j in range(3))
        for fold,sel,source in subsets:
            if np.sum(sel)<3:
                continue
            block=source[:,:,sel,:]
            f=curve[sel]
            fits,grid,lines=sc.profiles(block,f,expected)
            if len(lines)==1:
                lines=[(lines[0] if fold=='line_'+str(i) else None) for i in range(3)]
            peaks=pack(dict(base,subset=fold,n=int(sel.sum())),fits,lines)
            peaks['edge']=max(abs(k*f+g).max() for k,g,z in fits.values())>700
            cases.append(peaks)
            if fold!='full':
                continue
            grids.extend(dict(base,k=k,score=z) for k,z in grid.items())
            output=[dict(base,transit_id=epochs[i]['transit_id'],factor=f[j]) for j,i in enumerate(idx)]
            for name,fit in fits.items():
                coeff,h,v=coadd(block,f,fit)
                peaks[name+'_depth']=h
                for r,(a,b),vel in zip(output,coeff.T,v,strict=True):
                    r.update({name+'_numerator':a,name+'_precision':b,name+'_velocity':vel})
            contrib.extend(output)
            amp,gamma,high,draw=sc.resample(block.sum(axis=1),f,expected,weight,fits)
            for j in range(nsim):
                bs.append(dict(base,trial=j,k=amp[j],gamma=gamma[j],score=high[j],
                               **{key:x[j] for key,x in draw.items()}))
            zero=draw['constant']
            quant=np.percentile(amp,[2.5,16,50,84,97.5])
            best=np.maximum(draw['predicted'],draw['reversed'])
            row.update(trials=nsim,q025=quant[0],q16=quant[1],q50=quant[2],q84=quant[3],q975=quant[4],
                       predicted_above_reversed=int((draw['predicted']>draw['reversed']).sum()),
                       predicted_above_zero=int((draw['predicted']>zero).sum()),
                       reversed_above_zero=int((draw['reversed']>zero).sum()),
                       either_above_zero=int((best>zero).sum()),positive_k=int((amp>0).sum()))
    return parts


def run(smoke,preview,trials,workers):
    assert smoke or (not preview and trials==TRIALS)
    dest=OUT/('smoke/ca_spectra' if smoke else 'ca_spectra')
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    archive=dict(sp.bundles(pins))
    pin(pins,OUT/'gaia_light/flags.json')
    if not preview:
        assert archive.keys()=={q['source_id'] for q in sp.panel(pins) if q['has_epoch_rvs']}
    tasks=[(s,m,archive[sid],trials) for sid,s,m in cp.elements(pins,set(archive),preview)]
    print('Models',sum(len(m) for _,m,_,_ in tasks),'on',len(tasks),'targets',flush=True)
    all_data={}
    with ProcessPoolExecutor(workers) as pool:
        for data in pool.map(analyze,tasks):
            for k,v in data.items():
                all_data.setdefault(k,[]).extend(v)
            tested=data['orbits']
            print(tested[0]['tic_id'],len(tested),len(data['comparisons']),len(data['bootstrap']),flush=True)
    files={}
    for name,values in all_data.items():
        path=(dest if smoke else CAT)/('ca_'+name+'.csv.gz')
        write(path,clean(values))
        files[path.name]=sha(path)
    stats=dict(targets=len(tasks),orbits=len(all_data['orbits']),cases=len(all_data['comparisons']),
               transits=len(all_data['epochs']),selected=sum(bool(r['usable']) for r in all_data['epochs']),
               status=Counter(q['status'] for q in all_data['orbits']),grid=len(all_data['grid']),
               simulations=len(all_data['bootstrap']))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats,seed=SEED,n=trials))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
