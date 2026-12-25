"""Conditional response of the held-season test to injected pulse trains.

Use the exact image and pipeline masks of TIC 274625582. Inject the same
exposure-averaged pulse into each *extracted* time series at the same
rotated perturbed epoch and period. Keep weights, observing masks and local
noise fixed. Compare with the original zero-injection phase rotations.
There is no independent discovery probability or pipeline simulation here.
"""
import argparse

import numpy as np
from scipy.sparse import csr_matrix

from scripts.pixels.tic52869343 import contrast, pulse
from scripts.search.selection3_review import clean
from . import CAT, OUT, dump, load, sha
from .catalog import write
from .clock_scan import LABELS, ellipse, statistics
from .repeat_test import images, reductions
from .roster import records
from .season_test import SID, KEY, PRIMARY, GRID, choose

HEIGHTS = (0, 180, 260)
SEED = 461
CHUNK = 40


def project(times, cadence, width, scan, trial_centers):
    """Apply the local linear polynomial projection to sparse injected trains.

    There is at most one true injected pulse in a sector. Store only nonzero
    responses. The target amplitude at an off-center trial can be negative.
    """
    assert np.all(np.diff(times) > 0) and width > 0 and cadence > 0
    half = max(.75, 2.5 * width)
    # Exact projection onto every scanned template, in units of peak ppm.
    pointers = np.zeros(len(scan['t'])+1, dtype=np.int64)
    ix, values = [], []
    for k, t0 in enumerate(scan['t']):
        m, _ = contrast(times, t0, cadence, width, half)
        assert (m is not None) == (scan['weight'][k] > 0)
        if m is not None:
            ix.append(np.arange(m.sl.start,m.sl.stop))
            values.append(m.w)
        pointers[k+1] = pointers[k] + (len(m.w) if m is not None else 0)
    operator = csr_matrix((np.concatenate(values),np.concatenate(ix),pointers),
                          shape=(len(scan['t']),len(times)))
    radius = (width+cadence)/2
    start = np.searchsorted(times,trial_centers-radius)
    end = np.searchsorted(times,trial_centers+radius,side='right')
    pointers = np.r_[0,np.cumsum(end-start)]
    order = np.repeat(np.arange(len(start)),end-start)
    ix = np.arange(len(order)) + start[order] - pointers[order]
    injected = pulse(times[ix]-trial_centers[order],width,cadence)
    trains = csr_matrix((injected,ix,pointers),shape=(len(start),len(times)))
    # Pack a narrow strip around each true pulse center. Values outside this
    # strip are zero by the support of the template and the two local flanks.
    radius_bins = int(np.ceil((half+radius)/scan['step']))+2
    mid = np.rint((trial_centers-scan['t'][0])/scan['step']).astype(int)
    offsets = mid-radius_bins
    array = np.zeros((len(mid),2*radius_bins+1))
    q = (trains@operator.T).tocoo()
    columns = q.col-offsets[q.row]
    assert np.all((columns >= 0) & (columns < array.shape[1]))
    array[q.row,columns] = q.data
    return offsets,array


def locations(reference,p,t,phase):
    q = (t-reference)/p + phase
    return reference + (q-np.rint(q))*p


def read_series(gaia):
    p,tc,w = gaia['theta'][0],gaia['t0_btjd'],gaia['duration_days']
    cal = dict(load(OUT/'prf'/KEY/'result.json'),center=tc,period=p,width=w)
    yield from images(OUT/'imaging'/SID,cal)
    folder = OUT/'variants'/SID
    assert sha(folder/'products.csv') == load(folder/'receipt.json')['sha256']
    for row in records(folder/'products.csv'):
        if row['provenance'] in ('QLP','TESS-SPOC'):
            yield from reductions(row)


def prepare(gaia,period,epoch,phase):
    ref = gaia['theta'][0],gaia['t0_btjd'],gaia['duration_days']
    p,t0,w = ref
    series = {k:{} for k in LABELS}
    for curve in read_series(gaia):
        sector,product,times,_,cadence,_ = curve
        if product not in series:
            continue
        d = statistics(curve,t0,p,w)
        if d is None:
            continue
        assert sector not in series[product]
        d['ref'] = (d['t'][0]+d['t'][-1])/2
        assert np.ptp(times)+2*w < min(period)
        d['true'] = locations(d['ref'],period,epoch,phase)
        d['offset'],d['change'] = project(times,cadence,w,d,d['true'])
        series[product][sector] = d
    return series


def extract(d,p,t,phase,ids):
    """Look up observed and unit-height contrasts once per visit and clock."""
    center = locations(d['ref'],p,t,phase)
    j = np.rint((center-d['t'][0])/d['step']).astype(int)
    ok = (j>=0) & (j<len(d['t']))
    k = np.where(ok,j,0)
    weighted = np.where(ok,d['weighted'][k],0.)
    weight = np.where(ok,d['weight'][k],0.)
    offset = j - d['offset'][ids]
    shift = np.where((offset>=0) & (offset<d['change'].shape[1]),offset,0)
    resp = d['change'][ids,shift]
    change = np.where(offset==shift,resp,0.)*weight
    return weighted,weight,change,center


def test_block(curves,spans,grid,phase,ids,width):
    p,t,penalty = grid
    # Score the identical clock grid on all training seasons for each height.
    parts = []
    for block in spans:
        a,b,n,h = np.zeros((4,len(ids),len(p)))
        for s in block['sectors']:
            if s in curves[PRIMARY]:
                v,w,c,_ = extract(curves[PRIMARY][s],p,t,phase[ids,None],ids[:,None])
                a += v
                b += w
                n += w>0
                h += c
        parts.append((a,b,n,h))
    results = {}
    for i,block in enumerate(spans):
        # Refit the amplitude and clock for each injection, excluding this block.
        a,b,n,h = [sum(x[k] for j,x in enumerate(parts) if j!=i) for k in range(4)]
        for height in HEIGHTS:
            pick,hat,valid = choose(a+height*h,b,n,penalty,1)
            for label,series in curves.items():
                key = (height,label)
                if key not in results:
                    results[key] = np.zeros((8,len(ids)))
                visits,positive,wgt,num,scores,groups,nz,matched = results[key]
                heard = np.zeros(len(ids),bool)
                for s in block['sectors']:
                    if s not in series:
                        continue
                    d = series[s]
                    y,w,c,tc = extract(d,p[pick],t[pick],phase[ids],ids)
                    y += height*c
                    use = valid & (w>0)
                    heard |= use
                    visits += use
                    positive += use & (y>0)
                    wgt += np.where(use,w,0.)
                    num += np.where(use,y,0.)
                    scores += np.where(use,2*hat*y-hat*hat*w,0.)
                    nz += use & (hat!=0)
                    matched += use & (hat>0) & (abs(tc-d['true'][ids]) < width/2)
                groups += heard
    return results


def describe(scores,rotations,keep):
    outputs = []
    paired = []
    for height in HEIGHTS:
        both = keep.copy()
        strong = keep.copy()
        weak = keep.copy()
        for label in LABELS:
            zero = rotations['positive_'+label][:,:len(keep)]
            n,_,_,_,value,g,_,m = scores[height,label]
            assert np.all((m>=0) & (m<=n))
            ok = keep & (n>=4) & (g>=2)
            base = keep & (zero[0]>=4) & (zero[5]>=2)
            cut95,cut99 = np.quantile(zero[4,base],[.95,.99])
            median = np.median(value[ok])
            obs = zero[4,0]
            info = dict(product=label, peak_ppm=height, trials=int(keep.sum()), eligible=int(ok.sum()),
                        observed=obs, control_n=int(base.sum()), control_p95=cut95, control_p99=cut99,
                        median=median, le_observed=int(np.sum(ok & (value<=obs))),
                        above_p95=int(np.sum(ok & (value>cut95))),above_p99=int(np.sum(ok & (value>cut99))),
                        at_least_half_matched=int(np.sum(ok & (2*m>=n))) if height else None)
            outputs.append(info)
            if label == PRIMARY:
                weak &= value<=obs
                both &= ok
            elif label in ('TESS-SPOC_PDC','QLP_corrected'):
                strong &= value>=obs
                both &= ok
        paired.append(dict(peak_ppm=height,eligible=int(both.sum()),
                           both_ge=int(np.sum(both & strong)),prf_le=int(np.sum(both & weak)),
                           joint=int(np.sum(both & weak & strong))))
    return outputs, paired


def run(smoke):
    root = OUT/'smoke/season_recovery' if smoke else OUT/'season_recovery'
    root.mkdir(exist_ok=True,parents=True)
    folder = root if smoke else CAT
    actual = OUT/'season'
    spec = load(actual/'predictions.json')
    gaia = load(OUT/'gaia_checks'/(KEY+'.json'))['valid']['fits']['free']
    assert not spec['preliminary'] and spec['source_id']==SID
    assert sha(actual/'rotations.npz') == spec['rotations_sha256']
    p,t,w = spec['period'],spec['center'],spec['width']
    assert (p,t,w)==(gaia['theta'][0],gaia['t0_btjd'],gaia['duration_days'])
    cov = np.array(gaia['epoch_period_covariance'])
    grid = ellipse(t,p,cov,GRID)
    with np.load(actual/'rotations.npz') as source:
        rotations = {k:v.copy() for k,v in source.items()}
    phase = rotations['phase'][:81 if smoke else None]
    assert phase[0]==0 and len(phase)==(81 if smoke else spec['draws']+1)
    rng = np.random.default_rng([int(SID),20261223,SEED])
    period,epoch = rng.multivariate_normal([p,t],cov,size=len(phase)).T
    # Common exclusion around the original and the half-period epochs.
    keep = np.abs((phase+.25)%.5-.25)*p >= 2.
    data = prepare(gaia,period,epoch,phase)
    blocks = []
    for i in range(0,len(phase),CHUNK):
        out = test_block(data,spec['seasons'],grid,phase,np.arange(i,min(i+CHUNK,len(phase))),w)
        blocks.append(out)
        if i%800 == 0:
            print(i,'of',len(phase),flush=True)
    scores = {key:np.hstack([b[key] for b in blocks]) for key in blocks[0]}
    # Reconstruct every unperturbed statistic independently at zero height.
    for label in LABELS:
        np.testing.assert_allclose(scores[0,label][:7],rotations['positive_'+label][:,:len(phase)],
                                   rtol=1.e-10,atol=1.e-10)
    table,pairs = describe(scores,rotations,keep)
    write(folder/'season_recovery.csv',clean(table))
    write(folder/'season_comparison.csv',clean(pairs))
    arrays = {f'{v}_{k}':a for (v,k),a in scores.items()}
    path = root/'simulations.npz'
    np.savez_compressed(path,phase=phase,period=period,epoch=epoch,keep=keep,**arrays)
    report = dict(preliminary=smoke,targets=1,source_id=SID,peak_ppm=HEIGHTS,seed=SEED,
                  injected=int(keep.sum()),draws=len(phase)-1,grid=len(grid[0]),
                  rotations=sha(actual/'rotations.npz'),simulations=sha(path),null_verified=True,
                  columns=['visits','positive','weight','weighted','score','seasons','nonzero','matched'],
                  files={k:sha(folder/k) for k in ('season_recovery.csv','season_comparison.csv')})
    dump(root/'summary.json',clean(report))
    print(pairs)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
