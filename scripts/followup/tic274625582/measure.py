"""Test signed flux contrasts at the archived times of TIC 274625582.

The pulse, nearby dip and rear conjunction have different timing origins.
The early template was selected on the same data. Its local S/N is descriptive.
All products share TESS exposures. Never combine them as independent evidence.
"""
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
import csv
import hashlib
import json

import numpy as np
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[3]
CAT = ROOT / 'catalogs/tic274625582'
META = json.loads((CAT/'inputs.json').read_text())
PULSE, EARLY = sorted(META['epochs'], key=lambda r: -r['sign'])
T0, PERIOD, WIDTH = [PULSE[k] for k in ('center_btjd','period_days','duration_days')]
PRODUCTS = ('PRF4', 'PRF', 'TESS-SPOC_PDC', 'TESS-SPOC_SAP', 'QLP_corrected',
            'QLP_SAP', 'TARS_flux', 'SPOC_PDC', 'SPOC_SAP')
FRONT = ('pulse','early')
BACK = ('rear',)
SEED = 274625582


def inputs():
    path = CAT/'series.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == META['series_sha256']
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def write(dest, name, rows):
    rows = list(rows)
    with (dest / (name+'.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.10f') if isinstance(v,(float,np.floating)) else v
                        for k,v in r.items()})


def mad(x, axis=None):
    return 1.4826022185 * np.median(abs(x - np.median(x, axis=axis, keepdims=True)), axis=axis)


def fold(time, center, period=PERIOD):
    return (time - center + period/2) % period - period/2


def load_curve(a, s, product):
    prefix = f's{s}_'
    def col(k):
        return a[prefix+k].astype(float)
    if product in ('PRF4','PRF'):
        t = col('time')
        cad = col('count') * META['sectors'][str(s)]['cadence']
        pixels, proj, prf = map(col, ('pixels','proj','profiles'))
        pc = col('pc') if product == 'PRF4' else np.empty((len(t),0))
        g = proj @ prf[0]
        y = pixels @ ((g @ proj) / (g @ g))
    else:
        t,cad,y = col(product)
        pixels = proj = prf = None
        pc = np.empty((len(t),0))
    assert np.min(np.diff(t)) > 0 and np.isfinite(y).all()
    # One mask per sector, determined without event phase. Clip only large
    # isolated excursions relative to a 6.5 h running median.
    white = mad(np.diff(y))/np.sqrt(2)
    ok = abs(y - median_filter(y,13)) < 7 * white
    return SimpleNamespace(s=int(s), product=product, t=t, cad=cad, y=y, pc=pc, ok=ok,
                           proj=proj, prf=prf, pixels=pixels, white=white)


def design(cycle, rear):
    delay = EARLY['center_btjd']-T0 + (EARLY['period_days']-PERIOD)*cycle
    pre = EARLY['duration_days']/2
    return np.array([[-WIDTH/2,WIDTH/2],[delay-pre,delay+pre]]), np.array([rear[[6,9]]])


def overlap(dt, cad, edges):
    return np.maximum(0., np.minimum(dt+cad/2,edges[1])-np.maximum(dt-cad/2,edges[0])) / cad


def fit(curve, center, edges, half=1., degree=1, detail=False):
    # Bin-integrated boxes describe the contrast. A 30-minute bin with
    # missing exposures is approximated by one exposure of the observed length.
    t = curve.t
    a,b = np.searchsorted(t, [center-half,center+half])
    ii = np.flatnonzero(curve.ok[a:b])+a
    if len(ii) < 30:
        return
    dt = t[ii] - center
    cad = curve.cad[ii]
    if min(sum(dt<edges.min()-.04),sum(dt>edges.max()+.04)) < 7:
        return
    signals = np.column_stack([overlap(dt,cad,e) for e in edges])
    coverage = (cad @ signals) / (edges[:,1]-edges[:,0])
    if min(coverage)<.70:
        return
    base = np.column_stack((np.vander(dt,degree+1),curve.pc[ii]))
    base /= np.linalg.norm(base,axis=0).clip(min=1e-12)
    X = np.column_stack((signals,base))
    if not np.isfinite(X).all() or np.linalg.cond(X)>1e5:
        return
    W = np.linalg.pinv(X)[:len(edges)]
    v = W @ curve.y[ii]
    norm = np.linalg.norm(W,axis=1)
    if not detail:
        return v,norm
    return SimpleNamespace(ii=ii, W=W, v=v, norm=norm, X=X, signals=signals,
                           dt=dt, coverage=coverage, cad=cad)


def calibrate(curve, edges, origin, half, degree):
    values = []
    for t in np.arange(curve.t[0]+.44,curve.t[-1]-.44,.125):
        if min(abs(fold(t,T0)),abs(fold(t,origin))) < 1.55:
            continue
        r = fit(curve,t,edges,half,degree,True)
        if r is not None:
            values.append(r)
    assert len(values)>=30,(curve.s,curve.product,len(values))
    q = np.array([r.v/r.norm for r in values])
    bias = np.median(q,axis=0)
    scale = np.maximum(curve.white,mad(q,axis=0))
    return SimpleNamespace(models=values,bias=bias,scale=scale,noise=(q-bias)/scale)


def measure(curve, rear, half=1., degree=1, omit_pulse=False, omit_early=False):
    for names, origin, j in [(FRONT,T0,0),(BACK,rear[5],1)]:
        n = round((np.median(curve.t)-origin)/PERIOD)
        c = origin + n*PERIOD
        edges = design(n, rear)[j]
        if names == FRONT and omit_pulse:
            names, edges = ('early',), edges[1:]
        if names == FRONT and omit_early:
            names, edges = ('pulse',), edges[:1]
        model = fit(curve,c,edges,half,degree,True)
        if model is None:
            continue
        cal = calibrate(curve,edges,rear[5],half,degree)
        for i,name in enumerate(names):
            center = c+edges[i].mean()
            val = model.v[i]-cal.bias[i]*model.norm[i]
            err = cal.scale[i]*model.norm[i]
            row = dict(event=name, product=curve.product, sector=curve.s, cycle=n,
                       btjd=center, duration_h=24*np.ptp(edges[i]),
                       phase=0. if name=='pulse' else ((center-T0)/PERIOD)%1,
                       coverage=min(1.,model.coverage[i]),
                       ppm=val, error=err, z=val/err, controls=len(cal.models),
                       raw_ppm=model.v[i], bias_ppm=model.v[i]-val, samples=len(model.ii))
            yield SimpleNamespace(row=row,model=model,cal=cal,i=i,curve=curve)


def combine(y, e):
    w = e**-2
    err = np.sum(w,axis=0)**-.5
    return np.sum(w*y,axis=0)*err**2,err


def summarize(items, rng):
    rows = [q.row for q in items]
    assert len(set(q['cycle'] for q in rows)) == len(rows)
    y,e = [np.array([r[k] for r in rows]) for k in ('ppm','error')]
    avg,err = combine(y,e)
    noise = np.zeros(10000)
    for q,sigma in zip(items,e):
        noise += rng.choice(q.cal.noise[:,q.i],len(noise))*err/sigma
    sign = 1 if rows[0]['event']=='pulse' else -1
    worst = np.argmax(sign*y/e)
    keep = np.arange(len(y))!=worst
    less = dict(drop_sector='',drop_ppm='',drop_error='',drop_z='',loo_min='',loo_max='')
    if keep.any():
        m,b = combine(y[keep],e[keep])
        loo = [combine(np.delete(y,i),np.delete(e,i))[0] for i in range(len(y))]
        less = dict(drop_sector=rows[worst]['sector'],drop_ppm=m,drop_error=b,
                    drop_z=m/b,loo_min=min(loo),loo_max=max(loo))
    return dict(event=rows[0]['event'],product=rows[0]['product'],n=len(rows),
                sectors=' '.join(str(r['sector']) for r in rows), same_sign=int(sum(sign*y>0)),
                ppm=avg,error=err,z=avg/err,chi2=sum(((y-avg)/e)**2),
                control_tail=(1+sum(sign*noise>=sign*avg/err))/(1+len(noise)),**less)


def run(data, dest):
    dest.mkdir(exist_ok=True,parents=True)
    rear = data['rear'][48]
    assert rear[0]==0 and np.isclose(rear[3],PERIOD) and np.isclose(rear[4],T0)
    curves = {(k,s):load_curve(data,s,k) for k in PRODUCTS for s in data['sectors']
              if k.startswith('PRF') or f's{s}_{k}' in data}
    visits = []
    sets = defaultdict(list)
    rng = np.random.default_rng(SEED)
    for (k,s),lc in curves.items():
        for q in measure(lc,rear):
            visits.append(q.row)
            sets[k,q.row['event']].append(q)
    write(dest,'visits',visits)
    results = [summarize(items,rng) for items in sets.values()]
    write(dest,'contrasts',results)
    for row in results:
        if row['product'] in ['PRF4','PRF','QLP_corrected','TESS-SPOC_PDC']:
            print('%-14s %-6s %2d %4.0f +/- %3.0f   z %5.2f  drop %s %s' % (
                row['product'],row['event'],row['n'],row['ppm'],row['error'],row['z'],
                row['drop_sector'],round(row['drop_z'],2) if row['drop_z']!='' else '-'),flush=True)
    return curves,sets


if __name__=='__main__':
    run(inputs(),CAT)
