"""Compare the preselected and scanned timings with alternate reductions."""
import csv
from collections import defaultdict
from copy import copy

import numpy as np

from measure import (CAT, T0, PERIOD, SEED, inputs, run, fit, measure, calibrate,
                     combine, write, mad, summarize)
from diagnostics import pixel_fit


def alternatives(a, lc):
    aux = a[f's{lc.s}_aux'].astype(float)
    strict = copy(lc)
    strict.ok = lc.ok & (aux[:,0]==1.)
    strict.product = 'PRF4_strict'
    yield strict
    # This check uses field pointing and total SAP background. Do not use
    # flux-weighted target centroids as nuisance predictors of its light.
    inst = copy(lc)
    inst.ok = lc.ok & np.all(np.isfinite(aux[:,1:4]),axis=1)
    aux = aux[:,1:4] - np.nanmedian(aux[:,1:4],axis=0)
    inst.pc = np.column_stack((lc.pc,aux))
    inst.product = 'PRF4_instrument'
    yield inst


def selected(lc,ref,origin,hours):
    c = origin + np.rint((np.median(lc.t)-origin)/PERIOD)*PERIOD
    edges = np.array([[-hours/48,hours/48]])
    m = fit(lc,c,edges,detail=True)
    if m is None:
        return
    cal = calibrate(lc,edges,ref[5],1.,1)
    return c,m.v[0]-m.norm[0]*cal.bias[0],m.norm[0]*cal.scale[0]


def housekeeping(a,lc,c,h):
    b = a[f's{lc.s}_aux'].astype(float)
    dt = abs(lc.t-c)*24
    inside = dt<h/2
    side = (dt>h/2+1.) & (dt<=18)
    assert inside.sum()>0 and side.sum()>0
    delta = np.nanmedian(b[inside,1:],axis=0)-np.nanmedian(b[side,1:],axis=0)
    local = np.array([mad(x[np.isfinite(x)]) for x in b[side,1:].T])
    return dict(quality_fraction=np.average(b[inside,0],weights=lc.cad[inside]),
                bkg_diff_eps=delta[0],bkg_mad=local[0],
                pos1_diff_pix=delta[1],pos2_diff_pix=delta[2],pos1_mad=local[1],pos2_mad=local[2],
                mom1_diff_pix=delta[3],mom2_diff_pix=delta[4])


def main():
    data=inputs()
    ref=data['rear'][48]
    curves,sets=run(data,CAT)
    rng=np.random.default_rng(SEED+3)
    visits=[]
    groups=defaultdict(list)
    diagnostics=[]
    with (CAT/'phase_tests.csv').open() as f:
        targets=[(float(r['phase']),float(r['width_h'])) for r in csv.DictReader(f)]
    for (key,s),lc in curves.items():
        if key=='PRF4':
            for code in ('pulse','early','rear'):
                for v in sets[key,code]:
                    if v.curve.s!=s:
                        continue
                    r=v.row
                    diagnostics.append(dict(event=code,sector=s,btjd=r['btjd'],
                                        **housekeeping(data,lc,r['btjd'],r['duration_h'])))
            for alt in alternatives(data,lc):
                for q in measure(alt,ref):
                    groups[alt.product,q.row['event']].append(q)
        if key in ('SPOC_SAP','SPOC_PDC'):
            continue
        for phi,h in targets:
            for curve in [lc,*(alternatives(data,lc) if key=='PRF4' else [])]:
                result=selected(curve,ref,T0+phi*PERIOD,h)
                if result is None:
                    continue
                c,y,e=result
                name='scan_'+str(int(h))+'h'
                visits.append(dict(event=name,phase=phi,product=curve.product,sector=s,
                                   btjd=c,ppm=y,error=e,z=y/e))
                if curve.product=='PRF4':
                    diagnostics.append(dict(event=name,sector=s,btjd=c,**housekeeping(data,lc,c,h)))
    write(CAT,'quality',diagnostics)
    write(CAT,'scan_visits',visits)
    write(CAT,'instrument', [summarize(v,rng) for v in groups.values()])
    write(CAT,'instrument_visits',[q.row for v in groups.values() for q in v])
    rows=[]
    for name,product in sorted({(v['event'],v['product']) for v in visits}):
        sub=[v for v in visits if (v['event'],v['product'])==(name,product)]
        y,e=(np.array([r[k] for r in sub]) for k in ('ppm','error'))
        avg,sigma=combine(y,e)
        bad=np.argmin(y/e)
        m,b=combine(np.delete(y,bad),np.delete(e,bad))
        rows.append(dict(event=name,product=product,phase=sub[0]['phase'],n=len(sub),
                         ppm=avg,error=sigma,z=avg/sigma,drop_sector=sub[bad]['sector'],
                         drop_ppm=m,drop_error=b))
    write(CAT,'scan_comparisons',rows)
    # Spatial sensitivity to omitting each sector, and to removing the PCs.
    spatial=[]
    for event in ('pulse','early','rear'):
        seq=sets['PRF4',event]
        for drop in seq:
            _,stats=pixel_fit(data,[v for v in seq if v is not drop],rng)
            spatial.extend(dict(test='omit',excluded=drop.curve.s,**r) for r in stats)
        for mode,subset in [('PRF',sets['PRF',event]),
                            ('instrument',groups['PRF4_instrument',event])]:
            _,stats=pixel_fit(data,subset,rng)
            spatial.extend(dict(test=mode,excluded='',**r) for r in stats)
    write(CAT,'location_checks',spatial)


if __name__=='__main__':
    main()
