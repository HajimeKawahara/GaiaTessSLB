"""Profile timings and compare signed difference images with the Gaia positions."""
from collections import defaultdict

import numpy as np

from measure import (inputs, run, measure, summarize, calibrate, design,
                     fit, write, combine, mad, CAT, T0, PERIOD, SEED, META)

NNULL = 4096


def pixel_fit(a, visits, rng):
    """Joint score on a common east/north grid, respecting the camera rotations.

    Regress the identical temporal contrast in every pixel. Project a sloping
    sky and both image gradients out of both data and response. Normalize
    by measured off-time scatter along the target PRF. The simultaneous
    three-source fit uses signed, unconstrained amplitudes in target units.
    """
    name = visits[0].row['event']
    sign = 1 if name=='pulse' else -1
    grid = a['grid']
    b = np.zeros(3+len(grid))
    power = np.zeros_like(b)
    gram = np.zeros((3,3))
    control = np.zeros((NNULL,3))
    for q in visits:
        lc,i = q.curve,q.i
        v = lc.prf @ lc.proj.T
        v0 = v[0]@v[0]
        diffs = np.array([(r.W[i]@lc.pixels[r.ii]) / r.norm[i]
                          for r in [q.model,*q.cal.models]])
        norm = q.model.norm[i]
        projected = diffs @ lc.proj.T
        scale = q.row['error']
        # Subtract the off-window median for each trial location.
        response = projected @ v.T / v0
        response -= np.median(response[1:],axis=0)
        scores = response * norm / scale**2
        b += scores[0]
        power += np.sum(v*v,axis=1)/v0/scale**2
        gram += v[:3]@v[:3].T/v0/scale**2
        control += scores[rng.integers(1,len(scores),size=NNULL),:3]
    z = b / np.sqrt(power)
    amplitudes = b/power
    assert np.isclose(amplitudes[0], combine(*[np.array([r.row[k] for r in visits])
                                              for k in ('ppm','error')])[0],atol=1e-6)
    mid = np.flatnonzero(np.all(grid==0,axis=1))[0]
    assert np.isclose(z[0],z[3+mid],atol=1e-5)
    best = (sign*z[3:]).argmax()
    result = [dict(event=name,east_arcsec=x,north_arcsec=y,ppm=m,score=h)
              for (x,y),m,h in zip(grid,amplitudes[3:],z[3:])]
    cov = np.linalg.inv(gram)
    joint = cov @ b[:3]
    joint_noise = control @ cov
    scatter = np.maximum(np.sqrt(np.diag(cov)),mad(joint_noise,axis=0))
    stats = []
    for j,star in enumerate(META['stars']):
        corr = gram[0,j]/np.sqrt(gram[0,0]*gram[j,j])
        stats.append(dict(event=name,n=len(visits),member=j,gaia_dr4_source_id=star['source_id'],
                          separation_arcsec=float(star['separation_deg'])*3600,
                          isolated_ppm=amplitudes[j],isolated_error=power[j]**-.5,
                          score=z[j],correlation=corr,joint_ppm=joint[j],joint_error=scatter[j],
                          best_east_arcsec=grid[best,0],best_north_arcsec=grid[best,1],
                          best_score=z[3+best]))
    return result,stats


def profiles(a, curves):
    # Use all profiles passing the original Gaia cost cut. No fit is
    # selected from this scan to replace the original pulse ephemeris.
    for k in ('PRF4','PRF','QLP_corrected','TESS-SPOC_PDC'):
        for r in a['rear']:
            if r[1] > 9:
                continue
            rows = []
            for (product,s),lc in curves.items():
                if k!=product:
                    continue
                n = round((np.median(lc.t)-r[5])/PERIOD)
                time = r[5]+PERIOD*n
                edges = design(n,r)[1]
                m = fit(lc,time,edges,detail=True)
                if m is None:
                    continue
                # At most a few seconds of duration change across this grid.
                cal = calibrate(lc,edges,a['rear'][48,5],1.,1)
                rows.append((s,m.v[0]-m.norm[0]*cal.bias[0],m.norm[0]*cal.scale[0]))
            if not rows:
                continue
            s,y,e = np.array(rows).T
            val,err = combine(y,e)
            yield dict(product=k,index=int(r[0]),delta_chi2=r[1],phase=r[2],
                       shift_h=(r[5]-a['rear'][48,5])*24,n=len(s),
                       sectors=' '.join(map(str,s.astype(int))),ppm=val,error=err,
                       z=val/err,delta_chi2_200=((val+200.)**2-val**2)/err**2)


def sensitivity(a,curves,rng):
    for k in ('PRF4','TESS-SPOC_PDC','QLP_corrected'):
        for label,kw in [('short',dict(half=.75)),('long',dict(half=1.4)),
                         ('quadratic',dict(degree=2)),('no_pulse',dict(omit_pulse=True)),
                         ('no_early',dict(omit_early=True))]:
            groups=defaultdict(list)
            for (product,s),lc in curves.items():
                if k!=product:
                    continue
                for q in measure(lc,a['rear'][48],**kw):
                    if label.startswith('no_') and q.row['event']=='rear':
                        continue
                    groups[q.row['event']].append(q)
            for v in groups.values():
                yield dict(test=label,**summarize(v,rng))


def phase_scan(curves, rear, rng):
    # Same test duration and weights throughout each orbit. Random circular
    # sector shifts preserve gaps, trends and correlations inside a sector.
    num = round(48*PERIOD)
    phase = np.arange(num)/num
    scans,tests = [],[]
    for k in ('PRF4','TESS-SPOC_PDC','QLP_corrected'):
        for hours in (4.,7.):
            edges=np.array([[-hours/48,hours/48]])
            cols=[]
            for (product,s),lc in curves.items():
                if k!=product:
                    continue
                cal=calibrate(lc,edges,rear[5],1.,1)
                t=phase*PERIOD+T0
                t+=np.rint((np.median(lc.t)-t)/PERIOD)*PERIOD
                values=np.zeros((num,2))
                for i in np.flatnonzero((t>=lc.t[0])&(t<=lc.t[-1])):
                    r=fit(lc,t[i],edges)
                    if r is None:
                        continue
                    v,n=r
                    phi=v[0]-cal.bias[0]*n[0]
                    w=(cal.scale[0]*n[0])**-2
                    values[i]=phi*w,w
                cols.append(values)
            def scores(totals,counts):
                nume,den=totals[...,0],totals[...,1]
                return np.where(counts>=5,nume/np.sqrt(den.clip(min=1e-12)),np.inf)
            values=np.stack(cols)
            counts=(values[:,:,1]>0).sum(axis=0)
            sums=values.sum(axis=0)
            score=scores(sums,counts)
            best=np.argmin(score)
            for i in np.flatnonzero(counts>=5):
                scans.append(dict(product=k,width_h=hours,phase=phase[i],n=counts[i],
                                  ppm=sums[i,0]/sums[i,1],error=sums[i,1]**-.5,z=score[i]))
            # Use only the pixel fit for the empirical extrema comparison.
            if k!='PRF4':
                continue
            trials=[]
            for _ in range(NNULL//64):
                sums0=np.zeros((64,num,2))
                n0=np.zeros((64,num),int)
                for item in cols:
                    idx=(np.arange(num)[None,:]+rng.integers(num,size=(64,1)))%num
                    v=item[idx]
                    sums0+=v
                    n0+=v[:,:,1]>0
                trials.extend(scores(sums0,n0).min(axis=1))
            tests.append(dict(product=k,width_h=hours,n_grid=num,n_tested=sum(counts>=5),
                              phase=phase[best],n=counts[best],ppm=sums[best,0]/sums[best,1],
                              error=sums[best,1]**-.5,z=score[best],rotations=len(trials),
                              rotation_tail=(1+sum(trials<=score[best]))/(len(trials)+1)))
    return scans,tests


def recovery(qs, rng):
    # Insert a target-only -200 ppm box in off-event difference windows.
    # Noise weights, cadence masks and orthogonal PCs are held fixed.
    signed=[]
    err=[]
    for q in qs:
        lc=q.curve
        prf=lc.prf[0]
        response=lc.proj@prf
        op=(response@lc.proj)/(response@response)
        v=[]
        for m in q.cal.models:
            injected=lc.pixels[m.ii]-200.*m.signals[:,0,None]*prf
            value=m.W[0]@(injected@op)
            assert np.isclose(value-m.v[0],-200.,atol=1e-6)
            v.append((value+200.)/m.norm[0]-q.cal.bias[0])
        # Express each null draw on the actual event's coverage and leverage.
        signed.append(rng.choice(v,NNULL)*q.model.norm[0]-200.)
        err.append(q.row['error'])
    z,e=combine(np.array(signed),np.array(err)[:,None])
    actual=combine(np.array([q.row['ppm'] for q in qs]),np.array(err))[0]
    return dict(n=len(qs),trials=len(z),injection=-200.,median=np.median(z),
                p16=np.percentile(z,16),p84=np.percentile(z,84),
                frac_below_minus3=sum(z/e<-3)/len(z),
                tail_at_observed=(1+sum(z>=actual))/(len(z)+1))


def main():
    a=inputs()
    curves,sets=run(a,CAT)
    rng=np.random.default_rng(SEED+1)
    maps,stats=[],[]
    for name in ['pulse','early','rear']:
        cells,points=pixel_fit(a,sets['PRF4',name],rng)
        maps.extend(cells)
        stats.extend(points)
    write(CAT,'maps',maps)
    write(CAT,'locations',stats)
    write(CAT,'injection',[recovery(sets['PRF4','rear'],rng)])
    write(CAT,'sensitivity',sensitivity(a,curves,rng))
    print('Profiling eclipse times',flush=True)
    write(CAT,'rear_profile',profiles(a,curves))
    print('Full orbit scan',flush=True)
    scans,tests=phase_scan(curves,a['rear'][48],rng)
    write(CAT,'phase_scan',scans)
    write(CAT,'phase_tests',tests)
    print('Done',flush=True)


if __name__=='__main__':
    main()
