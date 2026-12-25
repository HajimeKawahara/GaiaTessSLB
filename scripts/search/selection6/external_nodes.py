"""Check the scale and node of the sampled reflex velocities on repeated spectra.

For the sources without a final Gaia NSS orbit and the controls use repeated
observations within a single survey. Include all associated LRS, MRS and
APOGEE observations in the small review panel, with their warning flags.
Require clean visits for the larger GALAH inventory. Compare against the
unselected correlated OpenOrbit draws, the positive-lens subset and the
individual exact signed clocks. Use the photocentre as the primary orbit.
If the companion emits light, or Gaia measures a subsystem, this assumption
can fail. Each pair is one diagnostic and a visit can occur in many pairs.
The percentiles describe sampled orbits, not measured velocity errors.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from unittest.mock import patch
import math

import numpy as np
from astropy.time import Time
from scripts.search.selection4_epoch import rv
from . import OUT,CAT,dump,sha,orbits
from . import draw_injections as di,dense_grid as dg,wd_grid
from .catalog import write
from .census import source
from .external_times import group

AU=149597870.7/86400.


def collect(pins):
    by=defaultdict(list)
    for name in ('external_times.csv','external_galah.csv.gz'):
        for r in source(CAT/name,pins):
            if r['associated']!='True' or not (r['control_tic'] or r['no_nss_solution']=='True'):
                continue
            if r['survey']=='GALAH' and r['clean']!='True':
                continue
            by[r['source_id'],r['survey']].append(r)
    pairs=defaultdict(list)
    for (sid,survey),v in by.items():
        for a,b in combinations(sorted(v,key=lambda q:(float(q['btjd']),q['visit'])),2):
            pairs[sid].append((a,b))
    return pairs


def generate(record,star,kind,batch):
    # Grab the same physical inputs as the tested sky-plane predictions.
    # Preserve the original source-specific random stream, acceptance
    # mask, order of the two node branches and adaptive batch number.
    saved={}
    nominal=orbits.conjunction
    root=orbits.mass_root
    def capture(p,e,inc,omega,tp,semimajor,radius,reference,branch):
        if not branch:
            saved.update(p=p,e=e,inc=inc,w=omega,tp=tp,axis=semimajor,ref=reference)
        return nominal(p,e,inc,omega,tp,semimajor,radius,reference,branch)
    def primary(f,m):
        saved['m1']=m
        return root(f,m)
    if kind=='draw':
        rng=np
        n=orbits.DRAWS
    else:
        rng=wd_grid.RandomStream(batch) if batch else dg.LargerDraws()
        n=dg.DRAWS
    with patch.multiple(orbits,np=rng,conjunction=capture,mass_root=primary):
        z=orbits.sample(record,star,n)
    m=len(saved['p'])
    p=z['period'][:m]
    m2=z['m2'][:m]
    e=saved['e']
    scale=saved['axis']*m2/(saved['m1']+m2)
    k=2.*np.pi*AU*scale*np.sin(np.deg2rad(saved['inc']))/(p*np.sqrt(1.-e**2))
    date=Time(saved['ref']+saved['tp'],format='jd',scale='tcb').tdb.jd-2457000.
    assert np.all(z['branch'][:m]==0) and np.all(z['branch'][m:]==1)
    assert np.all(z['period'][:m]==z['period'][m:])
    return z,[p,k,e,np.deg2rad(saved['w']),date,np.zeros(m)]


def predict(elements,r):
    v=rv(elements,float(r['btjd']))
    assert np.all(np.isfinite(v))
    return np.r_[v,-v]


def summary(row,values,filter_name):
    if not len(values):
        return dict(row,subset=filter_name,n=0)
    lo,med,hi=np.quantile(values,[.025,.5,.975])
    a,b,c=np.quantile(np.abs(values),[.025,.5,.975])
    return dict(row,subset=filter_name,n=len(values),q025=lo,q500=med,q975=hi,
                abs025=a,abs500=b,abs975=c,below_observed_abs=int((np.abs(values)<abs(row['observed'])).sum()))


def exact(q,z,theta,row,a,b):
    draw=int(q['draw'])
    i=draw%len(theta[0])
    p,k,e,w,tp,_=[x[i] for x in theta]
    assert int(q['branch'])==int(z['branch'][draw])
    w+=np.pi*z['branch'][draw]
    assert z['usable'][draw] and abs(p-float(q['period_days']))<1.e-9
    assert abs(z['t0'][draw]-float(q['center_btjd']))<1.e-8
    assert abs(z['m2'][draw]-float(q['m2']))<1.e-8
    def values(v):
        t=np.r_[float(v['btjd']),np.linspace(float(v['earliest']),float(v['latest']),101),
                float(v['alternate'])]
        return rv([p,k,e,w,tp,0.],t)
    left,right=values(a),values(b)
    dv=right[0]-left[0]
    return dict(row,test_id=q['test_id'],grid=q['grid'],model=q['model'],sign=q['sign'],primary=q['primary'],
                draw=draw,batch=q.get('batch',''),branch=q['branch'],period=p,semi=k,e=e,omega=w,tp=tp,
                mass=q['m2'],center=q['center_btjd'],z=q['z'],predicted=dv,
                minimum=right.min()-left.max(),maximum=right.max()-left.min(),residual=row['observed']-dv)


def run(smoke):
    pins={}
    pairs=collect(pins)
    stars=[r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in pairs]
    assert len(stars)==len(pairs) and all(q['primary_scale']=='FLAME' for q in stars)
    review=defaultdict(lambda:defaultdict(list))
    for name in ('pulse_panel','wd_clocks'):
        for r in source(CAT/(name+'.csv'),pins):
            batch=int(r.get('batch') or 0)
            review[r['source_id']][r['grid'] if batch else 'draw' if r['grid']=='draw' else 'dense',batch].append(r)
    shifts={q['source_id']:q for q in source(CAT/'external_lrs.csv',pins)}
    catalog,stellar=di.star_inputs(pins,stars)
    stats=[]
    tests=[]
    for s in stars:
        sid=s['source_id']
        for mode,batch in sorted({('dense',0),*review[sid]}):
            z,theta=generate(catalog[sid],stellar[sid],mode,batch)
            for a,b in pairs[sid]:
                info={k:s[k] for k in ('source_id','tic_id','control_tic','no_nss_solution','flag_bits')}
                info.update(survey=a['survey'],first=a['visit'],second=b['visit'],
                            clean=a['clean']==b['clean']=='True',days=float(b['btjd'])-float(a['btjd']),
                            observed=float(b['velocity'])-float(a['velocity']),
                            error=math.hypot(float(b['error']),float(a['error'])))
                if a['survey']=='LAMOST LRS':
                    info['ccf']=shifts[sid]['shift']
                if mode=='dense':
                    dv=predict(theta,b)-predict(theta,a)
                    for label,mask in [('all',slice(None)),('crossing',z['usable']),
                                       ('white_dwarf',z['usable_wd']),('point_lens',z['usable_nsbh'])]:
                        stats.append(summary(info,dv[mask],label))
                for q in review[sid][mode,batch]:
                    tests.append(exact(q,z,theta,info,a,b))
        print('Checked',s['tic_id'],len(pairs[sid]),len(stats),len(tests),flush=True)
    root=(OUT/'smoke' if smoke else OUT)/'external_nodes'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,records in [('external_nodes.csv',stats),('external_samples.csv',tests)]:
        path=(root if smoke else CAT)/name
        write(path,records)
        files[name]=sha(path)
    counts=dict(stars=len(stars),pairs=len(stats)//4,clean_pairs=sum(r['clean'] for r in stats)//4,
                no_nss=sum(q['no_nss_solution']=='True' for q in stars),
                tests=len(tests),clocks=len({r['test_id'] for r in tests}))
    dump(root/'checks.json',dict(inputs=pins,summary=counts,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
