"""Compare the clock and amplitude of additional recurring signals against Gaia data."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scripts.search.selection3_review import clean
from . import OUT,ROOT,load,dump,sha
from . import rv,dynamics,prf
from .solo import fit
from .rv import fore
from .prepare import mass
from .roster import BATCHES


def astrometric(star,record,al):
    """Fit the dark-orbit astrometric model at a fixed ephemeris, both nodes."""
    t,y,err,base,count=al
    c=record['centers'][0]
    p=record['period']
    out={}
    def fun(x,full=False):
        e,w,ci=x
        tp=c-fore(p,e,w)
        matrix=dynamics.apparent(t,base,p,e,w,tp,ci)
        beta=np.linalg.lstsq(matrix/err[:,None],y/err,rcond=None)[0]
        residual=(matrix@beta-y)/err
        if not full:
            return residual
        axis=np.hypot(*beta[-2:])
        px=beta[4]
        f=(axis/px)**3/(p/365.25)**2 if px>0 else None
        values=dict(p=p,c=c,e=e,omega=w,ci=ci,i_deg=np.degrees(np.arccos(ci)),tp=tp,
                    parallax_mas=px,axis_mas=axis,chi2=residual@residual)
        if f and star['primary_scale']=='FLAME':
            m1=float(star['primary_mass_msun'])
            m2=mass(f,m1)
            amp=(f*(1-ci*ci)**1.5/(1.036149e-7*p*(1-e*e)**1.5))**(1/3)
            values.update(dark_mass=m2,scales=dynamics.scales(star,[p,amp,e,w,tp,0],ci))
        return values
    for kind in ('exact','central'):
        lim=.95 if kind=='exact' else 1.e-8
        attempts=[]
        for s in record['starts']:
            for angle in [s['omega'],0,np.pi/2.,np.pi,1.5*np.pi]:
                x=[np.clip(s['e'],1.e-7,.98),angle,0]
                attempts.append(least_squares(fun,x,bounds=([1.e-8,-8*np.pi,-lim],[.985,8*np.pi,lim]),
                                  max_nfev=400,x_scale='jac'))
        best=min(attempts,key=lambda x:x.cost)
        out[kind]=dict(**fun(best.x,True),converged=best.success)
    return out


def run(key,part,smoke):
    base=BATCHES[part]
    raw=load(base/'velocity/events'/(key+'.json'))
    sid=raw['source_id']
    r=load(base/'targets'/(sid+'.json'))
    t=r['match']
    assert t['primary_scale']=='FLAME' and raw['outcome'] in ('measured','sparse')
    dyn=base/'followup'
    dynamics.OUT=base
    dynamics.FOLDER=rv.FOLDER=dyn
    e=next(u for u in load(base/'screen/targets'/(sid+'.json'))['events'] if u['event_id']==key)
    record=raw['fit']
    assert len(record['centers'])>=1
    data=dynamics.astrometric_epochs(sid)
    vel=rv.read_velocity(sid)
    full=len(vel[0])>=9 and len(record['centers'])>=2
    result=dict(source_id=sid,tic_id=e['tic_id'],event_id=key,valid_rv=len(vel[0]),
                al_transits=len(data[0]),joint_fit=full)
    if full:
        result['joint']=dynamics.check(key)
    else:
        # Ignore sparse or invalid velocities in this timing comparison.
        diagnostic=fit(t,record,data,tuple(a[:0] for a in vel))
        check=astrometric(t,record,data)
        for k,u in check.items():
            u['delta']=u['chi2']-diagnostic['fits']['free']['chi2']
        result.update(free=diagnostic['fits']['free'],fixed_clock=check)
        print(sid,len(vel[0]),'astrometry',result['free']['period'],
              check['exact']['delta'],check['central']['delta'],flush=True)
    width=e['duration_days'] if e['cycles'] else e['expected_duration_days']
    result.update(prf_duration=width)
    output=base/('smoke/extra' if smoke else 'extra_check')
    prf.FIELDS=base/'imaging'
    if smoke:
        # Read the original detection from an isolated copy for the preflight.
        path=base/'screen/targets'/(sid+'.json')
        dump(output/'screen/targets'/path.name,load(path))
    prf.assess(sid,key,output if smoke else base,width)
    dump(output/(key+'.json'),clean(result))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('events',nargs='+')
    cli.add_argument('--part',default='primary',choices=list(BATCHES))
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    for key in args.events:
        run(key,args.part,args.smoke)
