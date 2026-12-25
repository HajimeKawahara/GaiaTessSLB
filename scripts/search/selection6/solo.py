"""Local Gaia astrometry, RV and TESS image checks for a long-period single pulse.

Fit a common astrometric sky orbit but leave the projected photocentre
scale independent of the RV semi-amplitude. Invalid RV epochs have no
weight. Treat local least-squares differences as diagnostics only.
"""
import argparse

import numpy as np
from scipy.optimize import least_squares
from scripts.search.selection3_review import clean,write_table
from scripts.search.selection3_orbits import RSUN_AU
from scripts.pixels.tic52869343 import contrast,mad
from . import OUT,ROOT,load,dump,sha
from . import dynamics as dyn,rv
from .rv import fore,wrap
from .prf import calibrate,astrometry,measure
from .roster import BATCHES,records
from .prepare import mass


def fit(star,record,data,velocity):
    c=record['centers'][0]
    width=record['duration']
    p0=float(star['period_days'])
    dp=float(star['period_error_days'])
    radius=min(.25*p0,max(6*dp,.0005*p0))
    t,y,err,base,nccds=data
    tr,yr,sigma,strict=velocity
    nspec=len(tr)
    add=nspec>=9
    ci0=np.cos(np.radians(float(star['inclination_deg'])))
    low=np.array([p0-radius,-.65*p0,1.e-7,-8*np.pi,-.95])
    high=np.array([p0+radius,+.65*p0,.985,8*np.pi,.95])
    starts=[]
    for k in record['starts']:
        p,e,w,tp=(k[j] for j in ('p','e','omega','tp'))
        shift=wrap(tp+fore(p,e,w)-c,p)
        starts.append([p,shift,e,w,ci0])
    def model(q,report=False):
        p,dt,e,w,ci=q
        tc=c+dt
        tp=tc-fore(p,e,w)
        matrix=dyn.apparent(t,base,p,e,w,tp,ci)
        beta=np.linalg.lstsq(matrix/err[:,None],y/err,rcond=None)[0]
        al=(matrix@beta-y)/err
        residual=al
        k=gamma=None
        if add:
            curve=rv.rv((p,1.,e,w,tp,0.),tr)
            design=np.column_stack([curve,np.ones(len(tr))])
            k,gamma=np.linalg.lstsq(design/sigma[:,None],yr/sigma,rcond=None)[0]
            if k<0:
                k,gamma=0.,np.average(yr,weights=sigma**-2)
            r=(curve*k+gamma-yr)/sigma
            residual=np.r_[al,r]
        if not report:
            return residual
        axis=np.hypot(*beta[5:7])
        px=beta[4]
        r1=float(star['primary_radius_rsun'])
        m1=float(star['primary_mass_msun'])
        frac=(axis/px)**3/(p/365.25)**2 if px>0 else None
        values=dict(period=p,tc=tc,shift=dt,eccentricity=e,omega=w,cos_i=ci,
                    i_deg=np.degrees(np.arccos(ci)),tp=tp,K=k,gamma=gamma,
                    axis_mas=axis,parallax_mas=px,chi2=residual@residual,
                    al_chi2=al@al,rv_chi2=r@r if add else None,
                    photocentre_mass_function=frac)
        if frac and star['primary_scale']=='FLAME':
            m2=mass(frac,m1)
            a=((m1+m2)*(p/365.25)**2)**(1/3)
            los=a*(1-e*e)/(1+e*np.sin(w))
            b=abs(ci)*los/(r1*RSUN_AU)
            tau=p/np.pi*RSUN_AU*r1/a*np.sqrt(1-e*e)/(1+e*np.sin(w))
            point=3650.5*m2*los/r1**2
            values.update(dark_mass=m2,b=b,point_ppm=point,
                          central_width=tau,duration=tau*np.sqrt(max(0.,1.-b*b)))
            if add:
                values.update(rv_scales=dyn.scales(star,[p,k,e,w,tp,gamma],ci))
        return values
    result={}
    for kind in ('free','within','exact','central'):
        lower,upper=low.copy(),high.copy()
        if kind=='within':
            lower[1],upper[1]=-.5*width,.5*width
        keys={'free':[0,1,2,3,4],'within':[0,1,2,3,4],
              'exact':[0,2,3,4],'central':[0,2,3]}[kind]
        def expand(x):
            theta=np.zeros(5)
            theta[keys]=x
            return theta
        solutions=[]
        for seed in starts:
            initial=np.clip(seed,lower+1.e-9,upper-1.e-9)
            f=least_squares(lambda x:model(expand(x)),initial[keys],
                            bounds=(lower[keys],upper[keys]),x_scale='jac',max_nfev=600)
            solutions.append(f)
        best=min(solutions,key=lambda s:s.cost)
        solution=expand(best.x)
        starts.append(solution)
        z=model(solution,True)
        z['converged']=best.success
        cov=np.linalg.pinv(best.jac.T@best.jac,hermitian=True)
        z['p_error']=np.sqrt(max(0.,cov[0,0]))
        if 1 in keys:
            z['tc_error']=np.sqrt(max(0.,cov[1,1]))
            z['period_time_covariance']=cov[:2,:2].tolist()
        result[kind]=z
    for r in result.values():
        r['delta']=r['chi2']-result['free']['chi2']
    return dict(transits=len(t),ccds=nccds,valid_rv=nspec,used_rv=add,rv_status_zero=int(sum(strict)),
                free_dof=len(t)-12+(len(tr)-2 if add else 0),fits=result)


def native(a):
    """Fit the same fixed template with and without residual pointing terms."""
    a.t,a.y=a.raw
    a.lcs={k:(a.y-a.ref)@a.op[k][0]*a.units for k in ('prf','plain')}
    return a


def off_phase(a,w,c,p):
    half=max(1.5,2.5*w)
    visits=measure(a,c,p,w,half)
    out=[]
    for tc in np.arange(a.t[0],a.t[-1],max(w/10,a.cad)):
        d,_=contrast(a.t,tc,a.cad,w,half)
        if d is None:
            continue
        f=d.w@a.lcs['prf'][d.sl]
        error=d.norm*a.std['prf']
        out.append(dict(sector=a.s,epoch=tc,height=f,error=error,score=f/error,
                        cycle=int(round((tc-c)/p)),offset=wrap(tc-c,p)))
    return visits,out



def deblend(a,c,w,p,rows):
    """Separate target and neighboring profiles in a single difference image."""
    half=max(1.5,2.5*w)
    m,_=contrast(a.t,c,a.cad,w,half)
    event=m.w@(a.y[m.sl]-a.ref)*a.units
    refs=[]
    for tc in np.arange(a.t[0],a.t[-1],max(.04,w/5)):
        if abs(wrap(tc-c,p/2))<min(.2*p,half+w/2):
            continue
        r,_=contrast(a.t,tc,a.cad,w,half)
        if r is not None:
            refs.append(r.w@(a.y[r.sl]-a.ref)*a.units*m.norm/r.norm)
    controls=np.asarray(refs)
    stars=[j for j,r in enumerate(rows) if float(r['separation_deg'])*3600<=64.]
    candidates=np.array([a.model(a.xyz[j]) for j in stars])
    assert stars[0]==0 and np.allclose(candidates[0],a.prf)
    proj=a.proj['prf']
    fit=candidates@proj.T
    norms=np.linalg.norm(fit,axis=1)
    if len(stars)==1:
        return dict(controls=len(refs),others=[])
    # A target-only mock with the fitted positive amplitude on each real image
    # contrast. All sky positions share each control. The controls overlap.
    vec=fit@proj/norms[:,None]
    std=mad(controls@vec[0])
    scores=vec@event/std
    amp=max(0.,event@vec[0]/norms[0])
    null=(controls+amp*a.prf)@vec.T/std
    excess=max(scores)-scores[0]
    others=[]
    for j in range(1,len(stars)):
        pair=fit[[0,j]].T
        op=np.linalg.pinv(pair)@proj
        tested=op@event
        sample=controls@op.T
        errors=[mad(u) for u in sample.T]
        if min(errors)<=0:
            continue
        shift=scores[j]-scores[0]
        d=(a.xyz[stars[j]]-a.xy)@a.sky.T
        others.append(dict(source_id=rows[stars[j]]['source_id'],east=d[0],north=d[1],
                     arcsec=np.linalg.norm(d),relative_score=shift,
                     injection_ge=int(sum(null[:,j]-null[:,0]>=shift)),
                     condition=np.linalg.cond(pair),target_ppm=tested[0],target_error=errors[0],
                     other_ppm=tested[1],other_error=errors[1]))
    return dict(controls=len(controls),excess=excess,
                any_neighbor_ge=sum(null.max(axis=1)-null[:,0]>=excess),others=others)


def image_checks(dest,record,base,catalogue,series):
    sid=record['source_id']
    folder=base/'imaging'/sid
    members=sorted(records(folder/'field.csv'),key=lambda x:x['source_id']!=sid)
    assert members[0]['source_id']==sid and sha(folder/'field.csv')==load(folder/'field.json')['sha256']
    c,p,w=record['centers'][0],record['period'],record['duration']
    sector=series['sector']
    a=[]
    tests=[]
    grid=[]
    fail={}
    for path in sorted(folder.glob('s????.json')):
        try:
            b=native(calibrate(path,members,c,p,w))
            result,rows=off_phase(b,w,c,p)
            tests.extend(result)
            grid.extend(rows)
            a.append(b)
        except (ValueError,AssertionError,np.linalg.LinAlgError) as exc:
            fail[path.stem]=repr(exc)
    row=next(r for r in tests if r['sector']==sector and r['used'] and r['cycle']==0)
    center=next(b for b in a if b.s==sector)
    where=astrometry([center],[row],members,[int(sid),sector,35],trials=2000)
    separation=deblend(center,c,w,p,members)
    out=dict(position=where,deblend=separation,problems=fail,calibrations=[b.cal for b in a],
             fits=[{k:v for k,v in r.items() if k!='_delta'} for r in tests])
    out['alternative']=[]
    for factor,degree in [(1.8,2),(2.5,2),(3.5,2),(2.5,1)]:
        half=max(.7,factor*w)
        r=measure(center,c,p,w,half,degree)
        r=[x for x in r if x['cycle']==0 and x['used']]
        if r:
            x=r[0]
            out['alternative'].append(dict(half=half,order=degree,prf=x['prf'],
                      error=x['prf_error'],snr=x['prf']/x['prf_error']))
    ref=series['recurrence']
    periods={'release':p}
    if ref.get('prediction_period'):
        periods['best_other_in_survey']=ref['prediction_period']
    for k in ('free','exact'):
        periods[k]=catalogue['fits'][k]['period']
    anchors=[]
    for label,period in periods.items():
        for b in a:
            n=int(round((np.median(b.t)-c)/period))
            if n==0:
                continue
            tc=c+n*period
            m,count=contrast(b.t,tc,b.cad,w,max(1.5,2.5*w))
            if m is None:
                continue
            h=m.w@b.lcs['prf'][m.sl]
            err=b.std['prf']*m.norm
            anchors.append(dict(period_choice=label,p=period,n=n,epoch=tc,sector=b.s,prf=h,error=err,snr=h/err))
    out.update(other_cycles=anchors)
    # A period contrast on all *other* image windows. Preserve hits and misses.
    err=float(series['period_error_days'])
    checks=[]
    for period in np.linspace(max(.5*p,p-3*err),min(1.5*p,p+3*err),1201):
        heights=[]
        for b in a:
            n=int(round((np.median(b.t)-c)/period))
            if n==0:
                continue
            m,_=contrast(b.t,c+n*period,b.cad,w,max(1.5,2.5*w))
            if m is None:
                continue
            heights.append((m.w@b.lcs['prf'][m.sl],b.std['prf']*m.norm))
        rec=dict(period=period,covered=len(heights))
        if heights:
            x,y=np.array(heights).T
            f=np.average(x,weights=y**-2)
            e=np.sum(y**-2)**-.5
            rec.update(prf=f,error=e,snr=f/e)
        checks.append(rec)
    valid=[r for r in checks if r['covered']]
    if valid:
        out.update(tested=len(valid),largest=max(valid,key=lambda r:r['snr']),
                   smallest=min(valid,key=lambda r:r['snr']))
    dest.mkdir(exist_ok=True,parents=True)
    write_table(dest/'grid.csv',clean(grid))
    write_table(dest/'other_periods.csv',clean(checks))
    write_table(dest/'neighbors.csv',clean(where['field']))
    return out


def run(key,part,smoke):
    base=BATCHES[part]
    raw=load(base/'velocity/events'/(key+'.json'))
    sid=raw['source_id']
    record=raw['fit']
    star=load(base/'targets'/(sid+'.json'))['match']
    assert star['primary_scale']=='FLAME'
    e=next(x for x in load(base/'screen/targets'/(sid+'.json'))['events'] if x['event_id']==key)
    rec=next(x['stats'] for x in load(OUT/'recurrence/targets'/(sid+'.json'))['checks']
             if x['stats']['event_id']==key)
    dyn.FOLDER=rv.FOLDER=base/'followup'
    velocity=rv.read_velocity(sid)
    ast=dyn.astrometric_epochs(sid)
    z=fit(star,record,ast,velocity)
    print(sid,'epoch data',z['transits'],z['valid_rv'])
    for name,r in z['fits'].items():
        print(name,*(round(r[k],5) for k in ['delta','period','p_error','shift','i_deg','dark_mass','duration','point_ppm']),flush=True)
    dest=OUT/('smoke/solo' if smoke else 'solo')/key
    info=dict(recurrence=rec,period_error_days=star['period_error_days'],sector=e['sector'])
    b=image_checks(dest,record,base,z,info)
    print(b['problems'],{k:v for k,v in b['position'].items() if k!='field'})
    print('Other cycles',b['other_cycles'])
    dump(dest/'result.json',clean(dict(source_id=sid,tic_id=star['tic_id'],event_id=key,gaia=z,images=b)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('events',nargs='+')
    cli.add_argument('--part',default='primary',choices=list(BATCHES))
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    for key in args.events:
        run(key,args.part,args.smoke)
