"""Use Gaia epoch radial velocities to test the *foreground* ephemeris of a trigger.

Local, multi-start checks with official validity masks and formal epoch errors.
The comparison is descriptive. It does not include jitter, the photometric
likelihood, the astrometric likelihood or the look-elsewhere effect.
"""
import csv

import numpy as np
from scipy.optimize import least_squares
from astropy.time import Time
from astropy.io import fits

from scripts.search.selection4_epoch import rv, fore
from scripts.search.selection3_review import clean
from . import FITS, OUT, load, sha
from .orbits import REF, TCB_RATE

BT = Time(REF,format='jd',scale='tcb').tdb.jd-2457000.
FOLDER = OUT/'followup'


def retrieve(sid):
    """One worker process per request. Never combine two source IDs in one folder."""
    from scripts.fitting import fetch_candidate_epochs as get
    get.SID = sid
    get.OUT = get.RAWOUT = FOLDER/sid
    get.OUT.mkdir(exist_ok=True,parents=True)
    req = get.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')
    assert req['source_id'] == sid
    if req['complete']:
        return dict(source_id=sid,valid_csv=True,sha256=req['sha256'],rows=req['rows'])
    return dict(source_id=sid,valid_csv=False,message=req.get('error','empty response'),
                status=req.get('response',{}).get('http_status'))


def read_velocity(sid):
    parent=FOLDER/sid
    record=load(parent/'epoch_rv.request.json')
    path=parent/'epoch_rv.csv'
    assert record['complete'] and record['source_id']==sid and sha(path)==record['sha256']
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    assert {r['source_id'] for r in rows}=={sid}
    assert len({r['transit_id'] for r in rows})==len(rows)==record['rows']
    cols=('obs_time_rv','radial_velocity','radial_velocity_error')
    mask=[r for r in rows if r['rv_validity_flag'].lower()=='true' and r['rv_invalid_reason']=='0'
          and all(r[k] and np.isfinite(float(r[k])) for k in cols) and float(r[cols[-1]])>0]
    t,y,err=[np.asarray([float(r[k]) for r in mask]) for k in cols]
    t=Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000. if len(t) else t
    status=np.asarray([int(r['outlier_status'] or 0)==0 for r in mask],bool)
    return t,y,err,status


def spectroscopic(rows):
    for r in rows:
        if r['solution_type'] in {'AstroSpectroSB1','SB1','SB1C','AstroSpectroSB2','SB2','SB2C'} and all(
                r[k] for k in ('period','t_periastron','arg_periastron','semi_amplitude_primary','eccentricity')):
            yield dict(kind=r['solution_type'],p=float(r['period'])*TCB_RATE,
                       dp=float(r['period_error'] or 0)*TCB_RATE,e=float(r['eccentricity']),
                       omega=np.deg2rad(float(r['arg_periastron'])),tp=BT+float(r['t_periastron'])*TCB_RATE,
                       K=float(r['semi_amplitude_primary']))


def starts(t,rows):
    p=float(t['period_days'])
    with fits.open(FITS) as source:
        row=source[1].data.view(np.recarray)[int(t['row_index'])]
        assert str(row['source_id'])==t['source_id']
        omega=np.deg2rad(float(row['arg_periastron_deg']))
        tp=BT+float(row['t_periastron_days'])*TCB_RATE
    out=[z for z in spectroscopic(rows) if abs(z['p']/p-1)<.04]
    for j in range(2):
        out.append(dict(kind='OpenOrbit.'+str(j),p=p,dp=float(t['period_error_days']),
                        e=float(t['eccentricity']),omega=omega+j*np.pi,tp=tp,K=None))
    return out


def wrap(x,p):
    return (x+p/2)%p-p/2


def epoch_fit(data,initial,centers,period,width):
    t,y,err=data
    n=len(t)
    if n<9:
        return dict(n=n)
    lo,hi=np.min(centers),np.max(centers)
    cycles=int(np.rint((hi-lo)/period))
    pivot=np.median(t)
    nominal=initial[-1]['p']
    radius=min(.08*nominal,max(5*initial[-1]['dp'],1.3*abs(period-nominal),.0002*nominal))
    lower,upper=nominal-radius,nominal+radius
    center=np.median(y)
    half_range=max(.3,.5*np.ptp(y))
    amp_max=max(350,3*half_range)
    bounds=([lower,.001,1.e-7,-6*np.pi,pivot-1.5*nominal,center-amp_max],
            [upper,amp_max,.96,6*np.pi,pivot+1.5*nominal,center+amp_max])
    def objective(theta):
        return (rv(theta,t)-y)/err
    def summary(theta,fit):
        res=objective(theta)
        p,k,e,omega,tp,gamma=theta
        epoch=tp+fore(p,e,omega)
        dt=wrap(centers-epoch,p)
        return dict(theta=theta.tolist(),chi2=res@res,rms=np.sqrt(np.mean((res*err)**2)),
                    converged=fit.success,offset_days=dt.tolist(),max_offset=max(abs(dt)),
                    mass_function_msun=1.03615e-7*p*k**3*(1-e*e)**1.5)
    def optimize(fun,x,lim):
        x=np.clip(x,np.array(lim[0])+1.e-10,np.array(lim[1])-1.e-10)
        fit=least_squares(fun,x,bounds=lim,x_scale='jac',max_nfev=400,ftol=1.e-8)
        return fit
    seeds=[]
    for q in initial:
        tp=pivot+wrap(q['tp']-pivot,q['p'])
        seeds.append([q['p'],q['K'] or half_range,q['e'],q['omega'],tp,center])
    for angle in (0.,np.pi):
        seeds.append([period,half_range,.001,angle,pivot+wrap(lo-fore(period,.001,angle)-pivot,period),center])
    free=[optimize(objective,x,bounds) for x in seeds]
    best=min(free,key=lambda s:s.cost)
    # Limit phase differences at the first and last *observed* cycles.
    # For an isolated event we only know one center and let P vary freely.
    locked_bounds=([.001,1.e-7,-6*np.pi,center-amp_max,-width/2,-width/2 if cycles else lower],
                   [amp_max,.96,6*np.pi,center+amp_max,width/2,width/2 if cycles else upper])
    def expand(x):
        amp,e,omega,gamma,d0,d1=x
        p=period+(d1-d0)/cycles if cycles else d1
        tp=lo+d0-fore(p,e,omega)
        return np.array([p,amp,e,omega,pivot+wrap(tp-pivot,p),gamma])
    locked=[]
    for p,k,e,omega,tp,gamma in [best.x,*seeds]:
        start=[k,e,omega,gamma,0.,0. if cycles else p]
        locked.append(optimize(lambda z:objective(expand(z)),start,locked_bounds))
    chosen=min(locked,key=lambda s:s.cost)
    theta=expand(chosen.x)
    # If the constrained fit found another local mode, include its neighborhood.
    retry=optimize(objective,theta,bounds)
    if retry.cost<best.cost:
        best=retry
    a,b=summary(best.x,best),summary(theta,chosen)
    v=np.average(y,weights=err**-2)
    chi=np.sum(((y-v)/err)**2)
    return dict(n=n,median_error=np.median(err),flat_chi2=chi,free=a,foreground=b,
                free_chi2dof=a['chi2']/(n-6),delta_chi2=b['chi2']-a['chi2'],
                outside_period_window=not lower<=theta[0]<=upper,
                bounds=[lower,upper],success=bool(a['converged'] and b['converged']))


def check(source,e,rows,centers):
    sid=source['source_id']
    t,y,err,status=read_velocity(sid)
    initial=starts(source,rows)
    p=float(e.get('period_days') or source['period_days'])
    w=float(e['duration_days'])
    c=float(e['center_btjd'])
    if e['kind']=='single' or not len(centers):
        centers=[c]
    centers=np.unique(centers)
    record=dict(source_id=sid,event_id=e['event_id'],period=p,duration=w,
                centers=centers.tolist(),starts=initial,sha256=sha(FOLDER/sid/'epoch_rv.csv'),
                parameters=['period_days','K_km_s','eccentricity','omega_rad','tp_btjd','gamma_km_s'])
    record['valid']=epoch_fit((t,y,err),initial,centers,p,w)
    if status.all():
        record['status_zero']=record['valid']
    else:
        record['status_zero']=epoch_fit((t[status],y[status],err[status]),initial,centers,p,w)
    return clean(record)
