"""Check the single S102 pulse against the two astrometric branches and a flare."""
import json
from astropy.time import Time
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scripts.search.selection5_run import OUT, paths
from scripts.search.selection4_epoch import rv, TCB_RATE
from scripts.search.lc_lookalikes import profile, native
from scripts.search.selection3_review import write_table, clean
from scripts.fitting import fetch_candidate_epochs as get
from scripts.common.pulse_search import robust_sigma


SID='5795606707192913536'
DEST=OUT/'followup'/SID
MATCH=next(r for r in paths.read(OUT/'checks/priority_checks.csv') if r['source_id']==SID)
TC=float(MATCH['discovery_btjd'])


def branch():
    r=next(r for r in paths.read(OUT/'archive/astro_main_13_14_s10.csv') if r['source_id']==SID)
    get.SID=SID
    get.OUT=get.RAWOUT=DEST
    assert get.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')['complete']
    data=[d for d in paths.read(DEST/'epoch_rv.csv') if d['rv_validity_flag']=='true' and d['rv_invalid_reason']=='0']
    t,vel,err=np.array([[float(d[k]) for d in data] for k in ['obs_time_rv','radial_velocity','radial_velocity_error']])
    t=Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000
    tp=Time(2451545.+17.5*365.25+float(r['t_periastron']),format='jd',scale='tcb').tdb.jd-2457000
    e,p,om,inc,px,a=[float(r[k]) for k in ['eccentricity','period','arg_periastron','inclination','parallax','semi_major_axis']]
    p*=TCB_RATE
    k=2*np.pi*a/(px-float(r['tentative_parallax_bias'] or 0))*1731.4568/p*np.sin(np.deg2rad(inc))/np.sqrt(1-e**2)
    factor=rv([p,1,e,np.radians(om),tp,0],t)
    A=np.column_stack([factor,np.ones(len(t))])
    cov=np.linalg.inv((A.T/err**2)@A)
    fit=cov@(A.T/err**2)@vel
    with np.load(paths.SAMPLES/(SID+'.npz')) as z:
        delta=(z['t0']-TC+z['period']/2)%z['period']-z['period']/2
        select=z['branch']==int(fit[0]<0)
        same=select & z['usable']
        hits=same&(abs(delta)<.5)
        return dict(valid_rvs=len(vel),expected_K_kms=k,fixed_orbit_K_kms=fit[0],error_kms=np.sqrt(cov[0,0]),
                    chi2=np.sum(((A@fit-vel)/err)**2),foreground_draws=int(select.sum()),transiting=int(same.sum()),
                    foreground_minus_trigger_days=np.percentile(delta[select],[2.5,50,97.5]).tolist(),
                    transiting_within_half_day=int(hits.sum()),median_width_hours=24*np.median(z['duration'][hits]),
                    median_net_height_ppm=1e6*np.median(z['amplitude'][hits]))


def fit(time,flux,half,order,model):
    use=abs(time-TC)<half
    t=time[use]-TC
    y=1e6*flux[use]
    dt=np.median(np.diff(t))
    basis=np.vander(t,order+1,increasing=True)
    def evaluate(theta):
        h=profile(t,dt,model,*theta)
        X=np.column_stack([basis,h])
        b=np.linalg.lstsq(X,y,rcond=None)[0]
        return b, X@b
    def obj(theta):
        b,pred=evaluate(theta)
        return np.sum((pred-y)**2) if b[-1]>0 else 1e20
    seeds=[(0,.5),(-.05,.4),(-.15,.25),(-.12,.35)]
    best=min((minimize(obj,s,method='Nelder-Mead',bounds=[(-.26,.26),(.04,.8)]) for s in seeds),key=lambda z:z.fun)
    b,pred=evaluate(best.x)
    noise=robust_sigma(np.diff(y))/np.sqrt(2)
    return dict(half=half,order=order,model=model,peak_ppm=b[-1],btjd=TC+best.x[0],
                profile_width_hours=24*best.x[1],rss_over_white_variance=best.fun/noise**2),t,pred


def run():
    DEST.mkdir(exist_ok=True,parents=True)
    result=branch()
    file=OUT/'sectors'/(SID+'_s0102.json')
    lc=native(dict(product='QLP'),paths.ROOT/json.loads(file.read_text())['sector']['path'])
    t=lc['time']
    values=[]
    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    for kind in ['flux','sap']:
        y=lc[kind]
        for half in [.55,.75,1.,1.5]:
            for order in [1,2]:
                for model in ['pulse','flare']:
                    v,x,fit_y=fit(t,y,half,order,model)
                    values.append(dict(column=kind,**v))
                    if kind=='flux' and half==.75 and order==2:
                        right.plot(24*x,fit_y/1e3,lw=1.5,label=model.capitalize())
    write_table(DEST/'shapes.csv',values)
    diffs=[b['rss_over_white_variance']-a['rss_over_white_variance'] for a,b in zip(values[::2],values[1::2])]
    result.update(tic_id=MATCH['tic_id'],source_id=SID,discovery_btjd=TC,
        flare_minus_pulse_white_chi2=diffs,scope='Selected single event. Varying baseline and extraction are correlated. No trial correction or physical model selection.')
    left.scatter(t,lc['flux']*1e3,s=1,color='#315a78')
    left.axvline(TC,c='#c47031',lw=1)
    left.set(xlabel='BTJD',ylabel='Relative flux (ppt)',title='TIC 425703690   /   Sector 102')
    idx=abs(t-TC)<.75
    right.scatter(24*(t[idx]-TC),lc['flux'][idx]*1e3,s=3,color='#748795',alpha=.6)
    right.set(xlabel='Hours from the search center',ylabel='Relative flux (ppt)',title='Two fits to the QLP light curve')
    right.legend(frameon=False)
    fig.savefig(DEST/'single.pdf')
    paths.dump(DEST/'single.json',clean(result))
    print(clean(result))


if __name__=='__main__':
    run()
