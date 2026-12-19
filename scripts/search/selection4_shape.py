"""Compare an RV-constrained tide and a flexible lens-shaped pulse for a repeated event.

The equilibrium-tide shape follows the corrected K95 prescription used by Li et al.
(2024), https://arxiv.org/abs/2407.18621. This is a diagnostic. Formal residual
sums do not account for correlated TESS errors or period selection.
"""
import argparse
import csv
import json
import numpy as np
from astropy.time import Time
from scipy.optimize import least_squares
from scripts.search.selection3_orbits import covariance, RV_NAMES, TCB_RATE
from scripts.search.selection4_parent import ROOT, OUT, dump
from scripts.search.selection4_orbits import sample
from scripts.common.pulse_search import PROCESSED, robust_sigma
from scripts.search.selection3_review import clean


def fit(sid, source, data, key, window):
    ev = data['periodic']
    fits = next(e['fits'] for e in data['repeated_local_fits'] if e['event_id']==ev['event_id'])
    epochs = [v for v in fits if v['series']=='raw']
    epochs.sort(key=lambda r:r['cycle'])
    tlist=[]; ys=[]; weight=[]; groups=[]; Q=[]
    for row in epochs:
        s = row['sector']
        meta = json.loads((OUT/'sectors'/f'{sid}_s{s:04d}.json').read_text())['sector']
        with np.load(PROCESSED/(meta['label']+'.npz')) as z:
            t=z['time']
            flux=z[key]
        x=t-row['center_btjd']
        use=(abs(x)<window)&np.isfinite(flux)
        y=1.e6*flux[use]
        x=x[use]
        design=np.column_stack([np.ones(len(x)), x, x*x])
        Q.append(np.linalg.qr(design, mode='reduced')[0])
        weight.append(np.full(len(y),1/max(1.,robust_sigma(np.diff(y))/np.sqrt(2))))
        tlist.append(t[use]); ys.append(y)
        groups.append(slice(sum(map(len,ys))-len(y),sum(map(len,ys))))
    t=np.concatenate(tlist);y=np.concatenate(ys);w=np.concatenate(weight)
    def project(a):
        return np.concatenate([a[g]-q@(q.T@a[g]) for g,q in zip(groups,Q)])
    mu,L,_=covariance(source,'sb1_',RV_NAMES)
    ref=(2451545.+(float(source['ref_epoch'])-2000)*365.25)
    tref=Time(ref,format='jd',scale='tcb').tdb.jd-2457000
    peak=ev['center_btjd']
    pbest=ev['period_days']
    def model(x, kind):
        p,k,e,omega,tp=mu+L@x[:5]
        p*=TCB_RATE
        omega=np.deg2rad(omega)
        peri=tref+tp*TCB_RATE
        M=2*np.pi*((t-peri+p/2)%p-p/2)/p
        E=M+0.8*e*np.sign(M)
        for _ in range(7):
            E-=(E-e*np.sin(E)-M)/(1-e*np.cos(E))
        nu=2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2))
        boost=-x[5]*k*1.e6/299792.458*(np.cos(nu+omega)+e*np.cos(omega))
        if kind=='tide':
            return boost+x[6]*(1-3*np.sin(np.deg2rad(x[7]))**2*np.sin(nu+omega)**2)/(1-e*np.cos(E))**3
        if kind=='free':
            P=pbest+x[9]
            phase=((t-peak-x[8]+P/2)%P-P/2)
        else:
            nu0=np.pi/2-omega
            E0=2*np.arctan2(np.sqrt(1-e)*np.sin(nu0/2),np.sqrt(1+e)*np.cos(nu0/2))
            tc=peri+p*(E0-e*np.sin(E0))/(2*np.pi)
            phase=(t-tc+p/2)%p-p/2
        # Average a limb-darkened pulse over each 30-minute bin.
        grid=2*(phase[:,None]+np.linspace(-.01,.01,9))/x[7]
        u=.4+.6*np.sqrt(np.maximum(0,1-grid**2))
        # Smooth the contact edge over two minutes to stabilize the optimizer.
        u*=np.clip(.5+(1-abs(grid))*x[7]/.003,0,1)
        return boost+x[6]*np.mean(u,axis=1)
    def residual(x,kind):
        return np.r_[w*project(y-model(x,kind)),x[:5]]
    out={}
    figdata={}
    # Use a period close to the TESS value for the initial epochs. Allow the
    # SB1 covariance to adjust all RV elements in the fit.
    g=np.linalg.lstsq(L[[0,4]],np.array([pbest/TCB_RATE-mu[0],-.3]),rcond=None)[0]
    h0=max(200.,ev['raw_local_fit']['amplitude_ppm'])
    for kind in ('tide','free','lens'):
        a=[-6.]*5+[0.,0.];b=[6.]*5+[6.,max(2000.,4*h0)]
        starts=[]
        if kind=='tide':
            a+=[0.];b+=[90.]
            for z in [np.zeros(5),g]:
                for inc in (15.,55.,80.):
                    starts.append(np.r_[z,2.5,h0/20,inc])
        elif kind=='free':
            a+=[.12,-.5,-.01];b+=[1.6,.5,.01]
            for width in [.42,.62,.86]:
                starts.append(np.r_[np.zeros(5),2.5,h0,width,0.,0.])
        else:
            a+=[.12];b+=[1.6]
            # Initialize with shifted periastron times and the TESS period.
            def phase(x):
                pp,kk,ee,ww,tt=mu+L@x
                pp*=TCB_RATE
                vv=np.pi/2-np.deg2rad(ww)
                ee0=2*np.arctan2(np.sqrt(1-ee)*np.sin(vv/2),np.sqrt(1+ee)*np.cos(vv/2))
                cc=tref+tt*TCB_RATE+pp*(ee0-ee*np.sin(ee0))/(2*np.pi)
                return np.r_[((cc-peak+pp/2)%pp-pp/2)/.03,(pp-pbest)/.0005,x]
            align=least_squares(phase,np.zeros(5),bounds=(-6,6)).x
            for z in (np.zeros(5),align):
                for width in (.38,.62,.9):
                    starts.append(np.r_[z,2.5,h0,width])
        solutions=[]
        for s in starts:
            r=least_squares(residual,np.clip(s,a,b),bounds=(a,b),args=(kind,),max_nfev=140,x_scale='jac')
            solutions.append(r)
        r=min(solutions,key=lambda z:z.cost)
        x=r.x
        pred=model(x,kind)
        res=project(y-pred)
        out[kind]=dict(weighted_rss=float(sum((res*w)**2)),rms_ppm=float(np.std(res)),rv_penalty=float(x[:5]@x[:5]),
                 rv_values=(mu+L@x[:5]).tolist(),boost_factor=x[5],scale_ppm=x[6],shape=x[7],
                 per_window_rms_ppm=[float(np.std(res[g])) for g in groups],converged=bool(r.success))
        if kind=='free':
            out[kind].update(period=pbest+x[9],center_btjd=peak+x[8])
        figdata[kind]=project(pred)
    return dict(series=key,window=window,points=len(t),models=out),dict(time=t,base=project(y),**figdata)


def run(sid):
    with (OUT/'new_sources.csv').open() as f:
        source=next(r for r in csv.DictReader(f) if r['source_id']==sid)
    data=json.loads((OUT/'screen/targets'/(sid+'.json')).read_text())
    ev=data['periodic']
    fits=next(r['fits'] for r in data['repeated_local_fits'] if r['event_id']==ev['event_id'])
    t=[x['center_btjd'] for x in fits if x['series']=='raw']
    _,z=sample(source,n=262144)
    p=z['period']
    delta=np.max([abs((v-z['t0']+p/2)%p-p/2) for v in t],axis=0)
    use=z['usable']
    match=use & (delta < (ev['duration_days']+z['duration'])/2)
    out=dict(tic_id=ev['tic_id'],source_id=sid,epoch_btjd=t,rv_draws=len(p),positive=int(use.sum()),
        joint_contact=int(match.sum()),min_max_offset_days=float(delta.min()),
        at_least_150ppm_and_0_45d=int(sum(use & (1e6*z['amplitude']>=150)&(z['duration']>=.45))),
        fits=[],scope='Exploratory fits. Lens height and duration are free even in the RV-constrained case. The free model also floats pulse epoch and period independently. The tide shape parameter is inclination in degrees, and the two pulse shape parameters are widths in days. Photometric residuals are correlated.')
    for key,window in [('flux',1.5),('sap',1.5),('flux',2.0),('sap',2.0)]:
        result,series=fit(sid,source,data,key,window)
        out['fits'].append(result)
        print(key,window,[(k,round(x['weighted_rss']),round(x['rv_penalty'],1),round(x['rms_ppm'],2),round(x['shape'],4),round(x['scale_ppm'],2),x['converged']) for k,x in result['models'].items()],flush=True)
        dump(OUT/'followup'/(sid+'_shape.json'),clean(out))
        np.savez_compressed(OUT/'followup'/f'{sid}_{key}_{window}.npz',**series)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source_id')
    run(cli.parse_args().source_id)
