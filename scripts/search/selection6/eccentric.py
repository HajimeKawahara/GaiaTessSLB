"""TIC 373508969: is the pulse an eccentric-binary waveform?

A local equilibrium-tide diagnostic with independent astrometric and
spectroscopic amplitudes. It deliberately gives the empirical pulse fit
its own clock. Neither fit is a calibrated population model.
"""
import argparse
import numpy as np
from scipy.optimize import least_squares
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import pulse

from . import ROOT,OUT,CAT,load,dump,sha
from .catalog import write
from .rv import read_velocity,rv,fore,wrap
from .dynamics import astrometric_epochs,apparent,scales
from .waveforms import block,tide,select

SID='540151652837171072'
KEY=SID+'_periodic'
DEST=OUT/'eccentric'
ORBIT=OUT/'extra_check'/(KEY+'.json')


def gaia(params,astro,spec,star):
    p,tp,e,omega,ci=params
    t,y,sig,base,nccds=astro
    tr,yr,sr=spec
    design=apparent(t,base,p,e,omega,tp,ci)/sig[:,None]
    beta=np.linalg.lstsq(design,y/sig,rcond=None)[0]
    ast=design@beta-y/sig
    shape=rv([p,1.,e,omega,tp,0.],tr)
    mat=np.column_stack([shape,np.ones(len(shape))])/sr[:,None]
    k,g=np.linalg.lstsq(mat,yr/sr,rcond=None)[0]
    if k<.001:
        k=.001
        g=np.average(yr-k*shape,weights=sr**-2)
    spect=(g+k*shape-yr)/sr
    theta=[p,k,e,omega,tp,g]
    record=dict(theta=theta,i_deg=np.rad2deg(np.arccos(ci)),n_al=len(t),n_rv=len(tr),
          parallax=beta[4],alpha_mas=np.hypot(*beta[5:]),astrometry_chi2=ast@ast,rv_chi2=spect@spect,
          gaia_chi2=ast@ast+spect@spect,**scales(star,theta,ci))
    return np.r_[ast,spect],record


def visits(entries,theta,inc,h):
    result=[]
    for s,t,y,tc,d,dt in sorted(entries,key=lambda x:x[3]):
        b=block(t,y,tc,d,dt,h,theta,inc)
        assert b is not None
        x=(b['t']-tc)/h
        a=np.polynomial.polynomial.polyvander(x,2)
        q=np.linalg.qr(a,mode='reduced')[0]
        result.append(dict(t=b['t'],tc=tc,d=d,dt=dt,sector=s,sigma=b['sigma'],
                         q=q,y=b['residual'][:,0],h=b['data'][:,-1]))
    return result


def matrices(data,theta,inc,code,clock=None):
    t=np.concatenate([b['t'] for b in data])
    dt=np.concatenate([np.full(len(b['t']),b['dt']) for b in data])
    beam=-(rv(theta,t)-theta[-1])/299792.458*1.e6
    xs=[beam]
    if code in ('tide','combined'):
        xs.append(tide(t,theta,inc))
    if code=='combined':
        xs.append(np.concatenate([b['h'] for b in data]))
    if code=='free_pulse':
        p,c,d=clock
        xs.append(pulse(wrap(t-c,p),d,dt))
    columns=np.column_stack(xs)
    fitted=[]
    y=[]
    j=0
    for b in data:
        m=len(b['t'])
        x=columns[j:j+m]
        j+=m
        q=b['q']
        fitted.append((x-q@(q.T@x))/b['sigma'])
        y.append(b['y']/b['sigma'])
    return np.vstack(fitted),np.concatenate(y)


def solve(data,astro,spec,star,initial,code,ephem,seeds=None):
    p,k,e,w,tp,g=initial['theta']
    ci=np.cos(np.radians(initial['i_deg']))
    ip,ic,idur=ephem
    assert abs(tp-ic)<3 and e>.4
    x0=[p,tp,e,w,ci]
    limits=([p-.10,tp-3.,.35,w-1.4,-.48],[p+.10,tp+3.,.95,w+1.4,.48])
    scale=[.01,.5,.03,.08,.04]
    if code=='free_pulse':
        x0+=[ip,ic,idur]
        limits[0].extend([ip-.05,ic-.8,.08])
        limits[1].extend([ip+.05,ic+.8,2.])
        scale.extend([.01,.3,.2])
    x0+=[3.]
    limits[0].append(0.)
    limits[1].append(8.)
    scale.append(2.)
    if code!='free_pulse':
        x0.append(15.)
        limits[0].append(0.)
        limits[1].append(500.)
        scale.append(10.)
    if code!='tide':
        x0.append(300.)
        limits[0].append(0.)
        limits[1].append(3000.)
        scale.append(150.)
    def objective(x,get=False):
        gres,rec=gaia(x[:5],astro,spec,star)
        clock=x[5:8] if code=='free_pulse' else None
        beta=x[8:] if code=='free_pulse' else x[5:]
        m,y=matrices(data,rec['theta'],rec['i_deg'],code,clock)
        err=m@beta-y
        if not get:
            return np.concatenate([gres,err])
        rec.update(photometry_chi2=err@err,total_chi2=gres@gres+err@err,
                   beaming_factor=beta[0],parameters=x.tolist(),n_tess=len(y))
        if code!='free_pulse':
            rec['tide_ppm']=beta[1]
        if code!='tide':
            rec['pulse_ppm']=beta[-1]
        if clock is not None:
            rec.update(pulse_period=clock[0],pulse_btjd=clock[1],pulse_width=clock[2])
        return rec
    if seeds is None:
        seeds=[x0]
        if code!='free_pulse':
            for shift in (.0,.3,.6):
                for eccentricity in (.68,.78,.84):
                    seeds.append([ip,ic+shift,eccentricity,w,ci,*x0[5:]])
        else:
            seeds.extend([x0[:7]+[width]+x0[8:] for width in (.21,.38,.77)])
    attempts=[least_squares(objective,x,x_scale=scale,max_nfev=200,bounds=limits,
                            ftol=5.e-9,xtol=5.e-9) for x in seeds]
    best=min(attempts,key=lambda r:r.cost)
    out=objective(best.x,True)
    out.update(converged=best.success,attempts=len(seeds))
    return out


def predictions(data,fit,code):
    x=fit['parameters']
    clock=x[5:8] if code=='free_pulse' else None
    beta=x[8:] if code=='free_pulse' else x[5:]
    a,y=matrices(data,fit['theta'],fit['i_deg'],code,clock)
    return y,a@beta


def analyze(data,astro,spec,t,origin,ephem,jackknife):
    fits={}
    for code in ('tide','free_pulse','combined'):
        fits[code]=solve(data,astro,spec,t,origin,code,ephem)
        assert fits[code]['converged']
    print('Fit',[(k,round(float(r['gaia_chi2']),2),round(float(r['photometry_chi2']),2),round(float(r.get('pulse_ppm',0)),1))
                  for k,r in fits.items()],flush=True)
    tests=[]
    if jackknife:
        # These scores are conditional on the survey selection. Use
        # independent initial values and estimate the shapes on other sectors.
        for sec in sorted({b['sector'] for b in data}):
            held=[b for b in data if b['sector']==sec]
            train=[b for b in data if b['sector']!=sec]
            test=dict(sector=sec,visits=len(held))
            for code in fits:
                q=solve(train,astro,spec,t,origin,code,ephem)
                y,m=predictions(held,q,code)
                test[code]=np.sum((y-m)**2)
                test[code+'_converged']=q['converged']
            tests.append(test)
            print('Held out',sec,round(test['free_pulse']-test['tide'],2),flush=True)
    scores={k:sum(v[k] for v in tests) for k in fits} if tests else {}
    return clean(dict(fits=fits,cv=scores,held_out=tests))


def report(path,data,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from datetime import datetime,timezone
    from matplotlib.lines import Line2D
    dark='#152d43'
    teal='#00796e'
    rust='#b54c28'
    blue='#2972af'
    models=result['fits']
    figure,axs=plt.subplots(2,1,figsize=(10.4,8.0),gridspec_kw=dict(height_ratios=[2.3,1]))
    figure.subplots_adjust(left=.105,right=.95,top=.81,bottom=.19,hspace=.21)
    figure.text(.105,.945,'SELECTION 6    /    ECCENTRIC ORBIT',fontsize=10,color=teal,weight='bold')
    figure.text(.105,.893,'TIC 373508969     ·     Anatomy of a repeated brightening',fontsize=15,color=dark,weight='bold')
    fit=models['tide']
    p,k,e,w,tp,g=fit['theta']
    figure.text(.105,.85,f'P {p:.5f} d     e {e:.3f}     i {fit["i_deg"]:.2f}°     K {k:.1f} km/s     '
                +f'{len(data)} visits     {fit["n_al"]} Gaia transits and {fit["n_rv"]} RVs',color=dark)
    t=np.concatenate([b['t'] for b in data])
    noise=np.concatenate([np.full(len(b['t']),b['sigma']) for b in data])
    x=wrap(t-tp,p)
    y,pred=predictions(data,fit,'tide')
    _,pulse_only=predictions(data,models['free_pulse'],'free_pulse')
    _,joint=predictions(data,models['combined'],'combined')
    dx=fore(p,e,w)
    edges=np.linspace(-2.5,2.5,105)
    weights=noise**-2
    counts=np.histogram(x,edges,weights=weights)[0]
    valid=counts>0
    centers=(edges[1:]+edges[:-1])*.5
    def average(v):
        return np.histogram(x,edges,weights=weights*v*noise)[0][valid]/counts[valid]
    for ax in axs:
        ax.set(xlim=(-2.5,2.5))
        ax.axhline(0,c='#718598',lw=.85)
        ax.axvline(0,c=rust,lw=.85,ls='--')
        ax.axvline(dx,c=teal,lw=.85,ls=':')
        ax.grid(axis='y',color='#dfe7f0',lw=.55)
        ax.spines[['right','top']].set_visible(False)
    ax=axs[0]
    ax.set_xticklabels([])
    ax.scatter(x,y*noise,c='#6f8293',s=3,alpha=.2,rasterized=True,ec='none')
    ax.scatter(centers[valid],average(y),s=13,c=dark,zorder=4)
    for m,c in [(pulse_only,teal),(pred,rust),(joint,blue)]:
        ax.plot(centers[valid],average(m),lw=1.8,c=c,ls='--' if c==blue else '-')
    clip=np.nanpercentile(abs((noise*y)[abs(x)<2.5]),99.7)*1.16
    ax.set(ylim=(-clip,clip),ylabel='Locally detrended flux (ppm)')
    ax.text(.035,.87*clip,'Periastron',color=rust,fontsize=9)
    ax.text(dx+.035,.87*clip,'Foreground',color=teal,fontsize=9)
    ax=axs[1]
    ax.scatter(centers[valid],average(y-pred),s=11,c=dark)
    ax.plot(centers[valid],average(joint-pred),lw=1.5,c=blue,ls='--')
    ax.set(ylabel='After tide (ppm)',xlabel='Days from periastron on the fitted tidal orbit')
    handles=[Line2D([0],[0],lw=1.8,c=c,ls='--' if c==blue else '-') for c in (rust,teal,blue)]
    figure.legend(handles,['Tide','Free pulse','Tide + pulse at survey clock'],ncol=3,
                  loc='lower left',bbox_to_anchor=(.093,.068),frameon=False,fontsize=9.5)
    figure.text(.105,.043,'Every model includes Doppler beaming and the same local baseline basis. '
                'Only the free pulse has an independent period, epoch and width.',fontsize=8.2,color=dark)
    figure.savefig(path,dpi=160,metadata={'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)})
    plt.close(figure)


def run(smoke,full):
    target=OUT/'targets'/(SID+'.json')
    star=load(target)['match']
    root=OUT/'smoke/catalog' if smoke else CAT
    path=OUT/'smoke/eccentric' if smoke else DEST
    path.mkdir(exist_ok=True,parents=True)
    data=load(OUT/'screen/targets'/(SID+'.json'))
    det=next(r for r in data['events'] if r['event_id']==KEY)
    row=dict(det,sample='primary',preferred_width='detected',inclination_deg=star['inclination_deg'])
    inputs,entries,_=select(row,root)
    assert len(entries)==9
    epoch=OUT/'smoke/waveform'/(SID+'.json') if smoke else ORBIT
    first=load(epoch)
    orient=first.get('joint',first)['valid']['fits']['free']
    inputs[str(epoch.relative_to(ROOT))]=sha(epoch)
    theta=orient['theta']
    inc=orient['i_deg']
    p,k,e,w,tp,g=theta
    astro=astrometric_epochs(SID)
    tr,yr,er,good=read_velocity(SID)
    spectrum=(tr,yr,er)
    _,r=gaia([p,tp,e,w,np.cos(np.radians(inc))],astro,spectrum,star)
    assert np.isclose(r['gaia_chi2'],orient['chi2'])
    ephem=[float(row[k]) for k in ['period_days','center_btjd','duration_days']]
    analysis={}
    for h in ([4.4,2.8,6.] if full else [4.4]):
        data=visits(entries,theta,inc,h)
        result=analyze(data,astro,spectrum,star,orient,ephem,h==4.4 and full)
        analysis[str(h)]=result
        if h==4.4:
            report(path/'waveform.pdf',data,result)
    for code,r in analysis['4.4']['fits'].items():
        print(code,r['theta'],r['b'],r.get('tide_ppm'),r.get('pulse_width'),r.get('pulse_ppm'))
    dump(path/'comparison.json',dict(event_id=KEY,source_id=SID,baseline=orient,
              survey_ephemeris=ephem,inputs=inputs,analysis=analysis))
    if full:
        write(path/'held_out.csv',analysis['4.4']['held_out'])
        print(analysis['4.4']['cv'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    if not args.smoke and not args.full:
        parser.error('Use --full for the final comparison')
    run(**vars(args))
