"""Check recurrent brightenings for eccentric tidal and velocity variations.

The phase functions use a fixed external orbit. The local light-curve fits
are a diagnostic of waveform degeneracy, without stellar evolution,
irradiation or dynamic tides. Both hypotheses reuse the survey exposures.
"""
import argparse
from collections import Counter
import numpy as np
from scipy.optimize import lsq_linear
from scripts.common.pulse_search import robust_sigma
from scripts.pixels.tic52869343 import pulse
from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, load, sha, dump
from .roster import BATCHES,records
from .catalog import write
from .opposition import masked,ASTEROID
from .dynamics import axes
from .rv import rv, wrap,fore

DEST=OUT/'waveform'
MODELS={'beam':(0,), 'pulse':(0,2), 'tide':(0,1), 'joint':(0,1,2)}
TERMS=('beaming_factor','tidal_scale_ppm','height_ppm')


def tide(t,theta,inc):
    """Kumar et al. equilibrium term in the corrected K95+ convention.

    Use the emitting primary's argument of periastron. The orientation
    reversal for the companion leaves the squared sine unchanged.
    """
    p,k,e,w,tp,g=theta
    x,y=axes(t,p,e,w,tp)
    radius=np.hypot(x,y)
    return (1.-3.*(np.sin(np.radians(inc))*y/radius)**2)/radius**3


def components(t,tc,width,dt,theta,inc):
    b=-(rv(theta,t)-theta[5])*1.e6/299792.458
    g=tide(t,theta,inc)
    h=pulse(t-tc,width,dt)
    return np.column_stack((b,g,h))


def project(x,phase):
    a=np.polynomial.polynomial.polyvander(phase,2)
    return x-a@np.linalg.lstsq(a,x,rcond=None)[0]


def block(t,y,tc,width,dt,half,theta,inc):
    """Project every hypothesis against exactly the same quadratic baseline."""
    ok=(abs(t-tc)<=half)&np.isfinite(y)
    if ok.sum()<25:
        return None
    t=t[ok]
    y=(y[ok]-np.median(y[ok]))*1.e6
    sigma=robust_sigma(np.diff(y))/np.sqrt(2.)
    if not np.isfinite(sigma) or sigma<=0:
        return None
    terms=components(t,tc,width,dt,theta,inc)
    x=np.column_stack([y,terms])
    residual=project(x,(t-tc)/half)
    return dict(t=t,tc=tc,width=width,data=x,residual=residual,sigma=float(sigma))


def coeff(a,b,model):
    ix=MODELS[model]
    upper=np.array([8.,np.inf,np.inf])[list(ix)]
    fit=lsq_linear(a[:,ix],b,bounds=(np.zeros(len(ix)),upper),method='bvls',tol=1.e-10)
    assert fit.success and np.isfinite(fit.x).all()
    theta=np.zeros(3)
    theta[list(ix)]=fit.x
    return theta


def loss(y,x,beta):
    r=y-x@beta
    return float(r@r)


def fit(blocks):
    """Leave one whole TESS sector out, refitting only its local baselines."""
    data=np.vstack([b['residual']/b['sigma'] for b in blocks])
    sec=np.concatenate([np.full(len(b['t']),b['sector']) for b in blocks])
    y,x=data[:,0],data[:,1:]
    folds=np.unique(sec)
    results={}
    scores={}
    for name in MODELS:
        a=coeff(x,y,name)
        r=dict(zip(TERMS,a))
        r['chi2']=loss(y,x,a)
        if len(folds)>1:
            q={}
            for s in folds:
                test=sec==s
                u=coeff(x[~test],y[~test],name)
                q[str(s)]=loss(y[test],x[test],u)
            scores[name]=q
            r['cv']=sum(q.values())
        results[name]=r
    return results,scores


def select(row,root):
    sid,key=row['source_id'],row['event_id']
    base=BATCHES[row['sample']]
    directory=OUT/'windows' if row['kind']=='window' else base
    rvpath=directory/'velocity/events'/(key+'.json')
    target=base/'targets'/(sid+'.json')
    used=[rvpath,target,ASTEROID]
    if row['kind']=='window':
        path=directory/'targets'/(sid+'.json')
        detail=load(path)['detail']
    else:
        path=base/'screen/targets'/(sid+'.json')
        detail=next(r for r in load(path)['detail'] if r['key']==key)
    used.append(path)
    which='expected' if row['preferred_width']=='pred' else 'measured'
    epoch=load(ASTEROID)['center_btjd']
    pool=sorted(detail[which]['fits'],key=lambda r:r['error_ppm'])
    visits={}
    for f in pool:
        if not masked(f,row['tic_id'],epoch):
            visits.setdefault(f['cycle'],f)
    fit=load(rvpath)['fit']['valid']
    inc=float(row['inclination_deg'])
    origin='rv'
    theta=fit['free']['theta']
    # If present, use the free AL + RV solution as an additional clock.
    joint=None
    for p in (base/'gaia_checks'/(key+'.json'),base/'extra_check'/(key+'.json'),
              OUT/'smoke/waveform'/(sid+'.json') if root!=CAT and row['kind']=='periodic' else None):
        if p and p.exists():
            g=load(p)
            d=g.get('joint',g)
            if 'valid' in d:
                assert d['event_id']==key
                v=d['valid']['fits']['free']
                joint=(v['theta'],v['i_deg'])
                used.append(p)
                break
    entries=[]
    for f in visits.values():
        s=f['sector']
        src=base/'sectors'/f"{sid}_s{s:04d}.json"
        info=load(src)['sector']
        lc=base/'processed'/(info['label']+'.npz')
        used.extend([src,lc])
        with np.load(lc) as z:
            entries.append((s,z['time'],z['flux'],f['center_btjd'],f['duration_days'],
                            float(info['search_bin_days'])))
    inputs={str(v.relative_to(ROOT)):sha(v) for v in set(used)}
    clocks={origin:(theta,inc)}
    if joint:
        clocks['joint_gaia']=joint
    return inputs,entries,clocks


def examine(row,mode,params,entries):
    theta,inc=params
    p,k,e,w,tp,g=theta
    period=float(row['period_days'])
    front=tp+fore(p,e,w)
    blocks=[]
    for s,t,y,tc,width,dt in entries:
        half=min(.38*period,max(2.5,8.*width))
        r=block(t,y,tc,width,dt,half,theta,inc)
        if r:
            blocks.append(dict(r,sector=s))
    rec={k:row[k] for k in ['event_id','source_id','tic_id','kind','priority','preferred_width']}
    rec.update(clock=mode,n=len(blocks),sectors=len({r['sector'] for r in blocks}),
               p=p,k=k,e=e,omega=w,inclination=inc)
    if not blocks:
        return rec,{},blocks
    centers=np.array([b['tc'] for b in blocks])
    results,folds=fit(blocks)
    rec.update(near_periastron=np.median(abs(wrap(centers-tp,p))),
               near_front=np.median(abs(wrap(centers-front,p))),
               width=blocks[0]['width'],points=sum(len(b['t']) for b in blocks))
    for label,r in results.items():
        rec.update({label+'_'+q:a for q,a in r.items()})
    rec['pulse_minus_tide']=results['pulse']['chi2']-results['tide']['chi2']
    rec['delta_after_tide']=results['tide']['chi2']-results['joint']['chi2']
    if folds:
        rec.update(cv_pulse_minus_tide=results['pulse']['cv']-results['tide']['cv'],
                   cv_delta_after_tide=results['tide']['cv']-results['joint']['cv'],
                   prefer_tide=sum(folds['pulse'][s]>folds['tide'][s] for s in folds['tide']))
    return clean(rec),clean(folds),blocks


def figure(path,panels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from datetime import datetime,timezone
    dark='#152d43'
    teal='#00796e'
    rust='#b54c28'
    colors={'tide':rust,'pulse':teal}
    with PdfPages(path,metadata={'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)}) as pdf:
        for rec,blocks,params in panels:
            theta,inc=params
            p,k,e,w,tp,g=theta
            figure,axs=plt.subplots(2,1,figsize=(10.6,7.8))
            figure.subplots_adjust(left=.10,right=.958,top=.825,bottom=.155,hspace=.48)
            figure.text(.10,.942,'SELECTION 6     /     WAVEFORM CHECK',fontsize=10,color=teal,weight='bold')
            figure.text(.10,.891,f"TIC {rec['tic_id']}    ·    {rec['kind']}    ·    "+
                         ('Gaia AL + RV' if rec['clock']=='joint_gaia' else 'Gaia RV'),
                        fontsize=13.3,color=dark,weight='bold')
            figure.text(.959,.896,f'P = {p:.5f} d     e = {e:.3f}     i = {inc:.1f}°',ha='right',color=dark,fontsize=9.6)
            for i,ax in enumerate(axs):
                series=[]
                for b in blocks:
                    dt=b['t']-b['tc'] if i==0 else wrap(b['t']-tp,p)
                    pred=[b['residual'][:,1:]@np.array([rec[name+'_'+k] for k in TERMS]) for name in colors]
                    q=np.column_stack([dt,b['residual'][:,0],*pred,np.full(len(dt),b['sigma']**-2)])
                    series.append(q)
                allrows=np.vstack(series)
                x=allrows[:,0]
                lim=min(.48*p,max(1.55,4.*rec['width'])) if i==0 else min(.48*p,max(3.,6.*rec['width']))
                keep=abs(x)<lim
                ax.set_axisbelow(True)
                ax.axhline(0,c='#a6b2bd',lw=.85)
                ax.axvline(0,c='#647484',lw=.8,ls='--')
                if i==1:
                    offset=wrap(fore(p,e,w),p)
                    if abs(offset)<lim:
                        ax.axvline(offset,color=teal,lw=1.,ls=':')
                        ax.text(offset/lim*.5+.5,.89,'  foreground',ha='left' if offset<.7*lim else 'right',
                                transform=ax.transAxes,color=teal,fontsize=8)
                if keep.sum()>12:
                    x,y,a,b,inv=allrows[keep].T
                    ax.scatter(x,y,s=3.,c='#718598',alpha=.25,edgecolors='none',rasterized=True)
                    bins=np.linspace(-lim,lim,91)
                    denom=np.histogram(x,bins,weights=inv)[0]
                    ok=denom>0
                    avgs=[]
                    for col in [x,y,a,b]:
                        z=np.full(len(ok),np.nan)
                        z[ok]=np.histogram(x,bins,weights=inv*col)[0][ok]/denom[ok]
                        avgs.append(z)
                    for name,model in zip(colors,avgs[2:]):
                        ax.plot(avgs[0],model,lw=1.65,c=colors[name],zorder=4)
                    ax.scatter(avgs[0],avgs[1],s=9,c=dark,zorder=5)
                    rng=1.25*np.nanpercentile(abs(np.r_[a,b,y]),99)
                    if rng>0:
                        ax.set_ylim(-rng,rng)
                else:
                    ax.text(.5,.55,'No local coverage near periastron',ha='center',transform=ax.transAxes)
                ax.set(xlim=(-lim,lim),ylabel='Residual flux (ppm)',
                       xlabel='Days from '+('the TESS pulse clock' if i==0 else 'Gaia periastron'))
                ax.grid(axis='y',color='#dfe7f0',lw=.6)
                ax.spines[['top','right']].set_visible(False)
            handles=[Line2D([0],[0],lw=1.8,c=c) for c in [rust,teal]]
            figure.legend(handles,['K95+ tide and beaming','Pulse and beaming'],ncol=2,
                          loc='lower left',bbox_to_anchor=(.09,.049),frameon=False,fontsize=9.5)
            message=f"Pulse minus tide loss   {rec['pulse_minus_tide']:.1f}"
            if 'cv_pulse_minus_tide' in rec:
                message+=f"     Held-out sectors   {rec['cv_pulse_minus_tide']:.1f}"
            figure.text(.957,.072,message,ha='right',fontsize=9.5,color=dark)
            figure.text(.1,.032,'Same local quadratic removed from data and predictions. Each sector is withheld once for the loss comparison when possible.',
                        fontsize=8.3,color=dark)
            pdf.savefig(figure,dpi=148)
            plt.close(figure)


def run(smoke,keys):
    root=OUT/'smoke/catalog' if smoke else CAT
    dest=OUT/'smoke/waveform' if smoke else DEST
    dest.mkdir(exist_ok=True,parents=True)
    controls={r['event_id'] for r in records(root/'controls.csv')}
    requested=set(keys)|controls
    selected=[r for r in records(root/'repeated.csv') if
              r['rv_outcome']=='measured' and (not smoke or r['event_id'] in requested)]
    assert requested<={r['event_id'] for r in selected},requested-{r['event_id'] for r in selected}
    results=[]
    details={}
    timeline={}
    panels=[]
    for r in selected:
        inputs,entries,clocks=select(r,root)
        key=r['event_id']
        for f,pin in inputs.items():
            assert timeline.setdefault(f,pin)==pin
        details[key]={}
        for mode,params in clocks.items():
            row,folds,blocks=examine(r,mode,params,entries)
            results.append(row)
            details[key][mode]=dict(folds=folds,orbit=params)
            if key in requested:
                print(row['tic_id'],mode,row['n'],'visits',*[round(row.get(k,0),3) for k in
                       ('near_periastron','near_front','pulse_height_ppm','joint_height_ppm',
                        'pulse_minus_tide','cv_pulse_minus_tide','cv_delta_after_tide')])
                if blocks and (len(clocks)==1 or mode=='joint_gaia'):
                    panels.append((row,blocks,params))
    assert all(r['n']>0 and r['pulse_minus_tide']<0 for r in results if r['event_id'] in controls)
    figure(root/'waveforms.pdf',panels)
    write(root/'waveforms.csv',results)
    dump(dest/'diagnostics.json',dict(inputs=timeline,models=details))
    dump(dest/'summary.json',dict(events=len(selected),fits=len(results),pages=len(panels),
                  clocks=Counter(r['clock'] for r in results),requested=sorted(requested),
                  diagnostics=sha(dest/'diagnostics.json'),
                  outputs={f:sha(root/f) for f in ('waveforms.pdf','waveforms.csv')}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('keys',nargs='*')
    run(**vars(cli.parse_args()))
