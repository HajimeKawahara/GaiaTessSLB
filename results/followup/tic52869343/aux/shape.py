"""Compare two equally flexible pulse shapes at fixed orbital clocks on the same 11 windows."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from joint import photometry,P,T
widths=np.linspace(1.2,9.,391)
def integrate(form,width,x,exposure):
    bounds=x[:,None]+np.array([-.5,.5])*exposure[:,None]
    if form=='gaussian':
        s=width/(2*np.sqrt(2*np.log(2)))
        integral=np.sqrt(2*np.pi)*s*ndtr(bounds/s)
    else:
        # The original search shape has FWHM equal to full duration times sqrt(35/36).
        half=width/(2*np.sqrt(35/36))
        a=np.clip(bounds/half,-1.,1.)
        integral=half*(.4*a+.3*(np.arcsin(a)+a*np.sqrt(np.maximum(0.,1-a*a))))
    return np.diff(integral,axis=1).ravel()/exposure
def precision_model(ev,noise,mask):
    t,err,y,exp=[np.asarray(ev[k]) for k in ('time','error','flux','exposure')]
    keep=~((t>=4360.05)&(t<=4360.60)) if mask else np.ones(len(t),bool)
    t,err,y,exp=(a[keep] for a in (t,err,y,exp))
    x=t-ev['center']
    D=.02*np.column_stack([np.ones_like(x),x,x*x])
    red=np.exp(2*noise['log_red_amp']-abs(t[:,None]-t[None,:])/np.exp(noise['log_red_tau']))
    L=np.linalg.cholesky(red+np.diag(err**2+np.exp(2*noise['log_phot_jitter'])))
    W=solve_triangular(L,np.eye(len(x)),lower=True)
    baseline=W@np.column_stack([y,D])
    def gram(templates):
        base=baseline.T@baseline
        change=np.stack([W@(templates*a[:,None]) for a in [-np.ones(len(t)),*D.T]],axis=-1)
        middle=np.einsum('ki,knj->nij',baseline,change)
        top=np.einsum('kni,knj->nij',change,change)
        return np.broadcast_to(base,middle.shape),middle+middle.transpose(0,2,1),top
    return t,exp,gram
def logl(G):
    M=G[...,1:,1:]+np.eye(3)
    c=G[...,1:,0:1]
    return -.5*(np.linalg.slogdet(M)[1]+G[...,0,0]-(c.swapaxes(-1,-2)@np.linalg.solve(M,c))[...,0,0])
def run(out):
    released=json.loads((out/'release.json').read_text())
    nominal=json.loads(Path('wd_draw.json').read_text())['p']
    sample=np.load('wd_samples.npz')
    blank=np.load('null_samples.npz')
    params=['log_phot_jitter','log_red_amp','log_red_tau']
    flat={k:float(np.median(blank[k])) for k in params}
    events=[r for r in photometry() if r['kind']=='primary']
    assert len(events)==11
    phase={key:(x['days'],x['btjd']-133*x['days']) for key,x in
           [('gaia',released['gaia_clock']),('published',released['refined_clock'])]}
    phase.update(search=(P,T),joint=(np.median(sample['period']),np.median(sample['epoch_btjd'])))
    ref=pd.read_csv('wd_phot.csv').query("kind=='primary'")
    test=pd.read_csv('wd_delta.csv').query("kind=='primary'")
    sectors=np.array([a['sector'] for a in events])
    folds={'all':np.ones(len(events),bool),**{str(s):sectors!=s for s in np.unique(sectors)}}
    # Use the published early-sector clock for a chronological diagnostic.
    # The selection itself already used late data, so this is conditional.
    early=pd.read_csv(out/'forecast_comparison.csv').query("center_type=='pre2026_s87'").sort_values('cycle')
    assert len(early)==5
    slope,origin=np.polyfit(early.cycle,early.btjd_tdb,1)
    assert abs(slope*early.cycle+origin-early.btjd_tdb).max()<1.e-6
    phase['pre2026']=(slope,origin)
    folds['late']=sectors<=87
    errors=[]
    rows=[]
    for label,noise,mask,clocks in [('representative',nominal,False,list(phase)),('flat_noise',flat,False,['gaia','joint']),
                                    ('gap_cut',nominal,True,['gaia','joint'])]:
        mats=[precision_model(r,noise,mask) for r in events]
        if label=='representative':
            for ev,(t,ex,gram) in zip(events,mats):
                q=ref[abs(ref.time-ev['center'])<1]
                np.testing.assert_allclose(t,q.time,atol=1.e-9,rtol=0.)
                A,B,C=gram(q.model.to_numpy()[:,None])
                dt=(logl(A+B+C)-logl(A))[0]
                errors.append(abs(dt-test.loc[test.j==ev['cycle'],'delta'].iloc[0]))
            assert max(errors)<2.e-6,errors
        for key in clocks:
            per,epoch=phase[key]
            for form in ['limb','gaussian']:
                terms=[]
                for ev,(t,ex,gram) in zip(events,mats):
                    x=(t-epoch-ev['cycle']*per)*24
                    templates=np.column_stack([integrate(form,h,x,ex*24) for h in widths])*.001
                    terms.append(gram(templates))
                A,B,C=np.stack(terms,axis=1)
                origin=logl(A)
                def curve(scale):return logl(A+B*scale+C*scale**2)-origin
                # Bracket the best width using the locally quadratic amplitude dependence.
                v0,v1,v2=[curve(i) for i in (0.,1.,2.)]
                information=2*v1-v2-v0
                score=v1-v0+.5*information
                for excluded,keep in folds.items():
                    power=score[keep].sum(axis=0)
                    info=information[keep].sum(axis=0)
                    guess=np.clip(power/info,0.,4.)
                    exact=curve(guess[None,:,None,None])
                    i=int(np.argmax(exact[keep].sum(0)))
                    def delta(h):return logl(A[:,i]+B[:,i]*h+C[:,i]*h**2)-origin[:,i]
                    fit=minimize_scalar(lambda h:-delta(h)[keep].sum(),bounds=(0.,4.),method='bounded',options={'xatol':1.e-7})
                    assert fit.success
                    ll=delta(fit.x)
                    # Bound the grid-search approximation at the selected height.
                    check=curve(np.where(np.arange(len(widths))==i,fit.x,guess)[None,:,None,None])
                    assert np.argmax(check[keep].sum(0))==i
                    rows.append(dict(noise=label,clock=key,form=form,excluded=excluded,n=sum(len(x[0]) for x in mats),
                            peak_ppm=fit.x*1000,width_h=widths[i],delta_train=ll[keep].sum(),delta_test=ll[~keep].sum(),
                            height_refinement=ll[keep].sum()-exact[keep,i].sum()))
    data=pd.DataFrame(rows)
    data.to_csv(out/'shape_folds.csv',index=False,float_format='%.10g')
    res=[]
    for (n,c),d in data.groupby(['noise','clock']):
        def vals(tag):
            q=d[d.form==tag]
            r=q[q.excluded=='all'].iloc[0]
            return np.array([r.delta_train,q.loc[q.excluded!='late','delta_test'].sum(),r.width_h,r.peak_ppm,q.loc[q.excluded=='late','delta_test'].iloc[0]])
        limb,gauss=vals('limb'),vals('gaussian')
        res.append(dict(noise=n,clock=c,n=int(d.iloc[0].n),limb_logL=limb[0],gaussian_logL=gauss[0],
                        limb_minus_gaussian=limb[0]-gauss[0],held_limb=limb[1],held_gaussian=gauss[1],
                        held_difference=limb[1]-gauss[1],limb_fwhm_h=limb[2],gaussian_fwhm_h=gauss[2],
                        limb_peak_ppm=limb[3],gaussian_peak_ppm=gauss[3],late_limb=limb[4],late_gauss=gauss[4]))
    data_out=pd.DataFrame(res)
    data_out.to_csv(out/'shape.csv',index=False,float_format='%.9g')
    report=dict(test='Same fixed clocks, noise, exposure and marginal multiplicative quadratic baselines. No trial factor or model odds.',
            max_existing_loglike_difference=max(errors),max_height_refinement=data.height_refinement.max(),
            flat_noise=flat,representative={k:nominal[k] for k in params},clocks=phase)
    (out/'shape.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(data_out.round(2).to_string(index=False))
if __name__=='__main__':run(Path(sys.argv[1]))
