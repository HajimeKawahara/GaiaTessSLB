"""Plot follow-up of the periodic trigger, with sky-aligned TESS differences."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.wcs import WCS
from astropy.io import fits
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scripts.search.selection5_repeat import (DEST,T0,P,SID,pv,images,ROOT,read,dump,measure,template,stack)
from scripts.search.selection3_review import clean

D=json.loads((DEST/'diagnostics.json').read_text())
WIDTH=D['rv']['central_duration_days']
pv.PIX=DEST/'pixels'
N=30
north,east=np.mgrid[-N:N+1,-N:N+1]/10.
core=np.hypot(north,east)<1.9


def difference(record,folder=None,width=WIDTH,window=1.5):
    s=record['sector']
    r=json.loads(next((folder or pv.PIX).glob(f'*_s{s:04d}_*.json')).read_text())
    x0,y0=r['target_pixel']
    tc=record['center']
    with fits.open(ROOT/r['cutout_path']) as h:
        d=h[1].data
        mask=(d['QUALITY']==0)&np.isfinite(d['TIME'])&(abs(d['TIME']-tc)<window)
        mask&=np.all(np.isfinite(d['FLUX']),axis=(1,2))&np.any(d['FLUX']!=0,axis=(1,2))
        t=d['TIME'][mask].astype(float)
        y=d['FLUX'][mask].astype(float)
        cd=WCS(h[2].header).pixel_scale_matrix
    yy,xx=np.indices(y.shape[1:])
    radius=np.hypot(xx-x0,yy-y0)
    y-=np.median(y[:,radius>3],axis=1)[:,None,None]
    aperture=y[:,radius<1.6].sum(axis=1)
    norm=np.median(aperture)
    y=y.reshape(len(y),-1)/norm
    hp=template(t,tc,width)
    X=np.column_stack([np.ones(len(t)),t-tc,(t-tc)**2,hp])
    keep=(abs(aperture/norm-1)<.05)|(hp>0)
    coeff=np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
    xy=np.linalg.solve(cd,np.stack([east.ravel(),north.ravel()])*21/3600)
    pos=(xy[::-1]+np.array([[y0],[x0]])).reshape(2,*east.shape)
    return np.stack([map_coordinates(m.reshape(9,9),pos,order=1,mode='nearest')
                     for m in [coeff[0],1e6*coeff[-1]]])


def locate(pair):
    ref,delta=pair
    def resid(v):
        du,dv,amp,bg=v
        xy=np.array([north[core]-dv,east[core]-du])*10+N
        return delta[core]-amp*map_coordinates(ref,xy,order=1)-bg
    return least_squares(resid,[0.,0.,900.,0.],bounds=([-1.2,-1.2,0.,-np.inf],[1.2,1.2,np.inf,np.inf])).x


def fold(ax,series,shift,color,title):
    rows=measure(series,WIDTH,shift,radius='1.1')
    ts=[];ys=[];weights=[]
    for r in rows:
        _,t,d=next(item for item in series if item[0]==r['sector'])
        dt=t-r['center']
        sel=abs(dt)<.55
        x=dt[sel]/1.5
        a,b,c=r['baseline']
        ts.extend(24*dt[sel])
        ys.extend((d['1.1'][sel]-a-b*x-c*x*x)*1e3)
        weights.extend(np.full(len(x),r['error']**-2))
    t,y,w=map(np.asarray,[ts,ys,weights])
    ax.scatter(t,y,alpha=.25,c='#8292a2',s=7,edgecolors='none',rasterized=True)
    for c in np.arange(-11.25,11.26,.75):
        k=abs(t-c)<.375
        if k.sum()<3:continue
        mean=np.average(y[k],weights=w[k])
        error=np.sqrt(np.average((y[k]-mean)**2,weights=w[k])/(k.sum()-1))
        ax.errorbar(c,mean,error,marker='o',ms=4,color=color,lw=1,capsize=1.6)
    ax.axhline(0,lw=.8,c='#687482')
    ax.axvspan(-12*WIDTH,12*WIDTH,color=color,alpha=.10)
    ax.set(xlim=(-11.7,11.7),ylim=(-2.8,2.8),xlabel='Time from conjunction (h)',ylabel='Relative flux (ppt)')
    ax.set_title(title,loc='left',fontsize=11,weight='bold')
    return stack(rows)


def run():
    series=images()
    records=measure(series,WIDTH)
    data=np.array([difference(r) for r in records])
    weights=np.array([r['error']**-2 for r in records])
    mean=np.average(data,axis=0,weights=weights)
    best=locate(mean)
    rng=np.random.default_rng(20261219)
    trials=np.array([locate(np.average(data[ix],axis=0,weights=weights[ix])) for ix in rng.integers(len(data),size=(500,len(data)))])
    np.savez_compressed(DEST/'sky_stack.npz',east=east,north=north,per_cycle=data,weights=weights,
                        median_and_difference=mean,bootstrap=trials)
    result=dict(method='Fit a shifted and scaled mean stellar profile in a radius of 1.9 TESS pixels. The east and north offsets use 21 arcsec per pixel. The bootstrap resamples observed cycles.',
                parameters=['east_pixels','north_pixels','scale_ppm','background_ppm_per_pixel'],
                fitted=best.tolist(),bootstrap_p16_p50_p84=np.percentile(trials,[16,50,84],axis=0).tolist())
    plt.rcParams.update({'font.size':9.5,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#263950','axes.titlecolor':'#223751','text.color':'#223751'})
    fig=plt.figure(figsize=(11.2,8.2),layout='constrained')
    g=fig.add_gridspec(3,4,height_ratios=[1.1,1,1])
    fig.suptitle('TIC 52869343    /    Gaia DR4 5583084926455785728     •     Candidate self-lensing binary',
                 fontsize=15,weight='bold',x=.055,ha='left')
    ax=fig.add_subplot(g[0,:2])
    rv=read(DEST/'rv_fit.csv')
    t,v,err=np.array([[float(r[k]) for k in ['btjd','rv_kms','err_kms']] for r in rv]).T
    ax.errorbar(((t-T0)/P+.5)%1-.5,v,err,fmt='o',ms=3,lw=.8,color='#1c6680')
    phase=np.linspace(-.5,.5,401)
    gamma,k,tc,period=D['rv']['values']
    ax.plot(phase,gamma-k*np.sin(2*np.pi*phase),color='#e5754c',lw=1.1)
    ax.axvline(0,lw=.8,c='#687482',ls=':')
    ax.set(xlabel='Orbital phase from the TESS peak',ylabel='Radial velocity (km/s)',xlim=(-.5,.5))
    ax.set_title('Gaia velocities at the TESS period of 16.61875 d',loc='left',fontsize=11,weight='bold')
    ax=fig.add_subplot(g[0,2:])
    rows=measure(series,WIDTH,radius='1.1')
    val=stack(rows)
    x=np.arange(1,len(rows)+1)
    ax.errorbar(x,[r['height']*.001 for r in rows],[r['error']*.001 for r in rows],
                fmt='o',capsize=2,color='#116864',lw=1.2,ms=4)
    ax.axhline(0,lw=.8,c='#687482')
    ax.axhspan((val['height']-val['error'])/1e3,(val['height']+val['error'])/1e3,color='#116864',alpha=.13)
    ax.set_xticks(x,[str(r['sector']) for r in rows])
    ax.set(xlabel='TESS sector in chronological order',ylabel='Pulse height (ppt)')
    ax.set_title('Individual conjunctions in a 1.1-pixel aperture',loc='left',fontsize=11,weight='bold')
    result['primary']=fold(fig.add_subplot(g[1,:2]),series,0.,'#116864','Foreground conjunction')
    result['secondary']=fold(fig.add_subplot(g[1,2:]),series,P/2,'#9c5447','Opposite phase for a circular orbit')
    for i,(a,label) in enumerate(zip(mean,['Stellar profile','Difference image'])):
        ax=fig.add_subplot(g[2,2*i:2*i+2])
        if i:
            vmax=np.max(abs(a))
            opts=dict(vmin=-vmax,vmax=vmax,cmap='RdBu_r')
        else:opts=dict(cmap='cividis')
        im=ax.imshow(a,extent=[-3.05,3.05,-3.05,3.05],origin='lower',**opts)
        ax.plot(0,0,'+',color='white' if not i else '#1a232a',ms=10,mew=1.2)
        if i:ax.plot(*best[:2],'o',color='black',mfc='none',ms=7)
        ax.set(xlim=(3,-3),ylim=(-3,3),xlabel='East (TESS pixels)',ylabel='North (TESS pixels)')
        ax.set_title(label,loc='left',weight='bold',fontsize=11)
        fig.colorbar(im,ax=ax,shrink=.82,label='ppm per pixel' if i else 'Fraction of aperture flux')
    dump(DEST/'localization.json',clean(result))
    fig.savefig(DEST/'candidate.png',dpi=170)
    fig.savefig(DEST/'candidate.pdf')
    print(result)


if __name__=='__main__':
    run()
