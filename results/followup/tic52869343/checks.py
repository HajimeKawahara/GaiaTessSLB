"""Forced templates, baseline and extraction checks, shifted phases and phase curve."""
from photo import *
from scripts.followup.inspect_secondary import box
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from astropy.io.votable import parse_single_table

def curves(s,col):
    d=np.load(f'lc{s}.npz')
    if col not in d:return None
    t=d.get('t_'+col,d['t'])
    y=d[col]
    cad=np.median(np.diff(t))
    m=np.isfinite(y)&(abs(y-np.median(y))<8*robust_sigma(y))
    return t[m],y[m],cad,robust_sigma(np.diff(y[m]))/np.sqrt(2)

def forced(lc,offset=0,width=.15,span=1.,degree=2,secondary=False,epoch=T,period=P):
    results=[]
    for s,v in lc.items():
        if v is None:continue
        t,y,cad,sigma=v
        for j,c in events(t,epoch+offset+period*.5*secondary,period):
            a,b=np.searchsorted(t,[c-span,c+span])
            x=t[a:b]-c
            core=x[abs(x)<.14]
            if (len(core)<.6*.28/cad or np.diff(core).max(initial=0)>max(.04,2.5*cad)
                    or min(sum(x<-.25),sum(x>.25))<10):continue
            if secondary:z=-box(x,0,width,cad)
            else:z=template(x[:,None]+np.linspace(-.45,.45,10)*cad,0,width).mean(axis=1)
            B=np.vander(x,degree+1)
            z-=B@np.linalg.lstsq(B,z,rcond=None)[0]
            results.append(dict(s=s,j=j,c=c,amp=z@y[a:b]/(z@z),err=sigma/np.linalg.norm(z)))
    return results

def avg(rows):
    if not rows:return (0,np.nan,np.nan,np.nan,np.nan)
    a=np.array([r['amp'] for r in rows]);w=np.array([r['err']**-2 for r in rows])
    m=w@a/w.sum();sd=w.sum()**-.5
    return len(rows),m,sd,m/sd,np.sum((a-m)**2*w)

def controls(col):
    lc={s:curves(s,col) for s in sectors}
    out=[]
    shifts=np.linspace(-P/2,P/2,1024,endpoint=False)
    shifts=shifts[(abs(shifts)>.35)&(abs(shifts)<P/2-.35)]
    real=forced(lc)
    if col=='weighted':pd.DataFrame(real).to_csv('amplitudes.csv',index=False)
    shifted=[forced(lc,offset=x) for x in shifts]
    def add(label,obs,ctrl=None):
        n,amp,err,snr,chi=avg(obs)
        r=dict(col=col,label=label,n=n,ppm=amp,error=err,snr=snr,chi2=chi)
        if ctrl is not None:
            z=np.array([avg(o)[3] for o in ctrl]);z=z[np.isfinite(z)]
            r.update(nctrl=len(z),at_least=int(sum(z>=snr)),max=z.max(),control_sd=robust_sigma(z))
            if label=='all':np.savez(f'shifts_{col}.npz',offset=shifts,snr=z)
        out.append(r)
    add('all',real,shifted)
    if col=='weighted':
        for label,fn in [('early',lambda s:s<100),('late',lambda s:s>100)]:
            add(label,[r for r in real if fn(r['s'])],[[r for r in group if fn(r['s'])] for group in shifted])
        for s in sectors:add(f'omit{s}',[r for r in real if r['s']!=s])
        for width in [.08,.11,.13,.16,.18,.225,.30]:add(f'width{width}',forced(lc,width=width))
        for span in [.75,1.,1.5]:
            for degree in [1,2,3]:add(f'baseline{span}_{degree}',forced(lc,span=span,degree=degree))
        add('catalog',forced(lc,epoch=t0+32*p,period=p))
        add('secondary',forced(lc,secondary=True))
        add('secondary_catalog',forced(lc,secondary=True,epoch=t1+32*p-p/2,period=p))
    return out

def phase():
    # TESS photon-counting blackbody approximation at the catalogue temperature.
    tab=parse_single_table('../../../data/raw/wd_model/tess_response.xml').to_table()
    wave=np.asarray(tab['Wavelength'])
    x=1.438776877e8/(wave*5821.4)
    w=np.asarray(tab['Transmission'])*wave**-4/np.expm1(x)
    coeff=np.trapezoid(w*x/(-np.expm1(-x)),wave)/np.trapezoid(w,wave)
    print('blackbody',coeff,coeff*62.1/299792.458*1e6)
    rng=np.random.default_rng(52869343)
    out=[]
    for col in ['weighted','1.6','SAP_FLUX','FLUX']:
        for degree in [1,2]:
            for background in ([False,True] if col in ['weighted','1.6'] else [False]):
                pieces=[];n=0
                for s in sectors:
                    v=curves(s,col)
                    if not v:continue
                    t,y,cad,sd=v
                    m=abs((t-T+P/4)%(P/2)-P/4)>1.+cad/2
                    t=t[m];y=y[m];n+=len(t)
                    angle=2*np.pi*(t-T)/P
                    design=np.column_stack([np.sin(angle),-np.cos(2*angle),np.cos(angle),np.sin(2*angle),y])/sd
                    B=np.vander((t-np.mean(t))/np.ptp(t),degree+1)
                    if background:
                        d=np.load(f'lc{s}.npz')
                        B=np.column_stack([B,np.interp(t,d['t'],d['bg'])])
                    res=design-B@np.linalg.lstsq(B,design,rcond=None)[0]
                    pieces.append(res.T@res)
                blocks=np.array(pieces)
                boot=rng.integers(len(blocks),size=(4000,len(blocks)))
                stats=np.concatenate([blocks.sum(axis=0,keepdims=True),blocks[boot].sum(axis=1)])
                beta=np.linalg.solve(stats[:,:4,:4],stats[:,:4,4:])[:,:,0]
                be,el,co,si=beta[0]
                sbe,sel,sco,ssi=beta[1:].std(axis=0)
                out.append(dict(col=col,degree=degree,background=background,n=n,beaming=be,sd_beaming=sbe,ellip=el,sd_ellip=sel,cos=co,sd_cos=sco,sin2=si,sd_sin2=ssi))
    pd.DataFrame(out).to_csv('phase.csv',index=False)

if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        a=list(pool.map(controls,['weighted','1.1','1.6','2.1','2.5','3.0','SAP_FLUX','FLUX']))
    pd.DataFrame(sum(a,[])).to_csv('sensitivity.csv',index=False)
    phase()
