"""Fixed-time TESS difference images, PRF localization and same-sector injections."""
from photo import *
from scripts.pixels.inspect_prf_centroids import Fitter,TESS_PRF,PRFROOT,sky_matrix,difference
from scripts.followup.inspect_secondary import box
from concurrent.futures import ProcessPoolExecutor
import sys
from scipy.optimize import minimize

def masks(t,c,d,cad):
    x=t-c
    m=[abs(x)<d/2,(x>=-1.5*d)&(x<=-d/2),(x>=d/2)&(x<=1.5*d)]
    if all(a.sum()>=max(4,.70*d/cad) and np.diff(t[a]).max(initial=0)<max(.04,2.5*cad) for a in m):
        return m

def setup(s):
    t,a,err,xy,wcs,h=cube(s)
    d=np.load(f'lc{s}.npz')
    good=(abs(d['weighted'])<8*robust_sigma(d['weighted']))&(d['err']>0)
    t=t[good]
    i,j=np.rint(xy).astype(int)-4
    a=a[good,j:j+9,i:i+9]
    err=err[good,j:j+9,i:i+9]
    cam,ccd,col,row=detector(xy,h)
    prf=TESS_PRF(cam,ccd,s,col,row,localdatadir=str(PRFROOT))
    yy,xx=np.indices((9,9))
    a-=np.median(a[:,np.hypot(xx-4,yy-4)>3.5],axis=1)[:,None,None]
    noise=np.median(err,axis=0)
    f=Fitter(prf,noise)
    ref=f.fit(np.median(a,axis=0),xy-[i,j])
    J=sky_matrix(wcs,ref['xy']+[i,j])
    return t,a,f,ref,J,xy-[i,j]

def one(s):
    t,a,f,ref,J,cat=setup(s)
    cad=np.median(np.diff(t))
    signal=f.prf.locate(*ref['xy'],(9,9))*ref['amplitude']*1e-6
    b=f.project(signal.ravel()/f.noise)
    def forced(img):
        return f.project(img.ravel()/f.noise)@b/(b@b)
    phase=(t-T+P/4)%(P/2)-P/4
    for sign in [1,-1]:
        ref0=T if sign>0 else T+P/2
        width=.15
        amp=1000. if sign>0 else 300.
        valid=np.array([c for c,x in zip(t,t*0+phase) if abs(x)>3*width])
        valid=[x for x in valid[::max(1,int(.04/cad))] if masks(t,x,width,cad)]
        for cycle,c in events(t,ref0):
            win=masks(t,c,width,cad)
            if win is None:continue
            rng=np.random.default_rng(52869343+1000*s+cycle+200*(sign<0))
            name=('p' if sign>0 else 's')+str(cycle)
            obs=sign*difference(a,win)
            fit=f.fit(obs,ref['xy'])
            offset=J@(fit['xy']-ref['xy'])
            ctrls=[];mock=[];tails=[];amps=[]
            for cc in rng.choice(valid,67,replace=False):
                m=masks(t,cc,width,cad)
                shape=template(t,cc,width) if sign>0 else box(t,cc,width,cad)
                d=sign*difference(a,m)
                ctrls.append(d)
                inject=d+amp*difference(shape,m)*signal
                trial=f.fit(inject,ref['xy'])
                mock.append(J@(trial['xy']-ref['xy']))
                tails.append([cc,trial['boundary'],trial['success']])
                amps.append(forced(d))
            mid=np.median(mock,axis=0)
            tail=(1+np.sum(np.linalg.norm(mock-mid,axis=1)>=np.linalg.norm(offset-mid)))/68
            print(name,s,np.round(offset,1),round(tail,2),round(forced(obs)),round(robust_sigma(amps)),fit['boundary'],flush=True)
            np.savez(f'pixels/{name}.npz',s=s,c=c,cycle=cycle,sign=sign,diff=obs,model=fit['model'],reference=ref['model'],
                     ref=ref['xy'],cat=cat,J=J,noise=f.noise,target=signal,controls=ctrls,offset=offset,tail=tail,amp=forced(obs),
                     amp_std=robust_sigma(amps),mock=mock,tests=tails,success=fit['success'],boundary=fit['boundary'])
if __name__=='__main__':
    Path('pixels').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool:list(pool.map(one,sectors))
