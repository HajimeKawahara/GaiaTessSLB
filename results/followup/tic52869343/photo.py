"""Native aperture and independent PSF-weighted photometry."""
from cut import *
from scripts.common.pulse_search import robust_sigma, template
from scripts.search.search_compact import harmonic_residual
import json
r=json.loads(Path('search.json').read_text())['periodic']['8']
T,P=r['center_btjd'],r['period_days']
def events(t,epoch=T,period=P):
    for j in range(int(np.ceil((t.min()-epoch)/period)),int(np.floor((t.max()-epoch)/period))+1):
        yield j,epoch+j*period
def measure(t,y,c,d=.15,span=1.,degree=2):
    i=abs(t-c)<span
    x=t[i]-c
    if sum(abs(x)<d/2)<.55*d/np.median(np.diff(t)) or min(sum(x<-.25),sum(x>.25))<10:return np.nan,np.nan
    A=np.column_stack([template(x,0,d),np.vander(x,degree+1)])
    fit=np.linalg.lstsq(A,y[i],rcond=None)[0]
    return fit[0],robust_sigma(y[i]-A@fit)*np.linalg.norm(np.linalg.pinv(A)[0])
def extract(s):
    t,a,err,xy,w,h=cube(s)
    yy,xx=np.indices(a.shape[1:]);dist=np.hypot(xx-xy[0],yy-xy[1])
    img=np.median(a,axis=0)
    outer=(dist>3.5)&(img<np.percentile(img,50))
    bg=np.median(a[:,outer],axis=1)
    a-=bg[:,None,None]
    im=np.median(a,axis=0)
    print('s',s,'background',np.round(np.percentile(bg,[0,10,50,95,99,100]),1),'peak star',im.max())
    lc=dict(t=t,bg=bg)
    for radius in [1.1,1.6,2.1,2.5,3.]:
        mask=dist<radius
        f=a[:,mask].sum(axis=1)
        lc[str(radius)]=(f/np.median(f)-1)*1e6
    profile=np.maximum(im,0)*(dist<2.4)
    weights=profile/np.median(err,axis=0)**2
    f=a.reshape(len(t),-1)@weights.ravel()
    lc['weighted']=(f/np.median(f)-1)*1e6
    lc['err']=np.sqrt((err.reshape(len(t),-1)**2)@(weights.ravel()**2))/np.median(f)*1e6
    for ss,col,tt,y in data():
        if ss==s:
            lc[col]=y
            lc['t_'+col]=tt
    np.savez(f'lc{s}',**lc)
    for j,c in events(t):
        q=t0+(j+32)*p
        print(j,round(c,3),round(q,3),*[round(x) if np.isfinite(x) else '-' for x in [*measure(t,lc['weighted'],c),*measure(t,lc['weighted'],q),measure(t,lc['1.6'],c)[0],measure(t,lc['2.5'],c)[0],measure(t,bg,c)[0]*100,measure(lc.get('t_FLUX',t),lc.get('FLUX',lc['weighted']),c)[0]]])
if __name__=='__main__':
    for s in sectors:extract(s)
