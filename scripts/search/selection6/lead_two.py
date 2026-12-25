"""Joint two-template fit on common samples with out-of-pulse covariance.

Train the white plus Matérn kernel away from both pulse supports. Keep
the local time and component nuisance space fixed for the one- and
two-template comparisons. Estimate additional scatter from *pairs* at
other times with identical separation and fitted noise parameters.
"""
from types import SimpleNamespace
import numpy as np
from scipy.linalg import solve_triangular
from . import red_model as red
from .chord_test import chord,U

PAD=1.15
SPACING=1./48.


def paired(t,y,pc,cad,centers,widths,mu):
    mid=np.mean(centers)
    left,right=np.searchsorted(t,[min(centers)-PAD,max(centers)+PAD])
    d=t[left:right]-mid
    if len(d)<45:
        return
    stride=max(1,round(SPACING/cad))
    steps=np.rint(d/(stride*cad))
    first=np.r_[0,np.flatnonzero(np.diff(steps))+1]
    n=np.diff(np.r_[first,len(d)])
    if len(n)<42:
        return
    shapes=[]
    coverage=[]
    for c,w,z in zip(centers,widths,mu,strict=True):
        h=chord(d,c-mid,w,cad,z)
        area=w*(1.-U+U*z*np.pi/4.)/(1.-U+U*z)
        rho=h.sum()*cad/area
        if not (.85<=rho<=1.15) or (h>.02).sum()<2:
            return
        shapes.append(h)
        coverage.append(rho)
    Z=np.column_stack((np.ones(len(d)),d,d*d,pc[left:right]))
    obs=np.column_stack((d,y[left:right],*shapes,Z))
    b=np.add.reduceat(obs,first,axis=0)/n[:,None]
    time=b[:,0]
    guard=np.all(abs(time[:,None]-(np.array(centers)-mid))>np.array(widths)*.5+.055,axis=1)
    assert not (abs(b[guard,2:4])>1.e-8).any()
    if min(sum(time<min(centers)-mid-.2),sum(time>max(centers)-mid+.2))<7:
        return
    return SimpleNamespace(t=time,y=b[:,1],T=b[:,2:4],X=b[:,4:],train=guard,
                           e=np.sqrt(stride/n),coverage=coverage,dt=stride*cad)


def solve(x,fit):
    scale=fit['noise']
    K=np.diag(x.e*x.e)
    if fit['ratio']:
        K+=fit['ratio']**2*red.ker(np.subtract.outer(x.t,x.t),fit['length'])
    y=solve_triangular(np.linalg.cholesky(K),np.column_stack((x.y,x.T,x.X)),lower=True)/scale
    q=red.basis(y[:,3:])
    v=y[:,:3]-q@(q.T@y[:,:3])
    a,b=v[:,1:],v[:,0]
    p=a.T@a
    norm=np.linalg.norm(y[:,1:3],axis=0)
    if min(np.diag(p)/norm**2)<.002 or np.linalg.cond(p)>1.e5:
        return
    cov=np.linalg.inv(p)
    amp=cov@(a.T@b)
    return amp,cov


def inflate(pairs):
    """Winsorize standardized off-window amplitudes; only enlarge errors."""
    residual=[]
    for value,cov in pairs:
        residual.append(np.linalg.solve(np.linalg.cholesky(cov),value))
    a=np.stack(residual)
    bias=np.median(a,axis=0)
    h=a-bias
    scale=np.maximum(1.,1.4826*np.median(abs(h),axis=0))
    robust=np.clip(h,-4.*scale,4.*scale)
    m=robust.T@robust/len(robust)
    v,Q=np.linalg.eigh(m)
    return bias,(Q*np.maximum(v,1.))@Q.T


def measure(curve,centers,widths,mu):
    time,flux,pc,cad=curve
    x=paired(*curve,centers,widths,mu)
    if x is None:
        return dict(status='sampling')
    kernel=red.learn(x)
    if not kernel:
        return dict(status='training')
    nominal=solve(x,kernel)
    if nominal is None:
        return dict(status='rank')
    comparison=[]
    origin=np.array(centers)
    mid=origin.mean()
    # Avoid injecting either selected window into a control's baseline.
    for t in np.arange(time[0],time[-1],max(.12,np.ptp(time)/72)):
        if abs(t-mid)<PAD+np.ptp(origin)+max(widths):
            continue
        y=paired(*curve,origin+t-mid,widths,mu)
        if y is not None:
            a=solve(y,kernel)
            if a is not None:
                comparison.append(a)
    meta=dict(controls=len(comparison),samples=len(x.t),**kernel,coverage_up=x.coverage[0],
              coverage_down=x.coverage[1])
    if len(comparison)<16:
        return dict(meta,status='off-window coverage')
    bias,m=inflate(comparison)
    b,cov=nominal
    L=np.linalg.cholesky(cov)
    cal=b-L@bias
    C=L@m@L.T
    assert np.linalg.eigvalsh(C-cov).min()>=-1.e-7*max(np.diag(C))
    row=dict(meta,status='measured')
    for label,z,A in [('raw',b,cov),('adj',cal,C)]:
        row.update({label+'_'+k:v for k,v in stats(z,A).items()})
    return row


def stats(h,C):
    y,z=h
    a,b=np.sqrt(np.diag(C))
    corr=C[0,1]/(a*b)
    cost=h@np.linalg.solve(C,h)
    # Fixing the amplitude of the other peak to zero changes the estimate
    # of this peak. These quantities use the same data and the same baseline.
    return dict(up=y,down=z,up_error=a,down_error=b,correlation=corr,
                up_z=y/a,down_z=z/b,up_alone=y-z*corr*a/b,down_alone=z-y*corr*b/a,
                up_alone_error=a*np.sqrt(1.-corr*corr),down_alone_error=b*np.sqrt(1.-corr*corr),
                improvement=cost)


def combine(data,model,expected):
    p=np.zeros((2,2))
    q=np.zeros(2)
    cost=0.
    for r in data:
        def get(k):
            return float(r[model+'_'+k])
        a,b,d=get('up_error'),get('down_error'),get('correlation')
        inv=np.linalg.inv([[a*a,d*a*b],[d*a*b,b*b]])
        h=np.array([get('up'),get('down')])
        p+=inv
        q+=inv@h
        cost+=h@inv@h
    C=np.linalg.inv(p)
    fit=C@q
    row=stats(fit,C)
    row.update(chi2=cost-row['improvement'],predicted=expected,
               fixed_up=2*expected*q[0]-expected**2*p[0,0],
               cost_expected=(fit[0]-expected)**2/C[0,0])
    return row
