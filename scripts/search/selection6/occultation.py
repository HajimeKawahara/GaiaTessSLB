"""Conditional secondary-eclipse timings for the TIC 274625582 check.

Use the same retarded relative positions at both conjunctions. The
template is a unit trapezoid between the four external and internal
contacts of the cold white dwarf. It tests for a drop in the light of
the secondary. There is no assumed flux ratio or atmospheric model.
"""
from math import sqrt
import numpy as np
from scipy.optimize import brentq,least_squares
from scipy.sparse import csr_matrix
from . import lens_curve as lc


def conjunction(orbit):
    def derivative(t):
        x,y,v,w=orbit.relative(t)
        return x*v+orbit.ci**2*y*w
    p=orbit.p
    t=brentq(derivative,.38*p,.62*p)
    delay=t-orbit.nearest()
    b,los=orbit.distances(t)
    r=orbit.radius_wd()/orbit.radius
    assert b<1.-r and los<0.
    def edge(radius,dt):
        return brentq(lambda d:orbit.distances(t+d)[0]-radius,*sorted((0.,dt)))
    edges=[edge(1.+r,-p/8.),edge(1.-r,-p/8.),edge(1.-r,p/8.),edge(1.+r,p/8.)]
    assert edges[0]<edges[1]<0.<edges[2]<edges[3]
    return delay,b,edges


def profiles(problem,base,steps):
    # Profile h=e cos(omega) at the fixed foreground ephemeris. It controls
    # the leading offset from half a period. Keep b fixed only for the
    # two chord solutions, in the same signed convention as the orbit fit.
    z=np.array([float(base[k]) for k in ('period_days','center_btjd','h','k','ci','K','node')])
    fixed=base['prescription']=='chord'
    b=float(base['fixed_b'] or 0.)*np.sign(z[4])
    subset=[2,3,5,6] if fixed else [2,3,4,5,6]
    def build(x):
        v=z.copy()
        v[subset]=x
        if fixed:
            v[4]=0.
            if b:
                for _ in range(4):
                    a=problem.unpack(v)
                    v[4]=b*a.r*(1.+a.k)/(a.a*(1.-a.e*a.e))
        return v
    value=z[subset]
    assert np.allclose(z,build(value))
    def model(x):
        return problem.residual(build(x))
    step=np.maximum(1.,abs(value))*1.e-5
    g=np.column_stack([(model(value+t)-model(value-t))/(2.*step[j])
                       for j,t in enumerate(np.diag(step))])
    cov=np.linalg.inv(g.T@g)
    sigma=sqrt(cov[0,0])
    ref=float(base['chi2'])
    assert np.isclose(ref,model(value)@model(value),atol=1.e-6)
    for i in range(-steps,steps+1):
        u=i*4./steps
        x=value+(u/sigma)*cov[:,0]
        if i:
            opt=least_squares(lambda y:model(np.r_[x[0],y]),x[1:],x_scale='jac',
                              max_nfev=75,ftol=1.e-9,gtol=1.e-9,xtol=1.e-9)
            assert opt.success
            x[1:]=opt.x
        v=build(x)
        row=problem.residual(v,True)
        orbit=problem.unpack(v)
        delay,height,edges=conjunction(orbit)
        delta=row['chi2']-ref
        assert delta>=-1.e-5
        yield dict(model_id=base['model_id'],index=i,sigma_h=sigma,coordinate=u,delta=delta,
                   period=v[0],front=v[1],h=v[2],k=v[3],ci=v[4],K=v[5],node=v[6],
                   al=row['chi2_al'],rv=row['chi2_rv'],foreground_b=row['b'],mass=orbit.m2,
                   phase=delay/v[0],lag_days=delay-.5*v[0],back=v[1]+delay,back_b=height,
                   first=edges[0],second=edges[1],third=edges[2],last=edges[3])


def integral(t,edges):
    # Area accumulated from the first contact. The transition times
    # on either side need not be exactly equal.
    a,b,c,d=np.moveaxis(edges[:,:,None],1,0)
    u=np.clip(t-a,0.,b-a)
    v=np.clip(t-c,0.,d-c)
    return .5*u*u/(b-a)+np.clip(t-b,0.,c-b)+v*(1.-.5*v/(d-c))


def evaluate(curve,centers,edges):
    """Signed depth in physical flux units. Dimming is negative."""
    t,cad=curve.t,curve.cad
    a=np.searchsorted(t,centers+edges[:,0]-cad*.5)
    b=np.searchsorted(t,centers+edges[:,3]+cad*.5)
    i=a[:,None]+np.arange(max(1,max(b-a)))
    ok=i<b[:,None]
    i=np.minimum(i,len(t)-1)
    x=t[i]-centers[:,None]
    h=(integral(x+.5*cad,edges)-integral(x-.5*cad,edges))/cad
    h[~ok]=0.
    assert h.min()>-1.e-8 and h.max()<1.+1.e-8
    width=(edges[:,2]+edges[:,3]-edges[:,0]-edges[:,1])*.5
    cover=h.sum(axis=1)*cad/width
    design=csr_matrix((h[ok],i[ok],np.r_[0,np.cumsum(b-a)]),shape=(len(centers),len(t)))
    projection=design@curve.a
    g=(h*h).sum(axis=1)
    if curve.ratio:
        g-=curve.ratio**2*lc.quadratic(h,i,curve.var,curve.coef)
    hess=g-np.sum((projection@curve.inv)*projection,axis=1)
    usable=(cover>=.78)&(cover<=1.22)&(hess>.002*g)&(hess>1.e-8)&((h>.05).sum(axis=1)>=2)
    w=np.maximum(hess,1.e-8)
    return np.column_stack(((design@curve.v)/w,curve.white/np.sqrt(w),cover,usable))
