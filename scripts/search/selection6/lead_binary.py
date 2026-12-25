"""Finite-source test with a shared dark-companion orbit.

Time is BJD TDB - 2457000. The positive line of sight points away
from the observer. Solve the two light times separately. The clock
parameter refers to minimum *apparent* projected separation, including
the different emission times of the two stars. Formal Gaia errors
enter the local profiles without extra jitter. This is a diagnostic.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import pi, sqrt, sin, cos, atan2, hypot, tau

import numpy as np
from astropy import constants as ac, units as au
from scipy.optimize import brentq, least_squares
from scipy.special import ellipe,ellipk

from .rv import fore

GM=ac.GM_sun.to_value(au.au**3/au.day**2)
C=ac.c.to_value(au.au/au.day)
AU=(au.au/au.day).to(au.km/au.s)
R=ac.R_sun.to_value(au.au)
LENS=4.*GM/(C*R)**2


@dataclass(frozen=True)
class Binary:
    p: float
    h: float  # e cos omega, primary
    k: float  # e sin omega, primary
    ci: float
    mass: float
    K: float
    node: float
    radius: float

    def __post_init__(self):
        e=hypot(self.h,self.k)
        n=tau/self.p
        sini=sqrt(1.-self.ci**2)
        a1=self.K*sqrt(1.-e*e)/(AU*n*sini)
        func=n*n*a1**3/GM
        mass2=brentq(lambda m:m**3-func*(self.mass+m)**2,0.,func+2.*self.mass+1.,xtol=1.e-14)
        w=atan2(self.k,self.h)
        a=a1*(1.+self.mass/mass2)
        for name,value in dict(e=e,w=w,n=n,si=sini,a1=a1,a=a,m2=mass2,
                               dt=fore(self.p,e,w),r=self.radius*R).items():
            object.__setattr__(self,name,value)

    def state(self,clock,scale):
        # clock is measured from the geometric conjunction at true
        # longitude pi/2. Add the delay to Kepler's equation itself.
        phase=(clock+self.dt)*self.n
        factor=scale*self.si*self.n/C
        cs,sn=cos(self.w),sin(self.w)
        q=sqrt(1.-self.e**2)
        u=self.e-factor*q*cs
        v=factor*sn
        target=phase+v*self.e
        E=target
        for _ in range(6):
            E=E-(E-u*np.sin(E)+v*np.cos(E)-target)/(1.-u*np.cos(E)-v*np.sin(E))
        s,c=np.sin(E),np.cos(E)
        x=scale*((c-self.e)*cs-q*s*sn)
        y=scale*((c-self.e)*sn+q*s*cs)
        dE=scale*self.n/(1.-self.e*c)
        dx=dE*(-s*cs-q*c*sn)
        dy=dE*(-s*sn+q*c*cs)
        rate=1.+self.si*dy/C
        return x,y,dx/rate,dy/rate,dy*self.si*AU

    def relative(self,clock):
        a=self.state(clock,self.a1)
        b=self.state(clock,self.a1-self.a)
        return tuple(x-y for x,y in zip(a[:4],b[:4],strict=True))

    def nearest(self):
        t=0.
        for _ in range(5):
            x,y,v,w=self.relative(t)
            t-=(x*v+self.ci**2*y*w)/(v*v+self.ci**2*w*w)
        return t

    def distances(self,t):
        x,y,_,_=self.relative(t)
        return np.hypot(x,self.ci*y)/self.r,y*self.si

    def contact(self,dt):
        def gap(t):
            return self.distances(dt+t)[0]-1.
        assert gap(0.)<0.
        return brentq(gap,-self.p/8.,0.),brentq(gap,0.,self.p/8.)

    def radius_wd(self):
        q=(self.m2/1.44)**(2./3.)
        return .0112*sqrt(1./q-q)


class Fit:
    """Enforce a common reflex displacement and velocity for a dark secondary."""
    def __init__(self,al,velocity,parallax_bias,mass,radius):
        self.t,self.y,self.err,self.base,_=al
        self.tr,self.yr,self.sr=velocity
        self.bias=parallax_bias
        self.mass=mass
        self.radius=radius
        # The measured annual parallax includes the additive catalog bias.
        self.rhs=(self.y-self.base[:,4]*self.bias)/self.err

    def unpack(self,z):
        p,c,h,k,ci,K,node=z
        return Binary(p,h,k,ci,self.mass,K,node,self.radius)

    def residual(self,z,full=False):
        binary=self.unpack(z)
        clock=z[1]
        dt=binary.nearest()
        x,y,*_=binary.state(self.t-clock+dt,binary.a1)
        s,c=self.base[:,:2].T
        orbital=sin(binary.node)*(x*s-y*c*binary.ci)+cos(binary.node)*(x*c+y*s*binary.ci)
        model=self.base.copy()
        model[:,4]+=orbital
        matrix=model/self.err[:,None]
        fit=np.linalg.lstsq(matrix,self.rhs,rcond=None)[0]
        ast=matrix@fit-self.rhs
        rv=binary.state(self.tr-clock+dt,binary.a1)[-1]
        gamma=np.average(self.yr-rv,weights=self.sr**-2)
        res=(rv+gamma-self.yr)/self.sr
        if not full:
            return np.r_[ast,res]
        b,los=binary.distances(dt)
        item=dict(period_days=binary.p,center_btjd=clock,lag_s=dt*86400.,
                  periastron_btjd=clock-dt-binary.dt,h=binary.h,k=binary.k,
                  e=binary.e,omega=binary.w,ci=binary.ci,inclination_deg=np.degrees(np.arccos(binary.ci)),
                  node=binary.node,K=binary.K,gamma=gamma,al=len(ast),rv=len(res),
                  chi2_al=ast@ast,chi2_rv=res@res,chi2=ast@ast+res@res,
                  plx=fit[4],plx_bias=self.bias,axis=fit[4]*binary.a1,
                  offset_ra=fit[0],offset_dec=fit[1],pmra=fit[2],pmdec=fit[3],
                  primary_mass=self.mass,primary_radius=self.radius,companion_mass=binary.m2,
                  wd_radius=binary.radius_wd(),orbit_au=binary.a,projected_a1=binary.a1*binary.si,
                  b=b,los=los,einstein_rsun=sqrt(LENS*binary.m2*los))
        if b<1.:
            early,late=binary.contact(dt)
            item.update(early=early,late=late,width=late-early)
        return item

    def solve(self,seed,clock=None,impact=None):
        # The argument "impact" constrains signed height at true longitude
        # pi/2. Store the actual minimum b from the retarded orbit as well.
        z=seed.copy()
        if clock is not None:
            z[:2]=clock
        start=2 if clock is not None else 0
        subset=[i for i in range(start,len(z)) if i!=4 or impact is None]
        def build(x):
            trial=z.copy()
            trial[subset]=x
            if impact is not None:
                trial[4]=0.
                if impact:
                    for _ in range(4):
                        m=self.unpack(trial)
                        trial[4]=impact*m.r*(1.+m.k)/(m.a*(1.-m.e*m.e))
            return trial
        p,c,*_=z
        lower=np.array([p-.052,c-1.,-.16,-.16,-.2,18.,z[6]-.6])
        upper=np.array([p+.052,c+1.,.16,.16,.2,36.,z[6]+.6])
        fit=least_squares(lambda x:self.residual(build(x)),z[subset],
                         bounds=(lower[subset],upper[subset]),x_scale='jac',max_nfev=120,
                         ftol=1.e-11,xtol=1.e-11)
        assert fit.success and not fit.active_mask.any(),(fit.message,fit.x)
        x=build(fit.x)
        ans=self.residual(x,True)
        ans.update(evaluations=fit.nfev,dof=fit.fun.size-len(subset)-6)
        return x,ans


@lru_cache(None)
def nodes(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (1.+x)*.5,w*.5


def intensity(z,a,u):
    """Half the angle integral around the lens of 1 - u + u mu.

    Let B = 1 - (z-a)^2 and D = 4za. Then mu^2 = B-D sin^2(theta/2).
    Use a complete elliptic integral for full rings. For arcs change
    variables by sin(theta/2) = sqrt(B/D) sin(phi).
    """
    z,a=np.broadcast_arrays(z,a)
    b=1.-(z-a)**2
    d=4.*z*a
    ok=b>0.
    full=(d<=b)&ok
    part=ok&~full
    out=np.zeros_like(b,dtype=float)
    out[full]=pi*(1.-u)+2.*u*np.sqrt(b[full])*ellipe(d[full]/b[full])
    m=b[part]/d[part]
    phi=np.sqrt(m)
    # The combination below has a finite limit at m=1.
    mu=2.*np.sqrt(d[part])*(ellipe(m)-(1.-m)*ellipk(np.minimum(m,1.-1.e-16)))
    out[part]=2.*(1.-u)*np.arcsin(phi)+u*mu
    return out


def finite(z,re,rwd,u=.6,n=14):
    """Brightness change from the two images, including occultation.

    Source angular radius is one. For radial coordinate x in Einstein
    radii, the minor image is occulted above 1/p-p for a lens p<1.
    For p>1 both images are occulted below p-1/p. Elsewhere only
    the major image survives (Agol 2002, astro-ph/0207228).
    """
    z,re=np.broadcast_arrays(np.asarray(z,float),np.asarray(re,float))
    assert (re>0.).all() and (z>=0.).all() and rwd>=0. and 0.<=u<=1.
    ori=z.shape
    z,re=z.ravel(),re.ravel()
    p=rwd/re
    edge=abs(p-1./p) if rwd>0. else np.full_like(z,np.inf)
    lower=np.maximum(0.,(z-1.)/re)
    upper=(z+1.)/re
    mesh=np.broadcast_to([.125,.5,2.,8.,32.,128.],(len(z),6))
    div=np.column_stack((lower,abs(z-1.)/re,edge,mesh,upper))
    div=np.sort(np.clip(div,lower[:,None],upper[:,None]),axis=1)
    i,j=np.nonzero(np.diff(div,axis=1)>0.)
    x0=div[i,j]
    h=div[i,j+1]-x0
    v,w=nodes(n)
    x=(x0[:,None]+h[:,None]*np.sin(v*pi/2.)**2).ravel()
    index=np.repeat(i,n)
    f=np.sqrt(x*x+4.)
    extra=2./(f*(x*x+2.+x*f))
    weight=np.where(x>=edge[index],extra,np.where(p[index]>=1.,-x,2.*extra))
    profile=intensity(z[index],re[index]*x,u)
    value=(weight*profile).reshape(len(i),n)@(w*pi/2.*np.sin(pi*v))
    integral=np.bincount(i,weights=h*value,minlength=len(z))
    return (2.*re**2*integral/(pi*(1.-u/3.))).reshape(ori)


def exposure(binary,t,cad,u=.6,inflate=1.,space=14,time=12):
    """Time from apparent conjunction. Split each exposure at the stellar limb."""
    shift=binary.nearest()
    enter,leave=binary.contact(shift)
    rwd=binary.radius_wd()*inflate/binary.radius
    def evaluate(when):
        dist,sep=binary.distances(when+shift)
        re=np.sqrt(LENS*binary.m2*sep)/binary.radius
        return finite(dist,re,rwd,u,space)*1.e6
    peak=float(evaluate(0.))
    t=np.asarray(t,float)
    if not len(t):
        return np.empty(0),peak
    a=t-cad/2.
    b=t+cad/2.
    # The last visible arc of an image disappears at the tangency of
    # the source and the projected boundary of the opaque disk.
    edges=[enter,leave]
    if rwd:
        for sign in (-1.,1.):
            def change(t):
                z,los=binary.distances(shift+t)
                re2=LENS*binary.m2*los/binary.radius**2
                return z-1.-sign*abs(re2/rwd-rwd)
            if change(0.)<0.:
                for limit in [-binary.p/8.,binary.p/8.]:
                    edges.append(brentq(change,*sorted([0.,limit])))
    cuts=np.column_stack((a,*[np.clip(c,a,b) for c in sorted(edges)],b))
    i,j=np.nonzero(np.diff(cuts,axis=1)>0.)
    h=cuts[i,j+1]-cuts[i,j]
    x,w=nodes(time)
    y=np.empty(len(i))
    for low in range(0,len(i),256):
        k=slice(low,low+256)
        y[k]=evaluate(cuts[i[k],j[k],None]+h[k,None]*x)@w
    return np.bincount(i,weights=h*y,minlength=len(t))/cad,peak
