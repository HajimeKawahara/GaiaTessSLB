"""Local orbit predictions from Gaia alone for already selected stars.

Profile the linear motion, parallax, sky angle and the signed velocity
coefficient. The sign of K fixes which of the two possible conjunctions
has the companion in front. For astrometry only, keep both node choices.
No TESS epoch, duration or fitted period is supplied to the optimizer.
"""
import math

import numpy as np
from scipy.optimize import least_squares

from . import dynamics
from .rv import fore,rv,wrap

MAX_E=.97
AU_DAY=149597870.7/86400.


def eccentric(x,y):
    fac=MAX_E/np.sqrt(1.+x*x+y*y)
    return np.hypot(x,y)*fac,np.arctan2(y,x)


def decode(z):
    p,c,x,y=z[:4]
    ci=z[4] if len(z)>4 else 0.
    e,w=eccentric(x,y)
    return p,e,w,c-fore(p,e,w),ci


def event(z,other=False):
    """Return the foreground or the adjacent opposite epoch, as a continuous function."""
    if not other:
        return z[1]
    p,e,w,tp,_=decode(z)
    return z[1]+(tp+fore(p,e,w+np.pi)-z[1])%p


def jacobian(z,other):
    result=np.zeros((2,len(z)))
    result[0,0]=1.
    result[1,1]=1.
    if other:
        for i in [0,2,3]:
            h=1.e-5
            u=np.zeros_like(z)
            u[i]=h
            result[1,i]=(event(z+u,True)-event(z-u,True))/(2.*h)
    return result


def covariance(fit):
    # Profiled residual Jacobian, with the linear parameters projected out.
    jac=fit.jac
    sigma=np.linalg.norm(jac,axis=0)
    if min(sigma)<=0.:
        return None
    u,s,v=np.linalg.svd(jac/sigma,full_matrices=False)
    if min(s)<1.e-8*max(s):
        return None
    post=(v.T/s)/sigma[:,None]
    return post@post.T


class Conjunction:
    def __init__(self,astrom,vel,anchor):
        self.t,self.al,self.err,self.base,_=astrom
        self.rv_t,self.rv_y,self.rv_err=vel[:3]
        self.joint=len(self.rv_t)>=9
        self.p=float(anchor['p'])
        self.dp=float(anchor['dp'])
        self.epoch=np.median(self.t)
        self.span=min(.06*self.p,max(6.*self.dp,.0003*self.p))
        e=min(float(anchor['e']),.96)
        om=float(anchor['omega'])
        center=anchor['tp']+fore(self.p,e,om)
        self.c0=self.epoch+wrap(center-self.epoch,self.p)
        r=e/np.sqrt(MAX_E**2-e**2)
        self.init=np.array([self.p,self.c0,r*np.cos(om),r*np.sin(om),anchor['ci']])
        self.rhs=self.al/self.err

    def evaluate(self,z,details=False):
        p,e,w,tp,ci=decode(z)
        basis=dynamics.apparent(self.t,self.base,p,e,w,tp,ci)/self.err[:,None]
        co=np.linalg.lstsq(basis,self.rhs,rcond=None)[0]
        al=basis@co-self.rhs
        data=dict(al_chi2=float(al@al),offset_east=co[0],offset_north=co[1],
                  pm_east=co[2],pm_north=co[3],parallax=co[4],axis=np.hypot(*co[5:]),
                  east_coeff=co[5],north_coeff=co[6])
        residuals=al
        if self.joint:
            shape=rv((p,1.,e,w,tp,0.),self.rv_t)
            a=np.column_stack([shape,np.ones_like(shape)])/self.rv_err[:,None]
            b=self.rv_y/self.rv_err
            k,g=np.linalg.lstsq(a,b,rcond=None)[0]
            residual=a@[k,g]-b
            residuals=np.r_[residuals,residual]
            data.update(signed_k=k,gamma=g,rv_chi2=residual@residual)
        if not details:
            return residuals
        data.update(chi2=residuals@residuals,period_days=p,eccentricity=e,omega_rad=w,
                    periastron_btjd=tp,cos_i=ci,inclination_deg=np.degrees(np.arccos(ci)))
        return data

    def optimize(self,central,initial):
        width=self.span
        n=4 if central else 5
        low=np.array([self.p-width,self.c0-.56*self.p,-8.,-8.,-.8])[:n]
        high=np.array([self.p+width,self.c0+.56*self.p,8.,8.,.8])[:n]
        x=np.asarray(initial[:n])
        if not central and len(x)==4:
            x=np.r_[x,0.]
        clipped=np.clip(x,low+1.e-7*(high-low),high-1.e-7*(high-low))
        return least_squares(self.evaluate,clipped,bounds=(low,high),x_scale='jac',max_nfev=350)

    def solve(self):
        # A circular start and two displaced periods guard against a local
        # minimum. Tune none of the seeds with a photometric phase.
        seeds=[self.init,self.init*np.array([1.,1.,0.,0.,1.])]
        for side in [-1.,1.]:
            trial=self.init.copy()
            trial[0]+=side*min(self.span*.50,self.dp)
            seeds.append(trial)
        free=[self.optimize(False,z) for z in seeds]
        best=min(free,key=lambda m:m.cost)
        exact=[self.optimize(True,z) for z in (best.x,self.init,seeds[1])]
        central=min(exact,key=lambda m:m.cost)
        restarted=False
        if central.cost<best.cost:
            restarted=True
            free.append(self.optimize(False,central.x))
            best=min(free,key=lambda m:m.cost)
        return {'free':best,'central':central},dict(seeds=len(seeds),restarted=restarted,
            ordered=bool(best.cost<=central.cost+.00005),delta=2.*(central.cost-best.cost))

    def summaries(self,star,bias,common,solutions):
        a=len(self.t)
        m=len(self.rv_t) if self.joint else 0
        for geometry,fit in solutions.items():
            central=geometry=='central'
            data=self.evaluate(fit.x,True)
            pars=(14 if self.joint else 12)-int(central)
            rx=a+m-pars
            assert rx>0
            cov=covariance(fit)
            p,e,w,tp,ci=decode(fit.x)
            plx=data['parallax']-bias
            # K for a dark photocentre, corrected for the release PLX bias.
            dk=(math.tau*AU_DAY/p*data['axis']/plx*np.sqrt((1-ci*ci)/(1-e*e))
                if plx>0. else None)
            velocity=abs(data['signed_k']) if self.joint else dk
            extra=dict(pivot=self.epoch,initial_tc=self.c0,period_half_range=self.span,
                       fit_dof=rx,chi2dof=data['chi2']/rx,astrometric_k=dk,parallax_bias=bias,
                       expected_k=velocity,velocity_fit=self.joint,jac_ok=cov is not None,
                       converged=bool(fit.success),bound=bool(np.any(fit.active_mask)),
                       evaluations=fit.nfev,geometry=geometry)
            # Keep the opposite side as a comparison even if the RV sign is measured.
            for other in [False,True]:
                predicted=(bool(data['signed_k']<0.)==other) if self.joint else None
                label=('foreground' if predicted else 'opposite') if self.joint else ('node1' if other else 'node0')
                center=event(fit.x,other)
                omega=w+math.pi*other
                item=dict(data,**extra,**common,node=label,reverse=other,center_btjd=center,
                          conjunction_omega=omega)
                if cov is not None:
                    g=jacobian(fit.x,other)
                    pp,cc=(g@cov@g.T)
                    # C= [[var(P), cov(P,t0)], [cov(P,t0), var(t0)]].
                    assert pp[0]>0 and cc[1]>0.
                    item.update(sigma_period=np.sqrt(pp[0]),sigma_tc=np.sqrt(cc[1]),
                                covariance_pt=pp[1])
                if velocity is not None and 1.e-5<velocity<5000.:
                    item.update(dynamics.scales(star,[p,velocity,e,omega,tp,0.],ci))
                yield item


def solve(star,anchor,al,vel,bias):
    fit=Conjunction(al,vel,dict(anchor,ci=np.cos(np.radians(float(star['inclination_deg'])))))
    models,meta=fit.solve()
    return list(fit.summaries(star,bias,meta,models))
