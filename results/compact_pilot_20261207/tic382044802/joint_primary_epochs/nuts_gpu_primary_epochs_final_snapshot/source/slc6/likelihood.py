"""Epoch likelihood with marginalized baselines, astrometric offsets and signs.

Both signs of cos(i) are marginalized exactly, with equal isotropic prior
weight. This avoids relying on HMC crossings between mirrored inclinations.
Photometry and RV are invariant under that reflection. Linear sky position,
proper motion, colour and parallax zero-point nuisances are Gaussian-integrated.
"""
import numpy as np
import jax
jax.config.update("jax_enable_x64",True)
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from joint_slb.jax_fit import _event_likelihood
from .data import P_SEARCH
from .model import primary_curve,radial_velocity,photocentre_al,derived

SPECS = {
    "period":(P_SEARCH,.0002,21.69,21.72),
    "lambda0":(np.pi/2-.01,.01,1.3,1.85),
    "h":(.005,.005,-.1,.1), "k":(-.009,.005,-.1,.1),
    "cosi":(.016,.008,1e-8,.08), "node":(.8166,.03,-np.pi,np.pi),
    "m1":(1.362198,.18,.5,3.), "r1":(1.6083181,.15,.7,3.),
    "t1":(6630.0854,200.,4500.,8500.), "m2":(1.03,.08,.400001,1.299999),
    "t2":(10000.,5000.,3000.01,39999.9),
    "parallax":(4.3181,.03,2.,7.), "gamma":(36.42,.5,0.,80.),
    "q1":(.35,.2,.001,.999), "q2":(.3,.2,.001,.999),
    "third_light":(.015,.02,0.,.3),
    "log_rv_jitter":(np.log(.2),1.,-12.,2.3),
    "log_phot_jitter":(np.log(4e-5),1.,-16.,-5.),
    "log_red_amp":(np.log(1e-4),1.,-16.,-4.),
    "log_red_tau":(np.log(.12),1.,np.log(.01),np.log(2.)),
    "log_astrom_white":(np.log(.025),1.,-16.,0.),
    "log_astrom_transit":(np.log(.015),1.,-16.,0.),
}
KEYS=list(SPECS)
LOW=jnp.array([v[2] for v in SPECS.values()]); WIDTH=jnp.array([v[3]-v[2] for v in SPECS.values()])
_nom=jnp.array([v[0] for v in SPECS.values()]); _frac=(_nom-LOW)/WIDTH
CENTER=jnp.log(_frac)-jnp.log1p(-_frac)
SCALE=jnp.array([v[1] for v in SPECS.values()])/(WIDTH*_frac*(1-_frac))


def initial():
    return {k:v[0] for k,v in SPECS.items()}


def to_physical(z):
    logit=CENTER+SCALE*jnp.asarray(z)
    values=LOW+WIDTH*jax.nn.sigmoid(logit)
    jac=jnp.sum(jnp.log(WIDTH)+jnp.log(SCALE)+jax.nn.log_sigmoid(logit)+jax.nn.log_sigmoid(-logit))
    return {k:values[i] for i,k in enumerate(KEYS)},jac


def to_unconstrained(p):
    f=(jnp.array([p[k] for k in KEYS])-LOW)/WIDTH
    return (jnp.log(f)-jnp.log1p(-f)-CENTER)/SCALE


def transit_whiten(error,mask,matrix,white_jitter,transit_jitter):
    """Exact square-root whitening for diagonal + one common mode per transit."""
    variance=error**2+white_jitter**2
    inv=jnp.where(mask,1/jnp.sqrt(variance),0.)
    a=jnp.sum(inv**2,axis=1)
    root=jnp.sqrt(1+transit_jitter**2*a)
    factor=transit_jitter**2/(root*(1+root))
    scaled=matrix*inv[...,None]
    projection=jnp.sum(inv[...,None]*scaled,axis=1)
    whitened=scaled-inv[...,None]*(factor[:,None]*projection)[:,None,:]
    ld=jnp.sum(jnp.where(mask,jnp.log(variance),0.))+jnp.sum(jnp.log1p(transit_jitter**2*a))
    return whitened,ld


def marginal_gaussian(residual,design,logdet,n):
    """Residual can contain multiple alternative model columns; same nuisance prior."""
    D=jnp.eye(design.shape[1])+design.T@design
    v=design.T@residual
    solved=jnp.linalg.solve(D,v)
    chi=jnp.sum(residual**2,axis=0)-jnp.sum(v*solved,axis=0)
    return -.5*(chi+logdet+jnp.linalg.slogdet(D)[1]+n*jnp.log(2*jnp.pi))


class Likelihood:
    def __init__(self,data,oversample=15,order=40):
        self.data=data; self.oversample=oversample; self.order=order
        n=len(data["phot"]);size=max(len(e["time"]) for e in data["phot"])
        arrays={k:np.zeros((n,size)) for k in ["time","flux","error","exposure"]}
        mask=np.zeros((n,size),bool); centers=[]
        for j,event in enumerate(data["phot"]):
            count=len(event["time"]);mask[j,:count]=True;centers.append(event["center"])
            for key in arrays: arrays[key][j,:count]=event[key]
            arrays["time"][j,count:]=event["time"][-1];arrays["error"][j,count:]=1.
        self.phot={k:jnp.array(v) for k,v in arrays.items()}
        self.phot_mask=jnp.array(mask);self.centers=jnp.array(centers)
        self.rv={k:jnp.array(v) for k,v in data["rv"].items()}
        ast=data["ast"];cat=data["catalogue"]
        self.ast_time=jnp.array(ast["time"]);self.theta=jnp.deg2rad(jnp.array(ast["theta_deg"]))
        self.pf=jnp.array(ast["parallax_factor"])
        dt=ast["years_from_ref"];st,ct=np.sin(np.deg2rad(ast["theta_deg"])),np.cos(np.deg2rad(ast["theta_deg"]))
        self.pm_origin=np.array([float(cat["pmra"]),float(cat["pmdec"])])
        self.bias_mean=float(cat["tentative_parallax_bias"])
        self.ast_y=jnp.array(ast["al"]-dt*(self.pm_origin[0]*st+self.pm_origin[1]*ct)-self.bias_mean*ast["parallax_factor"])
        # The first four broad prior widths are 100 mas or mas/yr. Catalogue
        # proper motion is only a numerical origin; no catalogue covariance enters.
        design=np.column_stack([100*st,100*ct,100*dt*st,100*dt*ct,
                                ast["nu_eff_sigma"]*ast["colour_factor"],.02*ast["parallax_factor"]])
        count=len(ast["transit_ids"]);size=max(np.bincount(ast["transit_index"]))
        indices=np.zeros((count,size),int);amask=np.zeros((count,size),bool)
        for i in range(count):
            idx=np.flatnonzero(ast["transit_index"]==i);indices[i,:len(idx)]=idx;amask[i,:len(idx)]=True
        self.ast_indices=jnp.array(indices);self.ast_mask=jnp.array(amask)
        self.ast_error=jnp.array(np.where(amask,ast["error"][indices],1.))
        self.ast_design=jnp.array(design)[self.ast_indices]
        self.ast_n=len(ast["time"])
        star=data["star"]
        self.primary_mean=jnp.array([star["mass"],star["radius"],star["teff"]])
        self.primary_sigma=jnp.array([.15*star["mass"],.15*star["radius"],200.])

    def astrometry_loglikes(self,p):
        predictions=[]
        for sign in (1.,-1.):
            reflected={**p,"cosi":sign*p["cosi"]}
            predictions.append(p["parallax"]*self.pf+photocentre_al(self.ast_time,self.theta,reflected))
        residual=self.ast_y[:,None]-jnp.stack(predictions,axis=-1)
        matrix=jnp.concatenate([residual[self.ast_indices],self.ast_design],axis=-1)
        white,ld=transit_whiten(self.ast_error,self.ast_mask,matrix,
                               jnp.exp(p["log_astrom_white"]),jnp.exp(p["log_astrom_transit"]))
        white=white.reshape((-1,matrix.shape[-1]))
        return marginal_gaussian(white[:,:2],white[:,2:],ld,self.ast_n)

    def components(self,p):
        a=self.phot
        model=primary_curve(a["time"],p,a["exposure"],self.oversample,self.order)
        phot=jnp.sum(jax.vmap(_event_likelihood,in_axes=(0,0,0,0,0,0,None))(
            a["time"],a["flux"],a["error"],self.centers,self.phot_mask,model,p))
        var=self.rv["error"]**2+jnp.exp(2*p["log_rv_jitter"])
        residual=self.rv["velocity"]-radial_velocity(self.rv["time"],p)
        rv=-.5*jnp.sum(residual**2/var+jnp.log(2*jnp.pi*var))
        al=self.astrometry_loglikes(p)
        return dict(phot=phot,rv=rv,astrometry=logsumexp(al)-jnp.log(2.),
                    negative_cosi_probability=jax.nn.softmax(al)[1],rv_chi2=jnp.sum(residual**2/var))

    def log_prior(self,p):
        primary=jnp.array([p["m1"],p["r1"],p["t1"]])
        lp=-.5*jnp.sum(((primary-self.primary_mean)/self.primary_sigma)**2)
        lp-=.5*(p["third_light"]/.03)**2
        lp-=jnp.log(p["t2"])
        for key,scale in [("log_rv_jitter",1.),("log_phot_jitter",.001),("log_red_amp",.002),
                          ("log_astrom_white",.1),("log_astrom_transit",.1)]:
            lp+=p[key]-.5*(jnp.exp(p[key])/scale)**2
        return lp

    def potential(self,z):
        p,jac=to_physical(z); c=self.components(p)
        return -(c["phot"]+c["rv"]+c["astrometry"]+self.log_prior(p)+jac)
