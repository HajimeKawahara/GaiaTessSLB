"""Epoch AL replaces the old catalogue term; inclinations marginalized exactly."""
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from joint_slb.fit import SPECS as OLD_SPECS
from joint_slb import jax_fit
from slc6.likelihood import Likelihood as EpochBase,transit_whiten,marginal_gaussian
from slc6.parallel_ou import parallel_ou
from . import model
from .data import BASE,TREF
from joint_slb.model import EPOCH


class Transform:
    def __init__(self,full=True):
        specs={k:v for k,v in OLD_SPECS.items() if k!='parallax_bias'}
        specs.update(period=(79.60339182785012,.0002,79.,80.2),
            lambda0=(np.pi/2,.005,1.1,2.1),cosi=(.006,.003,1e-8,.025),node=(3.04,.02,-np.pi,np.pi),
            log_astrom_white=(np.log(.025),1.,-16.,0.),log_astrom_transit=(np.log(.02),1.,-16.,0.))
        if full:
            specs.update(log_qlp_red_amp=(np.log(.001),1.,-16.,-3.),
                log_qlp_red_tau=(np.log(.15),1.,np.log(.02),np.log(2.)),
                log_qlp_error_scale=(0.,.1,-.6,.6),log_qlp_signal_scale=(0.,.1,-.6,.6))
        self.specs=specs;self.keys=list(specs)
        self.low=jnp.array([v[2] for v in specs.values()]);self.width=jnp.array([v[3]-v[2] for v in specs.values()])
        nominal=jnp.array([v[0] for v in specs.values()]);frac=(nominal-self.low)/self.width
        self.center=jnp.log(frac)-jnp.log1p(-frac)
        self.scale=jnp.array([v[1] for v in specs.values()])/(self.width*frac*(1-frac))

    def physical(self,z):
        logits=self.center+self.scale*jnp.asarray(z);val=self.low+self.width*jax.nn.sigmoid(logits)
        jac=jnp.sum(jnp.log(self.width)+jnp.log(self.scale)+jax.nn.log_sigmoid(logits)+jax.nn.log_sigmoid(-logits))
        return dict(zip(self.keys,val)),jac

    def unconstrained(self,p):
        f=(jnp.array([p[k] for k in self.keys])-self.low)/self.width
        return (jnp.log(f)-jnp.log1p(-f)-self.center)/self.scale

    def initial(self):
        p={k:v[0] for k,v in self.specs.items()}
        with np.load(BASE/'joint_model/nuts_gpu_samples.npz') as a:
            for k in p:
                if k in a:p[k]=float(np.median(a[k]))
        p['cosi']=abs(p['cosi'])
        p['lambda0']=(p['lambda0']+2*np.pi*(TREF-EPOCH)/p['period']+np.pi)%(2*np.pi)-np.pi
        return p


class Likelihood(EpochBase):
    def __init__(self,data,atmosphere='DA',oversample=15,order=40):
        super().__init__(data,oversample,order)
        self.atmosphere=atmosphere;self.full=data['manifest']['full_tess'];self.transform=Transform(self.full)
        self.primary_sigma=jnp.array(data['star']['prior_sigma'])
        self.qlp=jnp.array([e['provenance']=='QLP' for e in data['phot']])
        jax_fit.ou_whiten=parallel_ou

    def astrometry_loglikes(self,p):
        predictions=[]
        for sign in (1.,-1.):
            predictions.append(p['parallax']*self.pf+model.photocentre_al(self.ast_time,self.theta,{**p,'cosi':sign*p['cosi']},self.atmosphere))
        residual=self.ast_y[:,None]-jnp.stack(predictions,axis=-1)
        matrix=jnp.concatenate([residual[self.ast_indices],self.ast_design],axis=-1)
        white,ld=transit_whiten(self.ast_error,self.ast_mask,matrix,jnp.exp(p['log_astrom_white']),jnp.exp(p['log_astrom_transit']))
        white=white.reshape((-1,matrix.shape[-1]))
        return marginal_gaussian(white[:,:2],white[:,2:],ld,self.ast_n)

    def phot_loglikes(self,p):
        a=self.phot
        curve=model.light_curve(a['time'],p,a['exposure'],self.oversample,self.order,self.atmosphere)
        if self.full:
            curve=1+(curve-1)*jnp.where(self.qlp,jnp.exp(p['log_qlp_signal_scale']),1.)[:,None]
        def event(t,f,e,c,mask,y,qlp):
            if self.full:
                e=e*jnp.where(qlp,jnp.exp(p['log_qlp_error_scale']),1.)
                pp={**p,'log_red_amp':jnp.where(qlp,p['log_qlp_red_amp'],p['log_red_amp']),
                    'log_red_tau':jnp.where(qlp,p['log_qlp_red_tau'],p['log_red_tau'])}
            else: pp=p
            return jax_fit._event_likelihood(t,f,e,c,mask,y,pp)
        return jax.vmap(event)(a['time'],a['flux'],a['error'],self.centers,self.phot_mask,curve,self.qlp)

    def components(self,p):
        phot=self.phot_loglikes(p)
        var=self.rv['error']**2+jnp.exp(2*p['log_rv_jitter'])
        residual=self.rv['velocity']-model.radial_velocity(self.rv['time'],p)
        rv=-.5*jnp.sum(residual**2/var+jnp.log(2*jnp.pi*var))
        al=self.astrometry_loglikes(p)
        return dict(phot=jnp.sum(phot),rv=rv,astrometry=logsumexp(al)-jnp.log(2.),
            negative_cosi_probability=jax.nn.softmax(al)[1],rv_chi2=jnp.sum(residual**2/var),
            phot_pdcsap=jnp.sum(jnp.where(self.qlp,0.,phot)),phot_qlp=jnp.sum(jnp.where(self.qlp,phot,0.)))

    def log_prior(self,p):
        lp=super().log_prior(p)
        if self.full:
            lp+=p['log_qlp_red_amp']-.5*(jnp.exp(p['log_qlp_red_amp'])/.003)**2
            lp-=.5*(p['log_qlp_error_scale']/.1)**2+.5*(p['log_qlp_signal_scale']/.1)**2
        return lp

    def potential(self,z):
        p,jac=self.transform.physical(z);c=self.components(p)
        return -(c['phot']+c['rv']+c['astrometry']+self.log_prior(p)+jac)
