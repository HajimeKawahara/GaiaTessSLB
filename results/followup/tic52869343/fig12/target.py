"""A local NUTS chart for the saved TIC 52869343 joint DA analysis."""
from joint import T,P,load,da,likelihood,epochs,jax_fit,parallel_ou
import numpy as np
import jax
import jax.numpy as jnp

KEYS=likelihood.KEYS
I=KEYS.index
BOUNDS={k:v[2:] for k,v in likelihood.SPECS.items()}
BOUNDS.update(period=(16.60,16.64),lambda0=(-.6,.6),cosi=(0.,.25),r1=(.5,3.),
              parallax=(1.,4.),gamma=(-80.,80.))
T90=T+90*P

def mean_longitude(h,k):
    s=jnp.sqrt(1-h*h-k*k)
    return jnp.pi/2-2*jnp.arctan2(h,1+s+k)-s*h/(1+k)

class Target:
    """Frozen pilot whitening. The coordinates leave the physical priors intact."""
    def __init__(self,order):
        jax_fit.ou_whiten=parallel_ou
        self.like=da.Likelihood(load(),oversample=order)
        with np.load('wd_samples.npz') as d:
            x=np.column_stack([d['tc_offset' if k=='lambda0' else k] for k in KEYS])
        lo,hi=np.array(list(BOUNDS.values()),float).T
        assert np.all((x>lo)&(x<hi))
        m1,m2,it=map(I,('m1','m2','t2'))
        x[:,it]=np.log(x[:,it])
        lo[it],hi[it]=np.log([lo[it],hi[it]])
        y=np.log(x-lo)-np.log(hi-x)
        self.tilt=float(np.cov(y[:,m1],x[:,m2],ddof=0)[0,1]/np.var(x[:,m2]))
        y[:,m1]-=self.tilt*x[:,m2]
        self.lo=jnp.array(lo)
        self.width=jnp.array(hi-lo)
        self.mu=jnp.array(y.mean(0))
        L=np.linalg.cholesky(np.cov(y.T))
        self.chol=jnp.array(L)
        self.const=float(np.log(np.diag(L)).sum()+np.log(hi-lo).sum())
        self.pilot_z=np.linalg.solve(L,(y-y.mean(0)).T).T

    def physical(self,z):
        raw=self.mu+self.chol@z
        m2=self.lo[I('m2')]+self.width[I('m2')]*jax.nn.sigmoid(raw[I('m2')])
        # Conditional tilt is triangular with unit determinant.
        raw=raw.at[I('m1')].add(self.tilt*m2)
        vals=self.lo+self.width*jax.nn.sigmoid(raw)
        p=dict(zip(KEYS,vals))
        dtime=p['lambda0']
        jac=self.const+jnp.sum(jax.nn.log_sigmoid(raw)+jax.nn.log_sigmoid(-raw))
        jac+=p['t2']+jnp.log(2*jnp.pi/p['period'])
        p['t2']=jnp.exp(p['t2'])
        p['lambda0']=mean_longitude(p['h'],p['k'])+2*jnp.pi*((epochs.TREF-T90-dtime)/p['period']+36)
        return p,jac

    def potential(self,z):
        p,jac=self.physical(z)
        c=self.like.components(p)
        return -(c['astrometry']+c['rv']+c['phot']+self.like.log_prior(p)+jac)
