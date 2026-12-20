"""Batched ensemble sampling of the native epoch likelihood."""
from joint import *
import time,sys

def equip(variant,oversample=5,order=40,col='weighted'):
    dark=variant=='dark'
    data=load('weighted' if col=='null' else col)
    L=(ns if dark else da).Likelihood(data,oversample=oversample,order=order)
    specs=ns.SPECS if dark else likelihood.SPECS
    specs=specs|dict(period=(P,.00014,16.60,16.64),lambda0=(0.,.014,-.6,.6),
                     cosi=(.010,.009,0.,.25),node=(-1.575,.04,-np.pi,np.pi),
                     m1=(.92,.13,.5,3.),r1=(.91,.11,.5,3.),parallax=(2.37,.021,1.,4.),
                     gamma=(-14.,.9,-80.,80.),h=(-.002,.009,-.1,.1),k=(-.003,.015,-.1,.1))
    # Sample the reference conjunction offset at cycle 90 and the RV
    # semi-amplitude instead of mean longitude and secondary mass.
    names=list(specs)
    lo,hi=np.array([v[2:4] for v in specs.values()]).T
    def unpack(z):
        q=dict(zip(names,z))
        period=q['period']
        center=T+90*P+q['lambda0']
        q['lambda0']=longitude(q['h'],q['k'])+2*np.pi*((epochs.TREF-center)/period+36)
        K=q['m2']
        f=period*(K/AU_KMS)**3/(2*np.pi*GM)*((1-q['h']**2-q['k']**2)/(1-q['cosi']**2))**1.5
        m=q['m1']
        x=f+2*m
        for _ in range(10):
            x=x-(x**3-f*(m+x)**2)/(3*x**2-2*f*(m+x))
        q['m2']=x
        logjac=jnp.log(2*np.pi/period*3*x*(m+x)/(K*(3*m+x)))
        v=jnp.stack([q[n] if n!='lambda0' else z[1] for n in names])
        valid=jnp.all((v>lo)&(v<hi))&(K>0)
        return q,logjac,valid
    def evaluate(z):
        q,jac,ok=unpack(z)
        c=L.components(q)
        lp=L.log_prior(q)+jac
        ll=lp+c['astrometry']+c['rv']+c['phot']
        return jnp.stack([jnp.where(ok&jnp.isfinite(ll),ll,-jnp.inf),c['astrometry'],c['rv'],c['phot'],lp,c['negative_cosi_probability'],q['m2'],q['lambda0']])
    return L,names,unpack,jax.jit(jax.vmap(evaluate))

def start(names,n,rng):
    q=initial()|dict(lambda0=0.,m2=62.4,m1=.9,r1=.91)
    scale=dict(period=.00010,lambda0=.012,h=.007,k=.012,cosi=.006,node=.03,m1=.10,r1=.09,t1=180.,m2=.85,
               t2=3000.,parallax=.02,gamma=.85,q1=.22,q2=.22,third_light=.016,
               log_astrom_white=.7,log_astrom_transit=.7,log_rv_jitter=.9,log_phot_jitter=.9,log_red_amp=.6,log_red_tau=1.)
    return np.column_stack([rng.normal(q[k],scale[k],n) for k in names])

if __name__=='__main__':
    print(jax.devices())
    jax_fit.ou_whiten=parallel_ou
    L,names,unpack,fn=equip(sys.argv[1],int(sys.argv[2]))
    rng=np.random.default_rng(52869343)
    z=start(names,64,rng)
    for i in range(6):
        now=time.time()
        y=np.asarray(fn(z))
        print(i,time.time()-now,y[:,0].max(),sum(np.isfinite(y[:,0])),y[0])
