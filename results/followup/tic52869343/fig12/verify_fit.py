"""Actual-data numerical checks for the target-specific NUTS chart."""
from target import *
from slb5_epochs.run import write
from slb5_epochs import model as other
from slb5_epochs.data import TREF as OTHER
from slc6.model import positions
from pathlib import Path
import time

def verify(target):
    L=target.like
    f=target.physical
    pilot=np.load('wd_samples.npz')
    idx=np.r_[9430,0,76799,np.random.default_rng(52869344).choice(76800,16,replace=False)]
    params,jac=jax.jit(jax.vmap(f))(target.pilot_z[idx])
    checks={}
    results={}
    def check(k,v,lim):
        results[k]=float(v)
        checks[k]=float(v)<lim
    check('max_physical_roundtrip',max(np.max(abs(np.array(params[k])-pilot[k][idx])) for k in KEYS),1e-8)
    def logj(z):
        J=jax.jacfwd(lambda b:jnp.array(list(f(b)[0].values())))(z)
        return jnp.linalg.slogdet(J)[1]
    check('log_determinant',np.max(abs(jax.jit(jax.vmap(logj))(target.pilot_z[idx])-jac)),1e-9)
    counts=[sum(e['kind']==name for e in L.data['phot']) for name in ('primary','secondary')]
    counts+=[int(L.phot_mask.sum()),L.ast_n,len(L.ast_indices),len(L.rv['time'])]
    results['counts']=counts
    checks['epoch_counts']=counts==[11,11,5425,886,101,52]
    z=target.pilot_z[9430]
    p,_=f(z)
    times=jnp.linspace(T90-.2,T90+P+.2,301)
    def orbit(z,fn):
        q=f(z)[0]
        return jnp.stack(fn(times,q,da.derived(q)))
    left=lambda b:orbit(b,da.phot_positions)
    right=lambda b:orbit(b,positions)
    check('orbit_au',jnp.max(abs(left(z)-right(z))),1e-12)
    check('orbit_derivative',jnp.max(abs(jax.jacfwd(left)(z)-jax.jacfwd(right)(z))),1e-10)
    hot={**p,'t2':10237.}
    a=da.light_curve(times,hot,1/144,L.oversample)
    # The original SLB5 radius grid stops at 1.20. Test only on shared support.
    shared={**hot,'m2':1.15}
    c=da.light_curve(times,shared,1/144,L.oversample)
    b=other.light_curve(times-epochs.TREF+OTHER,shared,1/144,L.oversample,40,'DA')
    check('rephased_slb5_at_1p15',np.max(abs(c-b)),1e-11)
    # Cross-check the extended radius at the actual high mass against the
    # SLB6 primary-only blackbody implementation in a foreground window.
    from slc6.model import primary_curve
    front=jnp.linspace(T90-.25,T90+.25,301)
    bb=da.light_curve(front,hot,1/144,L.oversample,40,'BB')
    check('slb6_high_mass_primary',np.max(abs(bb-primary_curve(front,hot,1/144,L.oversample))),1e-11)
    check('reflection',np.max(abs(a-da.light_curve(times,{**hot,'cosi':-p['cosi']},1/144,L.oversample))),1e-12)
    checks['pulse_and_dip']=a.max()>1.0001 and a.min()<.99999
    check('circular_longitude',abs(mean_longitude(0.,0.)-np.pi/2),1e-12)
    print('chart',checks,flush=True)
    vg=jax.jit(jax.value_and_grad(target.potential))
    val,grad=vg(z)
    grad=np.asarray(grad)
    checks['finite_gradient']=np.isfinite(grad).all() and np.isfinite(val)
    fn=jax.jit(target.potential)
    for step in [1e-4,1e-5]:
        fd=np.array([float(fn(z+x)-fn(z-x))/(2*step) for x in np.eye(len(z))*step])
        results[f'gradient_{step}']=np.abs(grad-fd)/np.maximum(1.,abs(grad))
        print('gradient',step,results[f'gradient_{step}'].max(),flush=True)
    checks['all_parameter_gradient']=max(results['gradient_1e-05'])<.006
    v4=jax.jit(jax.vmap(jax.value_and_grad(target.potential)))
    batch=target.pilot_z[idx[:4]]
    jax.block_until_ready(v4(batch))
    t=time.monotonic()
    for _ in range(60):v,g=v4(batch)
    jax.block_until_ready(g)
    results['seconds_per_batched_gradient']=(time.monotonic()-t)/60
    print('GPU',results['seconds_per_batched_gradient'],flush=True)
    curve=jax.jit(lambda p,ex:da.light_curve(L.phot['time'],p,L.phot['exposure'],ex),static_argnums=1)
    mask=np.asarray(L.phot_mask)
    fine=[]
    for ci in [.002,p['cosi'],.03]:
        pp={**hot,'cosi':ci}
        delta=np.asarray(curve(pp,L.oversample)-curve(pp,121))[mask]
        fine.append([1e6*abs(delta).max(),np.sum((delta/np.array(L.phot['error'])[mask])**2)])
    results['exposure_comparison']=fine
    checks['exposure']=all(row[0]<3 and row[1]<.03 for row in fine)
    return dict(quadrature=L.oversample,all_passed=bool(all(checks.values())),checks=checks,details=results)
if __name__=='__main__':
    import sys
    a=Target(int(sys.argv[1]))
    print(jax.devices(),float(a.tilt),flush=True)
    out=verify(a)
    write(Path(sys.argv[2]),out)
    print(out['checks'],flush=True)
