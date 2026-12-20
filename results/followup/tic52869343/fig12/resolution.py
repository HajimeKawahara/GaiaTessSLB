"""Posterior checks at the actual exposure lengths, including hot-tail stress draws."""
import numpy as np
from target import jax,jnp,da,KEYS,BOUNDS
from scripts.fitting.analyze_slb6_secondary import atmosphere_comparison
from slb5_epochs.analyze import batch

def verify(target,payload,derived,info):
    like=target.like
    a=like.phot
    mask=np.asarray(like.phot_mask)
    error=np.asarray(a['error'])[mask]
    shape=payload['m2'].shape
    n=np.prod(shape)
    flat={k:payload[k].ravel() for k in KEYS}
    z=payload['unconstrained'].reshape(n,-1)
    # The local time coordinate and the angular coordinate have distinct intervals.
    for k in KEYS:
        if k!='lambda0':assert np.all((flat[k]>BOUNDS[k][0])&(flat[k]<BOUNDS[k][1])),k
    physical,jac=jax.jit(jax.vmap(target.physical))(z)
    jac_error=np.max(abs(np.asarray(jac)-payload['logjac'].ravel()))
    physical_error=max(np.max(abs(np.asarray(physical[k])-flat[k])) for k in KEYS)
    assert physical_error<1.e-7 and jac_error<1.e-7
    selected={info['representative_draw_index'],0,n//2}
    for key in ['t2','cosi','r1']:
        order=np.argsort(flat[key])
        selected.update([int(order[int(f*n)]) for f in [.025,.975]])
    rng=np.random.default_rng(52869350)
    stress=set(np.argsort(derived['secondary_depth_ppm'])[-12:])
    stress.update(i*shape[1]+j for i in range(4) for j in rng.choice(shape[1],8,replace=False))
    stress.update(np.argsort(derived['impact'])[-4:])
    idx=np.array(sorted(stress|selected))
    params={k:v[idx] for k,v in flat.items()}
    def evaluate(p):
        signal=da.light_curve(a['time'],p,a['exposure'],like.oversample,40,'DA')
        fine=da.light_curve(a['time'],p,a['exposure'],121,40,'DA')
        return signal-fine
    off=batch(evaluate,params,2)[:,mask]
    weighted=np.sum((off/error)**2,axis=1)
    ppm=1e6*np.max(abs(off),axis=1)
    assert np.isfinite(off).all()
    rows=[dict(draw_index=i,max_ppm=m,weighted_square=w,standard=i in selected) for i,m,w in zip(idx,ppm,weighted)]
    standard=[r for r in rows if r['standard']]
    rule=lambda subset:all(r['max_ppm']<3 and r['weighted_square']<.03 for r in subset)
    quad=dict(nodes=like.oversample,reference_nodes=121,draws=rows,passes=rule(standard),max_ppm=max(r['max_ppm'] for r in standard),
        all_draws_pass=rule(rows),max_ppm_all=np.max(ppm),max_weighted_square_all=np.max(weighted),
        scope='Standard SLB6 indices and thresholds of 3 ppm and 0.03 in summed squared error units. Stress draws also include the largest secondary depths and impacts, plus eight samples per chain.')
    selected_idx=np.array(sorted(selected))
    energy=jax.jit(target.potential)
    errors=[float(energy(z[i])-payload['diagnostic_potential_energy'].ravel()[i]) for i in selected_idx]
    assert max(map(abs,errors))<1.e-4
    p=info['representative']
    centers=info['conjunction_btjd']
    offsets=jnp.asarray([-1.e-5,0.,1.e-5])
    for name,factor in [('primary',1),('secondary',-1)]:
        one,two=da.phot_positions(centers[name]+offsets,p,da.derived(p))
        rel=np.asarray(one-two)
        assert rel[1,2]*factor>0 and np.argmin(np.linalg.norm(rel[:,:2],axis=1))==1
    print('Quadrature',quad['max_ppm'],np.max(ppm),np.max(weighted),'energy error',max(map(abs,errors)),flush=True)
    return dict(transformed_physical_max_error=physical_error,logjac_max_error=jac_error,max_potential_error=max(map(abs,errors)),
        conjunction_minima_and_signs=True,posterior_quadrature=quad,atmosphere_comparison=atmosphere_comparison(p,'DA'))
