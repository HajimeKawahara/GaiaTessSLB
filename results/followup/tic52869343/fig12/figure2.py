"""Figure 2 arrays in the SLB6 display convention, with target-specific epochs."""
from posterior import *
from scripts.figures.slb5_manuscript import phase_bins
from slc6.likelihood import transit_whiten
import sys

def photometry(d,events,cond,p,centers,draws,checks):
    phot=jax.jit(jax.vmap(lambda q,t,ex:jnp.stack(da.light_curve(t,q,ex,ORDER,40,'DA',True))*1e6,in_axes=(0,None,None)))
    size=len(draws['m2'])
    step=min(size,16)
    assert size%step==0
    grid=np.linspace(-.34,.34,801)
    for kind in ('primary','secondary'):
        center=centers[kind]
        data=[(e,c) for e,c in zip(events,cond) if e['kind']==kind]
        cat=lambda name:np.concatenate([np.broadcast_to(e[name],e['time'].shape) for e,c in data])
        time=cat('time')
        exposure=cat('exposure')
        baseline=np.concatenate([c['baseline'] for e,c in data])
        flux=(cat('flux')-baseline)*1e6
        errors=np.concatenate([c['error'] for e,c in data])*1e6
        dt=(time-center+.5*p['period'])%p['period']-.5*p['period']
        t=np.r_[center+grid,time]
        ex=np.r_[np.full(grid.size,10/1440),exposure]
        bands=[];components=[];active=[]
        for i in range(0,len(t),256):
            count=min(256,len(t)-i)
            pad=lambda x:np.pad(x[i:i+count],(0,256-count),mode='edge')
            curves=np.concatenate([np.asarray(phot({k:v[j:j+step] for k,v in draws.items()},pad(t),pad(ex)))[...,:count]
                for j in range(0,size,step)])
            assert np.isfinite(curves).all()
            bands.append(np.quantile(curves.sum(axis=1),LEVELS,axis=0))
            components.append(np.median(curves,axis=0))
            active.append(np.mean(abs(curves.sum(axis=1))>1.e-6,axis=0))
        bands=np.concatenate(bands,axis=1)
        components=np.concatenate(components,axis=1)[:,:len(grid)]
        active=np.concatenate(active)[:len(grid)]
        median=bands[2,len(grid):]
        pts=np.column_stack([dt,flux,flux-median,errors,cat('sector')])
        bins=phase_bins(*pts[:,:4].T)
        products=dict(points=pts,bins=bins,grid=grid,components=components,bands=bands[:,:len(grid)],
            curve=bands[2,:len(grid)],active_fraction=active,observation_time=time,observation_median=median,observation_bands=bands[:,len(grid):],
            exposure_days=exposure,baseline_ppm=baseline*1e6,cycle=cat('cycle'))
        d.update({kind+'_'+k:v for k,v in products.items()})
        checks[kind+'_observations']=len(time)
        checks[kind+'_max_active_fraction_above_1e_6_ppm']=np.max(active)
        checks[kind+'_max_absolute_pointwise_median_ppm']=np.max(abs(products['curve']))
        checks[kind+'_windows']=[dict(sector=e['sector'],cycle=e['cycle'],center_btjd=e['center'],samples=len(e['time'])) for e,c in data]
        checks[kind+'_component_median_sum_difference_ppm']=np.max(abs(components.sum(axis=0)-bands[2,:len(grid)]))
        print(kind,len(time),'exposures in minutes',np.unique(np.round(exposure*1440,3)),
            'bin ranges',np.round([bins[:,1:3].min(0),bins[:,1:3].max(0)],2),flush=True)

def rv_panel(d,rv,p,centers,draws):
    tc=centers['primary']
    phase=np.linspace(0,1,601)
    t=jnp.asarray(np.r_[tc+phase*p['period'],rv['time']])
    curves=shared.batch(lambda q:orbit.radial_velocity(t,q),draws,64)
    bands=np.quantile(curves,LEVELS,axis=0)
    median=bands[2,len(phase):]
    error=np.hypot(rv['error'],np.exp(p['log_rv_jitter']))
    d.update(rv_phase=phase,rv_curve=bands[2,:len(phase)],rv_bands=bands[:,:len(phase)],
        rv_observation_time=rv['time'],rv_observation_median=median,rv_observation_bands=bands[:,len(phase):],
        rv_points=np.column_stack([((rv['time']-tc)/p['period'])%1,rv['velocity'],rv['velocity']-median,error]))

def astrometry(d,like,ast,info,draws,rng,checks):
    p=info['representative']
    a=like.data['ast']
    rows=ast['rows']
    points=np.array([[r[k] for k in ['time','observed','model','error']] for r in rows])
    theta=np.deg2rad(a['theta_deg'])
    vectors=np.column_stack([np.sin(theta),np.cos(theta)])
    D=np.column_stack([100*vectors,100*a['years_from_ref'][:,None]*vectors,a['nu_eff_sigma']*a['colour_factor'],.02*a['parallax_factor']])
    weights=(a['transit_index'][None,:]==np.arange(len(rows))[:,None])/(a['error']**2+np.exp(2*p['log_astrom_white']))
    weights/=weights.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(weights@a['time'],points[:,0],atol=1.e-10,rtol=0)
    W=jnp.asarray(weights)
    DJ=jnp.asarray(D)
    def conditional(q):
        al=da.photocentre_al(like.ast_time,like.theta,q,'DA')
        residual=like.ast_y-q['parallax']*like.pf-al
        matrix=jnp.concatenate([residual[like.ast_indices][...,None],like.ast_design],axis=-1)
        white,_=transit_whiten(like.ast_error,like.ast_mask,matrix,jnp.exp(q['log_astrom_white']),jnp.exp(q['log_astrom_transit']))
        white=white.reshape((-1,7))
        X=white[:,1:]
        C=jnp.linalg.inv(jnp.eye(6)+X.T@X)
        mean=C@X.T@white[:,0]
        prediction=W@(al+(q['parallax']-p['parallax'])*like.pf+DJ@mean-jnp.asarray(ast['nuisance']))
        return dict(mean=mean,prediction=prediction,nuisance_factor=W@DJ@jnp.linalg.cholesky(C))
    reference=jax.jit(conditional)({**p,'cosi':info['reference_sign']*p['cosi']})
    np.testing.assert_allclose(reference['mean'],ast['linear_coefficients'],atol=2e-6,rtol=0)
    np.testing.assert_allclose(reference['prediction'],points[:,2],atol=2e-6,rtol=0)
    prob=shared.batch(lambda q:jax.nn.softmax(like.astrometry_loglikes(q))[1],draws,64)
    signs=np.where(rng.random(len(prob))<prob,-1.,1.)
    signed={**draws,'cosi':draws['cosi']*signs}
    ac=shared.batch(conditional,signed,32)
    curves=ac['prediction']+np.einsum('nij,nj->ni',ac['nuisance_factor'],rng.normal(size=(len(prob),6)))
    bands=np.quantile(curves,LEVELS,axis=0)
    points[:,2]=bands[2]
    d.update(astrometry=points,astrometry_bands=bands,transit_ids=a['transit_ids'],inclination_sign=signs,
        negative_cosi_probability=prob)
    def sky(q,t):
        derived=da.derived(q,'DA')
        one,two=orbit.positions(t,q,derived)
        return (((1-derived['beta_g'])*one+derived['beta_g']*two)*q['parallax'])[...,jnp.array([1,0])]
    phase=np.linspace(0,1,1201)
    sky_time=info['conjunction_btjd']['primary']+phase*p['period']
    track=np.median(shared.batch(lambda q:sky(q,sky_time),signed,64),axis=0)
    ccd=shared.batch(lambda q:sky(q,a['time']),signed,64)
    projected=np.sum(ccd*vectors,axis=2)
    direct=shared.batch(lambda q:da.photocentre_al(a['time'],theta,q,'DA'),signed,64)
    np.testing.assert_allclose(projected,direct,rtol=0,atol=1.e-12)
    r=np.median(weights@ccd,axis=0)
    v=weights@vectors
    v2=np.sum(v*v,axis=1)
    assert np.sqrt(v2.min())>.99
    unit=v/np.sqrt(v2)[:,None]
    ac_unit=np.column_stack([-unit[:,1],unit[:,0]])
    residual=points[:,1]-points[:,2]
    anchor=r+(residual/v2)[:,None]*v
    sigma=(points[:,3]/v2)[:,None]*v
    constraints=np.column_stack([points[:,0],r,v,anchor,unit,residual,points[:,3],sigma])
    for x,axis,y in [(anchor-r,v,residual),(sigma,v,points[:,3]),(anchor-r,ac_unit,0.)]:
        np.testing.assert_allclose(np.sum(x*axis,axis=1),y,rtol=0,atol=1.e-12)
    delta=np.sum(r*v,axis=1)-np.median(projected@weights.T,axis=0)
    checks.update(all_transits_retained=len(rows),draw_projection_max_error_mas=np.max(abs(projected-direct)),
        median_projection_noncommutation_max_mas=np.max(abs(delta)),sky_endpoint_difference_mas=np.max(abs(track[0]-track[-1])),
        negative_sign_draws=np.sum(signs<0),conditional_AL_reference_error_mas=np.max(abs(reference['prediction']-np.array([r['model'] for r in rows]))))
    return dict(phase=phase,sky=track,constraints=constraints,ac_unit=ac_unit,
        locus_half_length_mas=.035*info['representative_derived']['photocenter_mas'])

def save_products(out,d,s,record):
    for suffix,arrays in [('_display.npz',d),('_sky_display.npz',s)]:
        for k,v in arrays.items():assert np.isfinite(v).all(),k
        np.savez_compressed(out/(STEM+suffix),**arrays)
    for suffix,values,header in [
        ('_sky.csv',np.column_stack([s['phase'],s['sky']]),'phase_from_primary,photocentre_east_mas,photocentre_north_mas'),
        ('_sky_constraints.csv',s['constraints'],'time_btjd,model_east_mas,model_north_mas,weighted_scan_east,weighted_scan_north,locus_anchor_east_mas,locus_anchor_north_mas,al_unit_east,al_unit_north,al_residual_mas,al_error_mas,error_vector_east_mas,error_vector_north_mas')]:
        np.savetxt(out/(STEM+suffix),values,delimiter=',',header=header,comments='')
    record['cached_inputs_sha256']={suffix:sha(out/(STEM+suffix)) for suffix in ('_display.npz','_sky_display.npz')}
    write(out/(STEM+'.json'),record)

def prepare(out,run,payload,receipt,per_chain=128):
    production=run is not None
    out.mkdir()
    target=Target(ORDER)
    like=target.like
    flat,derived,info=summarize(out,like,payload,production)
    cond,ast=condition(out,like,info)
    p=info['representative']
    centers=info['conjunction_btjd']
    shape=payload['m2'].shape
    rng=np.random.default_rng(SEED)
    chosen=np.concatenate([i*shape[1]+rng.choice(shape[1],per_chain,replace=False) for i in range(4)])
    assert len(np.unique(chosen))==4*per_chain and (not production or per_chain==128)
    draws={k:v[chosen] for k,v in flat.items()}
    d={}; checks={}
    photometry(d,like.data['phot'],cond,p,centers,draws,checks)
    rv_panel(d,like.data['rv'],p,centers,draws)
    sky=astrometry(d,like,ast,info,draws,rng,checks)
    assert (checks['primary_observations'],checks['secondary_observations'],checks['all_transits_retained'],len(d['rv_points']))==(2723,2702,101,52)
    record=dict(target='TIC 52869343',source_id='5583084926455785728',run=str(run) if production else 'pilot',
        samples_sha256=receipt['samples_sha256'],posterior_draws=len(chosen),draws_per_chain=per_chain,
        selected_flat_indices=chosen,seed=SEED,conjunction_btjd=centers,representative=p,
        central_statistic='Pointwise median of the total model. Each component has its own median.',
        display_reference='Fixed period and conjunctions of the representative joint draw. Conditional quadratic baseline removed. OU noise retained. Observation residuals use each actual time and exposure. AL includes the conditional nuisance draws.',
        sky_inset=dict(construction='Coordinatewise median photocentre in east and north. One signed scan residual at each median position. Across-scan positions come from the model.',geometry_checks=checks),
        preparation_source_sha256=sha(__file__),checks=checks)
    info.update(run=record['run'],samples_sha256=record['samples_sha256'],backend=jax.default_backend())
    if production:
        from resolution import verify
        from phase_draws import freeze
        freeze(out,flat|derived,da.TREF,'NUTS')
        info['validation']=verify(target,payload,derived,info)
        info['status']='complete' if (info['diagnostics_including_derived']['passes_scoped_thresholds'] and info['validation']['posterior_quadrature']['passes']) else 'requires_review'
    write(out/'analysis.json',info)
    save_products(out,d,sky,record)
    print('Prepared',out,checks,flush=True)

if __name__=='__main__':
    run,out=map(Path,sys.argv[1:])
    prepare(out,run,*load_posterior(run))
