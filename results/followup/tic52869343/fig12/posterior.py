"""Quantities used by the TIC 52869343 Figure 2 block and its checks."""
from pathlib import Path
from types import SimpleNamespace
import csv, json
import numpy as np
from target import Target, KEYS, T90, da, jax, jnp
import arviz as az
from scipy.linalg import cho_factor, cho_solve
from slb5_epochs import analyze as shared
from slb5_epochs.run import diagnostics
from slc6 import model as orbit
from scripts.followup.wd_cooling_age import CoolingGrid
from scripts.figures.slb6_secondary import sha
from scripts.figures.pointwise_medians import read_arrays, LEVELS

ORDER=51
STEM='tic52869343_joint_fit_orbit_inset'
SEED=52869349

def write(path,obj):
    path.write_text(json.dumps(obj,default=lambda x:np.asarray(x).tolist(),indent=2,allow_nan=False)+'\n')

def csv_rows(path,rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def load_posterior(run):
    summary=json.loads((run/'nuts_gpu_summary.json').read_text())
    sample=run/'nuts_gpu_samples.npz'
    assert summary['status']=='complete' and summary['streak']>=2
    assert summary['diagnostics']['passes_scoped_thresholds']
    assert sha(sample)==summary['samples_sha256']
    config=summary['configuration']
    assert config['tic']==52869343 and config['exposure_nodes']==ORDER and config['order']==40
    assert config['atmosphere']=='DA' and config['pilot_sha256']==sha('wd_samples.npz')
    for k,digest in config['code'].items():assert sha(Path('fig12')/k)==digest
    data=read_arrays(sample)
    assert diagnostics(data,KEYS)==summary['diagnostics']
    shape=data['m2'].shape
    assert shape==(4,summary['retained_per_chain']) and shape[1]>=2000
    assert np.unique(data['unconstrained'].reshape(4,-1),axis=0).shape[0]==4
    return data,summary

def properties(p):
    # Refine the projected minima of the light-time-corrected apparent orbit.
    d=da.derived(p)
    radius=p['r1']*da.RSUN_AU
    def separation(t):
        a,b=da.phot_positions(t,p,d)
        return jnp.sum((a-b)[...,:2]**2,axis=-1)
    def step(_,t):
        a,b,c=separation(t+jnp.array([-1.e-4,0.,1.e-4]))
        return t+jnp.clip(5.e-5*(a-c)/(a-2*b+c),-.25,.25)
    def center(t):return jax.lax.fori_loop(0,6,step,t)
    tc=center(jnp.asarray(T90))
    ts=center(T90+.5*p['period'])
    b=jnp.sqrt(separation(tc))/radius
    bs=jnp.sqrt(separation(ts))/radius
    velocity=2*jnp.pi*d['a_au']/p['period']*(1+p['k'])/jnp.sqrt(1-d['e']**2)
    peak,dip,sec=da.light_curve(jnp.stack([tc,ts]),p,10/1440,ORDER,40,'DA',True)
    d.update(primary_btjd_cycle90=tc,secondary_btjd_cycle90=ts,epoch_btjd=tc-90*p['period'],secondary_btjd=ts-90*p['period'],
        secondary_phase=(ts-tc)/p['period'],secondary_shift_days=ts-tc-.5*p['period'],impact=b,secondary_impact=bs,
        duration_hours=48*radius*jnp.sqrt(jnp.maximum(0.,1-b*b))/velocity,
        peak_ppm=1.e6*(peak[0]+dip[0]),lensing_10min_ppm=1.e6*peak[0],transit_10min_ppm=1.e6*dip[0],
        secondary_depth_10min_ppm=-1.e6*sec[1],inclination_offset_deg=jnp.rad2deg(jnp.arcsin(p['cosi'])),
        f_mass=p['m2']**3*(1-p['cosi']**2)**1.5/(p['m1']+p['m2'])**2)
    return d

def summarize(out,like,payload,production):
    shape=payload['m2'].shape
    flat={k:payload[k].ravel() for k in KEYS}
    derived=shared.batch(properties,flat,128)
    derived['cooling_Gyr']=CoolingGrid().age(flat['m2'],flat['t2'])/1e9
    derived['retrograde_prob']=shared.batch(lambda q:jax.nn.softmax(like.astrometry_loglikes(q))[1],flat,128)
    values=flat|derived
    assert all(np.isfinite(v).all() and v.shape==(np.prod(shape),) for v in values.values())
    posterior={k:np.quantile(v,[.025,.16,.5,.84,.95,.975]) for k,v in values.items()}
    diag={}
    if production:
        grouped={k:v.reshape(shape) for k,v in values.items()}
        td=diagnostics({**payload,**grouped},list(grouped))
        azdata=az.from_dict(posterior=grouped)
        mcse=az.mcse(azdata,method='mean')
        diag=td.pop('by_parameter')
        for k in values:diag[k]['mcse_mean']=float(mcse[k])
        print('All diagnostics',td,flush=True)
    else:td={'mode':'pilot'}
    csv_rows(out/'posterior_summary.csv',[dict(parameter=k,**dict(zip(['q025','q16','median','q84','q95','q975'],v)),
        **diag.get(k,{})) for k,v in posterior.items()])
    # Match the eligibility and minimum-distance rule in analyze_slb6_secondary.
    depth=derived['secondary_depth_ppm']
    eligible=abs(depth-np.median(depth))<.2*np.std(depth)
    scaled=np.stack([(flat[k]-np.median(flat[k]))/np.std(flat[k]) for k in ['m2','r1','t2','cosi','h','k']])
    assert eligible.any()
    idx=int(np.argmin(np.where(eligible,np.sum(scaled**2,axis=0),np.inf)))
    p={k:float(v[idx]) for k,v in flat.items()}
    rep={k:float(v[idx]) for k,v in derived.items()}
    centers={k:rep[k+'_btjd_cycle90'] for k in ('primary','secondary')}
    signed_probability=derived['retrograde_prob'].mean()
    near=np.mean(flat['m2']>1.28)
    selected={k:posterior[k] for k in ('period','epoch_btjd','m2','t2','peak_ppm','secondary_depth_10min_ppm','photocenter_mas')}
    print('Representative draw',idx,centers,'selected',selected,flush=True)
    info=dict(representative_draw_index=idx,representative=p,representative_derived=rep,conjunction_btjd=centers,
        representative_selection='Nearest actual draw to the six standardized physical medians within 0.2 SD of the median full secondary depth.',
        diagnostics_including_derived=td,above_1p28=near,negative_cosi_probability=signed_probability,
        fraction_crossing_primary=np.mean(derived['impact']<1),fraction_crossing_secondary=np.mean(derived['secondary_impact']<1),
        duration_convention='Straight chord across the source disk at conjunction speed, excluding the WD radius.',
        selected_quantiles=selected,levels=[.025,.16,.5,.84,.95,.975])
    return flat,derived,info

def fixed_amplitudes(out,events,results,rep,p):
    # Signed generalised least squares with the same fixed baseline design and OU noise.
    rows=[]
    for e,c in zip(events,results):
        x=e['time']-e['center']
        model=c['model']
        design=model[:,None]*np.column_stack([np.ones(len(x)),x,x*x])
        scale=rep['peak_ppm'] if e['kind']=='primary' else -rep['secondary_depth_ppm']
        template=(model-1)*1e6/scale
        cov=np.diag(c['error']**2)+np.exp(2*p['log_red_amp']-abs(x[:,None]-x[None,:])/np.exp(p['log_red_tau']))+.02**2*design@design.T
        ch=cho_factor(cov,lower=True)
        inv=cho_solve(ch,template)
        info=float(template@inv)
        score=float(e['flux']@inv)*(1 if e['kind']=='primary' else -1)
        assert info>0
        rows.append(dict(kind=e['kind'],sector=e['sector'],cycle=e['cycle'],n=len(x),weight=info,score=score,
                         amplitude_ppm=1e6*score/info,error_ppm=1e6/np.sqrt(info)))
    csv_rows(out/'amplitudes.csv',rows)
    def combine(items):
        info=sum(r['weight'] for r in items)
        return dict(windows=len(items),amplitude_ppm=1e6*sum(r['score'] for r in items)/info,error_ppm=1e6/np.sqrt(info))
    by={}
    for kind in ['primary','secondary']:
        sel=[r for r in rows if r['kind']==kind]
        by[kind]=dict(all=combine(sel),early=combine([r for r in sel if r['sector']<87]),late=combine([r for r in sel if r['sector']>=87]),
            leave_out={str(s):combine([r for r in sel if r['sector']!=s]) for s in sorted({r['sector'] for r in sel})})
    return by

def condition(out,like,info):
    p=info['representative']
    n=len(like.data['phot'])
    model=np.asarray(jax.jit(lambda q:da.light_curve(like.phot['time'],q,like.phot['exposure'],ORDER,40,'DA'))(p))
    mapping={id(e['time']):model[i,:len(e['time'])] for i,e in enumerate(like.data['phot'])}
    assert len(mapping)==n==22
    shared.model=SimpleNamespace(light_curve=lambda t,*args:mapping[id(t)],photocentre_al=da.photocentre_al)
    cond=[shared.phot_condition(dict(e,provenance='TESScut'),p,'DA') for e in like.data['phot']]
    results=jax.jit(like.components)(p)
    components={k:float(v) for k,v in results.items()}
    dense={kind:sum(c['loglike'] for c,e in zip(cond,like.data['phot']) if e['kind']==kind) for kind in ('primary','secondary')}
    delta={kind:float(v-components['phot_'+kind]) for kind,v in dense.items()}
    assert max(map(abs,delta.values()))<1.e-4
    al_ll=np.asarray(like.astrometry_loglikes(p))
    reflected=[{**p,'cosi':sign*p['cosi']} for sign in (1,-1)]
    ast=[shared.ast_condition(like,q) for q in reflected]
    diff=np.array([a['loglike'] for a in ast])-al_ll
    assert max(abs(diff))<.02
    index=int(np.argmax(al_ll))
    rv=like.data['rv']
    var=rv['error']**2+np.exp(2*p['log_rv_jitter'])
    velocity=np.asarray(orbit.radial_velocity(rv['time'],p))
    rv_delta=-.5*np.sum((rv['velocity']-velocity)**2/var+np.log(2*np.pi*var))-components['rv']
    assert abs(rv_delta)<1.e-6
    amplitudes=fixed_amplitudes(out,like.data['phot'],cond,info['representative_derived'],p)
    info.update(representative_likelihood_components=components,
        signed_amplitudes=amplitudes,amplitude_scope='Positive values mean primary brightening or secondary dimming. Formal conditional uncertainties with fixed geometry, covariance and baseline design. The geometry uses the same data.',
        likelihood_differences=dict(**delta,astrometry_both_signs=diff,rv=rv_delta),
        reference_sign=[1,-1][index])
    print('Dense checks',info['likelihood_differences'],'conditional amplitudes',[a['all'] for a in amplitudes.values()],flush=True)
    return cond,ast[index]
