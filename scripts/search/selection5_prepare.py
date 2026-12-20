"""Select the faint extension from Gaia and keep the original channel cuts."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scripts.search.selection5_fetch import BATCH, OUT
from scripts.search.selection4_parent import PREVIOUS, ROOT, sha, dump, read
from scripts.search.selection3_orbits import build_target, TCB_RATE
from scripts.search.selection3_review import write_table
from scripts.search.expand_compact import sample_orbit, number, mass_root

SAMPLES=ROOT/'data'/BATCH
LEDGERS=PREVIOUS+['selection4_search_20261213/final_coverage.csv']


def inputs():
    group=defaultdict(list)
    previous={r['source_id'] for f in LEDGERS for r in read(ROOT/'results'/f)}
    assert len(previous)==16669+61079
    counts={}
    for name,h in json.loads((OUT/'queries.json').read_text()).items():
        if name.startswith('supp_count'):continue
        kind,table=name.split('_')[:2]
        path=OUT/'archive'/(name+'.csv')
        assert sha(path)==h
        rows=read(path)
        counts[name]=len(rows)
        for r in rows:
            assert 13<=float(r['phot_g_mean_mag'])<14 and float(r['ref_epoch'])==2017.5
            group[r['source_id']].append(dict(r,kind=kind,catalogue=table))
    prior=set(group)&previous
    print('Initial sources',len(group),'overlap',len(prior),'rows',counts,flush=True)
    dump(OUT/'inventory.json',dict(counts=counts,prior_ids=sorted(prior),initial=len(group),
        ledgers={f:sha(ROOT/'results'/f) for f in LEDGERS}))
    return [group[k] for k in sorted(group.keys()-prior,key=int)]


def compact(r):
    sid=r['source_id']
    p,m,radius,g=[number(r,key) for key in ['period','mass_flame','radius_flame','phot_g_mean_mag']]
    sb=r['kind']=='rv'
    if sb:
        f=1.036149e-7*number(r,'semi_amplitude_primary')**3*p*(1-number(r,'eccentricity')**2)**1.5
        assert f>.15
    else:
        f=(number(r,'semi_major_axis')/(number(r,'parallax')-number(r,'tentative_parallax_bias',0)))**3/(p/365.25)**2
    nominal=mass_root(np.array([f]),np.array([m]))[0]
    wd=(not sb and 50<=p<=1000 and 80<number(r,'inclination')<100 and
        number(r,'inclination_error')<5 and m<3 and radius<3)
    if not wd and nominal<.8:return
    point,physical=sample_orbit(r,'NS_BH')
    for mode in (['WD'] if wd else [])+(['NS_BH'] if nominal>=.8 else []):
        z=sample_orbit(r,'WD')[0] if mode=='WD' else point
        ok=z['usable']
        if not ok.any():continue
        assert np.array_equal(z['t0'],point['t0'])
        z['amplitude_point']=point['amplitude']
        # Only transiting draws have a measured chord. Else keep the legacy timing fallback.
        chord=np.sqrt(np.maximum(0.,1-z['impact']**2))
        z['duration_central']=np.divide(z['duration'],chord,out=np.zeros_like(chord),where=chord>0)
        amp=float(np.median(z['amplitude'][ok]))
        width=float(np.median(z['duration'][ok]))
        prob=float(ok.mean())
        snr=amp/(.0004*10**(.2*(g-10.5)))*np.sqrt(width*48*max(1,50/p))
        m2=float(np.median(z['m2'][ok]))
        fields=dict(source_id=sid,catalogue=r['catalogue'],solution_type=r['solution_type'],
            ra=r['source_ra'],dec=r['source_dec'],g_mag=g,period_days=p*TCB_RATE,
            period_error_days=number(r,'period_error')*TCB_RATE,eccentricity=r['eccentricity'],
            inclination_deg=r['inclination'],inclination_error_deg=r['inclination_error'],
            primary_mass_msun=m,primary_radius_rsun=radius,primary_logg=r['logg'],
            m2_min_msun=nominal if sb else None,dark_companion_mass_msun=None if sb else nominal,
            conditional_sampled_companion_mass_msun=m2,
            lens_hypothesis='WD' if mode=='WD' else 'NS-mass' if m2<3 else 'BH-mass',mode=mode,
            transit_positive_fraction=prob,physical_draw_fraction=physical,
            gaia_geometry_fraction=float((z['detached'] & (z['impact']<1)).mean()),
            pulse_ppm=amp*1e6,duration_days=width,rough_repeated_snr=snr,
            preliminary_score=prob*min(1,50/p)*min(1,(snr/8)**2),channel=1 if mode=='WD' else 2)
        yield fields,z


def match_key(r):
    return (r['catalogue']!='main',r.get('astro_solution_type')!='AstroSpectroSB1',
            abs(number(r,'sb1_period')-number(r,'astro_period'))/
            np.hypot(number(r,'sb1_period_error'),number(r,'astro_period_error')),
            number(r,'astro_inclination_error'))


def process(rows):
    sid=rows[0]['source_id']
    choices=[]
    errors=[]
    seen=set()
    for r in sorted(rows,key=lambda v:match_key(v) if v['kind']=='pair' else (v['catalogue']!='main',)):
        key=r.get('solution_type','pair')
        if key in seen:continue
        seen.add(key)
        try:
            if key=='pair':
                r['astro_catalogue']=r['catalogue']
                t,z,_=build_target(r)
                prefix='astro_' if r['astro_solution_type']=='AstroSpectroSB1' else 'sb1_'
                t.update(channel=3,eccentricity=r[prefix+'eccentricity'],m2_min_msun=None)
                choices.append((t,z))
            else:
                choices.extend(compact(r))
        except Exception as exc:
            errors.append(dict(source_id=sid,solution=key,error=repr(exc)))
    channels=sorted({t['channel'] for t,z in choices})
    # Retain every qualifying orbit, search each light curve once as in the prior union.
    choices.sort(key=lambda v:(v[0]['channel']==3,-v[0]['preliminary_score']))
    out=[]
    for i,(t,z) in enumerate(choices):
        key=sid if i==0 else sid+'_alt'+str(i)
        file=SAMPLES/(key+'.npz')
        assert t['duration_days']>0 and np.isfinite(t['duration_days'])
        assert np.isfinite(z['t0']).all() and np.all(z['period']>0)
        np.savez(file,**z)
        t.update(orbit_key=key,orbit_sample_path=str(file.relative_to(ROOT)),sample_sha256=sha(file),
                 channels='|'.join(map(str,channels)),other_types='',primary=(i==0))
        out.append(t)
    return out,errors,dict(source_id=sid,channels='|'.join(map(str,channels)),orbits=len(rows),
                           selected=len(choices),g_mag=rows[0]['phot_g_mean_mag'])


def run():
    assert not (OUT/'run_manifest.json').exists(), 'Survey already started'
    SAMPLES.mkdir(parents=True,exist_ok=True)
    for d in ['targets','sectors','screen','checks','predictions']:(OUT/d).mkdir(exist_ok=True)
    candidates=inputs()
    ranked=[];errors=[];ledger=[]
    with ProcessPoolExecutor(10) as pool:
        for i,(rows,err,l) in enumerate(pool.map(process,candidates,chunksize=64),1):
            ranked.extend(rows);errors.extend(err);ledger.append(l)
            if i%5000==0:print('Prepared',i,'of',len(candidates),'hypotheses',len(ranked),'errors',len(errors),errors[:1],flush=True)
    dump(OUT/'preparation_errors.json',errors)
    write_table(OUT/'parent.csv',ledger)
    write_table(OUT/'hypotheses.csv',ranked)
    targets=sorted([r for r in ranked if r['primary']],key=lambda r:(-r['preliminary_score'],int(r['source_id'])))
    assert targets and len(targets)==len({r['source_id'] for r in targets})
    write_table(OUT/'targets.csv',targets)
    stats=dict(batch=BATCH,targets=len(targets),targets_sha256=sha(OUT/'targets.csv'),draws=4096,
               channels=Counter(r['channels'] for r in targets),assigned=Counter(r['channel'] for r in targets),
               hypotheses=Counter(r['lens_hypothesis'] for r in targets),failed=len(errors),
               selection='13 <= G < 14. Original faint WD, NS/BH and matched SB1 channels. No broad SB1-only extension.',
               inputs={f:sha(OUT/f) for f in ['queries.json','inventory.json','parent.csv','hypotheses.csv']})
    dump(OUT/'selection.json',stats)
    print(stats,flush=True)
    if errors:raise RuntimeError('Review orbit errors before searching')


if __name__=='__main__':
    run()
