"""Fetch and rank an exploratory WD, NS and BH extension of the Gaia search.

Mass labels describe hypotheses, not confirmed compact objects. Astrometric
masses assume a dark companion. SB1 masses use an isotropic inclination prior.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from astropy.time import Time

from scripts.common.archive import ROOT, RAW, tap
from scripts.search.fetch_gaia import QUERY
from scripts.search.rank_candidates import ORDERS, USED, number, RSUN_AU
from scripts.common.pulse_search import write_csv

OUT = ROOT / 'results/compact_extension_20261207'
SAMPLES = ROOT / 'data/compact_orbit_samples_20261207'
QUALITY = 'n.significance > 10 AND n.gof < 5 AND g.phot_g_mean_mag < 13'
SBORDER = ['center_of_mass_velocity', 'period', 'semi_amplitude_primary', 'eccentricity', 'arg_periastron', 't_periastron']


def read(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for catalogue, table in [('main', 'nss_two_body_orbit'), ('supp', 'nss_two_body_orbit_supp')]:
        for lo, hi in [(0.5, 50), (50, 1000), (1000, 3000)]:
            for maglo, maghi in [(0, 10), (10, 12), (12, 12.5), (12.5, 13)]:
                where = (f"n.solution_type IN ('Orbital','AstroSpectroSB1') AND n.period >= {lo} AND n.period < {hi} "
                         f'AND n.inclination BETWEEN 70 AND 110 AND n.inclination_error < 10 '
                         f'AND n.parallax > 0 AND n.parallax/n.parallax_error > 10 '
                         f'AND {QUALITY} AND g.phot_g_mean_mag >= {maglo} AND g.phot_g_mean_mag < {maghi}')
                tasks.append((f'astro_{catalogue}_p{lo}_{hi}_g{maglo}_{maghi}', table, where))
        for lo, hi in [(0.5, 50), (50, 1000), (1000, 3000)]:
            where = (f"n.solution_type='SB1' AND n.period >= {lo} AND n.period < {hi} AND {QUALITY} "
                     'AND g.parallax > 0 AND g.parallax/g.parallax_error > 10 '
                     'AND 1.036149e-7*n.semi_amplitude_primary*n.semi_amplitude_primary*n.semi_amplitude_primary*n.period*POWER(1-n.eccentricity*n.eccentricity,1.5)>0.15')
            tasks.append((f'sb1_{catalogue}_p{lo}_{hi}', table, where))
    def id_query(name, table, where, low=0, high=6917529027641081856, depth=0):
        bounds = f' AND n.source_id >= {low} AND n.source_id < {high}' if depth else ''
        query = f'SELECT n.source_id FROM gaiadr4.{table} AS n JOIN gaiadr4.gaia_source AS g ON n.source_id=g.source_id WHERE {where}{bounds}'
        try:
            return tap('compact20261207_ids_' + name, query, maxrec=50000)
        except RuntimeError as exc:
            if depth >= 5 or not any(s in str(exc) for s in ['Maximum execution time', 'MAXREC reached']):
                raise
            midpoint = (low+high)//2
            return (id_query(name+'_a',table,where,low,midpoint,depth+1)
                    + id_query(name+'_b',table,where,midpoint,high,depth+1))
    def ids(item):
        name, table, where = item
        rows = id_query(name, table, where)
        return {'name': name, 'table': table, 'where': where, 'ids': sorted({r['source_id'] for r in rows}, key=int), 'rows': len(rows)}
    groups = []
    errors = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(ids, item): item[0] for item in tasks}
        for future in as_completed(futures):
            try:
                group = future.result(); groups.append(group)
                print('ID GROUP', group['name'], group['rows'], flush=True)
            except Exception as exc:
                errors.append({'group': futures[future], 'error': str(exc)})
                print('ID ERROR', futures[future], str(exc)[:200], flush=True)
    dump(OUT / 'id_groups.json', groups)
    dump(OUT / 'retrieval_errors.json', errors)
    # Use indexed parameter lookups rather than a slow wide catalogue join.
    columns = QUERY[QUERY.index('n.*,'):QUERY.index('FROM ')]
    columns += ', g.ref_epoch, g.ra AS source_ra, g.dec AS source_dec, g.parallax AS source_parallax, g.parallax_error AS source_parallax_error '
    chunks = []
    for table in ['nss_two_body_orbit', 'nss_two_body_orbit_supp']:
        source_ids = sorted({sid for group in groups if group['table'] == table for sid in group['ids']}, key=int)
        for i in range(0, len(source_ids), 500):
            chunks.append((table, i // 500, source_ids[i:i+500]))
    def parameters(item):
        table, index, source_ids = item
        query = (f'SELECT {columns} FROM gaiadr4.{table} AS n JOIN gaiadr4.gaia_source AS g ON n.source_id=g.source_id '
                 f'LEFT OUTER JOIN gaiadr4.ap_xp AS x ON n.source_id=x.source_id '
                 f"WHERE n.solution_type IN ('Orbital','AstroSpectroSB1','SB1') AND n.source_id IN ({','.join(source_ids)})")
        rows = tap(f'compact20261207_parameters_{table}_{index:04d}', query, maxrec=50000)
        if {r['source_id'] for r in rows} != set(source_ids):
            raise ValueError('Indexed lookup did not return every requested source')
        return [{**r, 'catalogue': 'supp' if table.endswith('_supp') else 'main'} for r in rows]
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(parameters, item): item[:2] for item in chunks}
        for count, future in enumerate(as_completed(futures), 1):
            try:
                rows.extend(future.result())
            except Exception as exc:
                errors.append({'parameters': futures[future], 'error': str(exc)})
            print('PARAMETERS', count, '/', len(chunks), 'rows', len(rows), flush=True)
    write_csv(OUT / 'gaia_parameters.csv', rows)
    dump(OUT / 'retrieval_errors.json', errors)
    print('FETCH COMPLETE', len(rows), 'rows; unresolved groups', len(errors), flush=True)


def mass_root(f, m1):
    lo = np.zeros_like(f)
    hi = f + 2 * m1 + 1  # Brackets every positive root; no old 20-solar-mass cap.
    for _ in range(55):
        mid = (lo + hi) / 2
        lower = mid**3 / (m1 + mid)**2 < f
        lo = np.where(lower, mid, lo); hi = np.where(lower, hi, mid)
    return (lo + hi) / 2


def sample_orbit(row, mode, n=4096):
    sb1 = row['solution_type'] == 'SB1'
    order = SBORDER if sb1 else ORDERS[row['solution_type']]
    used = SBORDER if sb1 else USED
    corr = np.eye(len(order)); values = np.fromstring(row['correlations'].strip('()'), sep=',')
    if len(values) != len(order) * (len(order)-1)//2:
        raise ValueError('Correlation size mismatch')
    k = 0
    for j in range(1, len(order)):
        for i in range(j):
            corr[i, j] = corr[j, i] = values[k] if np.isfinite(values[k]) else 0
            k += 1
    mean = np.array([number(row, name) for name in used])
    err = np.array([number(row, name + '_error', 0) for name in used])
    if not np.all(np.isfinite(mean)):
        raise ValueError('Missing orbital parameter')
    err = np.nan_to_num(err)
    index = [order.index(name) for name in used]
    cov = corr[np.ix_(index, index)] * np.outer(err, err)
    rng = np.random.default_rng(int(row['source_id']) % 2**32)
    sample = rng.multivariate_normal(mean, cov, n, check_valid='raise', tol=1e-4)
    if sb1:
        gamma, p, velocity, e, omega, tp = sample.T
        # A stratified isotropic orientation prior improves rare-transit sampling.
        cosi = 2 * (rng.permutation(n) + rng.random(n)) / n - 1
        inc = np.rad2deg(np.arccos(cosi))
        extra = velocity > 0
    else:
        parallax, axis, inc, e, p, omega, tp = sample.T
        parallax -= number(row, 'tentative_parallax_bias', 0)
        extra = (parallax > 0) & (axis > 0)
    m1 = number(row, 'mass_flame'); radius = number(row, 'radius_flame')
    m = rng.normal(m1, max(.15*m1, (number(row,'mass_flame_upper',m1)-number(row,'mass_flame_lower',m1))/2), n)
    r = rng.normal(radius, max(.15*radius, (number(row,'radius_flame_upper',radius)-number(row,'radius_flame_lower',radius))/2), n)
    valid = extra & (p>0) & (e>=0) & (e<.99) & (inc>0) & (inc<180) & (m>0) & (r>0)
    if valid.sum() < n/3:
        raise ValueError('Too many unphysical Gaussian draws')
    p, e, inc, omega, tp, m, r = [a[valid] for a in [p,e,inc,omega,tp,m,r]]
    if sb1:
        f = 1.036149e-7 * velocity[valid]**3 * p * (1-e**2)**1.5 / np.sin(np.deg2rad(inc))**3
    else:
        f = (axis[valid]/parallax[valid])**3 / (p/365.25)**2
    m2 = mass_root(f, m)
    a = ((m+m2)*(p/365.25)**2)**(1/3)
    q = m/m2
    roche = a*(1-e)*.49*q**(2/3)/(.6*q**(2/3)+np.log1p(q**(1/3)))
    detached = r*RSUN_AU < .9*roche
    radius_lens = np.zeros(len(p))
    mass_ok = (m2>=1.2) & (m2<=100)
    if mode == 'WD':
        ratio = np.clip(m2/1.44, 1e-4, .99999)
        radius_lens = .0112*np.sqrt(ratio**(-2/3)-ratio**(2/3))
        mass_ok = (m2>=.3) & (m2<=1.4)
    reference = 2451545.0 + (number(row,'ref_epoch',2017.5)-2000)*365.25
    output = []
    # Spectroscopic omega resolves the foreground branch. Astrometry alone does not.
    for branch in ([0,1] if row['solution_type']=='Orbital' else [0]):
        nu = np.pi/2 + branch*np.pi - np.deg2rad(omega)
        # Minimize projected separation near this conjunction using vector Newton steps.
        center = nu.copy(); si2 = np.sin(np.deg2rad(inc))**2
        def derivative(v):
            u = v + np.deg2rad(omega)
            return e*np.sin(v)/(1+e*np.cos(v))*(1-si2*np.sin(u)**2)-si2*np.sin(u)*np.cos(u)
        for _ in range(8):
            deriv = (derivative(nu+1e-5)-derivative(nu-1e-5))/2e-5
            step = np.divide(derivative(nu), deriv, out=np.zeros_like(nu), where=abs(deriv)>1e-9)
            nu = center + np.clip(nu-center-np.clip(step,-.1,.1),-.3,.3)
        eccentric = 2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2),np.sqrt(1+e)*np.cos(nu/2))
        phase = (eccentric-e*np.sin(eccentric)) % (2*np.pi)
        t0 = Time(reference+tp+p*phase/(2*np.pi), format='jd', scale='tcb').tdb.jd-2457000
        separation = a*(1-e**2)/(1+e*np.cos(nu))
        u = nu + np.deg2rad(omega)
        impact = separation*np.sqrt(np.maximum(0,1-si2*np.sin(u)**2))/(r*RSUN_AU)
        duration = p/np.pi*r*RSUN_AU/a*np.sqrt(np.maximum(0,1-impact**2))*np.sqrt(1-e**2)/(1+e*np.cos(nu))/np.sin(np.deg2rad(inc))
        # Small Einstein-radius, uniform-source approximation for ranking only.
        amplitude = (.0036505*m2*separation*np.abs(np.sin(np.deg2rad(inc))*np.sin(u))-radius_lens**2)/r**2
        usable = mass_ok & detached & (impact<1) & (amplitude>0)
        output.append(dict(period=p*(1-1.550519768e-8),t0=t0,duration=duration,amplitude=amplitude,
                           usable=usable,impact=impact,m2=m2,branch=np.full(len(p),branch),detached=detached,
                           random_geometry=np.minimum(1,r*RSUN_AU/separation)))
    return {key:np.concatenate([s[key] for s in output]) for key in output[0]}, float(valid.mean())


def rank():
    OUT.mkdir(parents=True, exist_ok=True); SAMPLES.mkdir(parents=True, exist_ok=True)
    rows = read(OUT/'gaia_parameters.csv')
    # Retain one main-catalogue row per source/model before ranking hypotheses.
    unique = {}
    for row in sorted(rows, key=lambda r:r['catalogue']=='supp'):
        unique.setdefault((row['source_id'],row['solution_type']),row)
    prior = {r['source_id'] for r in read(ROOT/'results/all_assessed_status.csv')}
    ranked = []; skipped = []
    start = int(os.environ.get('GAIA_RANK_START', '0'))
    stop = int(os.environ.get('GAIA_RANK_STOP', str(len(unique))))
    partitioned = 'GAIA_RANK_STOP' in os.environ
    for count,row in enumerate(unique.values(),1):
        if count <= start or count > stop:continue
        m = number(row,'mass_flame'); radius = number(row,'radius_flame'); p = number(row,'period')
        g = number(row,'phot_g_mean_mag'); sb1 = row['solution_type']=='SB1'
        if not(.3<m<30 and .2<radius<20 and .5<=p<3000 and g<13):continue
        if not(number(row,'significance')>10 and number(row,'gof')<5):continue
        if sb1:
            if not(number(row,'source_parallax')>0 and number(row,'source_parallax')/number(row,'source_parallax_error')>10):continue
            f = 1.036149e-7*number(row,'semi_amplitude_primary')**3*p*(1-number(row,'eccentricity')**2)**1.5
            if f<=.15:continue
        else:
            if not(70<number(row,'inclination')<110 and number(row,'inclination_error')<10):continue
            if not(number(row,'parallax')>0 and number(row,'parallax')/number(row,'parallax_error')>10):continue
            parallax=number(row,'parallax')-number(row,'tentative_parallax_bias',0)
            f=(number(row,'semi_major_axis')/parallax)**3/(p/365.25)**2
        nominal=float(mass_root(np.array([f]),np.array([m]))[0])
        velocity=number(row,'semi_amplitude_primary')
        eccentricity=number(row,'eccentricity')
        rv_function=1.036149e-7*velocity**3*p*(1-eccentricity**2)**1.5 if np.isfinite(velocity) and 0<=eccentricity<1 else np.nan
        sine=1. if sb1 else np.sin(np.deg2rad(number(row,'inclination')))
        rv_mass=float(mass_root(np.array([rv_function/sine**3]),np.array([m]))[0]) if np.isfinite(rv_function) else None
        dark_k=None if sb1 else 2*np.pi*(number(row,'semi_major_axis')/parallax)*1731.45683633*sine/p/np.sqrt(1-eccentricity**2)
        k_ratio=float(velocity/dark_k) if dark_k and np.isfinite(velocity) else None
        modes=[]
        if (not sb1 and 12<=g<13 and .3<m<3 and .2<radius<3 and 50<=p<=1000
                and 80<number(row,'inclination')<100 and number(row,'inclination_error')<5):
            modes.append('WD')
        # A generous nominal prefilter; the sampled lower mass boundary is 1.2.
        if nominal>=.8:modes.append('NS_BH')
        for mode in modes:
            try: sample,physical=sample_orbit(row,mode)
            except (ValueError,np.linalg.LinAlgError) as exc:
                skipped.append({'source_id':row['source_id'],'solution_type':row['solution_type'],'mode':mode,'error':str(exc)});continue
            good=sample['usable']
            if not good.any():continue
            amp=float(np.median(sample['amplitude'][good])); duration=float(np.median(sample['duration'][good])); prob=float(good.mean())
            sigma=.0004*10**(.2*(g-10.5)); snr=amp/sigma*np.sqrt(duration*48)
            mode_mass=float(np.median(sample['m2'][good]))
            label='WD hypothesis' if mode=='WD' else 'NS-mass hypothesis' if mode_mass<3 else 'BH-mass hypothesis'
            key=f"{row['source_id']}_{row['solution_type']}_{mode}"
            np.savez_compressed(SAMPLES/(key+'.npz'),**sample)
            ranked.append(dict(source_id=row['source_id'],orbit_key=key,catalogue=row['catalogue'],solution_type=row['solution_type'],
                ra=row['source_ra'] if sb1 else row['ra'],dec=row['source_dec'] if sb1 else row['dec'],g_mag=g,
                period_days=p,period_error_days=number(row,'period_error'),eccentricity=row['eccentricity'],inclination_deg=row['inclination'],inclination_error_deg=row['inclination_error'],
                primary_mass_msun=m,primary_radius_rsun=radius,primary_logg=row.get('logg',''),dark_companion_mass_msun=nominal,
                nominal_mass_interpretation='edge-on minimum mass' if sb1 else 'dark-photocentre hypothesis',
                rv_mass_function_msun=float(rv_function) if np.isfinite(rv_function) else None,rv_companion_mass_msun=rv_mass,
                expected_dark_k_kms=dark_k,rv_to_dark_k_ratio=k_ratio,
                conditional_sampled_companion_mass_msun=mode_mass,lens_hypothesis=label,mode=mode,
                transit_positive_fraction=prob,physical_draw_fraction=physical,pulse_ppm=amp*1e6,duration_days=duration,
                rough_snr=snr,rough_repeated_snr=snr*np.sqrt(max(1,50/p)),
                preliminary_score=prob*min(1,50/p)*min(1,(snr*np.sqrt(max(1,50/p))/8)**2),
                nss_flags=row['flags'],stellar_flags=row.get('flags_flame',''),previously_assessed=row['source_id'] in prior))
        if count%1000==0:print('RANK',count,'/',len(unique),'hypotheses',len(ranked),flush=True)
    if partitioned:
        name = f'{start:06d}_{stop:06d}'
        part = OUT/'ranking_parts';part.mkdir(exist_ok=True)
        write_csv(part/(name+'.csv'),ranked)
        dump(part/(name+'_rejections.json'),skipped)
        dump(part/(name+'.json'),{'start':start,'stop':min(stop,len(unique)),
             'catalogue_rows':len(rows),'unique_source_models':len(unique),'ranked_hypotheses':len(ranked),
             'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
        print('RANK PART COMPLETE',name,len(ranked),flush=True)
        return
    write_ranking(ranked,skipped,len(rows),len(unique))


def write_ranking(ranked,skipped,catalogue_rows,unique_source_models):
    ranked.sort(key=lambda r:float(r['preliminary_score']),reverse=True)
    write_csv(OUT/'ranked_hypotheses.csv',ranked);dump(OUT/'ranking_rejections.json',skipped)
    # Search a source once. Keep every qualifying orbit/hypothesis for later phase checks.
    selected={}
    for row in ranked:selected.setdefault(row['source_id'],row)
    write_csv(OUT/'ranked_sources.csv',list(selected.values()))
    summary={'catalogue_rows':catalogue_rows,'unique_source_models':unique_source_models,'ranked_hypotheses':len(ranked),
             'ranked_sources':len(selected),'source_classes':dict(Counter(r['lens_hypothesis'] for r in selected.values())),
             'source_period_bands':dict(Counter('P < 50 d' if float(r['period_days'])<50 else '50 <= P <= 1000 d' if float(r['period_days'])<=1000 else 'P > 1000 d' for r in selected.values())),
             'previously_assessed_sources':sum(str(r['previously_assessed'])=='True' for r in selected.values()),
             'ranking_rejections':len(skipped), 'retrieval_errors':json.loads((OUT/'retrieval_errors.json').read_text()),
             'scope':'G < 13; 0.5 <= P < 3000 d. Astrometric i=70-110 deg and sigma_i<10 deg. SB1 mass function>0.15 Msun with isotropic i. Nominal M2>=0.8 prefilter for NS/BH, sampled 1.2-100 Msun. WD faint extension retains P=50-1000 d, i=80-100 deg, sigma_i<5 deg, M1=0.3-3 Msun, R1=0.2-3 Rsun. Rank under detached dark-companion hypothesis; no compact-object confirmation or completeness claim.',
             'foreground_rule':'Known spectroscopic omega: branch 0 only; pure astrometry: both ambiguous branches.',
             'time_system':'BTJD TDB, converted from Gaia reference epoch TCB.'}
    dump(OUT/'selection.json',summary);print(json.dumps(summary,indent=2),flush=True)


def assemble():
    ranked=[];skipped=[];cursor=0;meta=None
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for path in sorted((OUT/'ranking_parts').glob('*.json')):
        if path.name.endswith('_rejections.json'):continue
        meta=json.loads(path.read_text())
        assert meta['start']==cursor and meta['code_sha256']==digest, path
        cursor=meta['stop']
        ranked.extend(read(path.with_suffix('.csv')))
        skipped.extend(json.loads(path.with_name(path.stem+'_rejections.json').read_text()))
    assert meta and cursor==meta['unique_source_models'], 'Incomplete rank partitions'
    write_ranking(ranked,skipped,meta['catalogue_rows'],cursor)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['fetch','rank','assemble']);args=parser.parse_args()
    {'fetch':fetch,'rank':rank,'assemble':assemble}[args.stage]()
