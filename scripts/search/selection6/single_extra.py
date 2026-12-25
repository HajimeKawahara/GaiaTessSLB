"""Check Gaia epoch fits uniformly over the single-event image sample.

Keep weak and queue events in their original groups. Test all image outcomes,
including known objects in transit, failed photometry and negative amplitudes.
Compare the sky-orbit fit with a timing constraint and a central crossing.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

from scripts.search.selection3_review import clean
from . import OUT, CAT, FITS, ROOT, load, dump, sha, dynamics, solo, rv
from .catalog import write
from .roster import index, records, BATCHES
from . import epoch_checks as ep

PLACE = OUT/'single_extra'


def one_fit(star,record,al,velocity):
    # Use both node choices as starts. In case of inversion of the nested
    # chi-square values, offer the better orbit as an additional seed.
    current = solo.fit(star,record,al,velocity)
    history = []
    for _ in range(3):
        f = current['fits']
        order = ['free','within','exact','central']
        if all(f[a]['chi2']<=f[b]['chi2']+1.e-4 for a,b in zip(order,order[1:])):
            break
        history.append({k:q['chi2'] for k,q in f.items()})
        seeds = [dict(p=z['period'],e=z['eccentricity'],omega=z['omega'],tp=z['tp'])
                 for z in f.values()]
        record = dict(record,starts=record['starts']+seeds)
        result = solo.fit(star,record,al,velocity)
        for k in f:
            if result['fits'][k]['chi2']<f[k]['chi2']:
                f[k] = result['fits'][k]
        for r in f.values():
            r['delta'] = r['chi2']-f['free']['chi2']
    current['restarts'] = history
    current['ordered'] = all(f[a]['chi2']<=f[b]['chi2']+1.e-4 for a,b in zip(order,order[1:]))
    return current


def examine(item):
    r,t,planet = item
    sid, key = r['source_id'],r['event_id']
    base = BATCHES[r['sample']]
    target = base/'targets'/(sid+'.json')
    star = load(target)['match']
    assert star['tic_id']==r['tic_id'] and star['source_id']==sid and star['primary_scale']=='FLAME'
    inputs = {}
    pairs = ep.lightcurves(sid,r['sample'],r['tic_id'],inputs)
    c,w = float(r['center_btjd']),float(r['duration_days'])
    record = dict(source_id=sid,starts=rv.starts(star,[]),centers=[c],duration=w)
    rv.FOLDER = dynamics.FOLDER = base/'followup'
    al = dynamics.astrometric_epochs(sid)
    velocity = rv.read_velocity(sid)
    for name in ('epoch_astrometry','epoch_rv'):
        q = base/'followup'/sid/(name+'.request.json')
        meta = load(q)
        ep.pin(inputs,q)
        ep.pin(inputs,ROOT/meta['path'],meta['sha256'])
        if 'original_request' in meta:
            ep.pin(inputs,ROOT/meta['original_request'],meta['original_request_sha256'])
    raw = dict(gaia=one_fit(star,record,al,velocity))
    gaia = raw['gaia']
    if velocity[3].sum()>=9 and not velocity[3].all():
        raw['status_zero'] = one_fit(star,record,al,tuple(z[velocity[3]] for z in velocity))
    keys = ['event_id','source_id','tic_id','group','sector','sample','center_btjd','duration_days',
            'period_days','status','native_snr','pc4_ppm','pc4_error','pc4_snr','pc8_snr']
    row = {k:r[k] for k in keys}
    row.update(no_nss_solution=t['no_nss_solution'],no_astro_two_body=t['no_astro_two_body'],
               new_source=t['new_source'],objects_42_arcsec=planet['within_radius'],
               within_delta=gaia['fits']['within']['delta'],within_converged=gaia['fits']['within']['converged'],
               nested=gaia['ordered'],restarts=len(gaia['restarts']))
    ep.orbit_check(raw,row)
    if 'status_zero' in raw:
        q = raw['status_zero']['fits']
        row.update(strict_delta=q['exact']['delta'],strict_within_delta=q['within']['delta'],
                   strict_central_delta=q['central']['delta'],strict_nested=raw['status_zero']['ordered'],
                   strict_converged=all(f['converged'] for f in q.values()))
    visits = []
    ep.raw_checks(pairs,row,load(ep.ASTEROID)['center_btjd'],visits)
    return clean(dict(row=row,orbits=raw,visits=visits,inputs=inputs))


def run(smoke,workers):
    dest = OUT/'smoke/single_extra' if smoke else PLACE
    dest.mkdir(exist_ok=True,parents=True)
    output = dest if smoke else CAT
    stars = index(CAT/'targets.csv')
    planets = {**index(CAT/'minor_planets.csv','event_id'),**index(CAT/'weak_minor_planets.csv','event_id')}
    items = list(records(CAT/'single_images.csv'))
    assert len(items)==len(planets)==70 and {r['event_id'] for r in items}==planets.keys()
    todo = []
    for r in items:
        sid = r['source_id']
        if smoke:
            d = BATCHES[r['sample']]/'followup'/sid
            a,b = [d/(n+'.request.json') for n in ('epoch_astrometry','epoch_rv')]
            if not all(k.is_file() and load(k)['complete'] for k in [a,b]):
                continue
        todo.append((r,stars[sid],planets[r['event_id']]))
    print('Check',len(todo),'of',len(items),flush=True)
    inputs = {}
    for p in [FITS,ep.ASTEROID,*[CAT/(a+'.csv') for a in ['targets','minor_planets','weak_minor_planets','single_images']]]:
        ep.pin(inputs,p)
    rows,orbits,visits = [],{},[]
    with ProcessPoolExecutor(workers) as pool:
        for data in pool.map(examine,todo):
            row = data['row']
            rows.append(row)
            visits.extend(data['visits'])
            orbits[row['event_id']] = data['orbits']
            for k,h in data['inputs'].items():
                assert inputs.setdefault(k,h)==h
            print(len(rows),row['tic_id'],row['transits'],row['valid_rv'],row['nested'],
                  *[round(row[k],3) if row.get(k) is not None else '-' for k in
                    ('free_b','within_delta','central_delta','fixed_point_ppm')],flush=True)
    paths = [output/'single_epochs.csv',output/'single_probes.csv',dest/'fits.json']
    write(paths[0],rows)
    write(paths[1],visits)
    dump(paths[2],orbits)
    stats = dict(events=len(rows),sources=len({r['source_id'] for r in rows}),groups=Counter(r['group'] for r in rows),
                 nested=sum(r['nested'] for r in rows),probes=Counter(v['measurement'] for v in visits),
                 joint=sum(r['mass_scale']=='rv' for r in rows),status_zero=sum('status_zero' in x for x in orbits.values()),
                 converged=sum(all(d['converged'] for d in x['gaia']['fits'].values()) for x in orbits.values()))
    dump(dest/'checks.json',dict(inputs=inputs,summary=stats,files={p.name:sha(p) for p in paths}))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
