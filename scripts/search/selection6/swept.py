"""Supplement the center-time asteroid test with a finite-window check.

Use the second-pass astrometric positions from the saved JPL responses.
Identify objects that could enter the two-pixel circle at *any* time in
the pulse core. Use linear sky motion for screening only. Resolve close
cases with TESS-centered Horizons and independent pixel measurements.
"""
import argparse

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time

from . import CAT, OUT, load, sha, dump
from . import crossings
from .epoch_checks import pin
from .motion import trajectory
from .roster import records
from .catalog import write
from scripts.search.selection3_review import clean

SOURCES = (('main','minor_planets.csv'),('low','weak_minor_planets.csv'),
           ('pair','single_pair_objects.csv'),('long','long_minor_planets.csv'),
           ('repeat','repeat_objects.csv'))


def nearest(dx,dy,vx,vy,hours):
    """Minimum on [-hours, hours] at this speed in the local tangent plane."""
    speed2 = vx*vx+vy*vy
    tau = np.clip(-(dx*vx+dy*vy)/speed2,-hours,hours) if speed2>0 else 0.
    return float(tau),float(np.hypot(dx+vx*tau,dy+vy*tau))


def requests():
    result = {}
    for area in ['skybot','crossings/queries','single_images/queries','single_pair/queries',
                 'long_profiles/queries','repeat_objects/queries']:
        for file in sorted((OUT/area).glob('*/jpl_id.json')):
            result.setdefault(sha(file),file)
    return result


def independent(file,number,utc,vel,pins):
    """Verify the projected east rate convention with already tracked bodies."""
    name = file.parent.name
    for d in [file.parent,OUT/'crossings/tracks'/name,OUT/'single_images/tracks'/name]:
        if (d/f'{number}.json').exists():
            break
    else:
        return {}
    for path in [d/f'{number}.json',d/f'horizons_{number}.json']:
        pin(pins,path)
    t,coords = trajectory(d,number)
    ref = Time(float(utc),format='jd',scale='utc').tdb.jd-2457000.
    j = np.argmin(abs(t-ref))
    assert 0<j<len(t)-1
    pair = SkyCoord(coords[0,[j-1,j+1]],coords[1,[j-1,j+1]],unit='deg')
    a = pair[0].spherical_offsets_to(pair[1])
    speed = np.array([c.arcsec for c in a])/(24.*(t[j+1]-t[j-1]))
    delta = max(abs(speed-vel))
    assert delta<.2
    return dict(horizons_east=speed[0],horizons_north=speed[1],rate_difference=delta)


def inspect(tag,r,file,pins):
    digest = r['query_sha256']
    pin(pins,file,digest)
    rec = load(file)
    params = rec.get('params') or rec['parameters']
    assert abs(float(params['obs-time'])-float(r['observer_jd_utc']))<crossings.TIME_TOL
    ra = params['fov-ra-center'].replace('-',':')
    dec = params['fov-dec-center'].replace('-',':').replace('M','-')
    source = SkyCoord(ra,dec,unit=('hourangle','deg'))
    reply = rec['reply']
    raw = crossings.table(reply)
    assert reply['signature']['version']=='1.1'
    assert len(raw)==int(r['objects_in_field'])
    if raw:
        assert reply['fields_second'][-2:]==['RA rate ("/h)','Dec rate ("/h)']
    meta = {k:r[k] for k in crossings.COLUMNS}
    meta.update(sample_test=tag,query_sha256=digest,cycle=r.get('cycle',''))
    matches = []
    for obj in raw:
        body = SkyCoord(obj[1],obj[2].replace("'",' ').replace('"',''),unit=('hourangle','deg'))
        offset = np.array([v.arcsec for v in source.spherical_offsets_to(body)])
        d = np.linalg.norm(offset)
        assert abs(float(obj[5])-d)<max(1.,.006*d),(obj,d)
        v = np.array(obj[7:],float)
        h = 12*float(r['duration_days'])
        delta,dmin = nearest(*offset,*v,h)
        original = float(obj[5])<=crossings.RADIUS
        swept = dmin<=crossings.RADIUS
        n = obj[0].split()[0]
        item = dict(meta,object=obj[0],number=n if n.isdigit() else '',vmag=obj[6],ra=obj[1],dec=obj[2],
                    separation=float(obj[5]),east_arcsec=offset[0],north_arcsec=offset[1],
                    east_arcsec_h=v[0],north_arcsec_h=v[1],speed=np.linalg.norm(v),linear_hours=delta,
                    minimum_arcsec=dmin,best_btjd=float(r['center_btjd'])+delta/24.,
                    boundary=abs(delta)==h,center_hit=original,window_hit=swept,additional=swept and not original)
        if original and n.isdigit():
            item.update(independent(file,int(n),r['observer_jd_utc'],v,pins))
        matches.append(item)
    assert sum(x['center_hit'] for x in matches)==int(r['within_radius'])
    status = dict(meta,objects=len(raw),center_hits=int(r['within_radius']),
                  window_hits=sum(q['window_hit'] for q in matches),
                  additional_hits=sum(q['additional'] for q in matches))
    return status,matches


def preview():
    from . import repeat_objects as check
    for event,cycle in check.cases(CAT,{}):
        _,_,dest,alt = check.paths(event)
        file = next((d/'jpl_id.json' for d in [alt,dest] if (d/'jpl_id.json').exists()),None)
        if file:
            rec = load(file)
            prm = rec.get('params') or rec['parameters']
            raw = crossings.table(rec['reply'])
            yield dict(event,cycle=cycle,objects_in_field=len(raw),query_sha256=sha(file),
                       observer_jd_utc=prm['obs-time'],within_radius=sum(float(q[5])<=42. for q in raw))


def run(smoke,ongoing):
    assert smoke or not ongoing
    dest = OUT/('smoke/swept' if smoke else 'swept')
    dest.mkdir(exist_ok=True,parents=True)
    table = dest if smoke else CAT
    pins,files = {},{}
    queries = requests()
    intervals,measurements = [],[]
    for label,name in SOURCES:
        if ongoing and label=='repeat':
            feed = preview()
        else:
            pin(pins,CAT/name)
            feed = records(CAT/name)
        for row in feed:
            record,objects = inspect(label,row,queries[row['query_sha256']],pins)
            intervals.append(record)
            measurements.extend(objects)
    assert len({(q['event_id'],q['sector'],q['center_btjd'],q['sample_test']) for q in intervals})==len(intervals)
    for x in measurements:
        if x['additional']:
            print(x['tic_id'],x['sector'],x['object'],x['vmag'],x['separation'],round(x['linear_hours'],3),
                  round(x['minimum_arcsec'],2),round(x['best_btjd'],5),flush=True)
    for name,data in [('moving_windows.csv',intervals),('moving_objects.csv.gz',measurements)]:
        write(table/name,clean(data))
        files[name] = sha(table/name)
    stats = dict(visits=len(intervals),products=len({x['query_sha256'] for x in intervals}),
                 objects=len(measurements),center=sum(r['center_hits'] for r in intervals),
                 window=sum(r['window_hits'] for r in intervals),additional=sum(r['additional_hits'] for r in intervals),
                 tested=sum('rate_difference' in x for x in measurements))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--ongoing',action='store_true')
    run(**vars(cli.parse_args()))
