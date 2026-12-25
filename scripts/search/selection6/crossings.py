"""Look for known Solar System objects at the spacecraft at single-pulse epochs.

The cohort is the non-reference reading queue from the historical CCD check.
Additional Selection 6 CCD flags can demote an event and do not select extra
events. Keep each measured time and duration. A position match alone says
nothing about the amount of flux from a passing object.
"""
import argparse
import time

import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
import astropy.units as u

from . import CAT, OUT, ROOT, dump, load, sha
from . import imaging
from .catalog import write
from .roster import BATCHES, records
from .triage import assemble

DEST = OUT/'crossings'
RADIUS = 42.  # arcseconds
COLUMNS = ('source_id','tic_id','event_id','sample','sector','center_btjd','duration_days')


def sources(early):
    if early:
        data = records(OUT/'preview/priority.csv')
    else:
        data = (r for _,events in assemble(False) for r in events)
    out = []
    for r in data:
        if r['priority'] in ('review','caution') and r['kind']=='single':
            out.append({k:str(r[k]) for k in COLUMNS})
    assert len(out)==len({r['event_id'] for r in out})
    return sorted(out,key=lambda r:r['event_id'])


def paths(event):
    sid = event['source_id']
    base = BATCHES[event['sample']]
    s = int(event['sector'])
    label = f"{event['tic_id']}_s{s:04d}_{float(event['center_btjd']):.6f}"
    for folder in [base/'imaging'/sid, DEST/'imaging'/sid]:
        cube = folder/f's{s:04d}.json'
        if cube.is_file():
            break
    return base/'targets'/(sid+'.json'),cube,DEST/'queries'/label,OUT/'skybot'/label


def clock(event, cube):
    meta = load(cube)
    file = ROOT/meta['path']
    assert meta['source_id']==event['source_id'] and meta['sector']==int(event['sector'])
    assert sha(file)==meta['sha256']
    with fits.open(file) as h:
        t = h[1].data['TIME'].astype(float)
        correction = h[1].data['TIMECORR'].astype(float)
        ok = np.isfinite(t) & np.isfinite(correction)
        t,correction = t[ok],correction[ok]
        assert h[1].header['TIMESYS']=='TDB' and np.all(np.diff(t)>0)
        c = float(event['center_btjd'])
        assert t[0] < c < t[-1]
        delay = np.interp(c,t,correction)
    return Time(2457000,c-delay,format='jd',scale='tdb'),float(delay)


def request(url,params):
    # Use serial queries. Keep all complete responses across interrupted runs.
    time.sleep(1.5)
    result = requests.get(url,params=params,timeout=(25,240))
    result.raise_for_status()
    return result.url,result.json()


def jpl(url,path,params):
    full,reply = request(url,params)
    if reply.get('error'):
        raise ValueError(reply['error'])
    if 'horizons' in url:
        assert '$$SOE' in reply['result'] and '$$EOE' in reply['result']
    else:
        table(reply)
    dump(path,dict(url=full,parameters=params,reply=reply))


def table(reply):
    assert reply['signature']['source']=='NASA/JPL Small-Body Identification API'
    if 'data_second_pass' not in reply:
        assert reply.get('warning')=='no matching records', str(reply)[:300]
        return []
    found = reply['data_second_pass']
    assert len(found)==int(reply['n_second_pass'])
    assert 'Norm' in reply['fields_second'][5] and 'Visual magnitude' in reply['fields_second'][6]
    assert all(len(r)==9 and float(r[5])>=0 for r in found)
    return sorted(found,key=lambda q:float(q[5]))


# Previous SkyBoT visits used BTJD rounded to 1e-6 d (max 0.0432 s).
TIME_TOL = 0.05 / 86400


def vec(file,epoch):
    s = load(file)['reply']['result']
    assert 'TESS (spacecraft) (-95)' in s and 'Earth (399)' in s
    rows = s.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()
    assert len(rows)==1
    q = rows[0].split(',')
    assert abs(float(q[0])-epoch.tdb.jd)<TIME_TOL
    assert np.isfinite(np.asarray(q[2:8],float)).all()
    return ','.join(x.strip() for x in q[2:8])


def inspect(event,fetch):
    sid = event['source_id']
    target,cube,dest,legacy = paths(event)
    star = load(target)['match']
    assert star['source_id']==sid and star['tic_id']==event['tic_id']
    if fetch and not cube.exists():
        imaging.FIELDS = DEST/'imaging'
        cube.parent.mkdir(parents=True,exist_ok=True)
        imaging.cube(star,int(event['sector']))
    t,dt = clock(event,cube)
    pos = SkyCoord(float(star['ra']),float(star['dec']),unit='deg')
    if fetch:
        dest.mkdir(exist_ok=True,parents=True)
    state = dest/'state_tess.json'
    response = dest/'jpl_id.json'
    # Earlier studies used the same observer, radius and exposure time.
    if (legacy/'jpl_id.json').is_file():
        state, response = legacy/'state_tess.json', legacy/'jpl_id.json'
    if fetch and not state.exists():
        args=dict(COMMAND='-95',CENTER='500@399',OBJ_DATA='NO',EPHEM_TYPE='VECTORS',
                  REF_PLANE='FRAME',OUT_UNITS='KM-S',VEC_TABLE='2',TLIST=f'{t.tdb.jd:.9f}',CSV_FORMAT='YES')
        jpl('https://ssd.jpl.nasa.gov/api/horizons.api',state,
            {'format':'json',**{k:"'"+v+"'" for k,v in args.items()}})
    vector = vec(state,t)
    center_ra = pos.ra.to_string(unit=u.hourangle,sep='-',pad=True,precision=3)
    center_dec = pos.dec.to_string(unit=u.deg,sep='-',pad=True,precision=3)
    if pos.dec.degree < 0:
        center_dec = center_dec.replace('-','M',1)
    half = max(.15, round(.015/np.cos(pos.dec.radian),5))
    params = {'obs-time':f'{t.utc.jd:.8f}','xobs':vector,'fov-ra-center':center_ra,
              'fov-dec-center':center_dec,'fov-ra-hwidth':half,'fov-dec-hwidth':.15,
              'two-pass':'true','suppress-first-pass':'true'}
    if fetch and not response.exists():
        jpl('https://ssd-api.jpl.nasa.gov/sb_ident.api',response,params)
    data = load(response)
    actual = data.get('params') or data['parameters']
    assert abs(float(actual['obs-time'])-t.utc.jd)<TIME_TOL
    for k,v in params.items():
        if k!='obs-time':
            assert actual[k]==v, (k,v,actual[k])
    rows = table(data['reply'])
    info = dict(**event,observer_jd_utc=float(actual['obs-time']),
                rounding_seconds=86400*(float(actual['obs-time'])-t.utc.jd),timecorr_days=dt,
                objects_in_field=len(rows),within_radius=sum(float(a[5])<=RADIUS for a in rows),
                nearest=rows[0][0] if rows else None,nearest_arcsec=rows[0][5] if rows else None,
                nearest_vmag=rows[0][6] if rows else None,query_sha256=sha(response))
    close = []
    for r in rows:
        if float(r[5])<=RADIUS:
            close.append(dict(**event,object=r[0],arcsec=r[5],vmag=r[6],
                              ra_rate_arcsec_h=r[7],dec_rate_arcsec_h=r[8]))
    pins = {str(x.relative_to(ROOT)):sha(x) for x in (target,cube,state,response)}
    pins[load(cube)['path']] = load(cube)['sha256']
    return info,close,pins


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--early', action='store_true')
    a = cli.parse_args()
    assert not a.early or a.fetch
    events = sources(a.early)
    queue = DEST/'queue.csv'
    index = DEST/'queue_inputs.json'
    if a.fetch:
        DEST.mkdir(exist_ok=True)
    else:
        assert events==list(records(queue))
    assert events
    data, matched, pins, failed = [], [], {}, []
    for n,r in enumerate(events,1):
        try:
            detail, close, raw = inspect(r,a.fetch)
        except Exception as err:
            if not a.fetch:
                raise
            print('Incomplete',n,r['event_id'],type(err).__name__,str(err)[:440],flush=True)
            failed.append(r['event_id'])
            continue
        for k,v in raw.items():
            assert pins.setdefault(k,v)==v
        data.append(detail)
        matched.extend(close)
        print(n,len(events),r['tic_id'],detail['objects_in_field'],
              'near',[(q['object'],q['arcsec'],q['vmag']) for q in close],flush=True)
    assert not failed,failed
    if a.early:
        return
    if a.fetch:
        write(queue,events)
        dump(index,pins)
        return
    assert load(index)==pins
    write(CAT/'minor_planets.csv',data)
    write(CAT/'minor_planet_matches.csv',matched)
    stats = dict(events=len(events), targets=len({e['source_id'] for e in events}),
                 radius_arcsec=RADIUS, near_events=sum(bool(q['within_radius']) for q in data),
                 matches=len(matched), inputs=len(pins), index_sha256=sha(index),
                 queue_sha256=sha(queue), survey_sha256=sha(CAT/'minor_planets.csv'),
                 matches_sha256=sha(CAT/'minor_planet_matches.csv'))
    dump(DEST/'summary.json',stats)
    print(stats)


if __name__ == '__main__':
    main()
