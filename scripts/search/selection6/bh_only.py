"""Blind single-event audit of the four BH-list sources outside OpenOrbit v2.4.

These rows have no OpenOrbit covariance and do not enter the Selection 6
denominator. Use no phase gate, no inclination and no synthetic orbital draws.
"""
import csv
import io
import time
import requests
import numpy as np
from . import OUT,ROOT,RAW,load,dump,sha
from .extra import bh_table
from .fetch import TAP
from .prior import baseline
from . import survey,fast
from scripts.common.pulse_search import BIN,DURATIONS
from scripts.search import fetch_tess
from scripts.search.expand_coverage import audit_one
from scripts.search.selection3_review import clean
from scripts.search.search_compact import download,NO_USABLE_CADENCES

HERE=OUT/'bh_outside_fits'


def sources():
    extra={k:r for k,r in bh_table().items() if r['in_catalog']=='0'}
    assert len(extra)==4 and all(float(r['period_days'])>50 for r in extra.values())
    path=HERE/'positions.csv'
    q=('SELECT source_id,ra,dec,phot_g_mean_mag,ref_epoch FROM gaiadr4.gaia_source '
       'WHERE source_id IN ('+','.join(sorted(extra))+')')
    if path.exists():
        assert sha(path)==load(HERE/'query.json')['sha256']
    else:
        r=requests.post(TAP,data={'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':q},timeout=180)
        r.raise_for_status()
        assert {v['source_id'] for v in csv.DictReader(io.StringIO(r.text))}==set(extra)
        path.write_bytes(r.content)
        dump(HERE/'query.json',dict(query=q,sha256=sha(path)))
    history=baseline()
    with path.open() as f:
        for row in csv.DictReader(f):
            s=row['source_id']
            assert row['ref_epoch']=='2017.5'
            yield dict(source_id=s,ra=row['ra'],dec=row['dec'],g_mag=row['phot_g_mean_mag'],
                       name=extra[s]['name'],period_days=extra[s]['period_days'],
                       prior=history.get(int(s),{}).get('prior',0))


def one(t):
    # Geometry is only used to order catalogue products by the shared lookup.
    # With unknown phase use constant ordering, then remove these placeholders.
    fetch_tess.geometry_window=lambda *args:0.
    row,products=survey.lookup(t,None)
    row.pop('best_window_fraction',None)
    for p in products:
        p.pop('joint_geometry_window_fraction',None)
    info=audit_one(dict(row,searched_sector_numbers=''))
    if not info['complete']:
        raise RuntimeError(info['error'])
    result=dict(target=row,coverage=info,events=[],measurements=[],unusable=[])
    by={int(v['sector']):v for v in products}
    for s in sorted(set(by)|set(info['footprint_sectors'])):
        path=HERE/(row['source_id']+f'_s{s:04d}.json')
        if not path.exists():
            z=None
            try:
                if s in by:
                    product=download(by[s])
                    z,meta=survey.supplied(product,BIN)
            except Exception as exc:
                print('Switch to TESS image data',row['name'],s,repr(exc)[:80],flush=True)
            if z is None:
                try:
                    file,url=survey.cutout(row,s)
                    z,meta=survey.extract(file,float(t['ra']),float(t['dec']),BIN)
                    product=dict(path=str(file.relative_to(ROOT)),uri=url,sha256=sha(file),provenance='TESScut aperture')
                except ValueError as exc:
                    if not (str(exc).startswith(survey.UNAVAILABLE) or str(exc)==NO_USABLE_CADENCES
                            or 'outside the CCD science region' in str(exc)):
                        raise
                    result['unusable'].append(dict(sector=s,reason=str(exc)))
                    continue
            dt=max(BIN,round(float(np.median(np.diff(z['time'])))*86400)/86400)
            events,scales=fast.search(z['time'],z['flux'],DURATIONS,dt)
            key=row['source_id']+f'_s{s:04d}'
            np.savez_compressed(HERE/(key+'.npz'),**z)
            dump(path,clean(dict(source_id=row['source_id'],sector=s,product=product,meta=meta,
                       bins=len(z['time']),scales=scales,events=events,sha256=sha(HERE/(key+'.npz')))))
        a=load(path)
        assert a['source_id']==row['source_id'] and a['sector']==s
        result['measurements'].append(dict(sector=s,record=sha(path),bins=a['bins']))
        result['events'].extend(dict(e,sector=s) for e in a['events'] if e['score']>=6)
    assert len(result['measurements'])+len(result['unusable'])==len(set(by)|set(info['footprint_sectors']))
    return result


def run():
    HERE.mkdir(exist_ok=True)
    survey.setup()
    result={}
    for t in sources():
        for attempt in range(3):
            try:
                data=one(t)
                break
            except Exception as exc:
                print(t['name'],repr(exc)[:160],flush=True)
                if attempt==2:
                    raise
                time.sleep(10*(attempt+1))
        print(t['name'],len(data['measurements']),len(data['events']),flush=True)
        result[t['source_id']]=data
    assert len(result)==4
    dump(HERE/'results.json',result)


if __name__=='__main__':
    run()
