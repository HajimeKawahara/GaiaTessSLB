"""Choose nearby comparison stars using only the TIC sky and magnitude information."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import time
from urllib.parse import urlencode
import zipfile

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scripts.common.archive import http
from . import ROOT,OUT,load,dump,sha
from .audit import camera

PLACE = OUT/'nearby'
CASES = {'5122755416908625536':[3,97],'3963947882960824064':[49],'5473907957300897536':[100]}
MAXIMUM = 36


def cone(sid):
    return ROOT/'data/raw/mast'/('sel6_field_05deg_'+sid+'.json')


def retrieve_cones():
    from scripts.common.archive import mast
    for sid in CASES:
        t = load(OUT/'targets'/(sid+'.json'))['match']
        mast('sel6_field_05deg_'+sid,'Mast.Catalogs.Tic.Cone',
             {'ra':float(t['ra']),'dec':float(t['dec']),'radius':.5})


def choose(sid):
    t = load(OUT/'targets'/(sid+'.json'))['match']
    data = load(cone(sid))
    assert data['status']=='COMPLETE' and data['paging']['pagesFiltered']==1
    entries = [r for r in data['data'] if r.get('Tmag') is not None and np.isfinite(r['Tmag'])
               and r.get('ra') is not None and r.get('dec') is not None and not r.get('disposition')]
    star, = [r for r in entries if str(r['ID'])==t['tic_id']]
    mag = np.array([r['Tmag'] for r in entries])
    sky = SkyCoord([r['ra'] for r in entries],[r['dec'] for r in entries],unit='deg')
    target = SkyCoord(float(t['ra']),float(t['dec']),unit='deg')
    dist = sky.separation(target).arcsec
    candidates = []
    for i,r in enumerate(entries):
        if (r['objType']!='STAR' or not 11<mag[i]<15.5 or abs(mag[i]-star['Tmag'])>1.5
                or dist[i]<220. or dist[i]>1730. or str(r['ID'])==t['tic_id']):
            continue
        sep = sky.separation(sky[i]).arcsec
        other = (sep<42.)&(np.arange(len(mag))!=i)
        contamination = np.sum(10.**(.4*(mag[i]-mag[other])))
        if contamination>.35 or (sep[other]<4.).any():
            continue
        if np.hypot(r.get('pmRA') or 0.,r.get('pmDEC') or 0.)>250.:
            continue
        candidates.append((dist[i]/1600.+abs(mag[i]-star['Tmag'])/1.5,i,float(contamination)))
    sources,where = [],[]
    for score,i,blend in sorted(candidates):
        if where and min(sky[where].separation(sky[i]).arcsec)<150.:
            continue
        r = entries[i]
        sources.append(dict(source_id=sid,tic_id=t['tic_id'],comp_id=str(r['ID']),
                       ra=float(r['ra']),dec=float(r['dec']),tmag=float(mag[i]),target_tmag=float(star['Tmag']),
                       separation=float(dist[i]),contamination=blend))
        where.append(i)
        if len(sources)>=MAXIMUM:
            break
    assert len({r['comp_id'] for r in sources})==len(sources)
    return sources


def jobs():
    for sid,sectors in CASES.items():
        stars = choose(sid)
        for s in sectors:
            meta = load(OUT/'sectors'/f'{sid}_s{s:04d}.json')['sector']
            cam,z = camera(ROOT/meta['path'])
            for r in stars:
                yield dict(r,sector=s,camera=int(cam),ccd=int(z))


def location(q):
    return PLACE/q['source_id']/('s%04d'%q['sector'])/q['comp_id']


def fetch(q):
    place = location(q)
    receipt = place/'receipt.json'
    if receipt.is_file():
        assert load(receipt)['source']==q
        return load(receipt)['status']
    url = 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(dict(ra=q['ra'],dec=q['dec'],
                                                  x=7,y=7,units='px',sector=q['sector']))
    archive = place/'cutout.zip'
    response = http(url,archive,max_time=360)
    if response['curl_exit'] or response['http_status']!='200':
        return 'retry'
    info = dict(source=q,request=response,archive=str(archive.relative_to(ROOT)),digest=sha(archive))
    if not zipfile.is_zipfile(archive):
        try:
            msg = load(archive)['msg']
        except (KeyError,ValueError):
            return 'retry'
        if not any(z in msg for z in ['No data found','Missing sector information','No FFIs found']):
            return 'retry'
        dump(receipt,dict(info,status='no data',message=msg))
        return 'no data'
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.endswith('.fits'):
                continue
            p = place/'stamp.fits'
            p.write_bytes(z.read(name))
            with fits.open(p) as h:
                assert h[1].header['SECTOR']==q['sector'] and h[1].header['TIMESYS']=='TDB'
                assert h[1].data['FLUX'].shape[1:]==(7,7)
            if camera(p)==(q['camera'],q['ccd']):
                dump(receipt,dict(info,status='same CCD',path=str(p.relative_to(ROOT)),sha256=sha(p),member=name))
                return 'same CCD'
    dump(receipt,dict(info,status='other detector'))
    return 'other detector'


def run(check,workers):
    if not check:
        retrieve_cones()
    todo = list(jobs())
    print('eligible',Counter((r['tic_id'],r['sector']) for r in todo),flush=True)
    if check:
        return
    stats = Counter()
    for j in range(5):
        retry = []
        with ProcessPoolExecutor(workers) as pool:
            for i,r in enumerate(pool.map(fetch,todo),1):
                if r=='retry':
                    retry.append(todo[i-1])
                else:
                    stats[r] += 1
                if i%12==0:
                    print(j+1,i,stats,len(retry),flush=True)
        if not retry:
            print('done',stats)
            return
        todo = retry
        time.sleep(45.)
    raise RuntimeError(f'{len(todo)} remaining')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
