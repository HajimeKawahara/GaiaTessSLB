"""Check the archive footprint independently with the TESS focal-plane model.

Propagate the DR4 ICRS coordinates linearly from J2017.5 at the published
proper motions, with the OpenOrbit motions as fallback. Apply the same
approximate geocentric aberration as TESS-Point at sector midtime. Keep
edge and unobserved predictions explicit. A projection is never a detection.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from importlib.metadata import version

import numpy as np
import tess_stars2px as tess
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.io import fits

from . import CAT, OUT, ROOT, FITS, dump, load, sha
from .catalog import write
from .roster import index,records

DEST = OUT/'footprint'
FAINT = ROOT/'results/selection6_faint_20261223'
PERIODS = tuple(range(1,112))+(1751,)
PLANNED = tuple(range(112,135))


def catalog():
    stars = [r for p in [CAT,CAT/'faint'] for r in records(p/'targets.csv')]
    assert len(stars)==len({r['source_id'] for r in stars})==74240
    return stars


def prepare(stars):
    global M,KEYS,RA,DEC,PMX,PMY
    M = tess.TESS_Spacecraft_Pointing_Data()
    assert set(M.sectors)==set(PERIODS+PLANNED)
    KEYS = [r['source_id'] for r in stars]
    which = np.array([int(r['row_index']) for r in stars])
    with fits.open(FITS,memmap=True) as h:
        d = h[1].data.view(np.recarray)
        assert np.array_equal(d['source_id'][which],np.asarray(KEYS,dtype='i8'))
        RA,DEC = [d[k][which].astype('f8') for k in ['ra','dec']]
        PMX,PMY = [d['gaia_pm'+k][which].astype('f8') for k in ['ra','dec']]
        bad = ~np.isfinite(PMX+PMY)
        for values,k in [(PMX,'ra'),(PMY,'dec')]:
            values[bad] = d['theta_pm'+k+'_masyr'][which[bad]]
    for z,k in [(RA,'ra'),(DEC,'dec')]:
        assert np.max(np.abs(z-np.array([float(r[k]) for r in stars])))<1.e-8
    assert np.isfinite(RA+DEC+PMX+PMY).all()
    return int(bad.sum())


def pixels(sector):
    i, = np.flatnonzero(M.sectors==sector)
    f = M.fpgObjs[i]
    time = Time(M.midtimes[i],format='jd')
    dt = (time.jyear-2017.5)/3600000.
    ra = RA+dt*PMX/np.cos(np.deg2rad(DEC))
    dec = DEC+dt*PMY
    p = SkyCoord(ra,dec,unit='deg',frame='icrs',obstime=time).transform_to('gcrs')
    a,d = p.ra.deg,p.dec.deg
    # TESS-Point requires latitude > 70 deg in an individual camera.
    # Preselect directions above 69.9 deg and use the same pixel routine.
    xyz = np.asarray(f.sphereToCart(a,d))
    use = np.flatnonzero(np.max(f.rmat4[:,2,:]@xyz,axis=0)>np.sin(np.radians(69.9)))
    data = []
    for j in use:
        cam,ccd,_,_,xs,ys = f.radec2pix(a[j:j+1],d[j:j+1])
        for c,z,x,y in zip(cam,ccd,xs+45.,ys+1.,strict=True):
            margin = min(x-44.,2093.-x,y,2049.-y)
            if margin>0:
                data.append(dict(source_id=KEYS[j],sector=sector,camera=int(c),ccd=int(z),
                            col=round(float(x),4),row=round(float(y),4),margin=round(float(margin),4)))
    return data


def project(workers,smoke):
    stars = catalog()
    if smoke:
        empty = {r['source_id'] for r in records(CAT/'coverage.csv') if r['searched']=='0'}
        stars = [r for r in stars if r['source_id'] in empty or r['control_tic'] or int(r['row_index'])%233==0]
    fallback = prepare(stars)
    hits = []
    with ProcessPoolExecutor(workers) as pool:
        for k,rows in enumerate(pool.map(pixels,PERIODS+PLANNED),1):
            hits.extend(rows)
            if k%25==0:
                print('sectors',k,'pairs',len(hits),flush=True)
    assert len({(x['source_id'],x['sector'],x['camera'],x['ccd']) for x in hits})==len(hits)
    pairs = len({(x['source_id'],x['sector']) for x in hits})
    dest = OUT/'smoke/footprint' if smoke else DEST
    dest.mkdir(exist_ok=True,parents=True)
    path = dest/'projected.csv.gz'
    write(path,hits)
    # Compare the camera and detector assignments on a direct, fixed-position
    # TESS-Point call well inside a chip for the four reference stars.
    verified = 0
    for j,r in enumerate(stars):
        if not r['control_tic']:
            continue
        result = tess.tess_stars2px_function_entry(int(r['control_tic']),RA[j],DEC[j],scInfo=M)
        reference = {(int(k),int(c),int(z)) for k,c,z in zip(*result[3:6],strict=True)}
        for x in hits:
            if x['source_id']==r['source_id'] and x['margin']>5.:
                assert (x['sector'],x['camera'],x['ccd']) in reference
                verified += 1
    assert verified>0
    info = dict(stars=len(stars),pairs=pairs,overlap=len(hits)-pairs,tess_point=version('tess-point'),past=sum(x['sector'] in PERIODS for x in hits),
                planned=sum(x['sector'] in PLANNED for x in hits),control_pairs=verified,
                motion_fallback=fallback,sha256=sha(path))
    dump(dest/'projection.json',info)
    print(info,flush=True)


def assess(part,smoke):
    base = FAINT if part=='faint' else OUT
    dest = OUT/'smoke/footprint' if smoke else DEST
    f = dest/'projected.csv.gz'
    assert sha(f)==load(dest/'projection.json')['sha256']
    lookup = CAT/'faint' if part=='faint' else CAT
    stars = index(lookup/'targets.csv')
    summary = load(base/'ledger/summary.json')
    archive = index(base/'ledger/sources.csv')
    assert stars.keys()==archive.keys()
    if smoke and part=='main':
        stars = {k:r for k,r in stars.items() if archive[k]['searched']=='0'
                 or r['control_tic'] or int(r['row_index'])%233==0}
    sectors = base/'ledger/sectors.csv.gz'
    assert sha(sectors)==summary['sectors_sha256']
    actual = defaultdict(dict)
    with gzip.open(sectors,'rt') as stream:
        for r in csv.DictReader(stream):
            k,s = r['source_id'],int(r['sector'])
            if k in stars:
                assert s in PERIODS and s not in actual[k]
                actual[k][s] = (r['usable']=='True',int(r['camera'] or 0),int(r['ccd'] or 0),r['reason'])
    predicted = defaultdict(lambda:defaultdict(list))
    with gzip.open(f,'rt') as stream:
        for x in csv.DictReader(stream):
            k,s = x['source_id'],int(x['sector'])
            if k in stars:
                predicted[k][s].append(x)
    gaps,roster,counts = [],[],Counter()
    for k,t in stars.items():
        a = archive[k]
        past,future = [],[]
        tested = {s for s,r in actual[k].items() if r[0]}
        assert len(tested)==int(a['searched']) and len(actual[k])==int(a['requested'])
        counts['searched'] += len(tested)
        missed = []
        for s,options in predicted[k].items():
            # The same sky position can be on two cameras in an overlap.
            # Count one visit. For missing sectors report the larger margin.
            x = max(options,key=lambda q:float(q['margin']))
            if s in PLANNED:
                future.append(s)
                continue
            past.append(s)
            good,c,z,reason = actual[k].get(s,(False,0,0,'not requested'))
            if good:
                matched = any((int(q['camera']),int(q['ccd']))==(c,z) for q in options)
                counts['matched' if matched else 'different_detector'] += 1
                continue
            missed.append(s)
            entry = dict(**x,detectors=len(options),tic_id=a['tic_id'],sample=t['sample'],searched=len(tested),
                         no_nss_solution=t['no_nss_solution'],new_source=t['new_source'],reason=reason)
            gaps.append(entry)
            counts['missing'] += 1
            if float(x['margin'])>5:
                counts['interior'] += 1
            if not tested:
                counts['unsearched_projections'] += 1
        counts['unpredicted'] += len(tested-set(past))
        if not tested:
            counts['no_data'] += 1
            counts['no_data_with_projection'] += int(bool(past))
            counts['no_data_future'] += int(bool(future))
        def labels(nums):
            return ' '.join(map(str,sorted(nums)))
        roster.append(dict(source_id=k,tic_id=a['tic_id'],sample=t['sample'],no_nss_solution=t['no_nss_solution'],
                      searched=len(tested),projected=len(past),grid_missing=labels(missed),
                      observed_unpredicted=labels(tested-set(past)),planned=labels(future)))
    assert counts['searched']==counts['matched']+counts['different_detector']+counts['unpredicted']
    output = dest if smoke else lookup
    write(output/'footprint.csv.gz',roster)
    write(output/'field_gaps.csv',gaps)
    report = dict(stars=len(stars),counts=counts,field_gaps=sha(output/'field_gaps.csv'),
                  footprint=sha(output/'footprint.csv.gz'))
    dump(dest/(part+'.json'),report)
    print(report,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['project','main','faint'])
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    args = cli.parse_args()
    if args.mode=='project':
        project(args.workers,args.smoke)
    else:
        assess(args.mode,args.smoke)
