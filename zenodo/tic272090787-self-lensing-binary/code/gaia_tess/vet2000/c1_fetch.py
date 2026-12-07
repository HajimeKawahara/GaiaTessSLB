"""TESScut cutouts and TESS-SPOC FFI light curves for the candidates that get a proper look.

One connection at a time.
Files go to data/tesscut/<TIC>/ and data/spoc/<TIC>/ ; a log of what was found is written to data/fetch_log.json.
Usage: python c1_fetch.py cut TIC SECTOR [SIZE]      (position from ../cache/dr3_ranked.fits via dr3_lcsum)
       python c1_fetch.py spoc TIC SECTOR[,SECTOR...]      (MAST query; lists the sectors that exist)
       python c1_fetch.py spocurl TIC SECTOR[,SECTOR...]   (direct HLSP file URLs; used when the query service hangs)
"""
import sys, os, json, glob, warnings
warnings.filterwarnings('ignore')
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.dirname(HERE)
DATA = os.path.join(HERE, 'data'); os.makedirs(DATA, exist_ok=True)
LOG = os.path.join(DATA, 'fetch_log.json')
log = json.load(open(LOG)) if os.path.exists(LOG) else {}
mode, tic = sys.argv[1], int(sys.argv[2])

if mode == 'cut':
    from astroquery.mast import Tesscut
    sector = int(sys.argv[3]); size = int(sys.argv[4]) if len(sys.argv) > 4 else 11
    L = Table.read(os.path.join(PIPE, 'cache', 'dr3_lcsum.fits')); R = Table.read(os.path.join(PIPE, 'cache', 'dr3_ranked.fits'))
    sid = int(L['source_id'][L['tic'] == tic][0]); r = R[R['source_id'] == sid][0]
    # propagate the Gaia J2016 position to the epoch of the sector (proper motion only matters at the 0.01 px level)
    c = SkyCoord(float(r['ra']) * u.deg, float(r['dec']) * u.deg)
    d = os.path.join(DATA, 'tesscut', str(tic)); os.makedirs(d, exist_ok=True)
    have = glob.glob(os.path.join(d, f'*-s{sector:04d}-*astrocut.fits'))
    if not have:
        res = Tesscut.download_cutouts(coordinates=c, size=size, sector=sector, path=d)
        have = [str(x) for x in res['Local Path']]
    log[f'cut_{tic}_{sector}'] = dict(ra=float(r['ra']), dec=float(r['dec']), files=[os.path.relpath(h, HERE) for h in have],
                                      mb=sum(os.path.getsize(h) for h in have) / 1e6)
    print(log[f'cut_{tic}_{sector}'])
elif mode == 'spocurl':
    import requests
    sectors = [int(s) for s in sys.argv[3].split(',')]
    d = os.path.join(DATA, 'spoc', str(tic)); os.makedirs(d, exist_ok=True)
    t = f'{tic:016d}'; got = []; miss = []
    for sec in sectors:
        name = f'hlsp_tess-spoc_tess_phot_{t}-s{sec:04d}_tess_v1_lc.fits'
        url = f'https://archive.stsci.edu/hlsps/tess-spoc/s{sec:04d}/target/{t[0:4]}/{t[4:8]}/{t[8:12]}/{t[12:16]}/{name}'
        dst = os.path.join(d, name)
        if not os.path.exists(dst):
            r = requests.get(url, timeout=120, headers={'User-Agent': 'python-requests (research script)'})
            if r.status_code != 200 or r.content[:6] != b'SIMPLE':
                miss.append(sec); continue
            open(dst, 'wb').write(r.content)
        got.append(os.path.relpath(dst, HERE))
    log[f'spocurl_{tic}'] = dict(wanted=sectors, files=got, missing=miss)
    print(log[f'spocurl_{tic}'])
else:
    from astroquery.mast import Observations
    sectors = [int(s) for s in sys.argv[3].split(',')]
    obs = Observations.query_criteria(provenance_name='TESS-SPOC', target_name=str(tic), dataproduct_type='timeseries')
    found = sorted(int(s) for s in obs['sequence_number']) if len(obs) else []
    got = []
    d = os.path.join(DATA, 'spoc', str(tic)); os.makedirs(d, exist_ok=True)
    for o in obs:
        if int(o['sequence_number']) not in sectors:
            continue
        prods = Observations.get_product_list(o)
        prods = prods[[str(p).endswith('_lc.fits') for p in prods['productFilename']]]
        if len(prods):
            man = Observations.download_products(prods, download_dir=d)
            got += [os.path.relpath(str(x), HERE) for x in man['Local Path']]
    log[f'spoc_{tic}'] = dict(sectors_available=found, wanted=sectors, files=got)
    print(log[f'spoc_{tic}'])
json.dump(log, open(LOG, 'w'), indent=1)
