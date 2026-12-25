"""Check the low-gravity boundary implicit in the first G<12 WD search.

The original bright Selection 1 used the FLAME radius rather than the
catalog gravity as its stellar-size constraint. Retrieve those missing
from the OpenOrbit query parent, including missing gravity estimates.
"""
import argparse
from collections import Counter,defaultdict

import numpy as np
from astropy.io import fits
from . import FITS,ROOT,dump,load,sha
from . import fetch,extra,prepare
from .roster import records
from .catalog import write

AREA = ROOT/'results/selection6_boundaries_20261223'
ARCH = AREA/'archive'


def candidates(d):
    p = d['period_days']
    old = ((d['phot_g_mean_mag']<12)&(abs(d['inclination_deg']-90)<=10)&
           (d['sigma_inclination_deg']<5)&(p>=50)&(p<=1000))
    return old & ~fetch.parent(d) & ~extra.broad(d)


def run(download,smoke):
    with fits.open(FITS) as h:
        d = h[1].data.view(np.recarray)
        index = np.flatnonzero(candidates(d))
        ids = d['source_id'][index].astype('i8')
    assert len(ids)==len(set(ids)) and min(ids)>0
    print('Bright WD geometry outside the query parent',len(ids),flush=True)
    if download:
        ARCH.mkdir(exist_ok=True,parents=True)
        fetch.ARC = ARCH
        for j in range(0,len(ids),4900):
            fetch.query(ids[j:j+4900],f'bright{j//4900:02d}')
        return
    out = AREA/'smoke' if smoke else AREA
    out.mkdir(exist_ok=True,parents=True)
    groups = defaultdict(list)
    pins,products = {},{}
    for meta in sorted(ARCH.glob('bright*.json')):
        obs = load(meta)
        pins[str(meta.relative_to(ROOT))] = sha(meta)
        if obs.get('split'):
            continue
        file = meta.with_suffix('.csv')
        assert obs['sha256']==sha(file) and obs['query']==fetch.QUERY
        pins[str(file.relative_to(ROOT))] = sha(file)
        products[file.name] = sha(file)
        pack = []
        for row in records(file):
            assert row['ref_epoch']=='2017.5'
            pack.append(row['source_id'])
            groups[row['source_id']].append(row)
        assert len(set(pack))==obs['sources'] and len(pack)==obs['rows']
    assert set(map(str,ids))==set(groups)
    result = []
    for i,sid in zip(index,map(str,ids),strict=True):
        lines = groups[sid]
        assert len({(q['mass_flame'],q['radius_flame']) for q in lines})==1
        flags = prepare.nss(lines)
        star = lines[0]
        m,r = [float(star[k] or 0) for k in ('mass_flame','radius_flame')]
        result.append(dict(source_id=sid,row_index=int(i),**flags,
            mass_flame=m or None,radius_flame=r or None,original_bounds=.5<m<2.5 and .4<r<3,
            current_bounds=.3<m<3 and .2<r<3))
    file = out/'bright.csv'
    write(file,result)
    stats = dict(total=len(ids),old=sum(e['original_bounds'] for e in result),
             current=sum(e['current_bounds'] for e in result),
             without_astrometry=sum(not e['nss_astro'] for e in result),
             absent_old=sum(e['original_bounds'] and not e['nss_astro'] for e in result),
             absent_current=sum(e['current_bounds'] and not e['nss_astro'] for e in result),
             nss=Counter(e['nss_class'] for e in result))
    print(stats,flush=True)
    dump(out/'bright.json',dict(inputs=pins,responses=products,summary=stats,table=sha(file)))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
