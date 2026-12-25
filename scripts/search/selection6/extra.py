"""Check all bright, near-edge-on systems to 3000 d and the paper's BH table."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv

from astropy.io import fits
import numpy as np
from . import OUT, ROOT, RAW, FITS, load, dump, sha
from .fetch import ARC, query, QUERY

MAIN=ROOT/'results/selection6_search_20261223'


def broad(d):
    """Fixed geometry. Require no astrometric two-body solution for the supplement."""
    p=d['period_days']
    i=abs(d['inclination_deg']-90)
    err=d['sigma_inclination_deg']
    return ((d['phot_g_mean_mag']<14)&(d['logg']>=3.5)&(p>=.5)&(p<3000)&(i<10)&(err<10)
            &((err<5)|(i<=3*err)|(p<50)))


def bh_table():
    with (RAW/'OpenOrbit_BH_candidates.csv').open() as f:
        return {r['source_id']:r for r in csv.DictReader(f)}


def go():
    assert OUT!=MAIN
    ARC.mkdir(parents=True,exist_ok=True)
    black=bh_table()
    assert len(black)==45
    with fits.open(FITS) as h:
        d=h[1].data.view(np.recarray)
        ids=d['source_id'].astype('i8')
        present=np.zeros(len(d),bool)
        present[np.load(MAIN/'rows.npy')]=True
        bright=broad(d)
        bhmask=np.isin(ids,[int(s) for s in black])
        assert {str(s) for s in ids[bhmask]}=={s for s,r in black.items() if r['in_catalog']=='1'}
        extra=(bright|bhmask)&~present
        rows=np.flatnonzero(extra)
        more=ids[rows]
    tasks=[(more[i:i+5000],f'additional{i//5000:02d}') for i in range(0,len(more),5000)]
    with ThreadPoolExecutor(2) as pool:
        groups=[r for group in pool.map(lambda a:query(*a),tasks) for r in group]
    assert sum(r['sources'] for r in groups)==len(more)
    groups_by_id={}
    for base,files in [(MAIN,load(MAIN/'archive.json')['responses']),
                       (OUT,{g['name']:g['sha256'] for g in groups})]:
        for group,digest in files.items():
            path=base/'archive'/(group+'.csv')
            assert sha(path)==digest
            with path.open() as f:
                for x in csv.DictReader(f):
                    groups_by_id.setdefault(x['source_id'],[]).append(x)
    from .prepare import nss
    with (MAIN/'targets.csv').open() as f:
        selected={r['source_id'] for r in csv.DictReader(f)}
    counts=Counter()
    for j in np.flatnonzero(bright):
        sid=str(ids[j])
        t=nss(groups_by_id[sid])
        counts['bright_with_orbit' if t['nss_astro'] else 'bright_without_orbit']+=1
        if not t['nss_astro'] and sid not in selected:
            counts[t['nss_class']]+=1
    np.save(OUT/'extra_rows.npy',rows)
    result=dict(query=QUERY,main_archive=sha(MAIN/'archive.json'),
                extra_responses={r['name']:r['sha256'] for r in groups},
                extra_sources=len(rows),counts=counts,bright=int(bright.sum()),
                bh_members=int(bhmask.sum()),bh_in_main=len(set(black)&selected),
                extra_index_sha256=sha(OUT/'extra_rows.npy'))
    dump(OUT/'extra_archive.json',result)
    print(result['counts'],result['extra_sources'],result['bh_members'],result['bh_in_main'])


if __name__=='__main__':
    go()

