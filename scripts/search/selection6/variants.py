"""Cross-check frozen epochs on separate archive reductions of the same TESS data."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from . import OUT,ROOT,dump,load,sha
from .roster import BATCHES
from scripts.common.archive import RAW
from scripts.search.download_lcs import download
from scripts.search.selection3_review import write_table


def collect(sid,base):
    a=load(base/'targets'/(sid+'.json'))
    assert a['complete'] and a['source_id']==sid
    tic=a['match']['tic_id']
    source=RAW/'mast'/('observations_tic_'+tic+'.json')
    observations=load(source)
    assert observations['status']=='COMPLETE'
    jobs=[]
    for obs in observations['data']:
        name=obs.get('provenance_name')
        s=obs.get('sequence_number')
        uri=obs.get('dataURL') or ''
        if (name not in ('SPOC','TESS-SPOC','QLP','TARS') or not s or
                not uri.lower().endswith(('_lc.fits','_llc.fits','-lc.fits'))):
            continue
        jobs.append(dict(source_id=sid,tic_id=tic,sector=int(s),uri=uri,provenance=name))
    assert len({(r['sector'],r['provenance']) for r in jobs})==len(jobs)
    def fetch(r):
        for attempt in range(3):
            try:
                d=download(r)
                assert sha(ROOT/d['path'])==d['sha256']
                return d
            except (ValueError,RuntimeError,OSError) as exc:
                print('Retry',r['provenance'],r['sector'],str(exc)[:60],flush=True)
                if attempt==2:
                    raise
                time.sleep(10*(1+attempt))
    dest=base/'variants'/sid
    dest.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(2) as pool:
        results=list(pool.map(fetch,jobs))
    write_table(dest/'products.csv',results)
    dump(dest/'receipt.json',dict(source_id=sid,tic_id=tic,input=sha(source),products=len(results),
                                  sha256=sha(dest/'products.csv')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',nargs='+')
    cli.add_argument('--batch',default='primary',choices=list(BATCHES))
    args=cli.parse_args()
    for sid in args.sources:
        collect(sid,BATCHES[args.batch])
