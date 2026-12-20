from spxfiles import *
from astropy.table import vstack
from astropy.io import fits
import sys
def data():
    initial=src('spxlist.xml')
    complete=vstack([src(f'spx_table_{k}.xml') for k in [0,65,130,195]])
    a={(row['collection'],row['observationid'],row['productid']):row['uri'] for row in complete}
    keys=[(k.split('?')[-2].split('/')[-1],*k.split('?')[-1].split('/')) for k in initial['access_url']]
    assert len(set(keys))==len(initial)==506
    for collection,obs,det in keys:
        uri=a[collection,obs,det]
        yield ('spx/'+obs+det+'.fits',cut('https://irsa.ipac.caltech.edu/'+uri))
if __name__=='__main__':
    (R/'spx').mkdir(exist_ok=True)
    pairs=list(data())
    # Start with a spread across observing dates.
    pairs=[a for i in range(10) for a in pairs[i::10]]
    if len(sys.argv)>1:pairs=pairs[:int(sys.argv[1])]
    run(dict(pairs),3)
