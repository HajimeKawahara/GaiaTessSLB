from acquire import *
from astropy.io.votable import parse
irsa='https://irsa.ipac.caltech.edu/TAP/sync'
def src(fn):return parse(R/fn).get_first_table().to_table(use_names_over_ids=True)
if __name__=='__main__':
    t=src('spxlist.xml')
    run({'spx_sample.xml':t['access_url'][0], 'spx_a.xml':tap(irsa,'SELECT TOP 1 * FROM spherex.artifact','votable'),
         'spx_p.xml':tap(irsa,'SELECT TOP 1 * FROM spherex.plane','votable'),
         'spx_o.xml':tap(irsa,'SELECT TOP 1 * FROM spherex.observation','votable'),
         'spxdata.html':'https://irsa.ipac.caltech.edu/data/SPHEREx/docs/cutout_tool.html'})
