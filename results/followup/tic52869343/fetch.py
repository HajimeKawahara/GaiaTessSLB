"""Retrieve public measurements for TIC 52869343."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from scripts.common import archive as a
from scripts.fitting import fetch_candidate_epochs as e
from scripts.search import download_lcs as d
tic=a.mast('tic_52869343_byid','Mast.Catalogs.Filtered.Tic',dict(columns='*',filters=[dict(paramName='ID',values=['52869343'])]))
assert str(tic[0]['GAIA'])=='5583084926455785728'
obs=a.mast('observations_tic_52869343','Mast.Caom.Filtered',dict(columns='*',filters=[dict(paramName='target_name',values=['52869343','TIC 52869343'])]))
a.RAW = d.RAW = e.RAWOUT = e.OUT = Path('raw').resolve()
e.SID = '5583084926455785728'
a.RAW.mkdir(exist_ok=True)
jobs = [(a.tap, (x, f"SELECT * FROM gaiadr4.{x} WHERE source_id={e.SID}")) for x in
        ('nss_two_body_orbit','gaia_source','ap_xp','all_source_flags','nss_two_body_orbit_supp')]
jobs += [(e.fetch, ('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')), (e.fetch, ('epoch_astrometry','EPOCH_ASTROMETRY','VOTABLE'))]
jobs += [(a.tap, ('neighbors',json.loads((a.ROOT/'data/raw/candidate_382044802_pixel_neighbors.request.json').read_text())['query'].replace('79.35052259248339,-56.55281937425922','102.073642,-33.017858')))]
base='https://mast.stsci.edu/tesscut/api/v0.1/'
pos='ra=102.073642&dec=-33.017858'
jobs += [(a.http,(base+'sector?'+pos,a.RAW/'sectors.json'))]
jobs += [(d.download, (dict(uri=o['dataURL'],tic_id=52869343,sector=o['sequence_number']),)) for o in obs if o['provenance_name'] in ('QLP','TARS')]
jobs += [(a.http, (base+'astrocut?'+pos+f'&x=15&y=15&units=px&sector={s}',a.RAW/f's{s}.zip',None,300)) for s in (6,7,33,34,87,108,109,110)]
with ThreadPoolExecutor(4) as pool:
    futures = [pool.submit(f,*args) for f,args in jobs if not (f==a.http and args[1].exists())]
    for future in futures:
        try: print(str(future.result())[:250])
        except Exception as exc: print(str(exc)[:500])
if all((a.RAW/(n+'.ecsv')).exists() for n in ('epoch_rv','epoch_astrometry')):
    e.summarize()
    path = a.RAW/'epoch_data_summary.json'
    path.write_text(path.read_text().replace('382044802','52869343'))
