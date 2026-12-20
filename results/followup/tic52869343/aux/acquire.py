"""Collect public archival records and preserve query provenance."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.common.archive import ROOT,http
from datetime import datetime, timezone
from urllib.parse import urlencode
import hashlib,json
R=Path('raw')
ra,dec=102.07364220091273,-33.017858286790904
sid='5583084926455785728'
pos=f'{ra} {dec}'
def get(pair):
    name,url=pair
    path=R/name
    form=None
    if isinstance(url,tuple):url,form=url
    rec=path.with_suffix(path.suffix+'.req')
    if path.exists() and rec.exists():
        old=json.loads(rec.read_text())
        if old['http_status']=='200' and not old['curl_exit'] and old['url']==url and old['form']==form:
            return
    meta=http(url,path,form,120)
    meta.update(form=form,date=datetime.now(timezone.utc).isoformat())
    b=path.read_bytes() if path.exists() else b''
    meta.update(bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
    rec.write_text(json.dumps(meta,indent=2))
    print(name,meta['http_status'],len(b),b[:60],flush=True)
def run(mapping,n=4):
    with ThreadPoolExecutor(n) as pool:list(pool.map(get,mapping.items()))
def viz(cat,r=60,**kw):
    return 'https://vizier.cfa.harvard.edu/viz-bin/votable?'+urlencode({'-source':cat,'-c':pos,'-c.rs':r,'-out.all':'','-out.add':'_r','-out.max':10000,'-sort':'_r',**kw})
def tap(url,q,fmt='csv'):
    return url+'?'+urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT=fmt,QUERY=q))
def mast(service,**kw):
    return 'https://mast.stsci.edu/api/v0/invoke',{'request':json.dumps(dict(service=service,params=kw,format='json',pagesize=5000,page=1))}
def dl(t,fmt='VOTABLE',rel='Gaia DR4'):
    return 'https://gea.esac.esa.int/data-server/data?'+urlencode(dict(ID=sid,RELEASE=rel,RETRIEVAL_TYPE=t,LINKING_PARAMETER='SOURCE_ID',FORMAT=fmt,DATA_STRUCTURE='DATAMODEL_GAIA'))
def hips(ident,fov=.22,width=400):
    return 'https://alasky.cds.unistra.fr/hips-image-services/hips2fits?'+urlencode(dict(hips=ident,width=width,height=width,fov=fov,projection='TAN',coordsys='icrs',ra=ra,dec=dec,format='fits'))
gaia='https://gea.esac.esa.int/tap-server/tap/sync'
heas='https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync'
if __name__=='__main__':
    jobs={'mast.json':mast('Mast.Caom.Cone',ra=ra,dec=dec,radius=.003),
          'galex.json':mast('Mast.Catalogs.Galex.Cone',ra=ra,dec=dec,radius=.04),
          'gobs.json':mast('Mast.Caom.Filtered.Position',columns='*',filters=[dict(paramName='obs_collection',values=['GALEX'])],position=f'{ra}, {dec}, 0.75'),
          'ais.xml':viz('II/335/galex_ais',1800),
          'links.xml':'https://gea.esac.esa.int/data-server/datalink/links?'+urlencode({'ID':'Gaia DR4 '+sid}),
          'simbad.csv':tap('https://simbad.cds.unistra.fr/simbad/sim-tap/sync',f"SELECT * FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},0.003))"),
          'cds.xml':'https://vizier.cds.unistra.fr/viz-bin/sed?'+urlencode({'-c':pos,'-c.rs':'3'}),
          'sky.csv':'https://skymapper.anu.edu.au/sm-cone/public/query?'+urlencode(dict(RA=ra,DEC=dec,SR=0.002,VERB=3,RESPONSEFORMAT='CSV',CATALOG='dr4.master')),
          'healist.csv':tap(heas,"select table_name,description from TAP_SCHEMA.tables where table_name like '%galex%' or table_name like '%uvot%' or table_name like '%rass%' or table_name like '%swiftmas%' or table_name like '%xmmom%' or table_name like '%erosita%'"),
          'phot.vot':dl('EPOCH_PHOTOMETRY'),
          'xp.vot':dl('XP_SAMPLED'),
          'rvs.vot':dl('RVS'),
          'xp3.vot':dl('XP_SAMPLED',rel='Gaia DR3')}
    for key in ['ap_rvs','ap_chem','ap_emission','ap_xp_supp','ap_class','ap_class_ir','all_source_rvs_rv']:
        jobs[key+'.csv']=tap(gaia,f'SELECT * FROM gaiadr4.{key} WHERE source_id={sid}')
    for key in ['racs_low','racs_mid','sumss','pulsars','racs_low_image','racs_mid_image']:
        o=json.loads((ROOT/f'data/raw/candidate_382044802_radio/{key}.request.json').read_text())
        jobs[key+('.fits' if 'image' in key else '.xml')]=o.get('response',o)['url'].replace('79.35052259248339',str(ra)).replace('-56.55281937425922',str(dec))
    jobs.update({'nvss.xml':viz('VIII/65/nvss',300),'rass.xml':viz('J/A+A/588/A103',300),'erass.xml':viz('J/A+A/682/A34',300),'atnf.xml':viz('VII/245',300)})
    run(jobs)
