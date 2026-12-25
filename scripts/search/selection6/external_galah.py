"""Public GALAH DR4 spectroscopy around the complete Selection 6 roster.

Archive all 8 arcsec associations before a conservative position and
cross-release identity cut. Keep repeated visits and flag the cases in
which single-star velocities are not useful. Approximate the tabulated
MJD as a UTC date. +/- 1 h is a timing sensitivity check, not a statement
about the actual integration window of any HERMES spectrum.
"""
import argparse
from collections import Counter
import math

from astropy.coordinates import SkyCoord,search_around_sky
from astropy.io import fits
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers
import numpy as np
import requests

from . import OUT,CAT,load,dump,sha
from .catalog import write
from .census import source
from .epoch_checks import pin
from .external_visits import DATA
from .external_times import ORIGIN,group

URL='https://cloud.datacentral.org.au/teamdata/GALAH/public/GALAH_DR4/catalogs/galah_dr4_allspec_240705.fits'
PATH=DATA/URL.split('/')[-1]
SHA256='cbb4a51c3eaae39c56c8959a93209f2faa9a57b23c7fb16e1769f3c06cd4b7bd'


def retrieve():
    DATA.mkdir(exist_ok=True,parents=True)
    if not PATH.is_file():
        part=PATH.with_suffix('.download')
        with requests.get(URL,stream=True,timeout=(30,150)) as response,part.open('wb') as f:
            response.raise_for_status()
            for block in response.iter_content(2**20):
                f.write(block)
        assert sha(part)==SHA256
        part.rename(PATH)
    assert sha(PATH)==SHA256
    note=dict(url=URL,sha256=SHA256,rows=1085520,size=PATH.stat().st_size)
    meta=PATH.with_suffix('.json')
    if not meta.is_file():
        dump(meta,note)
    assert load(meta)==note


def matches(stars,reviewed,pins):
    meta=PATH.with_suffix('.json')
    pin(pins,meta)
    pin(pins,PATH,SHA256)
    assert load(meta)==dict(url=URL,sha256=SHA256,rows=1085520,size=PATH.stat().st_size)
    with fits.open(PATH,memmap=True) as f:
        tab=f[1].data
        assert len(tab)==1085520
        sky=SkyCoord(tab['ra'],tab['dec'],unit='deg')
        pos=SkyCoord(np.array([[float(x['ra']),float(x['dec'])] for x in stars]),unit='deg')
        a,b,d,_=search_around_sky(pos,sky,8*u.arcsec)
        assert len(set(b))==len(b)
        t=Time(tab['mjd'][b].astype(float),format='mjd',scale='utc',location=ORIGIN)
        clock=t.tdb.jd+t.light_travel_time(pos[a],kind='barycentric').value-2457000.
        for i,j,sep,utc,tm in zip(a,b,d.arcsec,t.isot,clock,strict=True):
            v=tab[j]
            star=stars[i]
            sid=star['source_id']
            gaia=str(v['gaiadr3_source_id'])
            assoc=gaia==sid and float(sep)<3.
            z,err=float(v['rv_comp_1']),float(v['e_rv_comp_1'])
            valid=math.isfinite(z) and math.isfinite(err) and err>0.
            flags=[k for k in ('flag_sp','flag_sp_fit','flag_red','flag_fe_h') if int(v[k])]
            if int(v['rv_comp_nr'])!=1:
                flags.append('components')
            if v['setup']!='single':
                flags.append('setup')
            if not valid:
                flags.append('velocity')
            rec={k:star[k] for k in ('source_id','tic_id','control_tic','no_nss_solution','g_mag')}
            rec.update(survey='GALAH',visit=str(v['sobject_id']),panel=sid in reviewed,gaia_dr3=gaia,
                       separation_arcsec=sep,associated=assoc,flags='|'.join(flags),clean=assoc and not flags,
                       valid_velocity=valid,velocity=z if math.isfinite(z) else None,error=err if math.isfinite(err) else None,
                       observed_utc=utc,btjd=tm,earliest=tm-1./24.,latest=tm+1./24.,alternate=tm)
            for k in ('mjd','ra','dec','survey_name','setup','flag_sp','flag_sp_fit','flag_red','flag_fe_h',
                      'rv_comp_nr','rv_comp_2','teff','logg','fe_h','vsini'):
                item=v[k]
                if isinstance(item,(float,np.floating)):
                    item=float(item) if math.isfinite(item) else None
                rec[k]=item
            yield rec


def run(smoke,fetch):
    if fetch:
        return retrieve()
    pins={}
    stars=list(source(CAT/'census.csv.gz',pins))
    panel={q['source_id'] for q in source(CAT/'external_sources.csv',pins)}
    with iers.conf.set_temp('auto_download',False):
        data=list(matches(stars,panel,pins))
    data.sort(key=lambda q:(q['source_id'],q['btjd'],q['visit']))
    assert len(data)==len({r['visit'] for r in data})
    summary=[]
    for sid,records in group(data,'source_id').items():
        match=[r for r in records if r['associated']]
        clean=[r for r in records if r['clean']]
        entry={k:records[0][k] for k in ('source_id','tic_id','control_tic','no_nss_solution','g_mag','panel')}
        entry.update(cone=len(records),associated=len(match),clean=len(clean),
                     multiple=sum(int(r['rv_comp_nr'])>=2 for r in match),
                     valid=sum(r['valid_velocity'] for r in match))
        if len(clean)>=2:
            entry.update(span_days=clean[-1]['btjd']-clean[0]['btjd'],
                         range_kms=np.ptp([r['velocity'] for r in clean]))
        summary.append(entry)
    stats=dict(surveyed=len(stars),visits=len(data),stars=len(summary),matches=sum(r['associated'] for r in data),
               matched_stars=sum(bool(r['associated']) for r in summary),
               clean_stars=sum(bool(r['clean']) for r in summary),clean_visits=sum(r['clean'] for r in data),
               clean_repeated=sum(r['clean']>=2 for r in summary),
               no_nss=sum(bool(r['associated']) and r['no_nss_solution']=='True' for r in summary),
               no_nss_clean=sum(bool(r['clean']) and r['no_nss_solution']=='True' for r in summary),
               panel_matches=sum(bool(r['associated']) and r['panel'] for r in summary),
               panel_clean=sum(bool(r['clean']) and r['panel'] for r in summary),
               setups=Counter(v['setup'] for v in data))
    root=(OUT/'smoke' if smoke else OUT)/'external_galah'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,table in [('external_galah.csv.gz',data),('external_hermes.csv.gz',summary)]:
        path=(root if smoke else CAT)/name
        write(path,table)
        files[name]=sha(path)
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--fetch',action='store_true')
    run(**vars(cli.parse_args()))
