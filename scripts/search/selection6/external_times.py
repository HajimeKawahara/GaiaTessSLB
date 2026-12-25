"""One row per independent public ground spectroscopy visit.

Deduplicate releases, wavelength arms and sub-exposures. A positional
association can fail even inside the original search cone. No correction
is made for different stellar templates or spectrograph zero points.
Use the published heliocentric or barycentric velocities, including the
pipeline redshift only as a flagged fallback. Never combine those
fallbacks or flagged observations with the clean-visit comparison.
"""
import argparse
from collections import Counter,defaultdict
import math
import statistics

from astropy.coordinates import SkyCoord,EarthLocation
from astropy.io import fits
from astropy.time import Time
from astropy.utils import iers

from . import CAT,OUT,dump,sha
from . import external_catalogs as public
from .external_visits import DATA,inputs
from .catalog import write
from .census import source
from .epoch_checks import pin

C=299792.458
ORIGIN=EarthLocation.from_geocentric(0,0,0,unit='m')


def mjd(utc):
    # Some headers omit a leading zero on seconds.
    part=utc.rsplit(':',1)
    if len(part[-1].split('.')[0])==1:
        utc=part[0]+':0'+part[1]
    return float(Time(utc,scale='utc').mjd)


def timing(star,a,t,b,alternate):
    center=SkyCoord(float(star['ra']),float(star['dec']),unit='deg')
    times=Time([a,t,b,alternate],format='mjd',scale='utc',location=ORIGIN)
    jd=times.tdb.jd+times.light_travel_time(center,kind='barycentric').value
    offsets=[float(v)-2457000. for v in jd]
    assert a<=t+1.e-6 and t<=b+1.e-6 and 0.<=b-a<.6
    return dict(observed_utc=times[1].isot,earliest_utc=times[0].isot,latest_utc=times[2].isot,
                alternate_utc=times[3].isot,btjd=offsets[1],earliest=offsets[0],latest=offsets[2],
                alternate=offsets[3],alternate_minutes=1440.*(alternate-t))


def row(star,name,obs,sep,z,dz,match,flags,window,**detail):
    assert z is not None and 0.<dz<100. and math.isfinite(z)
    return dict(source_id=star['source_id'],tic_id=star['tic_id'],control_tic=star['control_tic'],
                no_nss_solution=star['no_nss_solution'],g_mag=star['g_mag'],survey=name,visit=obs,
                separation_arcsec=sep,associated=match,flags='|'.join(flags),clean=match and not flags,
                velocity=z,error=dz,**timing(star,*window),**detail)


def group(records,key):
    data=defaultdict(list)
    for r in records:
        data[r[key]].append(r)
    return data


def lamost(stars,visits,pins):
    # A DR11 exposure can appear in both the general and AFGK tables.
    old=[q for q in visits if q['catalog'].startswith('V/162/')]
    by_visit=group(old,'ObsID')
    lookup={s['source_id']:s for s in stars}
    for mode in public.COLS:
        med=mode=='med_combined'
        path,data=public.catalog(stars,mode)
        pin(pins,path)
        pin(pins,path.with_suffix('.json'))
        for obs,records in sorted(group(data,'obsid').items()):
            path,h=public.spectrum(obs,medium=med)
            pin(pins,path)
            sid,={q['source_id'] for q in records}
            star=lookup[sid]
            target,={q['gaia_source_id'] for q in records}
            mag,={float(q['gaia_g_mean_mag']) for q in records}
            d,={float(q['dist_arcsec']) for q in records}
            match=target==sid and abs(mag-float(star['g_mag']))<.25 and d<3.
            earlier=by_visit.pop(obs,[])
            assert all(v['source_id']==sid for v in earlier)
            flags=[]
            mask=int(h['FIB_MASK'])
            if mask:
                flags.append('fiber')
            dt=mjd(h['DATE-OBS'])
            start=mjd(h['DATE-BEG'])-8./24.
            end=mjd(h['DATE-END'])-8./24.
            details=dict(gaia_id=target,gaia_g=mag,dr11_rows=len(earlier),fiber_mask=mask,
                         reported_utc=h['DATE-OBS'],date_beg=h['DATE-BEG'],date_end=h['DATE-END'])
            if med:
                coadds=[v for v in records if v['coadd']=='1']
                singles=[v for v in records if v['coadd']=='0']
                assert len(coadds)==2 and len(singles)+2==len(records)
                exposures=group(singles,'lmjm')
                for g in [coadds,*exposures.values()]:
                    assert {v['band'] for v in g}=={'B','R'} and len(g)==2
                    for k in ('rv_br1','rv_br1_err','rv_br_flag'):
                        assert len({v[k] for v in g})==1
                ref=coadds[0]
                z,dz=float(ref['rv_br1']),float(ref['rv_br1_err'])
                if any(int(r['rv_br_flag']) for r in records):
                    flags.append('velocity')
                if any(int(r['fibermask']) for r in singles):
                    flags.append('individual_fiber')
                # Nominal visit time is the average of the original UTC
                # exposure centers. Do not add the coadd to the samples.
                with fits.open(path) as f:
                    centers=[]
                    differences=[]
                    for label in exposures:
                        headers=[f[arm+'-'+label].header for arm in ('B','R')]
                        pair=[mjd(tag['DATE-OBS']) for tag in headers]
                        start=min(start,*(mjd(tag['DATE-BEG'])-8./24. for tag in headers))
                        end=max(end,*(mjd(tag['DATE-END'])-8./24. for tag in headers))
                        centers.extend(pair)
                        differences.append(1440.*abs(pair[0]-pair[1]))
                t=statistics.mean(centers)
                alternate=dt
                details['arm_difference_minutes']=max(differences)
                if max(differences)>5.:
                    flags.append('arm_times')
                start,end=min([start,dt]+centers),max([end,dt]+centers)
                vels=[float(l[0]['rv_br1']) for l in exposures.values()]
                details.update(method='RVbr1',exposures=len(exposures),individual_min=min(vels),individual_max=max(vels))
                name='LAMOST MRS'
            else:
                r,=records
                assert int(r['fibermask'])==mask and h['HELIO']
                if r['rv'] and r['rv_err']:
                    z,dz=float(r['rv']),float(r['rv_err'])
                    assert abs(C*h['Z']-z)<.02
                    assert all(abs(float(v['RV'])-z)<.02 for v in earlier if v.get('RV'))
                else:
                    z,dz=C*h['Z'],C*h['Z_ERR']
                    flags.append('redshift_only')
                t=dt
                lst=[(int(x)-480)/1440. for x in h['LMJMLIST'].split('-')]
                alternate=statistics.mean(lst)+float(h['EXPTIME'])/len(lst)/172800.
                if abs(t-alternate)>30./1440.:
                    flags.append('header_times')
                start=min([start,t,alternate]+lst)
                end=max([end,t,alternate]+[x+float(h['EXPTIME'])/len(lst)/86400. for x in lst])
                details.update(method=h['ZFLAG'],exposures=len(lst),teff=r['teff'],logg=r['logg'],metallicity=r['feh'])
                name='LAMOST LRS'
            yield row(star,name,obs,d,z,dz,match,flags,(start,t,end,alternate),**details)
    assert not by_visit,by_visit.keys()


def infrared(stars,visits,pins):
    lookup={s['source_id']:s for s in stars}
    path,records=public.times(visits)
    pin(pins,path)
    pin(pins,path.with_suffix('.json'))
    for r in visits:
        if r['catalog'].startswith('V/162/'):
            continue
        star=lookup[r['source_id']]
        d=float(r['_r'])
        match=d<1.2
        flags=[]
        if r['catalog']=='III/286/allvis':
            obs=r['Visit']
            name='APOGEE'
            z,dz=float(r['VHelio']),float(r['e_RV'])
            assert abs(z-float(r['RV'])-float(r['BC']))<.02
            t=float(r['JD'])-2400000.5
            a=mjd(r['Date'])
            assert abs(t-a)<.3
            window=(min(a,t),t,max(a,t,2*t-a),a)
            if int(r['SFlag']) or int(r['FlRV']) or int(r['Ncomp'])!=1 or float(r['SNR'])<20.:
                flags.append('apogee')
            detail=dict(method='VHelio',visit_flag=r['SFlag'],rv_flag=r['FlRV'],components=r['Ncomp'])
        else:
            assert r['catalog']=='III/283/ravedr6'
            obs=r['ObsID']
            name='RAVE'
            v=records.pop(obs)
            z,dz=float(r['HRV']),float(r['e_HRV'])
            assert z==float(v['HRV']) and dz==float(v['e_HRV'])
            date=v['Obs.date'].replace('/','-')
            t0,t1=[mjd(date+'T'+v['Obs.'+k]) for k in ('st','end')]
            if t1<t0:
                t1+=1.
            window=(t0,.5*(t0+t1),t1,t0)
            if float(r['R'])<10. or float(r['S/N'])<20. or abs(float(r['cHRV']))>10.:
                flags.append('rave')
            detail=dict(method='HRV',signal=r['S/N'],rv_correction=r['cHRV'])
        yield row(star,name,obs,d,z,dz,match,flags,window,**detail)
    assert not records


def run(smoke):
    pins={}
    stars=inputs(pins)
    for name in ('III_283.txt','III_286.txt','V_162.txt'):
        pin(pins,DATA/name)
    visits=list(source(CAT/'external_visits.csv.gz',pins))
    with iers.conf.set_temp('auto_download',False):
        data=list(lamost(stars,visits,pins))
        data+=list(infrared(stars,visits,pins))
    data.sort(key=lambda q:(q['source_id'],q['btjd']))
    assert len({(r['survey'],r['visit']) for r in data})==len(data)
    for star in stars:
        allrows=[q for q in data if q['source_id']==star['source_id']]
        used=[q for q in allrows if q['associated']]
        good=[q for q in used if q['clean']]
        star.update(cone=len(allrows),matched=len(used),clean=len(good),
                    surveys='|'.join(sorted({r['survey'] for r in used})))
    stats=dict(stars=len(stars),visits=len(data),matches=sum(r['associated'] for r in data),
               clean=sum(r['clean'] for r in data),matched_stars=sum(r['matched']>0 for r in stars),
               multiple=sum(r['matched']>=2 for r in stars),surveys=Counter(r['survey'] for r in data),
               clean_stars=sum(r['clean']>0 for r in stars),clean_multiple=sum(r['clean']>=2 for r in stars))
    root=(OUT/'smoke' if smoke else OUT)/'external_times'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,table in [('external_times.csv',data),('external_coverage.csv',stars)]:
        path=(root if smoke else CAT)/name
        write(path,table)
        files[name]=sha(path)
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
