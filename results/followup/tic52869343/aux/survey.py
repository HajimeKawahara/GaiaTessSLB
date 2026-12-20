"""Summarize public field coverage, detections and flux constraints."""
from pathlib import Path
import json, tarfile, warnings, sys, hashlib
from astropy.io import fits
from astropy.io.votable import parse
from astropy.table import Table
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
from astropy.time import Time
import astropy.units as u
from astropy.utils.exceptions import AstropyWarning
from scipy.ndimage import map_coordinates
import pandas as pd
import numpy as np
import healpy as hp
warnings.filterwarnings('ignore',category=AstropyWarning)
H=Path(__file__).resolve().parent
R=H/'raw'
GAIA=pd.read_csv(H.parent/'raw/gaia_source.csv').iloc[0]
TARGET=SkyCoord(GAIA.ra,GAIA.dec,unit='deg')
def table(n):
    return Table.read(R/(n+'.xml'),format='votable')
def tables(n):
    v=parse(R/(n+'.xml'))
    assert not any(i.name=='QUERY_STATUS' and i.value!='OK' for r in v.resources for i in r.infos)
    for t in v.iter_tables():yield t.to_table(use_names_over_ids=True)
def audit():
    limits={'gcone':180,'uvsource':1800,'tiletest':180,'galexlog':7200,'ais':1800,'gasc':300,
        'uvot':300,'uvsuss':300,'uvit':900,'swiftmastr':2160,'swuvotssob':1800,'xmmomsuob':1800,
        'swuvotssc':108,'xmmomsuss':108,'hst_esac':720,'hst_fov':None,'hst_catalog':600,'hstsource':10,'guvcat':300,'swiftlog':2000,'xmmmaster':2160,
        'xmmssc':360,'xmmslew':720,'chanmaster':1800,'csc':300,'rass':300,'erass':300,
        'sxps':300,'DR2_Main':720,'DR2_Hard':720,'fermi':3600,'racs_low':300,'racs_mid':300,'nvss':300,
        'sumss':300,'TGSS':300,'vlass':300,'pulsars':300,'galah_mainstartable':None,'galah_mainspectable':None,
        'APOGEE':5,'RAVE':5,'ASAS':30,'ztf':3.6,'cds2':3,'gal_uv':9200,
        'vsx':45,'gcvs':45,'wisevar':30,'lamost':10,'eso_raw':None,'esoobs':None,
        'vhsfield':45,'exoplanets':None,'tois':None,'spxlist':None,'dr3ap':3,
        'td1':300,'uit':1500,'iue':240,'fuse':240,'faust':300,'akari':90,'akari_fis':120,'iras':120,
        'wise_cat':45,'xmmOMnew':90}
    slots=[]
    for name,radius in limits.items():
        src=R/(name+'.xml')
        vot=parse(src)
        meta=json.loads(Path(str(src)+'.req').read_text())
        assert meta['http_status']=='200' and not meta['curl_exit'] and hashlib.sha256(src.read_bytes()).hexdigest()==meta['sha256']
        data=list(tables(name))
        assert data
        for t,element in zip(data,vot.iter_tables()):
            sep=None
            if len(t):
                if '_r' in t.colnames:sep=np.min(t['_r'])
                if 'ra' in t.colnames and 'dec' in t.colnames:
                    sep=TARGET.separation(SkyCoord(t['ra'],t['dec'],unit='deg')).arcsec.min()
            slots.append(dict(file=src.name,table=element.name or name,radius_arcsec=radius,rows=len(t),min_arcsec=sep,
                              retrieved_utc=meta['date'],sha256=meta['sha256'],request=meta['url']))
    for name,radius in [('mastgalex_check',180),('mastgalex_off',180),('mastcaom',72)]:
        src=R/(name+'.json')
        data=json.loads(src.read_text())
        assert data['status']=='COMPLETE' and data['paging']['rowsTotal']==len(data['data'])
        meta=json.loads(Path(str(src)+'.req').read_text())
        assert meta['http_status']=='200' and not meta['curl_exit'] and hashlib.sha256(src.read_bytes()).hexdigest()==meta['sha256']
        slots.append(dict(file=src.name,table=name,radius_arcsec=radius,rows=len(data['data']),min_arcsec=None,
                          retrieved_utc=meta['date'],sha256=meta['sha256'],request=meta['url']))
    frame=pd.DataFrame(slots)
    frame.insert(2,'region',np.where(frame.file.isin(['tiletest.xml','mastgalex_off.json']),'off-target control','target'))
    return frame
def footprint(band):
    # NUNIQ encodes order and nested cell number.
    uval,h=fits.getdata(R/(band+'moc.fits'),header=True)
    assert h['COORDSYS']=='C' and h['ORDERING']=='NUNIQ'
    index=uval['UNIQ'].astype(np.int64)
    high=h['MOCORDER']
    order=(np.floor(np.log2(index)/2)-1).astype(int)
    cell=index-4*4**order
    pix=hp.ang2pix(2**high,GAIA.ra,GAIA.dec,nest=True,lonlat=True)
    inside=bool(np.any(pix//(4**(high-order))==cell))
    frac=np.sum(1./(12*4**order))
    small=fits.getdata(R/(band+'.fits'))
    image,header=fits.getdata(R/(band+'wide.fits'),header=True)
    row,col=np.nonzero(np.isfinite(image))
    nearest=np.min(TARGET.separation(WCS(header).pixel_to_world(col,row)).deg)
    return dict(in_moc=inside,moc_order=high,sky_fraction=frac,valid_pixels_small=np.isfinite(small).sum(),
        small_pixels=small.size,valid_pixels_wide=len(row),nearest_image_pixel_deg=nearest)
def erass(distance):
    d=table('DR2_Main')
    r=TARGET.separation(SkyCoord(d['ra'],d['dec'],unit='deg')).arcsec
    obj=d[np.argmin(r)]
    answer=dict(nearest_name=str(obj['iauname']),sep_arcsec=np.min(r),pos_err_arcsec=obj['pos_err'],
        radec_err_arcsec=obj['radec_err'],detection_likelihood=obj['det_like_0'],limits={})
    for k in ['DR1_eRASS1_024','DR2_eRASSc3_024','DR2_eRASSc3_023']:
        entry=json.loads((R/(k+'.json')).read_text())
        assert entry['de_sky'] and abs(entry['ra']-GAIA.ra)<1e-7 and abs(entry['dec']-GAIA.dec)<1e-7
        for name in ['UL_B','UL_S']:
            entry[name+'_L_erg_s']=4*np.pi*(distance*3.08567758149e18)**2*entry[name]
        answer['limits'][k]=entry
    return answer

def radio():
    near=[]
    for name in ['racs_low','racs_mid']:
        for t in tables(name):near.extend(zip(t['RAJ2000'],t['DEJ2000']))
    bands={}
    for key,year in [('racs_low_image',2019.5),('racs_mid_image',2021.5),('nvss_alt',1995.),('nvssrad',1995.)]:
        image,h=fits.getdata(R/(key+'.fits'),header=True)
        wcs=WCS(h)
        ra=GAIA.ra+GAIA.pmra*(year-2017.5)/3.6e6/np.cos(np.deg2rad(GAIA.dec))
        dec=GAIA.dec+GAIA.pmdec*(year-2017.5)/3.6e6
        x,y=wcs.world_to_pixel_values(ra,dec)
        yy,xx=np.indices(image.shape)
        scale=abs(h['CDELT1'])*3600
        dist=np.hypot(xx-x,yy-y)*scale
        src=map_coordinates(image,[[y],[x]],order=1)[0]
        keep=np.isfinite(image)
        for cx,cy in near:
            u,v=wcs.world_to_pixel_values(cx,cy)
            keep&=np.hypot(xx-u,yy-v)*scale>50.
        summary=[]
        for lo,hi in ([(90,650),(110,440),(180,810)] if key.startswith('nvss') else [(60,300),(45,180),(90,300)]):
            clean=(dist>lo)&(dist<hi)&keep
            _,bg,std=sigma_clipped_stats(image[clean],sigma=3,maxiters=5)
            summary.append(dict(annulus_arcsec=[lo,hi],center=(src-bg),rms=std,
                                snr=(src-bg)/std,peak_within_15_snr=(image[dist<15].max()-bg)/std))
        bands[key]=dict(unit=h.get('BUNIT'),pixel_arcsec=scale,year=year,results=summary)
    return bands
def psr():
    with tarfile.open(R/'psrcat.tar.gz') as tar:
        data=tar.extractfile('psrcat_tar/psrcat.db').read().decode()
    stars=[];skipped=[]
    for part in data.split('@'):
        a={line.split()[0]:line.split()[1] for line in part.splitlines() if len(line.split())>1 and not line.startswith('#')}
        name=a.get('PSRJ',a.get('PSRB'))
        if not name:continue
        try:
            if 'RAJ' in a and 'DECJ' in a:
                c=SkyCoord(a['RAJ'],a['DECJ'],unit=(u.hourangle,u.deg))
            else:
                c=SkyCoord(lon=float(a['ELONG'])*u.deg,lat=float(a['ELAT'])*u.deg,frame=BarycentricMeanEcliptic(equinox='J2000')).icrs
            stars.append((c.separation(TARGET).deg,name))
        except (KeyError,ValueError):skipped.append(name)
    return dict(version=data.splitlines()[0],usable=len(stars),skipped=skipped,closest_deg_name=min(stars))
def infrared(out):
    t=Table.read(R/'neowise.tbl',format='ascii.ipac').to_pandas()
    a=t[(t.qual_frame>0)&(t.saa_sep>5)&(t.cc_flags=='0000')&(t.moon_masked=='00')&(t.ph_qual=='AA')&(t.dist<1)].sort_values('mjd')
    assert len(a)==277
    g=a.groupby((a.mjd.diff()>15).cumsum())
    b=g[['mjd','w1mpro','w2mpro']].median()
    b['count']=g.size()
    b.to_csv(out/'neowise.csv',index=False)
    return dict(total=len(t),good=len(a),epochs=len(b),years=np.ptp(a.mjd.to_numpy())/365.25,
                median=a[['w1mpro','w2mpro']].median().to_list(),
                median_epoch_range=(b[['w1mpro','w2mpro']].max()-b[['w1mpro','w2mpro']].min()).to_list(),
                brightest_single_w1=a.loc[a.w1mpro.idxmin(),['mjd','w1mpro','w1sigmpro','w2mpro','w2sigmpro']].to_dict())
def motion(w,distance):
    xyz=SkyCoord(ra=GAIA.ra*u.deg,dec=GAIA.dec*u.deg,distance=distance*u.pc,
        pm_ra_cosdec=GAIA.pmra*u.mas/u.yr,pm_dec=GAIA.pmdec*u.mas/u.yr,radial_velocity=w['gamma']*u.km/u.s).galactic
    stars=pd.read_csv(R/'wide.csv')
    stars=stars[stars.source_id!=int(GAIA.source_id)]
    sep=TARGET.separation(SkyCoord(stars.ra.to_numpy(),stars.dec.to_numpy(),unit='deg')).arcsec
    dmu=np.hypot(stars.pmra-GAIA.pmra,stars.pmdec-GAIA.pmdec)
    return dict(l_deg=xyz.l.deg[0],b_deg=xyz.b.deg[0],distance_pc=np.median(distance),
               v_tan_km_s=np.median(distance)*GAIA.pm*4.74047e-3,uvw_heliocentric_km_s=np.median(xyz.velocity.d_xyz.value,axis=1),
               co_motion=dict(others=len(stars),nearest_arcsec=min(sep),min_pm_offset_mas_yr=min(dmu),min_parallax_mas=min(stars.parallax)))
def physical():
    ans={}
    for tag in ('wd','dark'):
        with np.load(H.parent/(tag+'_samples.npz')) as d:
            def at(x):
                return np.percentile(x,[5,16,50,84,95])
            einstein=np.sqrt(4*1476.625*d['m2']*d['a_au']*149597870700*(1-d['e']**2)/(1+d['k']))/695700000.
            ans[tag]=dict(e=at(d['e']),m2=at(d['m2']),m2_above1p3=np.mean(d['m2']>1.3),
                symmetric_mass_loss_msun=at((d['m1']+d['m2'])*d['e']),einstein_rsun=at(einstein),
                cancellation_radius_rsun=at(np.sqrt(2)*einstein),duration_hr=at(d['duration_hours']))
            if tag=='wd':
                ans[tag].update(t2=at(d['t2']),cooling_Gyr=at(d['cooling_Gyr']),rwd_rsun=at(d['rwd_solar']))
    return ans
def secondary(out,w):
    from astropy.coordinates import get_body_barycentric
    from astropy.constants import c
    cycles=np.arange(176,199)
    pred=w['secondary_btjd'][:,None]+cycles*w['period'][:,None]
    table=pd.DataFrame(np.percentile(pred,[2.5,16,50,84,97.5],axis=0).T,columns=['q025','q16','median','q84','q975'])
    for key in table.columns:
        b=Time(table[key].to_numpy()+2457000.,format='jd',scale='tdb')
        t=b
        for _ in range(3):
            t=b-(get_body_barycentric('earth',t).dot(TARGET.cartesian)/c).to(u.s)
        table[key+'_utc']=t.utc.isot
    table.insert(0,'cycle',cycles)
    table.to_csv(out/'secondary.csv',index=False,float_format='%.8f')
    width=w['duration_hours']*np.sqrt(np.maximum(0.,1-w['secondary_impact']**2)/(1-w['impact']**2))*(1+w['k'])/(1-w['k'])
    return dict(transit_fraction=np.mean(w['secondary_impact']<1),
                duration_hours=np.percentile(width,[2.5,16,50,84,97.5]),first=table.iloc[0].to_dict())
def run(out):
    with np.load(H.parent/'wd_samples.npz') as w:
        distance=1000/w['parallax']
        result=dict(GALEX={k:footprint(k) for k in ['FUV','NUV']},NEOWISE=infrared(out),
                    Swift_HiPS_finite_pixels={b:int(np.isfinite(fits.getdata(R/f'swt_{b}.fits')).sum()) for b in ['U','UVM2','UVW1','UVW2']},
                    UV_MOC_index=[r['ID'] for r in json.loads((R/'moc_uv.json').read_text())],
                    eROSITA=erass(np.median(distance)),radio=radio(),pulsars=psr(),motion=motion(w,distance),
                    orbit_q05_16_50_84_95=physical(),secondary=secondary(out,w))
    (out/'survey.json').write_text(json.dumps(result,default=lambda x:x.tolist(),indent=2,allow_nan=False)+'\n')
    a=audit()
    a.to_csv(out/'queries.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]))
