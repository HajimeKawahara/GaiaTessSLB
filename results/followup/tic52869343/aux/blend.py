"""Test each local Gaia source as the origin of the TESS differences."""
import json,sys
from pathlib import Path
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.time import Time
from zipfile import ZipFile
import numpy as np
from scripts.pixels.inspect_prf_centroids import TESS_PRF,Fitter,PRFROOT,fits,WCS

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
def run():
    tic={str(a['GAIA']):a for a in json.loads((HERE/'raw/near_tic.json').read_text())['data']}
    cat=pd.read_csv(HERE/'raw/gclose.csv',dtype={'source_id':str})
    target=cat[cat.source_id=='5583084926455785728'].iloc[0]
    sep=SkyCoord(target.ra,target.dec,unit='deg').separation(SkyCoord(cat.ra.to_numpy(),cat.dec.to_numpy(),unit='deg')).arcsec
    cat['sep']=sep
    cat=cat[cat.sep<=30].sort_values('sep').reset_index(drop=True)
    r0=SkyCoord(target.ra,target.dec,unit='deg')
    east,north=r0.spherical_offsets_to(SkyCoord(cat.ra.to_numpy(),cat.dec.to_numpy(),unit='deg'))
    mu=cat[['pmra','pmdec']].fillna(0).values
    center=np.c_[east.arcsec,north.arcsec]
    all_psf={};y=[];mocks=[];pred=[];rows=[]
    for p in sorted((BASE/'pixels').glob('p*.npz')):
        data=np.load(p)
        s=int(data['s'])
        if s not in all_psf:
            with ZipFile(BASE/f'raw/s{s}.zip') as z, z.open(z.namelist()[0]) as f, fits.open(f) as h:
                h1=h[1].header
                dx,dy=WCS(h[2].header).world_to_pixel_values(target.ra,target.dec)
                prf=TESS_PRF(h1['CAMERA'],h1['CCD'],s,h1['1CRV4P']+dx,h1['2CRV4P']+dy,localdatadir=str(PRFROOT))
            all_psf[s]=Fitter(prf,data['noise'])
        f=all_psf[s]
        def profile(pos):
            return f.project(f.prf.locate(*pos,(9,9)).ravel()/data['noise'])
        scale=data['target'].sum()
        std=np.linalg.norm(profile(data['ref']))*scale*data['amp_std']
        y.append(f.project(data['diff'].ravel()/data['noise'])/std)
        mocks.append([f.project(img.ravel()/data['noise'])/std for img in data['controls']])
        year=Time(float(data['c'])+2457000,format='jd',scale='tdb').jyear
        offsets=center+(mu-mu[0])*(year-2017.5)/1000.
        # Compare the fitted reference and the catalog WCS anchor.
        pred.append(np.array([[profile(origin+np.linalg.solve(data['J'],off))*scale/std for off in offsets+shift]
                    for origin,shift in [(data['ref'],[0.,0.]),(data['cat'],mu[0]*(year-2017.5)/1000.)]]))
    obs=np.ravel(y)
    draws=np.array(mocks).transpose(1,0,2).reshape(len(mocks[0]),-1)
    assert len(draws)==67
    for anchor,model in zip(['reference','catalog'],np.array(pred).transpose(1,2,0,3)):
        P=model.reshape(len(cat),-1)
        unit=P/np.linalg.norm(P,axis=1)[:,None]
        score=unit@obs
        ppm=score/np.linalg.norm(P,axis=1)
        if anchor=='reference':
            base=json.loads((BASE/'stack.json').read_text())['all']
            np.testing.assert_allclose([ppm[0],score[0]],[base['amp'],base['score']],rtol=1e-7)
        for i,r in cat.iterrows():
            tv=tic.get(r.source_id,{})
            T=tv.get('Tmag',np.nan)
            ratio=10**(-.4*(T-tic[target.source_id]['Tmag']))
            # Condition on an injection with the same fitted reference amplitude.
            contrast=unit[0]-unit[i]
            stat=score[0]-score[i]
            other=(draws+P[i]*ppm[0])@contrast
            main=(draws+P[0]*ppm[0])@contrast
            rows.append(dict(tic=tv.get('ID',''),gaia=r.source_id,sep_arcsec=r.sep,east=east.arcsec[i],north=north.arcsec[i],
                         G=r.phot_g_mean_mag,T=T,flux_ratio=ratio,anchor=anchor,score=score[i],forced_ppm=ppm[i],
                         required_fractional_rise=ppm[0]*1e-6/ratio,score_difference=stat,
                         neighbor_as_target_tail_count=int(sum(other>=stat)),target_recovery=int(sum(main>0)),neighbor_recovery=int(sum(other<0)),trials=len(other)))
    return pd.DataFrame(rows)
if __name__=='__main__':
    run().to_csv(Path(sys.argv[1])/'blends.csv',index=False,float_format='%.9g')
