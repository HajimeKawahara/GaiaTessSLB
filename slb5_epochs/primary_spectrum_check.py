"""Isolate primary blackbody versus CK04 surface-flux conversion systematics.

This diagnostic does not add the published empirical SED as a likelihood, and
does not claim another independently sampled posterior.
"""
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from astropy.io import fits
from astropy.constants import G,M_sun,R_sun,h,c,sigma_sb
from joint_slb.wd import _bandpass,radius_solar,surface_photon_flux
from .atmosphere import direct_flux
from .data import RAW,OUT,sha,save


def prepare():
    temperatures=np.arange(4000,7501,250.);gravities=np.arange(3.,5.01,.5);metals=np.array([0.,.5])
    values={b:np.empty((2,len(temperatures),len(gravities))) for b in ['TESS','G']};bol=[];files={}
    for i,name in enumerate(['ckp00','ckp05']):
        for j,t in enumerate(temperatures):
            path=RAW/'primary_ck04'/f'{name}_{int(t)}.fits';files[str(path)]=sha(path)
            data=fits.getdata(path,1);wave=np.array(data['WAVELENGTH'],float)*1e-10
            for k,g in enumerate(gravities):
                flux=np.array(data[f'g{int(g*10):02d}'],float)*1e7  # FLAM cgs/A -> SI/m, already surface F_lambda
                assert np.any(flux>0) and np.all(flux>=0)
                bol.append(np.trapezoid(flux,wave)/(sigma_sb.value*t**4))
                for band in values:
                    fw,ft=_bandpass(band);grid=np.union1d(fw,wave[(wave>=fw[0])&(wave<=fw[-1])])
                    values[band][i,j,k]=np.trapezoid(np.interp(grid,wave,flux)*np.interp(grid,fw,ft)*grid/(h.value*c.value),grid)
    np.savez_compressed(OUT/'primary_ck04_band_grid.npz',temperature=temperatures,logg=gravities,metallicity=metals,**values)
    check=dict(surface_flux_convention='STScI CK04 FITS HISTORY: surface F_lambda erg s^-1 cm^-2 A^-1; multiply by (R/D)^2, with no additional pi.',
        bolometric_ratio_to_sigma_T4_range=[min(bol),max(bol)],files=files,
        spectral_model='Castelli & Kurucz 2004; fixed [M/H] cases 0, 0.3636 (Gaia catalogue), 0.5; no metallicity measurement or SED likelihood added.')
    assert max(abs(np.array(bol)-1))<.015
    save(OUT/'primary_ck04_validation.json',check)
    return temperatures,gravities,metals,values


def main():
    tt,gg,zz,values=prepare();interp=RegularGridInterpolator((zz,tt,gg),np.log(values['TESS']),bounds_error=True)
    p=json.loads((OUT/'full_DA/initialization.json').read_text())['parameters']
    g=np.log10((G*M_sun/R_sun**2).cgs.value*p['m1']/p['r1']**2)
    r=radius_solar(p['m2'],p['t2']);gw=np.log10((G*M_sun/R_sun**2).cgs.value*p['m2']/r**2)
    original=r*r*direct_flux(p['t2'],gw,'TESS','DA');rows=[]
    for z in [0.,.3636,.5]:
        ratio=float(np.exp(interp([[z,p['t1'],g]])[0])/surface_photon_flux(p['t1'],'TESS'))
        def objective(temp):
            rw=radius_solar(p['m2'],temp);logg=np.log10((G*M_sun/R_sun**2).cgs.value*p['m2']/rw**2)
            return rw*rw*direct_flux(temp,logg,'TESS','DA')-ratio*original
        temp=brentq(objective,5000,15000)
        rows.append(dict(primary_metallicity=z,TESS_surface_flux_ratio_CK04_to_BB=ratio,
                         reference_Twd=p['t2'],mapped_Twd=temp,temperature_difference_K=temp-p['t2']))
    save(OUT/'primary_spectrum_temperature_check.json',dict(rows=rows,
        scope='At the initializer, fixed stellar Teff, gravity, mass, radii relation and measured TESS light ratio. A temperature-conversion sensitivity, not a new posterior fit.',
        distinction='The larger published primary-flux difference also changes Teff, radius and absolute flux constraints; it cannot be attributed to blackbody spectral shape alone.'))
    print(rows)


if __name__=='__main__':main()
