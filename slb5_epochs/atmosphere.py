"""Photon integrals of public Warwick DA / pure-He Eddington-flux grids.

These are spectral models, independent of the adopted thick-H cooling radius.
The He option changes only the spectrum and is an isolated sensitivity case;
it is not a self-consistent thin-H/He evolutionary solution.
"""
import re
import tarfile
from functools import lru_cache
import numpy as np
from astropy.constants import h
from joint_slb.wd import _bandpass
from .data import RAW, OUT, sha, save


def read_model(text):
    lines=text.splitlines(); n=int(lines[0].split()[0]); i=1; values=[]
    while len(values)<n:
        values.extend(map(float,lines[i].split())); i+=1
    assert len(values)==n
    wave=np.array(values)*1e-10
    assert np.all(np.diff(wave)>0)
    models={}
    while i<len(lines):
        if 'Effective temperature' not in lines[i]: i+=1; continue
        tokens=lines[i].replace('=',' ').split(); temp=float(tokens[2]); gravity=float(tokens[4])
        i+=1; values=[]
        while len(values)<n:
            values.extend(map(float,lines[i].split())); i+=1
        assert len(values)==n
        models[temp]=np.array(values)
    return wave,models,gravity


@lru_cache(None)
def spectra(kind):
    name='grid_ir.tar' if kind=='DA' else 'he-grid_v3.tar'
    pattern=r'grid_IR/(\d+)_LyA_IR$' if kind=='DA' else r'models/(\d+)_300_ML125$'
    rows=[]
    with tarfile.open(RAW/name) as archive:
        for member in archive.getmembers():
            match=re.fullmatch(pattern,member.name)
            if not match: continue
            logg=int(match[1])/100
            wave,models,g=read_model(archive.extractfile(member).read().decode())
            assert abs(np.log10(g)-logg)<5e-5  # published gravity rounded to four significant figures
            rows.append((logg,wave,models))
    rows.sort(key=lambda r:r[0]); assert len(rows)==(7 if kind=='DA' else 5)
    return rows


def integrate(wave,hnu,band,wavelength_shift=1.):
    # H_nu cgs -> hemispheric F_lambda SI -> photon flux, applying 4 pi
    # and lambda/(hc) exactly once. Result photons/(s m^2 emitting surface).
    fw,ft=_bandpass(band); wave=wave*wavelength_shift
    assert wave.min()<fw.min() and wave.max()>fw.max()
    w=np.union1d(fw,wave[(wave>=fw.min())&(wave<=fw.max())])
    hh=np.interp(w,wave,hnu); through=np.interp(w,fw,ft)
    return np.trapezoid(4*np.pi*1e-3*hh*through/(h.value*w),w)


def direct_flux(temp,logg,band,kind='DA'):
    rows=spectra(kind); gs=np.array([r[0] for r in rows])
    assert gs.min()<=logg<=gs.max()
    hi=np.clip(np.searchsorted(gs,logg),1,len(gs)-1); values=[]
    for j in [hi-1,hi]:
        _,w,m=rows[j]; tt=np.array(sorted(m)); k=np.clip(np.searchsorted(tt,temp),1,len(tt)-1)
        assert tt.min()<=temp<=tt.max()
        a=(temp-tt[k-1])/(tt[k]-tt[k-1])
        hn=np.exp((1-a)*np.log(np.maximum(m[tt[k-1]],1e-300))+a*np.log(np.maximum(m[tt[k]],1e-300)))
        values.append((w,hn))
    b=(logg-gs[hi-1])/(gs[hi]-gs[hi-1])
    w=values[0][0]
    hn=np.exp((1-b)*np.log(values[0][1])+b*np.log(np.maximum(np.interp(w,*values[1]),1e-300)))
    return integrate(w,hn,band)


def prepare():
    payload={}; results={}
    for kind in ['DA','He']:
        rows=spectra(kind)
        # Integrating at native temperature/gravity nodes is enough for the
        # smooth broadband flux; interpolation accuracy is measured below.
        temps=sorted(set.intersection(*(set(r[2]) for r in rows)))
        temps=np.array(temps,float)
        grav=np.array([r[0] for r in rows])
        payload[kind+'_temp']=temps;payload[kind+'_logg']=grav
        for band in ['TESS','G']:
            values=np.array([[integrate(w,models[t],band) for t in temps] for _,w,models in rows])
            assert np.all(np.isfinite(values)&(values>0))
            payload[kind+'_'+band]=np.log(values)
        # Check off-node interpolation against integration AFTER full spectral
        # interpolation. This catches unit factors and spectral-line curvature.
        rng=np.random.default_rng(272090787); checks=[]
        for _ in range(30):
            t=rng.uniform(6000,11000);g=rng.uniform(7.6,8.4)
            for band in ['TESS','G']:
                logs=payload[kind+'_'+band]
                interp=np.exp(np.interp(g,grav,[np.interp(t,temps,v) for v in logs]))
                exact=direct_flux(t,g,band,kind)
                checks.append(abs(interp/exact-1))
        results[kind]=dict(max_relative_flux_interpolation_error_6000_11000K=max(checks),
                           temperatures=temps.tolist(),logg=grav.tolist())
        assert max(checks)<.004
    path=OUT/'atmosphere_band_grid.npz';path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**payload)
    results.update(grid_sha256=sha(path),sources={n:sha(RAW/n) for n in ['grid_ir.tar','he-grid_v3.tar']},
        units='photons s^-1 m^-2 surface; log grid. Eddington Hnu -> 4pi Hnu. TESS and Gaia G response photon weighted once.',
        interpolation='log integrated flux, linear temperature and logg; supported domain only.',
        wavelength_note='Published air wavelengths used in response integral, as in the supplied Zenodo analysis; atmospheric air/vacuum shift is sub-per-mille in wavelength.',
        primary='Blackbody retained with the original TIC priors for controlled comparisons. No new SED likelihood.',
        helium='Pure-He spectral sensitivity with the same thick-H radius; not evidence for atmospheric composition or a self-consistent He cooling model.')
    save(OUT/'atmosphere_validation.json',results)
    print({k:v.get('max_relative_flux_interpolation_error_6000_11000K') for k,v in results.items() if isinstance(v,dict)})


if __name__=='__main__':prepare()
