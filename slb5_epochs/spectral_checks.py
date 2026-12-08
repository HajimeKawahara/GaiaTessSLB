"""Independent units and interpolation checks beyond the initialization region."""
import numpy as np
from astropy.constants import c, sigma_sb
from .atmosphere import spectra, integrate, direct_flux
from .data import OUT, save, sha


def main():
    path=OUT/'atmosphere_band_grid.npz'
    with np.load(path) as a:grid={k:a[k].copy() for k in a.files}
    rng=np.random.default_rng(272090788);report={}
    for kind in ['DA','He']:
        checks=[]
        for _ in range(80):
            temp=rng.uniform(5000.,16000.);logg=rng.uniform(7.5,8.5)
            for band in ['TESS','G']:
                logs=grid[kind+'_'+band]
                tabulated=np.exp(np.interp(logg,grid[kind+'_logg'],
                    [np.interp(temp,grid[kind+'_temp'],row) for row in logs]))
                direct=direct_flux(temp,logg,band,kind)
                checks.append(dict(temp=float(temp),logg=float(logg),band=band,
                    relative_error=float(tabulated/direct-1)))
        gravity,wave,models=next(row for row in spectra(kind) if row[0]==8.)
        bolometric=[]
        for temp in [6000.,8000.,10000.,12000.,14000.]:
            hn=models[temp]
            # Hnu [erg s^-1 cm^-2 Hz^-1 sr^-1] to surface Fbol [W m^-2].
            flux=np.trapezoid(4*np.pi*1e-3*hn*c.value/wave**2,wave)
            bolometric.append(dict(temp=temp,logg=gravity,
                flux_over_sigma_T4=float(flux/(sigma_sb.value*temp**4))))
        air={band:float(integrate(wave,models[8000.],band,1.00028)/
                        integrate(wave,models[8000.],band)-1) for band in ['TESS','G']}
        maximum=max(abs(row['relative_error']) for row in checks)
        maximum_bolometric=max(abs(row['flux_over_sigma_T4']-1) for row in bolometric)
        assert maximum<.004,(kind,maximum)
        assert maximum_bolometric<.01,(kind,maximum_bolometric)
        report[kind]=dict(interpolation=checks,max_relative_interpolation_error=maximum,
            bolometric=bolometric,max_bolometric_relative_error=maximum_bolometric,
            air_vacuum_illustrative_relative_shift=air)
    report.update(passes=True,grid_sha256=sha(path),
        scope='Off-node broadband interpolation at 5000–16000 K, logg 7.5–8.5; independent bolometric flux normalization at logg 8 and five temperatures. Air/vacuum check uses an illustrative constant wavelength factor 1.00028 at 8000 K, logg 8.')
    save(OUT/'spectral_checks.json',report)
    print({k:{x:v[x] for x in ['max_relative_interpolation_error','max_bolometric_relative_error']}
           for k,v in report.items() if isinstance(v,dict)})


if __name__=='__main__':main()
