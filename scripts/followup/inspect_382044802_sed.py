"""Reproduce the TIC 382044802 optical/IR photosphere and held-out WISE check."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/candidate_382044802_sed'
OUT = ROOT / 'results/compact_pilot_20261207/tic382044802/sed'
BANDS = ['B', 'V', 'G', 'BP', 'RP', 'J', 'H', 'Ks', 'W1', 'W2', 'W3', 'W4']
RA, DEC = 79.35052259248339, -56.55281937425922
PARALLAX = 4.2591699431076995


def extinction(wave):
    """CCM89 Rv=3.1 optical/NIR; continue the NIR power law beyond 3.3 um."""
    # Only wavelengths >= 0.303 micron are used by these filters.
    x = np.minimum(1e4 / np.asarray(wave), 3.3)
    y = x - 1.82
    a = np.polyval([.32999, -.77530, .01979, .72085, -.02427, -.50447, .17699, 1], y)
    b = np.polyval([-2.09002, 5.30260, -.62251, -5.38434, 1.07233, 2.28305, 1.41338, 0], y)
    return np.where(x < 1.1, (.574 - .527 / 3.1) * x**1.61, a + b / 3.1)


def load_photometry():
    tic = json.loads((ROOT / 'data/raw/mast/tic_4763604543604790272.json').read_text())
    tic = next(r for r in tic['data'] if str(r['ID']) == '382044802')
    gaia = parse_single_table(RAW / 'gaia_dr3.xml').to_table()[0]
    assert int(gaia['Source']) == 4763604543604790272
    twomass = next(r for r in csv.DictReader((RAW / 'twomass.csv').open())
                   if r['designation'] == '05172408-5633108')
    wise_rows = list(csv.DictReader((RAW / 'allwise.csv').open()))
    wise = next(r for r in wise_rows if r['designation'] == 'J051724.10-563310.3')
    rows = []
    for band in BANDS:
        if band in ['B', 'V']:
            mag, err = tic[band + 'mag'], tic['e_' + band + 'mag']
            source, quality = 'TIC v8 / transformed Tycho-2', 'Transformation systematic included in 2% floor'
        elif band in ['G', 'BP', 'RP']:
            key = {'G': 'G', 'BP': 'BP', 'RP': 'RP'}[band]
            mag = float(gaia[key + 'mag'])
            err = 2.5 / np.log(10) * float(gaia['e_F' + key]) / float(gaia['F' + key])
            source, quality = 'Gaia DR3 I/355', 'Published DR3 bandpass; 2% calibration/model floor'
        elif band in ['J', 'H', 'Ks']:
            key = {'J': 'j', 'H': 'h', 'Ks': 'k'}[band]
            mag, err = float(twomass[key + '_m']), float(twomass[key + '_msigcom'])
            source, quality = '2MASS PSC', 'AAA / combined magnitude uncertainty'
        else:
            key = band.lower()
            mag, err = float(wise[key + 'mpro']), float(wise[key + 'sigmpro'])
            source = 'AllWISE'
            quality = f"ph_qual={wise['ph_qual']}; cc_flags={wise['cc_flags']}; ext_flg={wise['ext_flg']}; {key}sat={wise[key+'sat']}"
        tab = parse_single_table(RAW / f'filter_{band}.xml')
        meta = {p.name: p.value for p in tab.params}
        zp = float(meta['ZeroPoint'])
        flux = zp * 10**(-.4 * mag)
        rows.append(dict(band=band, magnitude=float(mag), magnitude_error=float(err),
                         flux_jy=flux, error_jy=flux * np.log(10) / 2.5 * err,
                         zero_point_jy=zp, wavelength_um=float(meta['WavelengthEff']) / 1e4,
                         fit_used=band not in ['W1', 'W2', 'W3', 'W4'], source=source, quality=quality))
    neighbors = []
    target = SkyCoord(RA*u.deg, DEC*u.deg)
    for r in wise_rows:
        sep = target.separation(SkyCoord(float(r['ra'])*u.deg, float(r['dec'])*u.deg)).arcsec
        neighbors.append(dict(designation=r['designation'], separation_arcsec=sep,
                              W1=r['w1mpro'], W3=r['w3mpro'], W4=r['w4mpro'], ph_qual=r['ph_qual']))
    neighbors.sort(key=lambda r: r['separation_arcsec'])
    return rows, tic, wise, twomass, neighbors


class Photosphere:
    def __init__(self):
        temps = np.arange(6000, 7251, 250)
        gravities = np.arange(3.5, 4.51, .5)
        spectra = []
        for metal in ['ckm05', 'ckp00']:
            group = []
            for temp in temps:
                t = fits.getdata(RAW / f'{metal}_{temp}.fits', 1)
                self.wave = np.asarray(t['WAVELENGTH'], float)
                group.append([np.asarray(t[f'g{round(g*10):02d}'], float) for g in gravities])
            spectra.append(group)
        self.interpolator = RegularGridInterpolator(([-.5, 0.], temps, gravities), np.asarray(spectra))
        vega = fits.getdata(RAW / 'alpha_lyr_stis_011.fits', 1)
        self.filters = []
        for band in BANDS:
            table = parse_single_table(RAW / f'filter_{band}.xml')
            meta = {p.name: p.value for p in table.params}
            f = table.to_table()
            fw = np.asarray(f['Wavelength'], float)
            ft = np.asarray(f['Transmission'], float)
            lo, hi = min(fw), max(fw)
            # Integrate on the union of filter and atmosphere knots.
            grid = np.unique(np.r_[fw, self.wave[(self.wave > lo) & (self.wave < hi)]])
            weight = np.interp(grid, fw, ft) * grid**int(meta['DetectorType'])
            reference = np.trapezoid(np.interp(grid, vega['WAVELENGTH'], vega['FLUX']) * weight, grid)
            self.filters.append((grid, weight, reference, float(meta['ZeroPoint'])))

    def spectrum(self, params, logg=4.1398, mh=-.0445):
        log_scale, temp_kK, av = params
        flux = self.interpolator([[mh, temp_kK*1000, logg]])[0]
        return flux * 10**log_scale * 10**(-.4 * av * extinction(self.wave))

    def interpolate_spectrum(self, wave, flux):
        # CK04 jumps from 10 to 20 micron. Linear FLAM interpolation there
        # overpredicts W3/W4; a log-log continuum preserves the RJ-like slope.
        linear = np.interp(wave, self.wave, flux)
        ir = self.wave >= 99800
        log_ir = np.exp(np.interp(np.log(wave), np.log(self.wave[ir]), np.log(flux[ir])))
        return np.where(wave >= 99800, log_ir, linear)

    def predict(self, params, logg=4.1398, mh=-.0445):
        flux = self.spectrum(params, logg, mh)
        return np.array([zp * np.trapezoid(self.interpolate_spectrum(w, flux) * response, w) / reference
                         for w, response, reference, zp in self.filters])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tic, wise, twomass, neighbors = load_photometry()
    model = Photosphere()
    obs = np.array([r['flux_jy'] for r in rows])
    err = np.array([r['error_jy'] for r in rows])
    used = np.array([r['fit_used'] for r in rows])
    def fit(logg=4.1398, mh=-.0445, floor=.02, nir_only=False):
        mask = np.array([r['band'] in ['J', 'H', 'Ks'] for r in rows]) if nir_only else used
        sigma = np.hypot(err, floor * obs)
        def residual(p):
            # TIC spectroscopic temperature; Schlegel E(B-V) is only a weak dust guide.
            return np.r_[(model.predict(p, logg, mh)[mask] - obs[mask]) / sigma[mask],
                         (p[1]*1000-6558.4)/113.934, (p[2]-.047337)/.031]
        result = least_squares(residual, [-19.65, 6.56, .047],
                               bounds=([-22, 6., 0.], [-18, 7.25, .3]), x_scale='jac')
        covariance = np.linalg.inv(result.jac.T @ result.jac)
        return result, covariance, sigma, mask
    result, covariance, sigma, mask = fit()
    pred = model.predict(result.x)
    steps = np.array([1e-5, 1e-5, 1e-5])
    jac = np.column_stack([(model.predict(result.x + np.eye(3)[i]*s) -
                           model.predict(result.x - np.eye(3)[i]*s))/(2*s) for i, s in enumerate(steps)])
    pred_err = np.sqrt(np.einsum('ij,jk,ik->i', jac, covariance, jac) + (.02*pred)**2)
    for i, row in enumerate(rows):
        row.update(photosphere_jy=pred[i], photosphere_error_jy=pred_err[i],
                   observed_over_photosphere=obs[i]/pred[i],
                   excess_sigma=(obs[i]-pred[i])/np.hypot(err[i], pred_err[i]))
    scenarios = []
    for label, kwargs in [('TIC_metallicity', {'mh': -.29}), ('metal_poor', {'mh': -.5}),
                           ('lower_gravity', {'logg': 4.}), ('higher_gravity', {'logg': 4.5}),
                           ('3pct_floor', {'floor': .03}), ('NIR_normalization', {'nir_only': True})]:
        r, _, _, _ = fit(**kwargs)
        pr = model.predict(r.x, kwargs.get('logg', 4.1398), kwargs.get('mh', -.0445))
        scenarios.append(dict(name=label, parameters=r.x.tolist(),
                              W3_ratio=obs[-2]/pr[-2], W4_ratio=obs[-1]/pr[-1],
                              W4_measurement_only_sigma=(obs[-1]-pr[-1])/err[-1]))
    radius = np.sqrt(10**result.x[0]) * (1000/PARALLAX) * 3.085677581491367e18 / 6.957e10
    summary = dict(target='TIC 382044802', gaia_source_id='4763604543604790272',
        method='CK04 surface atmosphere / CALSPEC Vega / SVO band-integrated synthetic photometry',
        normalization='(R/d)^2; no extra pi factor', fitted_bands=[b for b, ok in zip(BANDS, used) if ok],
        held_out_bands=BANDS[-4:], parameter_names=['log10_R_over_d_squared', 'Teff_kK', 'Av_mag'],
        parameters=result.x.tolist(), linearized_parameter_covariance=covariance.tolist(),
        teff_K=result.x[1]*1000, Av_mag=result.x[2], radius_solar=radius,
        parallax_mas=PARALLAX, fixed_logg=4.1398, fixed_metallicity=-.0445,
        photometric_chi2=float(np.sum(((pred[used]-obs[used])/sigma[used])**2)),
        photometric_points=int(used.sum()), fitted_parameters=3, prior_penalty=float(np.sum(result.fun[-2:]**2)),
        optimizer_success=bool(result.success),
        ir_results=rows[-4:], sensitivities=scenarios, allwise_match=wise, twomass_match=twomass,
        nearest_allwise_sources=neighbors[:6],
        tic_temperature_prior={'teff_K':6558.4,'sigma_K':113.934,'provenance':'TIC spectroscopic entry'},
        dust_guide={'Av_mag':.047337,'sigma_mag':.031,'caveat':'Schlegel total-column map, not a measured stellar Av'},
        gaia_dr3_optical_source='I/355/gaiadr3 via VizieR Harvard; ESA sync endpoint timed out',
        uv='No GALEX AIS catalogue match within 30 arcsec; coverage and sensitivity not established, no UV upper limit',
        limitations=[
            'Single-star photosphere check, not a compact-companion fit or a WD/NS classification.',
            '2% model/calibration floor; prediction error combines linearized fit covariance and 2% IR floor.',
            'Formal covariance is local and is not a sampled posterior; band calibration correlations are not modeled.',
            'CALSPEC Vega is assigned zero magnitude in all filters; percent-level zero-point differences enter the floor.',
            'CK04 infrared flux is interpolated in log wavelength/log flux beyond 9.98 um across its sparse 10-to-20 um grid.',
            'CCM89 Rv=3.1 with a near-IR power-law continuation beyond 3.3 um; extinction is small.',
            'WISE photometry is held out. W1 has 1% saturated pixels and a large reported error; W4 is a S/N 6.3 detection.',
            'Catalogue quality flags and resolved neighbors do not exclude unresolved blends or W4 background structure.'])
    summary['conclusion'] = 'No >=3 sigma W3/W4 excess in this photosphere check; W4 is a marginal positive residual.' if max(r['excess_sigma'] for r in rows[-2:]) < 3 else 'Inspect WISE residuals and model adequacy before interpreting an excess.'
    with (OUT/'photometry.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    inputs = sorted([p for p in RAW.iterdir() if p.suffix in ['.xml','.fits','.csv','.json']])
    inputs += [Path(__file__), ROOT/'data/raw/mast/tic_4763604543604790272.json']
    (OUT/'inputs.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in inputs},indent=2)+'\n')
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={'height_ratios':[3,1]})
    wavelength = np.array([r['wavelength_um'] for r in rows])
    continuous = model.spectrum(result.x)*model.wave**2/2.99792458e18*1e23
    axes[0].loglog(model.wave/1e4, continuous, color='0.45', lw=1, label='CK04 photosphere')
    for select, color, label in [(used,'#2474a5','Optical + 2MASS (fit)'), (~used,'#d46b24','WISE (held out)')]:
        axes[0].errorbar(wavelength[select], obs[select], err[select], fmt='o', color=color, ms=5, label=label)
        axes[1].errorbar(wavelength[select], obs[select]/pred[select], err[select]/pred[select], fmt='o', color=color, ms=5)
    axes[0].plot(wavelength, pred, 's', mfc='none', mec='black', ms=6, label='Band-integrated prediction')
    axes[1].fill_between(np.sort(wavelength), (1-pred_err/pred)[np.argsort(wavelength)],
                         (1+pred_err/pred)[np.argsort(wavelength)], color='0.85')
    for i in [5,6,7,8,9,10,11]: axes[0].annotate(BANDS[i], (wavelength[i],obs[i]),xytext=(0,9),textcoords='offset points',ha='center',fontsize=8)
    axes[0].set(ylabel='Flux density (Jy)', title='TIC 382044802: photosphere and infrared residuals', ylim=(.0015,.6),xlim=(.36,30))
    axes[0].legend(fontsize=8,loc='lower left')
    axes[1].axhline(1,color='0.4',lw=1);axes[1].set(xlabel='Wavelength (micron)',ylabel='Observed/model',ylim=(.65,1.9))
    axes[1].text(.03,.83,f"W3: {rows[-2]['excess_sigma']:+.2f} sigma; W4: {rows[-1]['excess_sigma']:+.2f} sigma",transform=axes[1].transAxes,fontsize=9)
    for ax in axes: ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(OUT/'sed.pdf');fig.savefig(OUT/'sed.png',dpi=180);plt.close(fig)
    print(json.dumps({k:summary[k] for k in ['teff_K','Av_mag','radius_solar','photometric_chi2','prior_penalty','conclusion']},indent=2))
    print(json.dumps([{k:r[k] for k in ['band','flux_jy','photosphere_jy','observed_over_photosphere','excess_sigma']} for r in rows[-4:]],indent=2))


if __name__ == '__main__':
    main()
