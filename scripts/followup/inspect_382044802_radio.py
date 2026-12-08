"""Audit radio catalogues and RACS HiPS images at TIC 382044802."""
from pathlib import Path
import hashlib
import json
import numpy as np
from astropy.coordinates import SkyCoord, BarycentricMeanEcliptic
from astropy.io import fits
from astropy.io.votable import parse
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
import astropy.units as u
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/raw/candidate_382044802_radio'
OUT = ROOT / 'results/compact_pilot_20261207/tic382044802/radio'
RA, DEC = 79.35052259248339, -56.55281937425922
TARGET = SkyCoord(RA*u.deg, DEC*u.deg)


def catalogues():
    results, coordinates = [], []
    for name in ['racs_low', 'racs_mid', 'sumss', 'pulsars']:
        votable = parse(RAW / f'{name}.xml')
        assert not any(i.name == 'QUERY_STATUS' and i.value == 'ERROR'
                       for r in votable.resources for i in r.infos)
        for table in votable.iter_tables():
            a = table.to_table()
            separations = np.asarray(a['_r'], float)
            nearest = None
            if len(a):
                row = a[int(np.argmin(separations))]
                nearest = {k:str(row[k]) for k in a.colnames}
                # RACS positions are decimal degrees. SUMSS has no nearby rows.
                if name.startswith('racs'):
                    coordinates.extend(zip(np.asarray(a['RAJ2000'], float), np.asarray(a['DEJ2000'], float)))
            results.append(dict(catalogue=name, table=table.ID, rows_within_300_arcsec=len(a),
                                matches_within_10_arcsec=int(np.sum(separations <= 10)), nearest=nearest))
    return results, coordinates


def pulsars():
    text = (RAW / 'psrcat.db').read_text()
    positions, skipped = [], []
    entries = [part for part in text.split('@') if 'PSRJ ' in part or 'PSRB ' in part]
    for part in entries:
        row = {line.split()[0]:line.split()[1] for line in part.splitlines()
               if len(line.split()) >= 2 and not line.lstrip().startswith('#')}
        name = row.get('PSRJ', row.get('PSRB'))
        try:
            if 'RAJ' in row and 'DECJ' in row:
                c = SkyCoord(row['RAJ'], row['DECJ'], unit=(u.hourangle,u.deg))
            else:
                c = SkyCoord(lon=float(row['ELONG'])*u.deg, lat=float(row['ELAT'])*u.deg,
                             frame=BarycentricMeanEcliptic(equinox='J2000')).icrs
            positions.append(dict(name=name, separation_arcsec=float(TARGET.separation(c).arcsec),
                                  ra_deg=float(c.ra.deg), dec_deg=float(c.dec.deg)))
        except (KeyError, ValueError) as error:
            skipped.append(dict(name=name, error=str(error)))
    positions.sort(key=lambda r:r['separation_arcsec'])
    return dict(version=text.splitlines()[0], total_entries=len(entries), usable_positions=len(positions),
                skipped=skipped, nearest=positions[:5],
                matches_within_300_arcsec=[r for r in positions if r['separation_arcsec'] <= 300],
                caveat='Positions at catalogue epochs; no pulsation time-series search or flux upper limit.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cats, neighbors = catalogues()
    psrs = pulsars()
    fig, axes = plt.subplots(1, 2, figsize=(10,4.6))
    measurements = []
    for ax, band, freq, epoch in zip(axes,['low','mid'],[887.5,1367.5],[2019.5,2021.5]):
        with fits.open(RAW/f'racs_{band}.fits') as h:
            data = h[0].data.astype(float); wcs = WCS(h[0].header)
            bunit = h[0].header.get('BUNIT')
        ra = RA + 20.22981041206687*(epoch-2017.5)/3.6e6/np.cos(np.deg2rad(DEC))
        dec = DEC + 32.13310946169251*(epoch-2017.5)/3.6e6
        x, y = wcs.world_to_pixel_values(ra,dec)
        yy, xx = np.indices(data.shape)
        scale = abs(wcs.wcs.cdelt[0])*3600
        radius = np.hypot(xx-x,yy-y)*scale
        clean = (radius > 60) & (radius < 300) & np.isfinite(data)
        for nr, nd in neighbors:
            nx, ny = wcs.world_to_pixel_values(nr,nd)
            clean &= np.hypot(xx-nx,yy-ny)*scale > 50
        mean, median, std = sigma_clipped_stats(data[clean], sigma=3, maxiters=5)
        center = float(map_coordinates(data,[[y],[x]],order=1)[0])
        snr = (center-median)/std
        peak_y, peak_x = np.unravel_index(np.argmax(np.where(radius < 10, data, -np.inf)), data.shape)
        peak_ra, peak_dec = wcs.pixel_to_world_values(peak_x, peak_y)
        annuli = []
        for lo, hi in [(45,180),(90,300)]:
            m = (radius > lo)&(radius < hi)&np.isfinite(data)
            for nr, nd in neighbors:
                nx,ny=wcs.world_to_pixel_values(nr,nd);m &= np.hypot(xx-nx,yy-ny)*scale > 50
            _, med, noise = sigma_clipped_stats(data[m],sigma=3,maxiters=5)
            annuli.append(dict(inner_arcsec=lo,outer_arcsec=hi,center_snr=(center-med)/noise,rms_native=float(noise)))
        measurements.append(dict(band='RACS-'+band,frequency_MHz=freq,epoch_year_approximate=epoch,
            center_value_native=center,background_native=float(median),rms_native=float(std),
            center_snr=float(snr),max_pixel_snr_within_10_arcsec=float(np.max((data[radius<10]-median)/std)),
            peak_within_10_arcsec=dict(ra_deg=float(peak_ra),dec_deg=float(peak_dec),
                west_arcsec=float((peak_x-x)*scale),north_arcsec=float((peak_y-y)*scale),
                separation_arcsec=float(radius[peak_y,peak_x])),
            finite_fraction=float(np.mean(np.isfinite(data))),background_pixels=int(clean.sum()),
            annulus_sensitivity=annuli,BUNIT=bunit,calibrated_flux_limit_mJy=None,
            caveat='HiPS resampling correlates pixels. BUNIT/beam are absent; native pixel values are not promoted to a calibrated flux-density upper limit.'))
        extent=[(0-x)*scale,(data.shape[1]-x)*scale,(0-y)*scale,(data.shape[0]-y)*scale]
        im=ax.imshow((data-median)/std,origin='lower',extent=extent,vmin=-3,vmax=6,cmap='gray_r')
        ax.plot(0,0,'+',color='#d15d20',ms=15,mew=1.5)
        ax.add_patch(plt.Circle((0,0),10,fill=False,color='#d15d20',lw=.8))
        ax.set(xlim=(-180,180),ylim=(-180,180),xlabel='West offset (arcsec)',ylabel='North offset (arcsec)',
               title=f'RACS-{band}: {freq:g} MHz\nTarget pixel: {snr:+.2f} local RMS')
        ax.grid(alpha=.15)
    fig.subplots_adjust(wspace=.28)
    for m, other in zip(measurements, measurements[::-1]):
        peak=m['peak_within_10_arcsec']
        band=other['band'].split('-')[-1]
        with fits.open(RAW/f'racs_{band}.fits') as h:
            ox,oy=WCS(h[0].header).world_to_pixel_values(peak['ra_deg'],peak['dec_deg'])
            value=float(map_coordinates(h[0].data.astype(float),[[oy],[ox]],order=1)[0])
        peak['other_band_snr']=(value-other['background_native'])/other['rms_native']
    fig.colorbar(im,ax=axes,shrink=.8,label='(Image - local background) / local RMS',pad=.03)
    fig.suptitle('TIC 382044802: radio continuum images',y=1.01)
    fig.savefig(OUT/'radio_images.pdf',bbox_inches='tight');fig.savefig(OUT/'radio_images.png',dpi=180,bbox_inches='tight');plt.close(fig)
    summary=dict(target='TIC 382044802',gaia_source_id='4763604543604790272',
        match_radius_arcsec=10,search_radius_arcsec=300,catalogues=cats,atnf=psrs,images=measurements,
        conclusion='No positional radio-continuum counterpart or catalogued pulsar identified; no significant positive signal at the target in the two inspected RACS HiPS maps.',
        weak_nearby_feature='A 3.36 local-RMS pixel occurs about 8.5 arcsec from the star in RACS-mid. It is not a catalogue detection or a secure positional counterpart; inspect its cross-band value in the image measurements.',
        scope='RACS-low1, RACS-mid1, SUMSS and the downloaded ATNF catalogue. Not an exhaustive all-epoch radio search.',
        ns_interpretation='Non-detection does not exclude an NS companion: beaming, radio-quiet states, absorption, intermittency and finite continuum sensitivity remain possible. No radio pulsation search was performed.',
        not_covered=['NVSS and VLASS do not cover this declination.'],
        reproduction='Run .venv/bin/python inspect_382044802_radio.py with saved inputs.')
    assert all(r['matches_within_10_arcsec']==0 for r in cats)
    assert not psrs['matches_within_300_arcsec']
    assert all(r['center_snr'] < 3 for r in measurements)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    files=[p for p in RAW.iterdir() if p.suffix in ['.xml','.fits','.json','.db','.properties']]+[Path(__file__)]
    (OUT/'inputs.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in sorted(files)},indent=2)+'\n')
    print(json.dumps(dict(atnf_version=psrs['version'],pulsars=psrs['total_entries'],usable=psrs['usable_positions'],
                         skipped=psrs['skipped'],nearest=psrs['nearest'][:1],images=measurements),indent=2))


if __name__ == '__main__':
    main()
