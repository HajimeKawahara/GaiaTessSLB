"""Add an observed 2MASS J image to the saved per-pulse centroid figure."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import AsinhStretch, ImageNormalize
from astropy.wcs import WCS
from matplotlib.patches import Rectangle
from scipy.ndimage import map_coordinates

from archive import ROOT, RAW, http
from inspect_382044802_event_centroids import OUT, plot, sector_styles

FOLDER = RAW/'tic382044802_2mass'
TESS_PIXEL_ARCSEC = 21.


def prepare_image():
    receipt = json.loads((FOLDER/'retrieval.json').read_text())
    gaia_path = ROOT/'results/compact_pilot_20261207/gaia_parameters.csv'
    gaia = next(r for r in csv.DictReader(gaia_path.open()) if r['source_id'] == '4763604543604790272')
    dates = [datetime.strptime(r['metadata']['ut_date']+' '+r['metadata']['ut'],
                               '%y%m%d %H:%M:%S.%f').isoformat() for r in receipt['records']]
    observed = Time(float(np.mean(Time(dates, scale='utc').jd)), format='jd', scale='utc')
    years = observed.jyear-float(gaia['ref_epoch'])
    ra, dec = float(gaia['ra']), float(gaia['dec'])
    origin = SkyCoord((ra+float(gaia['pmra'])*years/(3.6e6*np.cos(np.deg2rad(dec))))*u.deg,
                      (dec+float(gaia['pmdec'])*years/3.6e6)*u.deg)
    # One-arcsecond sky grid, north up and east right, matching the centroid axes.
    grid = np.arange(-169.5, 170., 1.)
    east, north = np.meshgrid(grid, grid)
    sky = origin.spherical_offsets_by(east*u.arcsec, north*u.arcsec)
    images = []
    zeropoint = float(np.mean([float(r['metadata']['magzp']) for r in receipt['records']]))
    scales, roundtrips = [], []
    for record in receipt['records']:
        path = ROOT/record['path']
        if not path.exists():
            status = http(record['url'], path)
            if status['http_status'] != '200' or status['curl_exit']:
                raise RuntimeError(status)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
        with fits.open(path) as hdus:
            header = hdus[0].header
            assert header['FILTER'].strip().lower() == 'j'
            values = (hdus[0].data.astype(float)-header['SKYVAL'])*10**(.4*(zeropoint-header['MAGZP']))
            wcs = WCS(header)
            x, y = wcs.world_to_pixel(sky)
            images.append(map_coordinates(values, [y, x], order=1, mode='constant', cval=np.nan))
            scales.append([float(v.to_value(u.arcsec)) for v in wcs.proj_plane_pixel_scales()])
            restored = wcs.pixel_to_world(x[::30, ::30], y[::30, ::30])
            roundtrips.append(float(np.max(restored.separation(sky[::30, ::30]).arcsec)))
    stack = np.asarray(images)
    coverage = np.isfinite(stack).sum(axis=0)
    mosaic = np.divide(np.nansum(stack, axis=0), coverage,
                       out=np.full(east.shape, np.nan), where=coverage > 0)
    return mosaic, coverage, dict(dataset=receipt['dataset'], dataset_doi=receipt['dataset_doi'],
        acquisition_date_utc=observed.isot, image_paths=[r['path'] for r in receipt['records']],
        input_sha256={r['path']:r['sha256'] for r in receipt['records']},
        catalogue_path=str(gaia_path.relative_to(ROOT)),
        catalogue_sha256=hashlib.sha256(gaia_path.read_bytes()).hexdigest(),
        catalogue_ref_epoch=float(gaia['ref_epoch']), pmra_mas_year=float(gaia['pmra']), pmdec_mas_year=float(gaia['pmdec']),
        image_center_ra_deg=origin.ra.deg, image_center_dec_deg=origin.dec.deg,
        grid_pixel_arcsec=1., native_pixel_arcsec=scales,
        maximum_wcs_roundtrip_error_arcsec=max(roundtrips),
        image_extent_arcsec=[-170.,170.,-170.,170.],
        processing='Subtract each Atlas SKYVAL, match MAGZP, bilinearly reproject to a 1 arcsec sky grid and average covered pixels. Asinh display stretch only; no source fitting or synthetic stars.',
        orientation='North up; east right, matching the centroid panels.',
        tess_pixel_arcsec=TESS_PIXEL_ARCSEC,
        tess_scale_reference='https://heasarc.gsfc.nasa.gov/docs/tess/telescope_information.html')


def main():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob('primary_*.json'))]
    mosaic, coverage, metadata = prepare_image()
    coordinate = np.arange(-169.5, 170., 1.)

    def panel(ax, limit):
        inside = (abs(coordinate[:,None]) <= limit) & (abs(coordinate[None,:]) <= limit)
        assert np.all(coverage[inside] > 0), 'Missing image coverage in displayed field'
        values = mosaic[inside]
        norm = ImageNormalize(vmin=-1., vmax=float(np.percentile(values, 99.9)), stretch=AsinhStretch(.02))
        ax.imshow(mosaic, origin='lower', extent=metadata['image_extent_arcsec'],
                  cmap='gray_r', norm=norm, interpolation='nearest', rasterized=True)
        ax.scatter(0, 0, marker='+', s=100, linewidth=1.3, color='#D55E00')
        ax.add_patch(Rectangle((-35,-35), 70, 70, fill=False, linestyle='--',
                               linewidth=1.1, edgecolor='#0072B2'))
        start, height = -limit+18., -limit+22.
        ax.plot([start,start+TESS_PIXEL_ARCSEC],[height,height],color='black',linewidth=2.)
        ax.plot([start,start],[height-3,height+3],color='black',linewidth=1.2)
        ax.plot([start+TESS_PIXEL_ARCSEC]*2,[height-3,height+3],color='black',linewidth=1.2)
        ax.text(start,height+9,'1 TESS pixel (~21 arcsec)',fontsize=10,ha='left',va='bottom')
        ax.set(xlim=(-limit,limit),ylim=(-limit,limit),aspect='equal',
               title='2MASS J (1999-11-09)',xlabel='East offset (arcsec)',ylabel='North offset (arcsec)')
        metadata.update(display_half_width_arcsec=float(limit),
                        central_box_width_arcsec=70., displayed_coverage_fraction=1.,
                        display_vmin=float(norm.vmin),display_vmax=float(norm.vmax),asinh_a=.02)
        # The brightest nearby pixel should correspond to the target, without
        # moving the image to force that agreement.
        central=(abs(coordinate[:,None])<5)&(abs(coordinate[None,:])<5)
        y,x=np.unravel_index(np.nanargmax(np.where(central,mosaic,np.nan)),mosaic.shape)
        metadata['brightest_core_pixel_offset_arcsec']=[float(coordinate[x]),float(coordinate[y])]
        assert np.hypot(coordinate[x],coordinate[y]) < 2.

    plot(rows, sky_panel=panel)
    metadata['sector_styles']=sector_styles({r['sector'] for r in rows})
    metadata['symbol_encoding']='Eight colors combined with up/down triangles, squares and circles; the same sector style is used for large observed symbols and small faint injections. No figure-level title or explanatory subtitle.'
    metadata['centroid_analysis_commit']='401c670a6aa2e684e14a7222b0eb7aee3e4232da'
    metadata['centroid_records_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob('primary_*.json'))}
    metadata['plot_code_sha256']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                                 ['plot_382044802_pixel_field.py','inspect_382044802_event_centroids.py']}
    (OUT/'sky_context.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:metadata[k] for k in ['acquisition_date_utc','display_half_width_arcsec','displayed_coverage_fraction',
                     'tess_pixel_arcsec','brightest_core_pixel_offset_arcsec','maximum_wcs_roundtrip_error_arcsec']},indent=2))


if __name__ == '__main__':
    main()
