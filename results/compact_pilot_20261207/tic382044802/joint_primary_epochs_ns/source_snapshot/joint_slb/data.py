"""Cached TESS, Gaia epoch-RV and orbital-summary inputs for TIC 272090787.

Flux is fractional (zero out of event). No baseline subtraction or in-event
clipping is performed. Gaia is an approximate catalogue-summary likelihood,
not an epoch-astrometry likelihood. See ``input_manifest.json`` for exclusions.
"""
from functools import lru_cache
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from astropy.io import fits
from astropy.time import Time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/full_sample/candidate_272090787'
SOURCE_ID = '5213080743808714112'
GAIA_REFERENCE_JD_TCB = 2457936.875
GAIA_DOC = ('https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/'
            'chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_two_body_orbit.html')
CAMPBELL_ORDER = ['parallax', 'semi_major_axis', 'inclination', 'pos_ascending_node',
                  'eccentricity', 'arg_periastron', 'period', 't_periastron']
GAIA_ORDER = ['parallax_mas', 'a0_mas', 'inclination_rad', 'node_rad',
              'h', 'k', 'period_days', 'lambda_ref_rad']


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sigma(y):
    y = np.asarray(y)
    return float(1.4826 * np.median(np.abs(y - np.median(y))))


def gaia_transform(x):
    """Campbell (degrees, days TCB) to nonsingular eccentricity/phase coordinates.

    The reference time is converted separately to TDB. The TCB-to-TDB rate is
    applied to the period; ratios t_periastron / period remain unchanged.
    """
    plx, a0, inc, node, ecc, omega, period, tp = np.asarray(x)
    w = np.deg2rad(omega)
    rate = 1 - 1.550519768e-8  # IAU L_B, TDB = (1-L_B) TCB + constant.
    return np.array([plx, a0, np.deg2rad(inc), np.deg2rad(node),
                     ecc*np.cos(w), ecc*np.sin(w), period*rate,
                     w - 2*np.pi*tp/period])


def gaia_transform_jacobian(x):
    """Analytic Jacobian, retaining the near-perfect omega/t_periastron correlation."""
    _, _, _, _, e, omega, p, tp = x
    w = np.deg2rad(omega); d = np.pi/180
    j = np.zeros((8, 8))
    j[0,0] = j[1,1] = 1
    j[2,2] = j[3,3] = d
    j[4,4] = np.cos(w); j[4,5] = -e*np.sin(w)*d
    j[5,4] = np.sin(w); j[5,5] = e*np.cos(w)*d
    j[6,6] = 1-1.550519768e-8
    j[7,5] = d; j[7,6] = 2*np.pi*tp/p**2; j[7,7] = -2*np.pi/p
    return j


@lru_cache(maxsize=1)
def load_gaia():
    path = ROOT/'data/raw/full_main_assembled.csv'
    with path.open() as f:
        row = next(r for r in csv.DictReader(f) if r['source_id'] == SOURCE_ID)
    if row['solution_type'] != 'Orbital':
        raise ValueError('Independent epoch-RV combination requires an astrometry-only Orbital solution.')
    full_order = ['ra', 'dec', 'parallax', 'pmra', 'pmdec', 'semi_major_axis',
                  'arg_periastron', 'pos_ascending_node', 'inclination',
                  'eccentricity', 'period', 't_periastron']
    corr = np.eye(len(full_order))
    values = np.fromstring(row['correlations'].strip('()'), sep=',')
    if values.size != 66 or not np.isfinite(values).all():
        raise ValueError('Missing Gaia correlations; independent-error substitution is forbidden.')
    q = 0
    for col in range(1, len(full_order)):
        for r in range(col):
            corr[r,col] = corr[col,r] = values[q]; q += 1
    ix = [full_order.index(k) for k in CAMPBELL_ORDER]
    mean = np.array([float(row[k]) for k in CAMPBELL_ORDER])
    error = np.array([float(row[k+'_error']) for k in CAMPBELL_ORDER])
    cov = corr[np.ix_(ix, ix)] * error[:,None] * error[None,:]
    np.linalg.cholesky(cov)
    jac = gaia_transform_jacobian(mean)
    transformed_cov = jac @ cov @ jac.T
    chol = np.linalg.cholesky(transformed_cov)
    ref = float(Time(GAIA_REFERENCE_JD_TCB, format='jd', scale='tcb').tdb.jd - 2457000)
    return dict(mean=gaia_transform(mean), cov=transformed_cov, cholesky=chol,
                order=GAIA_ORDER, solution_type=row['solution_type'],
                reference_btjd=ref, reference_jd_tcb=GAIA_REFERENCE_JD_TCB,
                parallax_bias_mas=float(row['tentative_parallax_bias']),
                campbell_mean=mean, campbell_cov=cov, campbell_order=CAMPBELL_ORDER,
                source_id=SOURCE_ID, doc=GAIA_DOC, path=str(path.relative_to(ROOT)),
                sha256=_hash(path),
                convention='Photocentre orbit; for beta_G < mass fraction B it follows the primary. Node ambiguity maps (node,h,k,lambda) to (node+pi,-h,-k,lambda+pi).',
                caveat='First-order Gaussian transformation of the full Campbell covariance; not a calibrated posterior at low eccentricity. No RA/Dec/proper-motion constraints are imposed, so their covariance submatrix is marginalized. The loader supplies the central parallax-bias estimate; the likelihood is responsible for its nuisance parameter and uncertainty.')


def _native(row):
    """Read one already-selected product without reusing SAP and PDCSAP as data."""
    path = ROOT / row['path']
    with fits.open(path) as hdus:
        table = hdus[1].data; header = hdus[1].header
        names = table.columns.names
        column = 'PDCSAP_FLUX' if 'PDCSAP_FLUX' in names else ('SYS_RM_FLUX' if 'SYS_RM_FLUX' in names else 'FLUX')
        good = np.isfinite(table['TIME']) & np.isfinite(table[column]) & (table[column] > 0)
        if 'QUALITY' in names:
            good &= table['QUALITY'] == 0
        t = np.asarray(table['TIME'][good], dtype=float)
        normalization = float(np.median(table[column][good]))
        flux = np.asarray(table[column][good], dtype=float)/normalization-1
        error_column = column+'_ERR'
        if error_column in names:
            error = np.asarray(table[error_column][good], dtype=float)/normalization
        else:
            # DET_FLUX_ERR is not the uncertainty of QLP SYS_RM_FLUX.
            error = np.full(t.size, np.nan)
        cadence = float(header.get('TIMEDEL', np.median(np.diff(t))))
        if not np.isfinite(cadence) or cadence <= 0:
            cadence = float(np.median(np.diff(t)))
        timesys = header.get('TIMESYS', 'TDB assumed from TESS product convention')
        if header.get('TIMESYS', 'TDB') != 'TDB' or header.get('BJDREFI', 2457000) != 2457000:
            raise ValueError('Unexpected TESS time convention')
        metadata = dict(column=column, error_column=error_column if error_column in names else None,
                        normalization=normalization, crowdsap=header.get('CROWDSAP'),
                        timesys=timesys, dilution_note='PDCSAP crowding correction already applied; do not multiply by CROWDSAP again.' if column == 'PDCSAP_FLUX' else 'Dilution/attenuation not calibrated for this product.')
    order = np.argsort(t)
    return t[order], flux[order], error[order], cadence, metadata


def _bin(t, f, err, cadence, minutes):
    if minutes is None or cadence >= minutes/1440 * .99:
        return t, f, err, np.full(t.size,cadence), np.ones(t.size,dtype=int)
    keys = np.floor((t-t[0])/(minutes/1440)).astype(int)
    ts, fs, es, exposures, counts = [], [], [], [], []
    for key in np.unique(keys):
        ix = keys == key
        tt = t[ix]; n = int(ix.sum())
        if n < max(1, int(.6*minutes/1440/cadence)):
            continue
        if n > 1 and np.diff(tt).max() > 1.6*cadence:
            continue
        ts.append(tt.mean()); fs.append(f[ix].mean())
        es.append(np.sqrt(np.sum(err[ix]**2))/n)
        exposures.append(tt[-1]-tt[0]+cadence); counts.append(n)
    return tuple(np.asarray(x) for x in [ts,fs,es,exposures,counts])


def load_data(include_other=False, bin_minutes=10., window_days=1., write_manifest=True):
    """Load event windows once; independent variable is BTJD in TDB, RV in km/s.

    Default includes SPOC/TESS-SPOC products only. ``include_other=True`` also
    loads QLP and TARS, whose uncertain dilution and calibration need explicit
    sensitivity treatment. A returned ``exposure`` array describes each binned
    box exposure; gaps inside a bin are rejected. The default event mask is
    chosen from the old ephemeris for data selection only, not a fitting prior.
    """
    summary = json.loads((BASE/'summary.json').read_text())
    period = summary['trigger_based_period_days']; epoch = summary['trigger_based_epoch_btjd']
    phot = []; excluded = []; provenance = []; seen = set()
    for p in sorted((ROOT/'results/full_sample/sectors').glob(SOURCE_ID+'_s*.json')):
        row = json.loads(p.read_text())['sector']; sector = int(row['sector'])
        if sector in seen:
            raise ValueError('More than one selected light curve per sector')
        seen.add(sector)
        if row['provenance'] not in ['SPOC','TESS-SPOC'] and not include_other:
            excluded.append(dict(sector=sector, provenance=row['provenance'], reason='Alternative pipeline; omitted from default calibrated-photometry fit.'))
            continue
        t, f, error, cadence, metadata = _native(row)
        events = []
        for kind, shift in [('primary',0.),('secondary',.5)]:
            first = int(np.floor((t.min()-epoch)/period-shift))
            last = int(np.ceil((t.max()-epoch)/period-shift))
            for cycle in range(first,last+1):
                center = epoch+(cycle+shift)*period
                mask = abs(t-center) < window_days
                if mask.sum() < 30:
                    continue
                tt, ff, ee = t[mask], f[mask], error[mask]
                event = abs(tt-center) < .14
                # Coverage is independent of flux sign/amplitude.
                if event.sum() < .6*.28/cadence or not event.any() or np.diff(tt[event]).max(initial=0) > max(.04,2.5*cadence):
                    excluded.append(dict(sector=sector,kind=kind,cycle=cycle,reason='Insufficient predicted-event coverage.'))
                    continue
                if np.sum(tt<center-.25)<10 or np.sum(tt>center+.25)<10:
                    excluded.append(dict(sector=sector,kind=kind,cycle=cycle,reason='Insufficient baseline on both sides.'))
                    continue
                outside = abs(tt-center) > .25
                x = tt-center
                poly = np.polynomial.polynomial.polyfit(x[outside], ff[outside], 2)
                scatter = _sigma(ff[outside]-np.polynomial.polynomial.polyval(x[outside],poly))
                fallback = ~np.isfinite(ee) | (ee <= 0)
                ee = np.where(fallback, max(scatter,1e-8), ee)
                bt, bf, be, exposure, counts = _bin(tt,ff,ee,cadence,bin_minutes)
                if bt.size < 20:
                    continue
                bp = abs(bt-center) > .25
                residual = bf[bp]-np.polynomial.polynomial.polyval(bt[bp]-center,poly)
                ooe_sigma = max(_sigma(residual), float(np.median(be)))
                phot.append(dict(time=bt,flux=bf,error=be,exposure=exposure,native_count=counts.astype(int),
                                 sector=sector,kind=kind,cycle=cycle,center=center,provenance=row['provenance'],
                                 ooe_sigma=ooe_sigma,cadence_days=cadence,half_window_days=window_days,
                                 error_fallback=bool(fallback.any()),path=row['path'],**metadata))
                events.append(dict(kind=kind,cycle=cycle,points=len(bt),center_btjd=center))
        if events:
            provenance.append(dict(sector=sector,path=row['path'],sha256=_hash(ROOT/row['path']),events=events,**metadata))
    with (BASE/'epoch_rv/epoch_rv.csv').open() as f:
        rv_rows = list(csv.DictReader(f))
    rv = dict(time=np.array([float(r['btjd_tdb']) for r in rv_rows]),
              velocity=np.array([float(r['radial_velocity_kms']) for r in rv_rows]),
              error=np.array([float(r['radial_velocity_error_kms']) for r in rv_rows]),
              deblended=np.array([r['deblended_or_reblended'].lower()=='true' for r in rv_rows]))
    gaia = load_gaia()
    star = json.loads((BASE/'star_parameters.json').read_text())
    manifest = dict(source_id=SOURCE_ID,selection_ephemeris=dict(epoch_btjd=epoch,period_days=period),
                    include_other=include_other,bin_minutes=bin_minutes,window_days=window_days,
                    event_count=len(phot),photometry_points=sum(len(r['time']) for r in phot),rv_points=len(rv['time']),
                    input_files={
                        'epoch_rv':dict(path=str((BASE/'epoch_rv/epoch_rv.csv').relative_to(ROOT)),sha256=_hash(BASE/'epoch_rv/epoch_rv.csv')),
                        'stellar_parameters':dict(path=str((BASE/'star_parameters.json').relative_to(ROOT)),sha256=_hash(BASE/'star_parameters.json'))},
                    selected=provenance,excluded=excluded,
                    gaia={k:v for k,v in gaia.items() if k not in ['mean','cov','cholesky','campbell_mean','campbell_cov']},
                    independence='Gaia solution_type=Orbital is astrometry-only; no catalogue RV orbit or RV-derived mass is added as another datum. The joint fitter uses approximate TIC primary-star priors; Gaia-FLAME mass estimates are not added as another prior. Catalogue stellar estimates can share underlying data and are not guaranteed independent.',
                    error_policy='Use propagated pipeline errors when available; otherwise use robust out-of-event scatter. ooe_sigma is diagnostic; caller supplies jitter/correlated-noise likelihood. No in-event clipping.',
                    exposure_policy='Average of native contiguous exposures represented by a single box from first exposure start to last exposure end; bins with internal cadence gaps are rejected.')
    if write_manifest:
        out = BASE/'joint_model'; out.mkdir(exist_ok=True)
        suffix = '_all_products' if include_other else ''
        (out/f'input_manifest{suffix}.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
        (out/'input_gaia.json').write_text(json.dumps({k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in gaia.items()},indent=2,allow_nan=False)+'\n')
    return dict(phot=phot,rv=rv,gaia=gaia,star=star,manifest=manifest)


if __name__ == '__main__':
    data = load_data()
    print(json.dumps({k:data['manifest'][k] for k in ['event_count','photometry_points','rv_points']},indent=2))
