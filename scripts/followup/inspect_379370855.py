"""Audit TESS coverage and published Gaia RV phase for TIC 379370855.

Read the dated archive responses. This is not an epoch-RV fit: the ESA
CSV/VOTable/POST requests and AIP mirror failed during this audit.
"""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from astropy import constants as const
from astropy.time import Time
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT
from scripts.common.pulse_search import write_csv

SID = '522165669832276864'
TIC = '379370855'
RAW = ROOT / 'data/raw/followup_379370855_20261207'
BASE = ROOT / 'results/full_sample'
OUT = BASE / 'followup_379370855'
EVENT = 3646.818706353546
NSS_DOC = 'https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_combined/ssec_cu4nss_combined_processing.html'


def read(path):
    return list(csv.DictReader(path.open()))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    OUT.mkdir(exist_ok=True)
    star = next(r for r in read(ROOT / 'data/raw/full_main_assembled.csv') if r['source_id'] == SID)
    rv = read(ROOT / 'data/raw/followup_379370855_20261207_all_source_rvs.csv')[0]
    ref = read(ROOT / 'data/raw/followup_379370855_20261207_reference_epoch.csv')[0]
    assert rv['source_id'] == ref['source_id'] == SID
    epoch_request = json.loads((RAW / 'epoch_rv.request.json').read_text())
    assert epoch_request['response']['http_status'] != '200', 'Epoch RV data became available: fit them before using this audit.'
    current = json.loads((ROOT / 'data/raw/mast/followup_379370855_20261207_target.json').read_text())
    assert current['status'] == 'COMPLETE' and current.get('paging', {}).get('pagesFiltered', 1) == 1
    supplied = {int(r['sequence_number']) for r in current['data']
                if str(r.get('target_name')) in [TIC, 'TIC ' + TIC]
                and (r.get('dataURL') or '').lower().endswith(('_lc.fits', '_llc.fits', '-lc.fits'))
                and r.get('sequence_number') is not None and int(r['sequence_number']) > 0}
    footprints = {int(r['sector']) for r in json.loads((RAW / 'tesscut_sectors.json').read_text())['results']}
    rows = [r for r in read(BASE / 'searched_sectors.csv') if r['source_id'] == SID]
    searched = {int(r['sector']) for r in rows}
    assert len(rows) == 10 and searched == supplied == footprints
    coverage = []
    time_arrays = []
    for row in sorted(rows, key=lambda r: int(r['sector'])):
        assert digest(ROOT / row['path']) == row['sha256']
        checkpoint = json.loads((BASE / 'sectors' / f'{SID}_s{int(row["sector"]):04d}.json').read_text())
        assert checkpoint['complete'] and checkpoint['sha256'] == row['sha256']
        with np.load(ROOT / 'data/processed' / (row['label'] + '.npz')) as z:
            time = z['time'].copy()
        assert len(time) and np.isfinite(time).all() and np.all(np.diff(time) > 0)
        time_arrays.append(time)
        coverage.append(dict(sector=int(row['sector']), provenance=row['provenance'],
                             first_usable_btjd=float(time.min()), last_usable_btjd=float(time.max()),
                             usable_bins=len(time), bin_days=float(row['search_bin_days']),
                             quality_zero_fraction=float(row['quality_zero_fraction']),
                             input_sha256=row['sha256'], input_path=row['path']))
    write_csv(OUT / 'tess_coverage.csv', coverage)
    alltime = np.sort(np.concatenate(time_arrays))
    p = float(star['period']); e = float(star['eccentricity'])
    omega = np.deg2rad(float(star['arg_periastron']))
    inclination = np.deg2rad(float(star['inclination']))
    amplitude = float(star['semi_amplitude_primary'])
    gamma = float(star['center_of_mass_velocity'])
    reference = Time(float(ref['ref_epoch']), format='jyear', scale='tcb').jd
    periastron = reference + float(star['t_periastron'])
    event_tcb = Time(EVENT + 2457000, format='jd', scale='tdb').tcb.jd
    period_tdb = float(Time(periastron + p, format='jd', scale='tcb').tdb.jd
                       - Time(periastron, format='jd', scale='tcb').tdb.jd)
    recurrences = []
    for n in range(int(np.floor((alltime.min() - EVENT) / period_tdb)),
                   int(np.ceil((alltime.max() - EVENT) / period_tdb)) + 1):
        center = EVENT + n * period_tdb
        if not alltime.min() <= center <= alltime.max():
            continue
        nearest = float(np.min(abs(alltime - center)))
        recurrences.append(dict(cycle=n, center_btjd=center, nearest_usable_cadence_days=nearest,
                                within_half_template_width=nearest <= 0.4,
                                marginal_period_sigma_days=abs(n) * float(star['period_error'])))
    assert all(not r['within_half_template_width'] for r in recurrences if r['cycle'] != 0)
    write_csv(OUT / 'nominal_period_coverage.csv', recurrences)

    def mean_from_true(nu):
        anomaly = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
        return anomaly - e * np.sin(anomaly)

    def rv_model(tcb_jd):
        mean = 2 * np.pi * (np.asarray(tcb_jd) - periastron) / p
        anomaly = mean.copy()
        for _ in range(12):
            anomaly -= (anomaly - e * np.sin(anomaly) - mean) / (1 - e * np.cos(anomaly))
        nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(anomaly / 2), np.sqrt(1 - e) * np.cos(anomaly / 2))
        return gamma + amplitude * (np.cos(nu + omega) + e * np.cos(omega))

    branches = []
    for branch, name in enumerate(['companion_in_front', 'companion_behind']):
        nominal_nu = np.pi / 2 + branch * np.pi - omega
        def projected_squared(nu):
            radius = (1 - e * e) / (1 + e * np.cos(nu))
            return radius**2 * (1 - np.sin(inclination)**2 * np.sin(nu + omega)**2)
        nu = minimize_scalar(projected_squared, bounds=(nominal_nu - .1, nominal_nu + .1), method='bounded',
                             options={'xatol': 1e-12}).x
        epoch = periastron + p * mean_from_true(nu) / (2 * np.pi)
        epoch += np.round((event_tcb - epoch) / p) * p
        btjd = float(Time(epoch, format='jd', scale='tcb').tdb.jd - 2457000)
        slope = float((rv_model(epoch + .001) - rv_model(epoch - .001)) / .002)
        away = float(np.sin(nu + omega) * np.sin(inclination))
        assert (away > 0 and slope < 0) if branch == 0 else (away < 0 and slope > 0)
        branches.append(dict(branch=branch, configuration=name, nearest_epoch_btjd=btjd,
                             observed_event_minus_conjunction_days=EVENT - btjd, rv_slope_kms_per_day=slope))
    # The stored selection samples include the published covariance and both
    # conjunctions. They are conditional Gaussian draws, not a posterior fit.
    with np.load(ROOT / 'data/orbit_samples' / (SID + '.npz')) as z:
        for b in branches:
            good = z['usable'] & (z['branch'] == b['branch'])
            periods = z['period'][good]
            samples_tcb = z['t0'][good] + 2457000
            event_distance = (event_tcb - samples_tcb + periods / 2) % periods - periods / 2
            b.update(usable_covariance_draws=int(good.sum()),
                     absolute_phase_distance_quantiles_days=dict(zip(['min', 'p01', 'p16', 'median', 'p84', 'p99', 'max'],
                                                                     map(float, np.quantile(abs(event_distance), [0, .01, .16, .5, .84, .99, 1])))),
                     fraction_within_0p8_day=float(np.mean(abs(event_distance) < .8)))
    f = period_tdb * 86400 * (amplitude * 1000)**3 * (1 - e * e)**1.5 / (2 * np.pi * const.G.value * const.M_sun.value)
    m1 = float(star['mass_flame'])
    m2 = brentq(lambda m: m**3 * np.sin(inclination)**3 / (m1 + m)**2 - f, .001, 5)
    summary = dict(source_id=SID, tic_id=TIC, audited_at_utc=datetime.now(timezone.utc).isoformat(),
                   epoch_rv_download='unavailable: ESA HTTP 503 for CSV, VOTable and POST; AIP HTTP 502',
                   epoch_rv_fit_performed=False, catalogue_valid_rv_transits=int(rv['rv_nb_transits']),
                   catalogue_total_rvs_transits=int(rv['nb_transits_total']),
                   catalogue_rv_timespan_days=float(rv['rv_time_duration']),
                   catalogue_rv_range_kms=[float(rv['rv_min']), float(rv['rv_max'])],
                   catalogue_mean_epoch_error_kms=float(rv['rv_mean_of_errors']),
                   gaia_solution_type=star['solution_type'], period_days_tcb=p, period_error_days=float(star['period_error']),
                   primary_K_kms=amplitude, primary_K_error_kms=float(star['semi_amplitude_primary_error']),
                   gamma_kms=gamma, eccentricity=e, reference_epoch_jyear_tcb=float(ref['ref_epoch']),
                   mass_function_msun=float(f), adopted_primary_mass_msun=m1,
                   adopted_inclination_deg=float(star['inclination']), companion_mass_from_catalogue_rv_msun=float(m2),
                   event_btjd=EVENT, conjunctions=branches,
                   phase_convention='RV is positive away from the observer. A foreground dark companion requires the luminous primary at its far conjunction (nu + omega near pi/2; descending RV).',
                   orbital_model_documentation=NSS_DOC,
                   tess_current_supplied_sectors=sorted(supplied), tess_current_ffi_sectors=sorted(footprints),
                   tess_searched_sectors=sorted(searched), missing_tess_sectors=[],
                   tess_valid_bins=int(len(alltime)), tess_first_last_usable_utc=Time([alltime.min()+2457000, alltime.max()+2457000], format='jd', scale='tdb').utc.isot.tolist(),
                   additional_nominal_period_epochs_with_coverage=0,
                   assessment='The published AstroSpectroSB1 phase places the single brightening near the companion-behind conjunction. It is inconsistent with lensing of the luminous primary by this dark companion; withdraw its priority as a self-lensing follow-up. The transient origin remains unclassified.',
                   limitations=['No epoch-RV time series was obtained or fitted; all RV parameters here are catalogue values.',
                                'The AstroSpectroSB1 solution already uses Gaia RVs and is not an independent astrometry-only orbit.',
                                'Phase conclusions are conditional on the published orbit and the dark-companion interpretation.',
                                'Finite Gaussian covariance draws and search template widths do not establish calibrated probabilities or physical durations.',
                                'The all-sector audit applies to this target; FFI-only sectors have not been audited for every survey target.'])
    dump(OUT / 'assessment.json', summary)
    inputs = [ROOT / 'data/raw/full_main_assembled.csv', ROOT / 'data/orbit_samples' / (SID + '.npz'),
              ROOT / 'data/raw/followup_379370855_20261207_all_source_rvs.csv',
              ROOT / 'data/raw/followup_379370855_20261207_reference_epoch.csv',
              ROOT / 'data/raw/mast/followup_379370855_20261207_target.json', RAW / 'tesscut_sectors.json']
    dump(OUT / 'validation.json', dict(passed=True, raw_lightcurve_hashes_verified=len(rows),
                                     all_three_sector_sets_match=True, foreground_background_rv_slope_checks_passed=True,
                                     input_sha256={str(path.relative_to(ROOT)): digest(path) for path in inputs},
                                     analysis_code_sha256=digest(Path(__file__))))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout='constrained')
    for i, (row, time) in enumerate(zip(coverage, time_arrays)):
        axes[0].plot(time, np.full(len(time), i), '|', ms=5, label=None)
    axes[0].set(yticks=range(len(coverage)), yticklabels=[f'S{r["sector"]}' for r in coverage],
                xlabel='BJD(TDB) - 2457000', title='All 10 publicly listed sectors have searched light curves')
    for r in recurrences:
        axes[0].axvline(r['center_btjd'], color='C3', alpha=.5, ls='--')
    axes[0].axvline(EVENT, color='C3', label='Observed single brightening')
    axes[0].legend(loc='upper left', fontsize=8)
    grid = np.linspace(event_tcb - p / 2, event_tcb + p / 2, 1000)
    phase = (grid - event_tcb) / p
    axes[1].plot(phase, rv_model(grid), color='k', label='Published Gaia combined orbit')
    axes[1].axhline(gamma, color='.6', ls=':')
    for b, color in zip(branches, ['C0', 'C2']):
        axes[1].axvline((b['nearest_epoch_btjd']-EVENT)/period_tdb, color=color, ls='--',
                       label=b['configuration'].replace('_', ' '))
    axes[1].axvline(0, color='C3', label='Observed brightening')
    axes[1].set(xlabel='Phase relative to the TESS event', ylabel='Model RV (km/s)',
                title='Catalogue model only; epoch RV download unavailable')
    axes[1].legend(fontsize=8)
    fig.suptitle('TIC 379370855: TESS coverage and the foreground/background distinction')
    fig.savefig(OUT / 'coverage_and_catalogue_phase.png', dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
