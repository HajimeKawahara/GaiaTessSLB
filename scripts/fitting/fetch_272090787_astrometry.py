"""Retrieve and prepare Gaia epoch astrometry for TIC 272090787; no orbit fit."""
from datetime import datetime, timezone
import hashlib
import json
from urllib.parse import urlencode

import numpy as np
from astropy.table import Table, MaskedColumn
from astropy.time import Time

from scripts.common.archive import ROOT, RAW, http
from scripts.common.pulse_search import write_csv

SID = '5213080743808714112'
RAWOUT = RAW / 'candidate_272090787_epoch_astrometry/retrieved_20261207'
OUT = ROOT / 'results/full_sample/candidate_272090787/epoch_astrometry'
DOC = ('https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/'
       'chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html')
NS_PER_DAY = 86400_000_000_000


def finite(value):
    return not np.ma.is_masked(value) and bool(np.isfinite(value))


def fetch():
    RAWOUT.mkdir(parents=True, exist_ok=True)
    path = RAWOUT / 'epoch_astrometry.vot'
    receipt = RAWOUT / 'epoch_astrometry.request.json'
    cached = json.loads(receipt.read_text()) if receipt.exists() else {}
    if (cached.get('complete') and path.exists()
            and hashlib.sha256(path.read_bytes()).hexdigest() == cached.get('sha256')):
        return path, cached
    parameters = dict(ID=SID, RELEASE='Gaia DR4', RETRIEVAL_TYPE='EPOCH_ASTROMETRY',
                      LINKING_PARAMETER='SOURCE_ID', FORMAT='VOTABLE',
                      DATA_STRUCTURE='DATAMODEL_GAIA')
    pending = path.with_suffix('.vot.part')
    started = datetime.now(timezone.utc).isoformat()
    reply = http('https://gea.esac.esa.int/data-server/data?' + urlencode(parameters),
                 pending, max_time=90)
    record = dict(source_id=SID, tic_id='272090787', requested_at_utc=started,
                  parameters=parameters, response=reply, complete=False)
    try:
        if reply['http_status'] != '200' or reply['curl_exit'] != 0:
            raise RuntimeError('Epoch astrometry download failed')
        table = Table.read(pending, format='votable')
        if not len(table) or any(str(s) != SID for s in table['source_id']):
            raise ValueError('Empty product or unexpected source ID')
        if len(set(table['transit_id'])) != len(table):
            raise ValueError('Duplicate transit ID')
        pending.replace(path)
        record.update(complete=True, path=str(path.relative_to(ROOT)),
                      bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      fov_transits=len(table), columns=table.colnames)
    except Exception as exc:
        record['error'] = str(exc)
        raise
    finally:
        record['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        receipt.write_text(json.dumps(record, indent=2) + '\n')
    return path, record


def main():
    path, retrieval = fetch()
    table = Table.read(path, format='votable')
    assert len(table) and all(str(s) == SID for s in table['source_id'])
    assert len(set(table['transit_id'])) == len(table)
    OUT.mkdir(parents=True, exist_ok=True)
    ecsv = OUT / 'epoch_astrometry.ecsv'
    normalized = table.copy()
    for col in table.colnames:
        if table[col].dtype.kind == 'O':
            # VOTable variable-length arrays contain nested masks. Preserve them
            # as fixed CCD matrices before ECSV's data/mask serialization.
            assert len({np.shape(v) for v in table[col]}) == 1, col
            normalized.replace_column(col, MaskedColumn(
                np.ma.stack([np.ma.asarray(v) for v in table[col]]), name=col,
                unit=table[col].unit, description=table[col].description, meta=table[col].meta))
    normalized.write(ecsv, format='ascii.ecsv', serialize_method='data_mask', overwrite=True)
    restored = Table.read(ecsv, format='ascii.ecsv')
    # Compare every field, including nested masks and units, after serialization.
    assert table.colnames == restored.colnames and len(table) == len(restored)
    for col in table.colnames:
        assert table[col].unit == restored[col].unit, col
        for original, actual in zip(table[col], restored[col]):
            a, b = np.ma.asarray(original), np.ma.asarray(actual)
            np.testing.assert_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
            np.testing.assert_equal(a.compressed(), b.compressed())
    rows = []
    finite_count = used_count = 0
    for row in table:
        for col in ['obs_time_tcb', 'scan_pos_angle', 'centroid_pos_al',
                    'centroid_pos_error_al', 'used_by_agis_al']:
            assert len(row[col]) == 10
        for j in range(10):
            values = [row[k][j] for k in ['centroid_pos_al', 'centroid_pos_error_al', 'scan_pos_angle']]
            valid = all(finite(v) for v in values) and values[1] > 0
            used = not np.ma.is_masked(row['used_by_agis_al'][j]) and bool(row['used_by_agis_al'][j])
            finite_count += valid
            used_count += valid and used
            if j == 0 or not valid or not used:
                continue
            if not all(finite(v) for v in [row['obs_time_tcb'][j], row['obs_time_bary_corr'], row['parallax_factor_al']]):
                continue
            rows.append(dict(source_id=SID, transit_id=int(row['transit_id']), ccd='AF'+str(j),
                obs_time_tcb_ns_since_j2010=int(row['obs_time_tcb'][j]),
                obs_time_bary_corr_ns=float(row['obs_time_bary_corr']),
                centroid_pos_al_mas=float(values[0]), centroid_pos_error_al_mas=float(values[1]),
                scan_pos_angle_deg=float(values[2]), parallax_factor_al=float(row['parallax_factor_al']),
                colour_factor_al=float(row['colour_factor_al'][j]),
                agis_source_excess_noise_mas=float(row['agis_source_excess_noise']),
                ipd_error_al_mas=float(row['ipd_error_al'][j]), used_by_agis_al=True,
                transit_acq_flags=int(row['transit_acq_flags']), transit_proc_flags=int(row['transit_proc_flags']),
                ccd_proc_flags=int(row['ccd_proc_flags'][j]), blended=bool(row['blended']), multipeak=bool(row['multipeak'])))
    if not rows:
        raise ValueError('No usable AF epoch astrometry')
    rows.sort(key=lambda r: (r['obs_time_tcb_ns_since_j2010'], r['transit_id'], r['ccd']))
    ns = np.array([r['obs_time_tcb_ns_since_j2010'] for r in rows], dtype=np.int64)
    days, remainder = np.divmod(ns, NS_PER_DAY)
    correction = np.array([r['obs_time_bary_corr_ns'] for r in rows])
    observed = Time(2455197.5 + days, remainder / NS_PER_DAY, format='jd', scale='tcb')
    barycentric = Time(2455197.5 + days, (remainder + correction) / NS_PER_DAY, format='jd', scale='tcb')
    btjd = (barycentric.tdb - Time(2457000., format='jd', scale='tdb')).to_value('jd')
    for row, time in zip(rows, btjd):
        row['btjd_tdb'] = float(time)
    assert len({(r['transit_id'], r['ccd']) for r in rows}) == len(rows)
    write_csv(OUT / 'epoch_astrometry_af.csv', rows)
    summary = dict(source_id=SID, tic_id='272090787', target_epoch_data_downloaded=True,
        retrieved_at_utc=retrieval['completed_at_utc'], downloaded_fov_transits=len(table),
        finite_al_ccd_measurements=int(finite_count), finite_al_ccds_used_by_agis=int(used_count),
        selected_af_ccd_measurements=len(rows), selected_fov_transits=len({r['transit_id'] for r in rows}),
        selected_observation_utc_range=observed.utc.isot[[np.argmin(observed.jd), np.argmax(observed.jd)]].tolist(),
        selected_barycentric_tdb_span_days=float(np.ptp(btjd)),
        median_formal_al_error_mas=float(np.median([r['centroid_pos_error_al_mas'] for r in rows])),
        ra0_deg=float(table['ra0'][0]), dec0_deg=float(table['dec0'][0]),
        agis_source_excess_noise_mas=float(table['agis_source_excess_noise'][0]),
        selected_blended_ccds=sum(r['blended'] for r in rows), selected_multipeak_ccds=sum(r['multipeak'] for r in rows),
        selection='AF1-AF9; used_by_agis_al=true; finite AL/scan angle, positive error, and valid time/barycentric correction/parallax factor. No residual clipping.',
        time_convention='obs_time_tcb is integer nanoseconds since J2010.0 TCB at Gaia. Add obs_time_bary_corr once, then convert barycentric TCB to TDB. Integer day/remainder splitting preserves time precision.',
        uncertainty_scope='Formal per-CCD AL errors. CCDs within a FoV transit can be correlated; the single-star AGIS source excess noise is retained separately, not automatically added for a binary fit.',
        raw_product=dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()),
        full_ecsv=dict(path=str(ecsv.relative_to(ROOT)), sha256=hashlib.sha256(ecsv.read_bytes()).hexdigest()),
        validation='HTTP 200/curl success, SHA-256, source ID and unique transit IDs; every ECSV field/mask/unit roundtripped; unique selected transit/CCD pairs.',
        datamodel=DOC, current_joint_fit_changed=False, orbit_refit_performed=False,
        integration_note='The existing NUTS fit still uses the Gaia catalogue summary. An epoch fit must replace that astrometric likelihood, including parallax, rather than add these epochs as independent data.',
        previous_unavailable_record='results/full_sample/candidate_272090787/joint_model/epoch_astrometry_feasibility.json')
    (OUT / 'retrieval_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
