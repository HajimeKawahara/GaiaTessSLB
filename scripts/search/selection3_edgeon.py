"""Inventory a period-matched, nearly edge-on SB1/astrometric parent.

This prepares diagnostics and subtracts prior source ledgers; it does not run
TESS searches or identify compact companions. All alternative pairs are kept.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['source_id'])
        writer.writeheader()
        writer.writerows(rows)


def number(row, key):
    try:
        return float(row.get(key, ''))
    except (TypeError, ValueError):
        return math.nan


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def diagnose(row):
    row = dict(row)
    n = lambda key: number(row, key)
    period = n('sb1_period')
    mismatch = abs(period - n('astro_period'))
    period_sigma = math.hypot(n('sb1_period_error'), n('astro_period_error'))
    assert 0 < period < 1000
    assert n('sb1_period_error') > 0 and n('astro_period_error') > 0
    assert mismatch <= 3 * period_sigma * (1 + 1e-12)
    assert mismatch <= .05 * period * (1 + 1e-12)
    assert row['astro_solution_type'] in ('Orbital', 'AstroSpectroSB1')
    assert row['astro_subtype'] in ('Elliptical', 'Circular')
    assert 80 <= n('astro_inclination') <= 100
    assert 0 < n('astro_inclination_error') < 5
    assert .3 < n('mass_flame') < 30 and .2 < n('radius_flame') < 20
    assert n('logg') >= 3.5 and n('phot_g_mean_mag') < 13
    assert n('source_parallax') > 0 and n('source_parallax_error') > 0
    assert n('source_parallax') / n('source_parallax_error') > 10
    for prefix in ('sb1_', 'astro_'):
        assert n(prefix + 'significance') > 10 and n(prefix + 'gof') < 5
    assert n('astro_parallax') > 0 and n('astro_parallax_error') > 0
    assert n('astro_parallax') / n('astro_parallax_error') > 10
    assert n('sb1_semi_amplitude_primary') > 0 and 0 <= n('sb1_eccentricity') < .99
    prefix = 'astro_' if row['astro_solution_type'] == 'AstroSpectroSB1' else 'sb1_'
    p, k, e = (n(prefix + key) for key in ('period', 'semi_amplitude_primary', 'eccentricity'))
    assert p > 0 and k > 0 and 0 <= e < 1
    f = 1.036149e-7 * k**3 * p * (1 - e*e)**1.5
    corrected = f / math.sin(math.radians(n('astro_inclination')))**3
    m1 = n('mass_flame')
    lo, hi = 0., corrected + 2*m1 + 1
    for _ in range(80):
        mid = (lo + hi) / 2
        if mid**3 / (m1 + mid)**2 < corrected:
            lo = mid
        else:
            hi = mid
    m2 = (lo + hi) / 2
    assert math.isclose(m2**3 / (m1 + m2)**2, corrected, rel_tol=1e-10)
    a = ((m1 + m2) * (p/365.25)**2)**(1/3)
    q13 = (m1/m2)**(1/3)
    roche_fraction = .49*q13*q13 / (.6*q13*q13 + math.log1p(q13))
    filling = n('radius_flame') * .00465046726096 / (a*(1-e)*roche_fraction)
    e_sigma = math.hypot(n('sb1_eccentricity_error'), n('astro_eccentricity_error'))
    e_z = abs(n('sb1_eccentricity') - n('astro_eccentricity')) / e_sigma if e_sigma > 0 else math.nan
    regime = ('below_0.3' if m2 < .3 else '0.3_to_1.4' if m2 <= 1.4
              else '1.4_to_3' if m2 <= 3 else 'above_3')
    row.update(period_difference_sigma=mismatch/period_sigma,
               period_difference_fraction=mismatch/period,
               eccentricity_difference_sigma=e_z,
               edge_on_difference_sigma=abs(n('astro_inclination')-90)/n('astro_inclination_error'),
               mass_basis='joint_astrospectroscopic' if prefix == 'astro_' else 'SB1_RV_and_matched_astrometric_inclination',
               rv_mass_function_msun=f, companion_mass_msun_nominal=m2,
               companion_mass_interval_nominal=regime,
               semimajor_axis_au_nominal=a, periastron_roche_filling_nominal=filling,
               detached_nominal=filling < .9)
    return row


def prepare(input_path, out, root=ROOT):
    manifest_path = input_path.parent/'fetch_summary.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest:
        assert manifest['assembled_sha256'] == digest(input_path)
    pairs = [diagnose(row) for row in read(input_path)]
    ledgers = [root/'results/all_assessed_status.csv', root/'results/compact_remaining_20261210/targets.csv']
    prior = set().union(*({r['source_id'] for r in read(path)} for path in ledgers))
    grouped = defaultdict(list)
    for row in pairs:
        row['previously_assessed'] = row['source_id'] in prior
        grouped[row['source_id']].append(row)
    # Choose an inventory representative, retaining every pair for later vetting.
    def preference(row):
        return (row['astro_catalogue'] != 'main', row['astro_solution_type'] != 'AstroSpectroSB1',
                row['sb1_catalogue'] != 'main', number(row, 'period_difference_sigma'),
                number(row, 'astro_inclination_error'))
    representatives = [min(rows, key=preference) for rows in grouped.values()]
    representatives.sort(key=lambda row: (row['previously_assessed'], number(row, 'edge_on_difference_sigma'), int(row['source_id'])))
    new = [row for row in representatives if not row['previously_assessed']]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('pairs.csv', pairs), ('sources.csv', representatives), ('new_sources.csv', new)]:
        write(out/name, rows)
    count_bins = lambda rows: dict(Counter('below_10' if number(r,'sb1_period') < 10 else '10_to_50' if number(r,'sb1_period') < 50 else '50_to_1000' for r in rows))
    report = dict(status='Preselection and nominal diagnostics only; no TESS search or companion classification.',
        input_sha256=digest(input_path), implementation_sha256=digest(__file__),
        retrieval_complete=manifest.get('all_requested_queries_complete', False),
        retrieval_manifest_sha256=digest(manifest_path) if manifest_path.exists() else None,
        prior_ledgers={str(p.relative_to(root)):digest(p) for p in ledgers}, prior_unique_sources=len(prior),
        retained_pairs=len(pairs), unique_sources=len(representatives), new_sources=len(new),
        previously_assessed_sources=len(representatives)-len(new),
        period_bins_all=count_bins(representatives), period_bins_new=count_bins(new),
        nominal_mass_intervals_new=dict(Counter(r['companion_mass_interval_nominal'] for r in new)),
        nominal_detached_new=sum(r['detached_nominal'] for r in new),
        multiple_pair_sources=sum(len(rows)>1 for rows in grouped.values()),
        new_sources_eccentricity_difference_above_3sigma=sum(number(r,'eccentricity_difference_sigma') > 3 for r in new),
        assumptions=['A separately published SB1 solution is required; joint-only AstroSpectroSB1 sources are outside this branch.',
          'Period matching is a prefilter, not a confirmed same-orbit association.',
          'Masses and Roche filling use nominal FLAME and orbit values, with no uncertainty propagation.',
          'Mass intervals do not identify WD, NS or BH companions; luminous stellar companions are allowed.',
          'A joint astrospectroscopic solution replaces the SB1 values for nominal diagnostics; RV is not counted twice.',
          'No source is rejected on nominal companion mass, Roche filling, or finite transit draws.',
          'All alternative pairs are retained; representatives are for inventory only.',
          'TESS availability, finite-cadence pulse response, net lensing and source vetting remain unevaluated.'],
        output_sha256={p.name:digest(p) for p in (out/'pairs.csv',out/'sources.csv',out/'new_sources.csv')})
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/selection3_edgeon_20261212')
    args=parser.parse_args()
    prepare(args.input,args.output)
