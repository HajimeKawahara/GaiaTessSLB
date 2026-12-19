"""Prepare Selection 4 display arrays from the local survey, keeping the earlier snapshot intact."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import json

import numpy as np
from astropy.time import Time

import fields
import freeze
import localize
from sector105 import TIME, contrast
from targets import ROOT, R, read

OUT = R/'selection4_search_20261213'
CACHE = R/'pulse_catalog_20261215'
PRF = CACHE/'prf'
RECORD = ROOT/'mceg/evidence/20261215'
FOLLOW = OUT/'followup'
EXPORT = ROOT/'catalogs/selection4'
FIELDS = CACHE/'fields'


def get(path):
    return json.loads(path.read_text())


def index(rows):
    table = {r['event_id']: r for r in rows}
    assert len(table)==len(rows)
    return table


def inputs():
    fp = read(FOLLOW/'false_positives.csv')
    earlier = index(read(ROOT/'catalogs/selection4_review/singles.csv'))
    next_id = len(earlier)
    native = {}
    for row in fp:
        k = row['event_id']
        if k in earlier:
            row['review_id'] = earlier[k]['review_id']
        else:
            next_id += 1
            row['review_id'] = f'S4-{next_id:04}'
        if row['native_pass']=='True':
            native[k] = row
    rv = {r['tic_id']: r for r in read(FOLLOW/'rv_checks.csv') if r['interpretation'] in ('hold','heartbeat candidate')}
    wanted = set(rv) | {r['tic_id'] for r in native.values()}
    with (OUT/'tess_matches.csv').open() as f:
        stars = {r['tic_id']: r for r in csv.DictReader(f) if r['tic_id'] in wanted}
    assert len(fp)==289 and len(native)==96 and len(rv)==11 and set(stars)==wanted and len(stars)==105
    checks = index(read(OUT/'checks/priority_checks.csv')+read(OUT/'checks/supplement.csv'))
    return fp, native, rv, stars, checks


def jobs(native, rv, checks):
    for k,r in native.items():
        c = checks[k]
        pixel = get(OUT/'pixels'/(k+'.json'))
        yield (r['tic_id'],r['review_id'],int(r['sector']),float(c['fitted_btjd']),
               float(c['fitted_hours'])/24,float(c['native_ppm']),pixel['cutout_path'])
    for tic,r in rv.items():
        sid = r['gaia_dr4_source_id']
        ephem = get(FOLLOW/sid/'rv_phase_check.json')
        path = OUT/('aperture_review/screen' if r['adjusted_sectors']=='True' else 'screen/targets')
        screen = get(path/(sid+'.json'))
        fits = next(s['fits'] for s in screen['repeated_local_fits'] if s['event_id']==ephem['event_id'])
        # One illustrative localization for each heartbeat candidate, all four windows on hold.
        fits = sorted((f for f in fits if f['series']=='raw'),key=lambda f:-f['local_snr'])
        for f in (fits if r['interpretation']=='hold' else fits[:1]):
            sec = int(f['sector'])
            files = sorted((OUT/'pixels').glob(f'tic{tic}_s{sec:04}_gaia{sid}_*.json'))
            archive = get(files[0])['cutout_path'] if files else None
            yield (tic,f'S4-{tic}-s{sec}',sec,f['center_btjd'],f['duration_days'],f['amplitude_ppm'],archive)


def prepare(native, rv, stars, checks):
    localize.DIR = PRF
    PRF.mkdir(exist_ok=True,parents=True)
    tasks = list(jobs(native,rv,checks))
    assert len(set(x[1] for x in tasks))==len(tasks)
    print(len(tasks),'localization windows',flush=True)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(localize.fit,[(stars[x[0]],x) for x in tasks[::-1]]))
    missing = [x[1] for x in tasks if not (PRF/(x[1]+'.json')).exists()]
    if missing:
        raise RuntimeError(missing)


def sectors(star, adjusted):
    sid = star['source_id']
    base = OUT/'aperture_review' if adjusted else OUT
    target = freeze.load(base/'targets'/(sid+'.json'))
    result = []
    numbers = set(target['coverage']['footprint_sectors'])
    if len(numbers)!=target['requested_sectors']:
        # Archive light curves can add sectors outside the footprint prediction.
        numbers = {int(p.stem.split('_s')[-1]) for p in (base/'sectors').glob(sid+'_s*.json')}
    assert len(numbers)==target['requested_sectors']
    for sec in sorted(numbers):
        info = freeze.load(base/'sectors'/f'{sid}_s{int(sec):04}.json')
        if info['complete']:
            result.append(info['sector'])
    assert len(result)==target['searched_sectors'] and result, sid
    return result


def event_table(native, checks):
    controls = index(read(OUT/'checks/controls.csv'))
    images = index(read(OUT/'checks/frames.csv'))
    rows = defaultdict(list)
    for k,r in native.items():
        c, m, a = checks[k], images[k], controls[k]
        assert c['native_pass']=='True' and m['image_status']!='unavailable'
        assert c['source_id']==r['source_id'] and c['tic_id']==a['tic_id']==r['tic_id']
        fields = ('native_min fitted_btjd fitted_hours samples native_ppm native_sap_ppm side_rms '
                  'formal_snr core_rms_ratio best_alt alt_gain prepared_ppm').split()
        event = dict(review_id=r['review_id'],selection='4',tic_id=r['tic_id'],gaia_dr4_source_id=r['source_id'],
                     sector=r['sector'],camera=a['camera'],ccd=a['ccd'],center_btjd=r['center_btjd'],
                     duration_days=str(float(r['duration_hours'])/24),pattern=r['pattern'],evidence=r['evidence'],
                     disposition='FP',also_matched='',**{f:c[f] for f in fields},
                     aperture_ppm=m['aperture_ppm'],fixed_sky_ppm=m['fixed_sky_ppm'],
                     controls_pos=a['n_above_3'],controls_n=a['controls'],event_id=k,
                     cutout_url=m['cutout_url'],page='',slot='')
        rows[r['tic_id']].append(event)
    return rows


def event_data(obj, data, by_sector):
    from scripts.search.lc_lookalikes import native
    from scripts.search.selection4_review import extended
    events = obj['events']
    peak = max(events, key=lambda e:float(e['native_ppm']))
    obj.update(category='FP',kind=' + '.join(dict.fromkeys(freeze.LABELS[e['pattern']] for e in events)),
               height_ppm=float(peak['native_ppm']),height_basis='Largest native-cadence pulse fit',
               count=len(events),count_basis='Reviewed brightenings at native cadence',
               epoch_btjd=float(peak['fitted_btjd']),phase_zero='Largest trigger',
               period_basis='Gaia binary orbit',evidence=peak['evidence'])
    for j,e in enumerate(events):
        k = e['event_id']
        q = str(j)
        m = by_sector[int(e['sector'])]
        assert obj['gaia_dr4_source_id']==e['gaia_dr4_source_id']==m['source_id']
        e.update(product=m['provenance'],flux_column=m['flux_column'],lc_uri=m['uri'])
        t = float(e['fitted_btjd'])
        width = max(.26,1.5*float(e['fitted_hours'])/24)
        source = freeze.source(ROOT/m['path'])
        assert freeze.sha(source)==m['sha256']
        z = native(dict(product=m['provenance'],ra_deg=obj['ra_deg'],dec_deg=obj['dec_deg']), source)
        use = abs(z['time']-t)<width
        data['local'+q] = np.column_stack([(z['time'][use]-t)*24,
            (z['flux'][use]-np.median(z['flux'][use]))*1e6,z['sap'][use]*1e6]).astype('f4')
        with np.load(freeze.source(OUT/'pixels'/(k+'.npz'))) as z:
            for name in ['target','median_image','delta']:
                data[name+q] = z[name].astype('f4')
            use = abs(z['time']-t)<width
            data['aperture'+q] = np.column_stack([(z['time'][use]-t)*24,z['aperture'][use]]).astype('f4')
        with np.load(freeze.source(ROOT/'data/processed'/(m['label']+'.npz'))) as z:
            data['sector'+q] = np.column_stack([z['time']-t,z['flux']*1e6]).astype('f4')
        if e['pattern']=='MOVE':
            if e['review_id']=='S4-0978':
                data['frames'+q] = extended(k)[0].astype('f4')
            else:
                with np.load(freeze.source(OUT/'frames'/(k+'.npz'))) as z:
                    data['frames'+q] = z['frames'].astype('f4')


def stellar(obj, data, rv):
    hold = rv['interpretation']=='hold'
    offset = float(rv['offset_from_periastron_days'])
    period = float(rv['test_period_days'])
    evidence = (f"The selected peak lies {abs(offset):.2f} d {'before' if offset<0 else 'after'} "
                f"periastron in a velocity fit at the tested period. The recurrent structure near "
                f"periastron suggests heartbeat variability in this eccentric binary.")
    if hold:
        evidence = ('The Gaia velocities allow a foreground conjunction near the tested times. '
                    'The apparent repeat weakens in independent aperture photometry. '
                    'Its origin remains unresolved.')
    obj.update(category='Hold' if hold else 'Variable',kind='On hold' if hold else 'Heartbeat candidate',
               epoch_btjd=float(rv['epoch_btjd']),period_days=period,phase_zero='Tested brightening',
               height_ppm=float(rv['local_mean_ppm']),count=int(rv['cycles_with_fits']),
               period_basis='Gaia SB1 period' if hold else 'Photometric search period',
               height_basis='Mean local fit in prepared flux',count_basis='Cycles with usable fits',
               evidence=evidence,rv_n=int(rv['valid_rvs']),m2_min_msun=float(rv['m2_min_msun']),
               gaia_k1_kms=float(rv['gaia_k1_kms']),periastron_offset_days=offset)
    # Same validity cuts and barycentric time conversion as selection4_epoch.test.
    path = FOLLOW/obj['gaia_dr4_source_id']/'epoch_rv.csv'
    rows = read(freeze.source(path))
    cols = ('obs_time_rv','radial_velocity','radial_velocity_error')
    values = [[float(r[k]) for k in cols] for r in rows if r['rv_validity_flag'].lower()=='true'
              and int(r['rv_invalid_reason'])==0 and all(r[k] and np.isfinite(float(r[k])) for k in cols)
              and float(r['radial_velocity_error'])>0]
    assert len(values)==obj['rv_n']
    t,y,sigma = np.array(values).T
    jd = Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000
    data['rv'] = np.column_stack([jd,y,sigma])
    if hold:
        windows = read(freeze.source(FOLLOW/'tic165313195_apertures.csv'))
        data['aperture_test'] = np.array([[int(r['sector']),float(r['center_btjd']),
            float(r['amplitude_ppm']),float(r['off_window_mad_sigma_ppm'])] for name in ('PDCSAP','SAP','2.5 px')
            for r in windows if r['product']==name]).reshape(3,4,4)
        assert (data['aperture_test'][:,:,0]==[15,22,48,75]).all()


def shared(events, by_sector, curves, measures):
    for e in events:
        if e['pattern']!='COMMON' or e['sector']!='105' or abs(float(e['center_btjd'])-TIME)>.1:
            continue
        m = by_sector[105]
        assert m['provenance']=='TESScut aperture'
        with np.load(freeze.source(ROOT/'data/processed'/(m['label']+'.npz'))) as z:
            t = 24*(z['time']-TIME)
            y,raw,sky = z['flux']*1e6,z['sap']*1e6,z['background']
        near = abs(t)<12
        curves['s'+e['tic_id']] = np.array([t[near],y[near],raw[near],sky[near]])
        row = dict(tic_id=e['tic_id'],camera=int(e['camera']),ccd=int(e['ccd']),selection=4,
                   product=m['provenance'],member=True)
        for name,series in [('prepared',y),('aperture',raw),('background',sky)]:
            for hours in [0,12,24]:
                value = contrast(t+hours,series)
                row[f'{name}_{hours}h'] = round(float(value),4) if np.isfinite(value) else None
        measures.append(row)


def snapshot(fp,native,rv,stars,checks):
    previous = freeze.load(RECORD.parent/'20261213/pulse_catalog.json')
    search = freeze.load(RECORD/'selection4_search.json')
    review = freeze.load(RECORD/'selection4_review.json')
    assert freeze.sha(RECORD/'selection4_search.json')==review['search_record_sha256']
    assert not (set(stars) & {o['tic_id'] for o in previous['objects']})
    # The TIC lookup table is an additional input to the site snapshot.
    freeze.source(OUT/'tess_matches.csv')
    for name in ('followup/rv_checks.csv','followup/false_positives.csv',
                 'checks/priority_checks.csv','checks/supplement.csv','checks/controls.csv','checks/frames.csv'):
        path = freeze.source(OUT/name)
        assert freeze.sha(path)==search['sha256'][str(path.relative_to(ROOT))]
    original = index(read(freeze.source(ROOT/'catalogs/selection4_review/false_positives.csv')))
    for row in fp:
        old = original.get(row['event_id'])
        if old and row['pattern']==old['pattern']:
            row['evidence'] = old['evidence'].replace(' in extended.pdf',' in the extended sequence')
    event_rows = event_table(native,checks)
    loc = defaultdict(list)
    for tic,key,*_ in jobs(native,rv,checks):
        result = freeze.load(PRF/(key+'.json'))
        assert result['key']==key and result['tic']==tic
        loc[tic].append(result)
    objects,curves,measures = [],{},[]
    for tic in sorted(stars,key=int):
        r = stars[tic]
        temp = float(r['primary_teff_k'])
        data = dict(field=freeze.field_image(tic,CACHE))
        obj = dict(tic_id=tic,gaia_dr4_source_id=r['source_id'],selection=4,gaia_solution='SB1',
                   search_hypothesis='SB1 without an astrometric orbit',
                   ra_deg=float(r['ra']),dec_deg=float(r['dec']),gaia_period_days=float(r['period_days']),
                   gaia_eccentricity=float(r['eccentricity']),inclination_deg=None,
                   g_mag=float(r['g_mag']),t_mag=float(r['tmag']) if r['tmag'] else None,
                   tic_match='Gaia ID' if r['tic_match']=='same Gaia ID' else 'Proper motion and magnitude',
                   teff_k=temp,logg=float(r['primary_logg']),star_type=freeze.star_type(temp),
                   period_days=float(r['period_days']),field_url=fields.field_url(r),
                   events=sorted(event_rows[tic],key=lambda x:float(x['center_btjd'])))
        adjusted = rv.get(tic,{}).get('adjusted_sectors')=='True'
        rows = sectors(r,adjusted)
        by_sector = {int(s['sector']):s for s in rows}
        if tic in rv:
            assert r['source_id']==rv[tic]['gaia_dr4_source_id']
            stellar(obj,data,rv[tic])
        else:
            event_data(obj,data,by_sector)
            shared(obj['events'],by_sector,curves,measures)
        obj['centroids'] = freeze.localizations(tic,data,loc)
        proc = OUT/'aperture_review/processed' if adjusted else ROOT/'data/processed'
        freeze.fold(tic,obj,data,rows,proc)
        path = freeze.DATA/(tic+'.npz')
        np.savez_compressed(path,**data)
        obj['display_sha256'] = freeze.sha(path)
        objects.append(obj)
    assert len(curves)==len(measures)==10
    np.savez_compressed(freeze.DATA/'sector105-s4.npz',**curves)
    EXPORT.mkdir(exist_ok=True,parents=True)
    with (EXPORT/'false_positives_v0.2.0.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(fp[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(fp)
    parents = ['20261213/pulse_catalog.json','20261215/selection4_search.json','20261215/selection4_review.json']
    rec = dict(schema=1,date='2026-12-15',status='Catalog v0.2.0',selection=4,
               parents={k:freeze.sha(RECORD.parent/k) for k in parents},
               objects=objects,sector105=measures,sector105_sha256=freeze.sha(freeze.DATA/'sector105-s4.npz'),
               selection_counts=dict(sources=61079,usable=60157,single_triggers_reviewed=1595,fp_events_listed=96),
               fp_review_sha256=freeze.sha(EXPORT/'false_positives_v0.2.0.csv'),
               scope='Selection 4 adds all 96 reviewed native-cadence FPs, ten heartbeat candidates and one hold. The broader review includes 289 FPs. No completeness claim.',
               sources_sha256=freeze.SOURCES)
    (RECORD/'pulse_catalog.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print('Selection 4',Counter(o['category'] for o in objects),'shared',Counter(m['camera'] for m in measures))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fields','localize','freeze'])
    action = parser.parse_args().action
    fp,native,rv,stars,checks = inputs()
    if action=='fields':
        fields.CACHE = CACHE
        FIELDS.mkdir(exist_ok=True,parents=True)
        with ThreadPoolExecutor(3) as pool:
            assert all(ok for _,ok in pool.map(fields.field,stars.items()))
    elif action=='localize':
        prepare(native,rv,stars,checks)
    else:
        snapshot(fp,native,rv,stars,checks)
