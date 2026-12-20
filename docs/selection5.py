"""Build the Selection 5 catalog extension in the local search workspace."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import json

from astropy.time import Time
import numpy as np

import fields
import freeze
import localize
from targets import ROOT, R, read

OUT = R/'selection5_search_20261219'
WORK = R/'selection5_review_20261220'
CACHE = R/'pulse_catalog_20261220'
CAT = ROOT/'catalogs/selection5'
DATA = freeze.DATA/'selection5'
RECORD = ROOT/'mceg/evidence/20261220'
fields.CACHE = CACHE
localize.DIR = CACHE/'prf'


def get(path):
    return json.loads(path.read_text())


def window(row):
    tic, sid = row['tic_id'], row['source_id']
    star = get(OUT/'targets'/(sid+'.json'))['match']
    assert star['tic_id']==tic
    key = 'S5-'+row['event_id']
    if row['kind']=='single':
        pixels = get(WORK/'pixels'/(row['event_id']+'.json'))
        return star, (tic, key, int(row['sector']), float(row['fitted_btjd']),
                      float(row['fitted_hours'])/24, float(row['native_ppm']), pixels['cutout_path'])
    raw = get(OUT/'screen/targets'/(sid+'.json'))
    fits, = [w['fits'] for w in raw['repeated_local_fits'] if w['event_id']==row['event_id']]
    best = max((r for r in fits if r['series']=='raw'), key=lambda v:v['local_snr'])
    s = int(best['sector'])
    files = sorted((OUT/'pixels').glob(f'tic{tic}_s{s:04d}_gaia{sid}_*.json'))
    archive = get(files[0])['cutout_path'] if files else None
    if tic == '260476144':
        files = list((ROOT/'data/raw/selection5_pair_20261220').glob(f'tess-s{s:04d}-*96.193639*fits'))
        if files:
            archive = str(files[0].relative_to(ROOT))
    return star, (tic, key, s, best['center_btjd'], best['duration_days'], best['amplitude_ppm'], archive)


def prepare(rows):
    localize.DIR.mkdir(parents=True, exist_ok=True)
    tasks = [window(row) for row in rows]
    stars = {job[0]: star for star, job in tasks}
    with ThreadPoolExecutor(3) as threads, ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(localize.fit, job) for job in tasks]
        for tic, ok in threads.map(fields.field, stars.items()):
            print('Field', tic, ok, flush=True)
        for future in jobs:
            future.result()
    missing = [job[1] for _,job in tasks if not (localize.DIR/(job[1]+'.json')).is_file()]
    if missing:
        raise ValueError(missing)


FOLLOWUP = {
    '52869343': ('joint/posterior_summary.csv', 'tic52869343_en.pdf', 11),
    '63082902': ('comparison/posterior.csv', 'tic63082902_en.pdf', 8),
}


def candidate(obj):
    """Keep the joint ephemeris separate from the detection-time fits."""
    tic = obj['tic_id']
    root = RECORD/('tic'+tic)
    params, report, count = FOLLOWUP[tic]
    first = tic=='52869343'
    tab = {r['parameter' if first else 'name']:r for r in read(freeze.source(root/params))}
    obj.update(search_period_days=obj['period_days'],search_epoch_btjd=obj['epoch_btjd'],
               search_windows=obj['count'],search_mean_ppm=obj.pop('height_ppm'),
               search_error_ppm=obj.pop('height_ppm_error'),count=count,
               period_basis='Exploratory DA joint fit',phase_zero='Primary conjunction',
               count_basis='Primary windows in the joint fit',height_basis='Joint 10-minute peak',
               report='selection5-'+tic+'.pdf')
    for key,field in [('period','period_days'),('epoch_btjd' if first else 't_front','epoch_btjd'),
                      ('peak_ppm' if first else 'peak','height_ppm'),('m2','wd_mass_msun')]:
        p = tab[key]
        lo,mid,hi = [float(p[k]) for k in (('q16','median','q84') if first else ('p16','median','p84'))]
        assert lo < mid < hi
        obj[field]=mid
        obj[field+'_minus']=mid-lo
        obj[field+'_plus']=hi-mid
    if not first:
        track = freeze.load(root/'pixels/asteroid.json')
        assert abs(track['nearest_cadence_btjd']-obj['crossing_btjd']) < .05
        obj.update(asteroid=track['object'],closest_pixels=track['minimum_pixels'])
        obj['evidence'] = ('A moving source crosses the strongest search window in Sector 46. '
                           'All nine other survey fits are positive. The follow-up resolves '
                           'eight primary pulses and eleven secondary eclipses. The inferred '
                           'white dwarf radius depends on the extraction and light model.')


def chosen():
    repeats = [r for r in read(CAT/'periodic.csv') if r['disposition'] != 'unresolved']
    singles = [r for r in read(CAT/'false_positives.csv')
               if r['native_pass']=='True' or r['pattern']=='MOVE']
    return repeats+singles


def sectors(sid):
    target = freeze.load(OUT/'targets'/(sid+'.json'))
    assert target['complete']
    data = []
    for path in sorted((OUT/'sectors').glob(sid+'_s*.json')):
        entry = freeze.load(path)
        if entry['complete']:
            data.append(entry['sector'])
    assert len(data) == target['searched_sectors'] and data
    return data


def temperatures(ids):
    result = {}
    for f in sorted((OUT/'archive').glob('*.csv')):
        if f.name.startswith('supp_count'):
            continue
        with f.open() as stream:
            for r in csv.DictReader(stream):
                if r.get('source_id') in ids and r.get('teff'):
                    result[r['source_id']] = float(r['teff'])
                    freeze.source(f)
    assert set(result)==ids, ids-set(result)
    return result


def velocity(obj, data, sid):
    folder = OUT/'followup'/sid
    if not (folder/'epoch_rv.csv').is_file():
        folder = ROOT/'data/raw/selection5_pair_20261220'/sid
    if not (folder/'epoch_rv.csv').is_file():
        return
    path = freeze.source(folder/'epoch_rv.csv')
    request = freeze.load(folder/'epoch_rv.request.json')
    assert request['complete'] and request['sha256']==freeze.sha(path)
    cols = ['obs_time_rv','radial_velocity','radial_velocity_error']
    rows = read(path)
    assert all(r['source_id']==sid for r in rows)
    values = [[float(r[k]) for k in cols] for r in rows if r['rv_validity_flag'].lower()=='true'
              and int(r['rv_invalid_reason'])==0 and all(r[k] and np.isfinite(float(r[k])) for k in cols)
              and float(r['radial_velocity_error'])>0]
    t,y,e = np.array(values).T
    btjd = Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000
    data['rv'] = np.column_stack([btjd,y,e])
    obj['rv_n'] = len(y)


def repeat(obj,data,row,review):
    sid,tic = row['source_id'],row['tic_id']
    raw = freeze.load(OUT/'screen/targets'/(sid+'.json'))
    fits, = [r['fits'] for r in raw['repeated_local_fits'] if r['event_id']==row['event_id']]
    fits = sorted((r for r in fits if r['series']=='raw'),key=lambda r:r['center_btjd'])
    assert len(fits)==len({r['cycle'] for r in fits})==int(row['n_fits'])
    obj.update(category=row['disposition'],
               kind={'SLC':'SLC','WEAK':'On hold','DIP':'Eclipse-like','MOD':'Modulation','OSC':'Oscillations'}[row['pattern']],
               epoch_btjd=float(row['center_btjd']), period_days=float(row['fold_days']),
               phase_zero='Tested brightening', period_basis='Photometric search period',
               count_basis='Usable local fits', height_basis='Mean of all local pulse fits',
               evidence=row['evidence'], count=len(fits), height_ppm=float(row['amp_ppm']),
               height_ppm_error=float(row['amp_err_ppm']), positive_fits=int(row['positive']))
    if obj['category']=='SLC':
        assert review['candidates'][tic]==sid
        drop = np.zeros(len(fits),bool)
        if tic=='63082902':
            crossing = review['crossing']
            drop = np.array([abs(r['center_btjd']-crossing['center_btjd']) < .5*crossing['width_days']
                             for r in fits])
            assert drop.sum()==1 and fits[np.argmax(drop)]['sector']==46
            with np.load(freeze.source(WORK/'frames'/(crossing['event_id']+'.npz'))) as z:
                data['crossing']=z['frames']
                data['crossing_target']=z['target']
            obj.update(crossing_span_pix=crossing['span'],crossing_btjd=crossing['center_btjd'],
                       crossing_days=crossing['width_days'])
        arr = np.array([[r['sector'],r['cycle'],r['center_btjd'],r['amplitude_ppm'],r['error_ppm'],d]
                        for r,d in zip(fits,drop)])
        data['windows'] = arr
        good = arr[~drop]
        weight = good[:,4]**-2
        obj.update(count=len(good),positive_fits=int((good[:,3]>0).sum()),
                   height_ppm=float(np.average(good[:,3],weights=weight)),
                   height_ppm_error=float(weight.sum()**-.5), omitted_windows=int(drop.sum()),
                   discovery_peak_ppm=float(row['amp_ppm']), width_hours=float(row['hours']),
                   height_basis='Weighted mean of retained local fits',
                   count_basis='Retained windows with local fits')
        if tic=='63082902':
            assert np.isclose(obj['height_ppm']/obj['height_ppm_error'],float(row['other_snr']))
        candidate(obj)
    velocity(obj,data,sid)


def false_event(obj,data,r,sector):
    from scripts.search.lc_lookalikes import native
    from scripts.search.moving_source_tracks import arc
    key = r['event_id']
    keep = ('review_id selection tic_id sector camera ccd product flux_column pattern evidence disposition '
            'native_min fitted_btjd fitted_hours samples native_ppm native_sap_ppm side_rms formal_snr '
            'core_rms_ratio best_alt alt_gain prepared_ppm aperture_ppm fixed_sky_ppm controls_pos controls_n '
            'event_id lc_uri cutout_url shape_pass native_pass').split()
    event = {k:r[k] for k in keep}
    event.update(gaia_dr4_source_id=r['source_id'], center_btjd=r['discovery_btjd'],
                 duration_days=str(float(r['hours'])/24), also_matched='',page='',slot='')
    t = float(r['fitted_btjd'])
    obj.update(category='FP',kind=freeze.LABELS[r['pattern']], count=1, events=[event],
               height_ppm=float(r['native_ppm']),height_basis='Native-cadence pulse fit',
               count_basis='Illustrated false-positive event',epoch_btjd=t,
               phase_zero='Selected trigger',period_basis='Gaia binary orbit',evidence=r['evidence'])
    width = max(.26,1.5*float(r['fitted_hours'])/24)
    source = freeze.source(ROOT/sector['path'])
    assert freeze.sha(source)==sector['sha256'] and sector['source_id']==r['source_id']
    z = native(dict(product=sector['provenance'],ra_deg=obj['ra_deg'],dec_deg=obj['dec_deg']),source)
    use = abs(z['time']-t)<width
    data['local0'] = np.column_stack([(z['time'][use]-t)*24,
        (z['flux'][use]-np.median(z['flux'][use]))*1e6,z['sap'][use]*1e6]).astype('f4')
    with np.load(freeze.source(WORK/'pixels'/(key+'.npz'))) as z:
        for name in ('target','median_image','delta'):
            data[name+'0'] = z[name].astype('f4')
        use = abs(z['time']-t)<width
        data['aperture0'] = np.column_stack([(z['time'][use]-t)*24,z['aperture'][use]]).astype('f4')
    with np.load(freeze.source(ROOT/'data/processed'/(sector['label']+'.npz'))) as z:
        data['sector0'] = np.column_stack([z['time']-t,z['flux']*1e6]).astype('f4')
    if r['pattern']=='MOVE':
        with np.load(freeze.source(WORK/'frames'/(key+'.npz'))) as z:
            data['frames0'] = z['frames']
            tr = arc(z['frames'].astype(float),z['target'])
        for dest,k in [('frames','n'),('span_pix','span'),('rms_pix','rms'),('offset_pix','offset'),
                       ('first_frame','i'),('last_frame','j'),('first_x','x'),('first_y','y'),
                       ('last_x','x2'),('last_y','y2')]:
            event['track_'+dest] = str(tr[k])


def snapshot():
    DATA.mkdir(exist_ok=True, parents=True)
    review = freeze.load(RECORD/'selection5_review.json')
    for key,h in review['sha256'].items():
        assert freeze.sha(ROOT/key)==h, key
    rows = chosen()
    temp = temperatures({r['source_id'] for r in rows})
    objects = []
    for r in rows:
        star,job = window(r)
        tic, sid = r['tic_id'], r['source_id']
        assert sid==star['source_id']
        teff = temp[sid]
        data = dict(field=freeze.field_image(tic,CACHE))
        p = float(star['period_days'])
        hypothesis = {'1':'WD', '2':'Massive companion', '3':'Matched SB1 and astrometry'}[str(star['channel'])]
        obj = dict(tic_id=tic,gaia_dr4_source_id=sid,selection=5,gaia_solution=star['solution_type'],
                   search_hypothesis='Faint extension / '+hypothesis,
                   ra_deg=float(star['ra']),dec_deg=float(star['dec']),gaia_period_days=p,
                   gaia_eccentricity=float(star['eccentricity']),inclination_deg=float(star['inclination_deg']) if star['inclination_deg'] else None,
                   g_mag=float(star['g_mag']),t_mag=float(star['tmag']) if star['tmag'] else None,
                   tic_match='Gaia ID' if star['tic_match']=='same Gaia ID' else 'Proper motion and magnitude',
                   teff_k=teff,logg=float(star['primary_logg']) if star['primary_logg'] else None,
                   star_type=freeze.star_type(teff),period_days=p,field_url=fields.field_url(star),events=[])
        data_rows = sectors(sid)
        if r['kind']=='periodic':
            repeat(obj,data,r,review)
        else:
            false_event(obj,data,r,next(s for s in data_rows if int(s['sector'])==int(r['sector'])))
        loc = freeze.load(localize.DIR/(job[1]+'.json'))
        assert loc['tic']==tic and loc['key']==job[1] and loc['center']==job[3]
        obj['centroids'] = freeze.localizations(tic,data,{tic:[loc]})
        freeze.fold(tic,obj,data,data_rows)
        path = DATA/(tic+'.npz')
        np.savez_compressed(path,**data)
        obj.update(display_file=str(path.relative_to(freeze.DATA)),display_sha256=freeze.sha(path))
        objects.append(obj)
    assert len(objects)==len({o['tic_id'] for o in objects})
    parents = ['20261215/moving_sources.json','20261220/selection5_review.json',
               '20261220/selection5_pair/review.json','20261219/tic52869343/pixel_review.json']
    parents.append('20261220/tic63082902/pixels/asteroid.json')
    for tic,(params,report,_) in FOLLOWUP.items():
        parents.extend(f'20261220/tic{tic}/{name}' for name in
                       (params,report,'README.md','tracking.yaml'))
    record = dict(schema=1, date='2026-12-20', status='Catalog v0.4.0', selection=5, objects=objects,
                  scope='Selection 5 review snapshot. Two provisional self-lensing candidates. No completeness claim.',
                  parents={k:freeze.sha(RECORD.parent/k) for k in parents},
                  ledgers={p.name:freeze.sha(p) for p in sorted(CAT.glob('*.csv'))},
                  atlas_sha256=freeze.sha(CAT/'review.pdf'),
                  sources_sha256=freeze.SOURCES)
    (RECORD/'pulse_catalog.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('Selection 5',len(objects),'targets')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','freeze'])
    if parser.parse_args().action=='prepare':
        prepare(chosen())
    else:
        snapshot()
