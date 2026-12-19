"""Prepare per-event photometry, astrometry and image data for the motion extension."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import json
from pathlib import Path

from astropy.io import fits
import numpy as np

import fields
import freeze
import localize
from scripts.search import lc_lookalikes as lc
from scripts.search.moving_source_review import (
    ROOT, R, ALT, WORK, FOUR, THREE, EXT, OLD12, DATA, pixel_path, read, get, selections)
from scripts.search.moving_source_tracks import candidate

REC=ROOT/'mceg/evidence/20261215'
DIR=ROOT/'catalogs/moving_sources'
BASE=get(REC.parent/'20261213/pulse_catalog.json')['objects']+get(REC/'pulse_catalog.json')['objects']
EXISTING={o['tic_id']:o for o in BASE}
PUBLISHED={r['event_id'] for o in BASE for r in o['events']}
OUT=WORK/'measured'
fields.CACHE=WORK
localize.DIR=WORK/'prf'


def targets():
    stars={}
    for path in (R/'all_assessed_status.csv',EXT/'tess_matches.csv',THREE/'tess_matches.csv',FOUR/'tess_matches.csv'):
        for r in read(path):
            stars[r['source_id']]=r
    return stars


def shortlisted():
    return {r['event_id']:r for r in read(WORK/'tracks.csv')
            if r['event_id'] not in PUBLISHED and candidate(r)}


def meta(r):
    if int(r['selection'])<3:
        return S12[r['label']]
    p=R/r['batch']/'sectors'/f"{r['source_id']}_s{int(r['sector']):04d}.json"
    return get(p)['sector']


def light_curve(job):
    k,m=job
    label=m['id']
    if (OUT/(label+'.npz')).exists() and (OUT/(label+'.json')).exists() and (localize.DIR/(label+'.json')).exists():
        assert get(OUT/(label+'.json'))['event_id']==k
        return
    r=TRIGGERS[k]
    star=STARS[r['source_id']]
    assert r['tic_id']==star['tic_id']
    s=meta(r)
    assert s['label']==r['label'] and s['source_id']==r['source_id']
    pixel=pixel_path(r)
    image=get(pixel/(k+'.json'))
    stamp=get(WORK/'frames'/(k+'.json'))
    cutout=ROOT/image['cutout_path']
    hdr=fits.getheader(cutout,1)
    assert hdr['SECTOR']==int(r['sector'])
    c=float(r['center_btjd'])
    w=float(r['duration_days'])
    path=ROOT/s['path']
    assert freeze.sha(path)==s['sha256']
    z=lc.native(dict(product=s['provenance'],ra_deg=star['ra'],dec_deg=star['dec']),path)
    fit=lc.compare(z,c,w)
    if not fit or not fit['native_ppm']>0:
        raise ValueError('No usable native fit')
    fit={key:(val.item() if isinstance(val,np.generic) else val) for key,val in fit.items()}
    ok=(r['shape']=='True' and lc.close_fit(fit))
    t=float(fit['fitted_btjd'])
    width=max(.26,1.5*float(fit['fitted_hours'])/24)
    use=np.abs(z['time']-t)<width
    data=dict(local=np.column_stack([(z['time'][use]-t)*24,
              (z['flux'][use]-np.median(z['flux'][use]))*1e6,z['sap'][use]*1e6]).astype('f4'))
    proc=ALT/'processed' if r['batch'].endswith('aperture_review') else DATA
    with np.load(proc/(r['label']+'.npz')) as z:
        data['sector']=np.column_stack([z['time']-t,z['flux']*1e6]).astype('f4')
    with np.load(pixel/(k+'.npz')) as z:
        for name in ('target','median_image','delta'):
            data[name]=z[name].astype('f4')
        use=np.abs(z['time']-t)<width
        data['aperture']=np.column_stack([(z['time'][use]-t)*24,z['aperture'][use]]).astype('f4')
    with np.load(WORK/'frames'/(k+'.npz')) as z:
        data['frames']=z['frames'].astype('f4')
        assert np.allclose(z['target'],data['target'])
    np.savez_compressed(OUT/(label+'.npz'),**data)
    info=dict(review_id=label,selection=r['selection'],tic_id=r['tic_id'],gaia_dr4_source_id=r['source_id'],
              sector=r['sector'],camera=str(hdr['CAMERA']),ccd=str(hdr['CCD']),center_btjd=r['center_btjd'],
              duration_days=r['duration_days'],product=s['provenance'],flux_column=s['flux_column'],lc_uri=s['uri'],
              prepared_ppm=r['amplitude_ppm'],event_id=k,cutout_url=image['url'],
              aperture_ppm=stamp['aperture_ppm'],fixed_sky_ppm=stamp['fixed_sky_ppm'],controls_pos='',controls_n='',
              shape_pass=r['shape'],native_pass=str(bool(ok)),lc_sha256=s['sha256'],lc_file=s['path'])
    for key in ('native_min fitted_btjd fitted_hours samples native_ppm native_sap_ppm side_rms '
                'formal_snr core_rms_ratio best_alt alt_gain').split():
        info[key]=fit[key] if isinstance(fit[key],str) or np.isfinite(fit[key]) else ''
    (OUT/(label+'.json')).write_text(json.dumps(info,allow_nan=False))
    localize.fit((star,(r['tic_id'],label,int(r['sector']),t,fit['fitted_hours']/24,fit['native_ppm'],image['cutout_path'])))


def job(item):
    try:
        light_curve(item)
    except Exception as exc:
        print('FAIL',item[1]['id'],repr(exc),flush=True)


def prepare():
    global STARS, TRIGGERS, S12
    STARS=targets()
    TRIGGERS={r['event_id']:r for r in selections()}
    S12={r['label']:r for r in read(OLD12/'sectors.csv')}
    for path in [OUT,WORK/'fields',localize.DIR]:
        path.mkdir(exist_ok=True)
    todo=shortlisted()
    sky={m['tic_id']:STARS[TRIGGERS[k]['source_id']] for k,m in todo.items() if m['tic_id'] not in EXISTING}
    print('Processing',len(todo),'triggers with',len(sky),'additional targets',flush=True)
    with ProcessPoolExecutor(7) as pool, ThreadPoolExecutor(4) as images:
        jobs=pool.map(job,todo.items())
        status=list(images.map(fields.field,sky.items()))
        list(jobs)
    print('Fields',Counter(ok for tic,ok in status),flush=True)


def previous_four():
    # Keep the evidence hash for the pre-motion snapshot valid.
    ledger=ROOT/'catalogs/selection4/false_positives.csv'
    previous=ledger.with_name('false_positives_v0.2.0.csv')
    if not previous.exists():
        assert freeze.sha(ledger)==get(REC/'pulse_catalog.json')['fp_review_sha256']
        previous.write_bytes(ledger.read_bytes())
    assert freeze.sha(previous)==get(REC/'pulse_catalog.json')['fp_review_sha256']
    rows=read(freeze.source(previous))
    return ledger, {r['event_id']:r for r in rows}


def survey_rows(star, data12):
    sid=star['source_id']
    if star['selection']<3:
        rows=data12[sid]
        assert rows and all(r['source_id']==sid for r in rows)
        return rows,DATA
    base=THREE if star['selection']==3 else FOUR
    if base==FOUR and (ALT/'targets'/(sid+'.json')).exists():
        base=ALT
    target=freeze.load(base/'targets'/(sid+'.json'))
    numbers=set(target['coverage']['footprint_sectors'])
    if len(numbers)!=target['requested_sectors']:
        numbers={int(p.stem.split('_s')[-1]) for p in (base/'sectors').glob(sid+'_s*.json')}
    assert len(numbers)==target['requested_sectors']
    rows=[]
    for sec in sorted(numbers):
        result=freeze.load(base/'sectors'/f'{sid}_s{int(sec):04d}.json')
        if result['complete']:
            rows.append(result['sector'])
    assert len(rows)==target['searched_sectors'] and rows
    return rows,ALT/'processed' if base==ALT else DATA


def new_target(tic,r):
    n=r['selection']
    temp=float(r['primary_teff_k']) if n==4 else r['teff']
    obj=dict(tic_id=tic,gaia_dr4_source_id=r['source_id'],selection=n,gaia_solution=r['solution_type'],
             search_hypothesis={1:r.get('lens_hypothesis') or 'WD',2:r.get('lens_hypothesis',''),
                                3:'Matched SB1 and astrometry',4:'SB1 without an astrometric orbit'}[n],
             ra_deg=float(r['ra']),dec_deg=float(r['dec']),gaia_period_days=float(r['period_days']),
             gaia_eccentricity=float(r['eccentricity']) if r.get('eccentricity') else None,
             inclination_deg=float(r['inclination_deg']) if r.get('inclination_deg') else None,
             g_mag=float(r['g_mag']),t_mag=float(r['tmag']) if r.get('tmag') else None,
             tic_match='Gaia ID' if r['tic_match']=='same Gaia ID' else 'Proper motion and magnitude',
             teff_k=temp,logg=float(r['primary_logg']) if n==4 else r['logg'],
             star_type=freeze.star_type(temp),period_days=float(r['period_days']),
             field_url=fields.field_url(r),events=[],centroids=[])
    return obj


def object_data(tic,star,extra,rows12):
    if tic in EXISTING:
        obj=EXISTING[tic].copy()
        assert obj['category']=='FP' and obj['gaia_dr4_source_id']==star['source_id']
        path=freeze.source(freeze.DATA/(tic+'.npz'))
        assert freeze.sha(path)==obj['display_sha256']
        with np.load(path,allow_pickle=False) as z:
            data=dict(z)
    else:
        obj=new_target(tic,star)
        data=dict(field=freeze.field_image(tic,WORK))
    start=len(obj['events'])
    loc=defaultdict(list)
    for i,e in enumerate(extra,start):
        key=e['motion_id']
        with np.load(freeze.source(OUT/(key+'.npz'))) as z:
            for name in z.files:
                data[name+str(i)]=z[name]
        if e['image_quality']=='invalid_norm':
            assert np.isfinite(data['local'+str(i)][:,2]).all() and e['flux_column']!='SAP_FLUX'
            data['aperture'+str(i)]=np.empty((0,2),dtype='f4')
        m=freeze.load(localize.DIR/(key+'.json'))
        assert m['tic']==tic and m['key']==key and m['sector']==int(e['sector'])
        loc[tic].append(m)
    mocks={}
    centroids=freeze.localizations(tic,mocks,loc)
    for name,value in mocks.items():
        data['mock'+str(len(obj['centroids'])+int(name[4:]))]=value
    obj['centroids']=obj['centroids']+centroids
    obj['events']=obj['events']+extra
    peak=max(obj['events'],key=lambda e:float(e['native_ppm']))
    obj.update(category='FP',kind=' + '.join(dict.fromkeys(freeze.LABELS[e['pattern']] for e in obj['events'])),
               height_ppm=float(peak['native_ppm']),height_basis='Largest native-cadence pulse fit',
               count=len(obj['events']),count_basis='Reviewed brightenings at native cadence',
               epoch_btjd=float(peak['fitted_btjd']),phase_zero='Largest trigger',
               period_basis='Gaia binary orbit',evidence=peak['evidence'])
    rows,processed=survey_rows(star,rows12)
    assert {int(r['sector']) for r in rows} >= {int(e['sector']) for e in extra}
    freeze.fold(tic,obj,data,rows,processed)
    path=freeze.DATA/'motion'/(tic+'.npz')
    np.savez_compressed(path,**data)
    obj.update(display_file=str(path.relative_to(freeze.DATA)),display_sha256=freeze.sha(path))
    return obj


def save_rows(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def event_row(tr, track, previous):
    key=track['id']
    r=freeze.load(OUT/(key+'.json'))
    assert r['event_id']==tr['event_id']==track['event_id'] and r['sector']==tr['sector']
    assert r['gaia_dr4_source_id']==tr['source_id'] and r['tic_id']==tr['tic_id']==track['tic_id']
    evidence=(f"A compact excess moves {float(track['span']):.2f} pixels from "
              f"({track['x']}, {track['y']}) in frame {track['i']} to "
              f"({track['x2']}, {track['y2']}) in frame {track['j']}. "
              f"The track lies {float(track['offset']):.2f} pixels from the target at the trigger center.")
    old=previous.get(tr['event_id'])
    if old:
        assert old['pattern']=='MOVE'
        r['review_id']=old['review_id']
    lc_file=r.pop('lc_file')
    freeze.SOURCES[lc_file]=r.pop('lc_sha256')
    quality=freeze.load(WORK/'frames'/(r['event_id']+'.json'))['image_status']
    assert quality in ('strict','bit2048','invalid_norm')
    if quality=='invalid_norm':
        assert r['aperture_ppm'] is None and r['fixed_sky_ppm'] is None
        evidence+=' The independent aperture has a non-positive baseline. The photometry uses the native light curve.'
    r.update(motion_id=key,image_quality=quality,pattern='MOVE',disposition='FP',also_matched='',evidence=evidence,page='',slot='',
             motion_origin='prior MOVE' if track['pattern']=='MOVE' else 'new classification',
             track_frames=track['n'],track_span_pix=track['span'],track_offset_pix=track['offset'],
             track_rms_pix=track['rms'],track_first_frame=track['i'],track_last_frame=track['j'],
             track_first_x=track['x'],track_first_y=track['y'],track_last_x=track['x2'],track_last_y=track['y2'])
    if r['selection']=='4' and not old:
        previous[r['event_id']]=dict(tic_id=r['tic_id'],source_id=r['gaia_dr4_source_id'],sector=r['sector'],
            center_btjd=r['center_btjd'],duration_hours=round(float(r['duration_days'])*24,8),
            local_ppm=r['prepared_ppm'],native_pass=r['native_pass'],pattern='MOVE',evidence=evidence,
            event_id=r['event_id'],review='motion',review_id=r['review_id'])
    return {k:str(v) if v is not None else '' for k,v in r.items()}


def summarize(decisions):
    from scripts.search.moving_source_review import requests
    from scripts.search.moving_source_tracks import candidate
    triggers=selections()
    drift=read(WORK/'motion.csv')
    checks=read(WORK/'tracks.csv')
    errors=read(WORK/'errors.csv')
    lookup={r['event_id']:r for r in triggers}
    images={r['event_id']:r for r in checks}
    assert len(lookup)==len(drift)==41720 and len(images)==len(checks)
    assert all(r['event_id']==s['event_id'] for r,s in zip(triggers,drift))
    eligible={r['event_id'] for r in requests()}
    missing=eligible-images.keys()
    flags=read(WORK/'flags.csv')
    strict_fail={r['event_id'] for r in errors}
    relaxed={r['event_id'] for r in flags if r.get('status')=='ok'}
    assert relaxed<=strict_fail
    assert missing==strict_fail-relaxed,(len(missing),len(errors))
    assert all(get(WORK/'frames'/(k+'.json'))['image_status']=='bit2048' for k in relaxed)
    assert all(r['event_id'] in eligible or r['archived']=='True' for r in checks)
    assert all(candidate(r)==(r['candidate']=='True') for r in checks)
    assert all(r['decision'] in {'MOVE','inconclusive','no_native_fit'} for r in decisions.values())
    def counts(keys):
        tally=Counter(lookup[k]['selection'] for k in keys)
        return [tally[str(i)] for i in range(1,5)]
    added={k for k,r in decisions.items() if r['decision']=='MOVE'}
    stats=dict(triggers=counts(lookup),shape=counts(k for k,r in lookup.items() if r['shape']=='True'),
               centroids=counts(r['event_id'] for r in drift if r['drift']),
               eligible=counts(eligible),unavailable=counts(missing),sequences=counts(images),
               archived=counts(k for k,r in images.items() if r['archived']=='True'),
               nominated=counts(decisions),added=counts(added),
               old_move=counts(k for k in added if images[k]['pattern']=='MOVE'),
               new_move=counts(k for k in added if images[k]['pattern']!='MOVE'),
               decisions=Counter(r['decision'] for r in decisions.values()),strict_errors=errors,flag_recovery=counts(relaxed),
               flags_listed=counts(k for k in added if get(WORK/'frames'/(k+'.json'))['image_status']=='bit2048'),
               missing=[r for r in errors if r['event_id'] in missing])
    (WORK/'counts.json').write_text(json.dumps(stats,indent=2)+'\n')
    return stats


def snapshot():
    DIR.mkdir(exist_ok=True)
    (freeze.DATA/'motion').mkdir(exist_ok=True)
    ledger,previous=previous_four()
    selected=shortlisted()
    decisions={r['event_id']:r for r in read(freeze.source(DIR/'review.csv'))}
    assert selected.keys()==decisions.keys()
    inputs={r['event_id']:r for r in selections()}
    stars=targets()
    wanted={}
    grouped=defaultdict(list)
    for k,m in sorted(selected.items(),key=lambda kv:kv[1]['id']):
        decision=decisions[k]
        assert decision['motion_id']==m['id']
        assert all(decision[a]==m[b] for a,b in [('selection','selection'),('tic_id','tic_id'),
            ('sector','sector'),('track_frames','n'),('span_pix','span'),('offset_pix','offset'),
            ('rms_pix','rms'),('score','score'),('previous_pattern','pattern')])
        if decision['decision']!='MOVE':
            continue
        r=inputs[k]
        if get(WORK/'frames'/(k+'.json'))['image_status']=='bit2048':
            assert int(m['n'])>=7 and float(m['contrast'])>=5
        tic=r['tic_id']
        star=stars[r['source_id']]
        star['selection']=int(r['selection'])
        assert tic==star['tic_id'] and (tic not in wanted or wanted[tic]['source_id']==r['source_id'])
        wanted[tic]=star
        grouped[tic].append(event_row(r,m,previous))
    print('Retained motion entries',len(wanted),sum(map(len,grouped.values())),flush=True)
    freeze.gaia_rows({k:v for k,v in wanted.items() if v['selection']<4 and k not in EXISTING})
    data12=defaultdict(list)
    for row in read(freeze.source(OLD12/'sectors.csv')):
        if row['tic_id'] in wanted:
            data12[row['source_id']].append(row)
    def assemble(tic):
        events=sorted(grouped[tic],key=lambda e:float(e['center_btjd']))
        return object_data(tic,wanted[tic],events,data12)
    with ThreadPoolExecutor(6) as pool:
        objects=list(pool.map(assemble,sorted(wanted,key=int)))
    additions=[r for obj in objects for r in obj['events'] if r.get('motion_id')]
    assert len(additions)==len({r['event_id'] for r in additions})
    save_rows(DIR/'false_positives.csv',additions)
    save_rows(ledger,list(previous.values()))
    stats=summarize(decisions)
    for file in (WORK/'triggers.csv',WORK/'motion.csv',WORK/'tracks.csv',WORK/'counts.json',WORK/'flags.csv',WORK/'errors.csv',
                 R/'all_assessed_status.csv',EXT/'tess_matches.csv',THREE/'tess_matches.csv',FOUR/'tess_matches.csv',
                 Path(__file__).resolve(),ROOT/'scripts/search/moving_source_review.py',
                 ROOT/'scripts/search/moving_source_tracks.py'):
        freeze.source(file)
    record=dict(schema=1,date='2026-12-15',status='Catalog v0.3.0',
        parents={name:freeze.sha(REC.parent/name) for name in ('20261213/pulse_catalog.json','20261215/pulse_catalog.json')},
        counts=stats,objects=objects,inputs_sha256=freeze.SOURCES,
        fp_review_sha256=freeze.sha(ledger),motion_sha256=freeze.sha(DIR/'false_positives.csv'),
        decisions_sha256=freeze.sha(DIR/'review.csv'),
        scope='Search for compact moving residuals across the four selections. Counts describe reviewed events. Sensitivity and completeness are uncalibrated.')
    (REC/'moving_sources.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('Added',Counter(e['selection'] for e in additions),'S4 review',len(previous),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','freeze'])
    if cli.parse_args().action=='prepare':
        prepare()
    else:
        snapshot()
