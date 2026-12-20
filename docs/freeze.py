"""Freeze compact display data and their provenance. Requires the survey caches."""
import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from astropy.io import fits
from scripts.followup.inspect_slb6_beaming import bin_native
from targets import CACHE, INPUT, L, P, R, ROOT, S, SLB, VARIABLE, read, selection12, stars
from fields import field_url
from sector105 import study

MCEG = ROOT/'mceg/evidence'
REC = MCEG/'20261213/pulse_catalog.json'
DATA = ROOT/'catalogs/pulse_catalog'
PARENT = MCEG/'20261212/lc_lookalikes.json'
F2 = MCEG/'20261209/figure2_pointwise_medians.json'
S12 = R/'selection12_single_review_20261212'
TABLE = R/'doc_slb6_secondary_numbers_20261208/table1/joint_system_parameters.json'
LABELS = dict(MOVE='Moving source', COMMON='Shared signal', REDUCTION='Extraction', OFF='Off target',
              SHIFT='Image shift', SKY='Background')
SOURCES = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(path):
    SOURCES[str(path.relative_to(ROOT))] = sha(path)
    return path


def load(path):
    return json.loads(source(path).read_text())


def gaia_rows(targets):
    ids = {r['source_id'] for r in targets.values()}
    files = sorted((ROOT/'data/raw').glob('full*ids_part_*.csv')) + [
        R/'compact_pilot_20261207/gaia_parameters.csv', R/'compact_extension_20261207/gaia_parameters.csv',
        R/'selection3_edgeon_20261212/archive/joined_orbits.csv']
    rows = {}
    for path in files:
        with source(path).open() as f:
            for r in csv.DictReader(f):
                sid = r['source_id']
                if sid in ids:
                    rows.setdefault(sid,[]).append(r)
    for tic, star in targets.items():
        def score(r):
            typ = star['solution_type']
            p = r.get('period') or r['astro_period' if typ=='AstroSpectroSB1' else 'sb1_period']
            return (r.get('solution_type',typ)!=typ,abs(float(p)-float(star['period_days'])))
        subset = [r for r in rows[star['source_id']] if ('sb1_period' in r)==(star['selection']==3)]
        row = min(subset,key=score)
        assert score(row)[1]<.05*float(star['period_days'])
        star.update(teff=float(row['teff']),logg=float(row['logg']) if row.get('logg') else None)
        if star['selection']==3:
            prefix = 'astro_' if star['solution_type']=='AstroSpectroSB1' else 'sb1_'
            star['eccentricity'] = row[prefix+'eccentricity']


def star_type(t):
    # Broad temperature labels only. Boundaries are rounded, not spectral fits.
    return 'MKGFAB'[np.searchsorted([3900,5300,6000,7300,10000],t,side='right')]


def field_image(tic, cache=CACHE):
    img = fits.getdata(source(cache/'fields'/f'{tic}.fits')).astype(float)
    assert img.shape==(320,320) and np.isfinite(img).mean()>.98
    lo, high = np.nanpercentile(img,[3,99.98])
    v = np.arcsinh(60*np.clip((img-lo)/(high-lo),0,1))/np.arcsinh(60)
    return np.round(255*np.nan_to_num(v[:,::-1])).astype('uint8')


def localizations(tic, data, new):
    origin = {'272090787':R/'full_sample/candidate_272090787/prf_centroids',
              '382044802':R/'compact_pilot_20261207/tic382044802/prf_centroids_per_event'}
    if tic in SLB:
        records = [load(path) for path in sorted(origin[tic].glob('primary*.json'))]
        assert len(records)==(10 if tic=='272090787' else 35)
    else:
        records = sorted(new[tic],key=lambda r:r['center'])
    assert records
    loc = []
    for n, r in enumerate(records):
        if 'excluded' in r:
            loc.append(dict(sector=r['sector'],center=r['center'],excluded=r['excluded']))
            continue
        mock = r['mocks']
        if tic=='272090787':
            xy = [[v['east_arcsec'],v['north_arcsec']] for v in mock]
        elif tic=='382044802':
            xy = [v['offset_arcsec'] for v in mock]
        else:
            xy = [v[1:3] for v in mock]
        data[f'mock{n}'] = np.asarray(xy,dtype='f4')
        loc.append(dict(sector=int(r['sector']),center=r.get('center',r.get('center_btjd')),
                        offset=r['offset_arcsec'],mocks=len(xy),supplemental=r.get('supplemental',False),
                        boundary=r.get('boundary',r.get('fit_boundary',False)),
                        success=r.get('success',r.get('fit_success')),key=r.get('key',r.get('event_id')),
                        injection_ppm=r.get('injection_ppm',r.get('injection_peak_ppm',r.get('mock_amplitude_ppm')))))
    return loc


def slb_data(tic, obj, data, posterior, fig):
    name = SLB[tic].lower()
    key = name+'_wd'
    params = {r['parameter']:r[key] for r in posterior['rows']}
    for out, param in [('wd_mass_msun','m2'),('period_days','period'),('height_ppm','primary_peak_10min_ppm'),
                       ('secondary_depth_ppm','secondary_depth_ppm'),('wd_teff_k','t2'),('primary_fit_teff_k','t1')]:
        for field,suffix in [('median',''),('minus','_minus'),('plus','_plus')]:
            obj[out+suffix] = params[param][field]
    f=next(p for p in fig['products_sha256'] if f'/{name}/' in p and p.endswith('_display.npz') and '_sky_' not in p)
    assert sha(source(ROOT/f))==fig['products_sha256'][f]
    with np.load(ROOT/f) as a:
        for k in ('primary','secondary'):
            points = a[k+'_points']
            data[k] = points[:,[0,1,3]].astype('f4')
            data[k+'_bins'] = a[k+'_bins'][:,[0,1,3]].astype('f4')
            times = a[k+'_observation_time']-points[:,0]
            centers = np.unique(times.round(5))
            obj[k+'_windows'] = len(centers)
            if k=='primary':
                obj['epoch_btjd'] = float(np.min(times))
        for out, k in [('al','astrometry'),('rv','rv_points')]:
            data[out] = a[k][:,[0,1,3]]
            obj[out+'_n'] = len(data[out])
    assert (obj['primary_windows'],obj['secondary_windows'])==((11,6) if name=='slb5' else (40,36))
    obj.update(star_type='G dwarf' if name=='slb5' else 'F dwarf',category='SLB',kind=SLB[tic],
               count=obj['primary_windows'],height_basis='Joint WD fit, 10 min peak',
               count_basis='Primary windows retained for the joint fit',phase_zero='Primary pulse',
               period_basis='Joint WD fit',evidence='Primary brightenings and secondary eclipses are consistent with the Gaia orbit.')


def variable(tic, obj):
    obj.update(category='Variable',kind=VARIABLE[tic])
    if tic=='233126177':
        rows = read(source(ROOT/'catalogs/selection3_singles/dip_check.csv'))
        period,epoch=np.polyfit([int(r['cycle']) for r in rows],[float(r['dip_btjd']) for r in rows],1)
        obj.update(phase_zero='Repeated dip',epoch_btjd=float(epoch),period_days=float(period),
                   period_basis='Photometric dip ephemeris',count=0,height_ppm=None,height_basis='No isolated pulse',
                   count_basis='Only dips retained',dip_count=sum(int(r['n_deep'])>0 for r in rows),
                   evidence='Thirteen observed deep minima repeat near 65.94 d. Masking them removes the repeatability of the adjacent positive features. The eclipsing interpretation remains provisional.')
        return
    base = S if tic=='70983169' else P
    r=next(x for x in read(source(base/'periodic_review.csv')) if x['tic_id']==tic)
    obj.update(trigger_btjd=float(r['center_btjd']),trigger_days=float(r['duration_days']),
               epoch_btjd=float(r['center_btjd']),period_days=float(r['period_days']),
               period_basis='Photometric search period',phase_zero='Selected brightening')
    if tic=='70983169':
        d = S/'vetting/initial_periodics'
        fit=load(d/'70983169.json')['fits']['flux']
        hb=load(d/'heartbeat_spoc_diagnostics.json')[0]
        assert float(hb['orbit']['eccentricity'])==obj['gaia_eccentricity']
        obj.update(height_ppm=fit['mean_ppm'],height_ppm_error=fit['error_ppm'],count=fit['cycles'],
                   height_basis='Mean of local prepared-flux fits',count_basis='Locally covered cycles',
                   evidence='The broad rise peaks about 0.57 d before periastron and far from the expected foreground conjunction. The narrow excess in SAP reverses sign after allowing for tidal and radial-velocity variations. This favors heartbeat-like variability.')
    elif tic=='143150847':
        obj.update(height_ppm=float(r['amplitude_ppm']),count=int(r['cycles_with_in_pulse_samples']),
                   height_basis='Periodic search box in harmonic residuals',count_basis='Sampled search cycles',
                   evidence='The phase curve has positive and negative lobes of comparable size in a highly eccentric binary. This is a heartbeat candidate based on morphology alone. No tidal fit is available.')
    else:
        info=load(P/'followup_tic20227700/followup_summary.json')
        fit=info['photometric_checks'][0]
        eph=info['orbital_checks']
        obj.update(height_ppm=float(fit['amplitude_ppm']),height_ppm_error=float(fit['error_ppm']),
                   count=int(fit['events']),epoch_btjd=eph['primary_epoch_btjd'],period_days=eph['photometric_period_days'],
                   period_basis='Photometric eclipse ephemeris',phase_zero='Deeper eclipse',
                   height_basis='Local quadratic residual, sensitive to baseline',count_basis='Weak excess windows',
                   evidence='Two target-associated eclipses are about 4.7% and 4.1% deep. The weak positive feature falls between them, 2.79 d after the deeper minimum. Its height depends strongly on the baseline. The light curve supports an eccentric eclipsing binary.')


def false_events(obj, data, events, codes, labels):
    strongest=max(events,key=lambda r:float(r['native_ppm']))
    obj.update(category='FP',kind=' + '.join(dict.fromkeys(LABELS[r['pattern']] for r in events)),
               height_ppm=float(strongest['native_ppm']),height_basis='Largest native-cadence pulse fit',
               count=len(events),count_basis='Distinct reviewed brightenings',epoch_btjd=float(strongest['fitted_btjd']),
               phase_zero='Largest trigger',period_basis='Gaia binary orbit',evidence=strongest['evidence'])
    for n,r in enumerate(events):
        key=r['event_id']
        assert obj['gaia_dr4_source_id']==r['gaia_dr4_source_id'] and int(r['selection'])==obj['selection']
        fit=codes[key]
        t=float(r['fitted_btjd'])
        w=float(r['fitted_hours'])/24
        with np.load(source(L/f"n{fit['code']}.npz")) as z:
            use = abs(z['time']-t)<max(.26,1.5*w)
            data['local'+str(n)] = np.column_stack([(z['time'][use]-t)*24,
                   (z['flux'][use]-np.median(z['flux'][use]))*1e6,z['sap'][use]*1e6]).astype('f4')
        pixdir= S/'vetting/single_review/pixels' if r['selection']=='3' else S12/'pixels'
        with np.load(source(pixdir/(key+'.npz'))) as z:
            for k in ['target','median_image','delta']:
                data[k+str(n)] = z[k].astype('f4')
            use=abs(z['time']-t)<max(.26,1.5*w)
            data['aperture'+str(n)]=np.column_stack([(z['time'][use]-t)*24,z['aperture'][use]]).astype('f4')
        z=np.load(source(ROOT/'data/processed'/(labels[(r['tic_id'],r['sector'])]+'.npz')))
        data['sector'+str(n)] = np.column_stack([z['time']-t,z['flux']*1e6]).astype('f4')
        if r['pattern']=='MOVE':
            with np.load(source(S12/'frames'/(r['review_id']+'.npz'))) as z:
                data['frames'+str(n)]=z['frames'].astype('f4')


def fold(tic, obj, data, rows, processed=ROOT/'data/processed'):
    # Retain all available phase bins and their observed sampling counts.
    parts, types, paired = [],set(),[]
    for r in rows:
        if tic in SLB:
            if r['provenance'] not in ('SPOC','TESS-SPOC'):
                continue
            with fits.open(source(ROOT/r['path'])) as h:
                d=h[1].data
                ok=d['QUALITY']==0
                keys=['TIME','SAP_FLUX','SAP_FLUX_ERR']
                for k in keys:
                    ok &= np.isfinite(d[k]) & (d[k]>0)
                t,y,e=(np.array(d[k][ok],float) for k in keys)
                norm=np.median(y)
                t,y,e,_=bin_native(t,y,e,h[1].header['TIMEDEL'])
                y,e=y/norm-1,e/norm
            types.add('SAP')
        else:
            with np.load(source(processed/(r['label']+'.npz'))) as z:
                t,y = z['time'],z['flux']
                ix=np.isfinite(t)&np.isfinite(y)
                if 'crossing_btjd' in obj:
                    # Omit the contaminated conjunction from the candidate display fold.
                    ix &= abs(t-obj['crossing_btjd']) > 0.5
                if tic=='70983169' and r['provenance']=='TESS-SPOC':
                    a=z['sap']
                    m=ix & np.isfinite(a)
                    u=t[m]-t[m].mean()
                    # Compare the same measurements before and after PDC.
                    pair=[(v[m]-np.polyval(np.polyfit(u,v[m],1),u))*1e6 for v in (y,a)]
                    dt=((t[m]-obj['epoch_btjd']+.5*obj['period_days'])%obj['period_days'])-.5*obj['period_days']
                    paired.append(np.column_stack([dt,*pair]))
                t,y=t[ix],y[ix]
            if len(t)<3:continue
            e=np.ones_like(t)
            types.add(r['provenance'])
        x=t-t.mean()
        residual=y-np.polyval(np.polyfit(x,y,1,w=1/e),x)
        parts.append(np.column_stack([t,residual*1e6,e*1e6]))
    t,y,e=np.vstack(parts).T
    phase=((t-obj['epoch_btjd'])/obj['period_days']+.5)%1-.5
    index=np.floor((phase+.5)*220).astype(int)
    values=[]
    for k in np.unique(index):
        m=index==k
        a=e[m]**-2
        values.append([np.average(phase[m],weights=a),np.average(y[m],weights=a),m.sum()])
    data['fold']=np.array(values)
    obj.update(phase_samples=len(t),phase_sectors=len(parts),phase_sources=', '.join(sorted(types)))
    if tic=='382044802':
        assert (len(t),len(parts))==(122346,40)
    if paired:
        assert len(paired)==3
        data['matched']=np.vstack(paired).astype('f4')
    if obj['category'] in ('Variable','Hold','SLC'):
        data['orbital_points']=np.column_stack([phase,y]).astype('f4')

def main():
    DATA.mkdir(parents=True,exist_ok=True)
    REC.parent.mkdir(parents=True,exist_ok=True)
    previous=load(PARENT)
    for path, digest in previous['sha256'].items():
        if path.endswith('false_positives.csv') or path.endswith('screen.csv'):
            assert sha(source(ROOT/path))==digest
    for path in [R/'all_assessed_status.csv',P/'tess_matches.csv',S/'tess_matches.csv',
                 P/'prior_assessed_status.csv',P/'targets.csv',
                 ROOT/'catalogs/selection12_singles/review.csv', ROOT/'catalogs/selection3_singles/review.csv',
                 P/'status007/periodic_vetting.csv', S/'vetting/initial_periodics/dispositions.json']:
        source(path)
    records=stars()
    gaia_rows(records)
    posterior, fig = load(TABLE),load(F2)
    codes={r['event_id']:r for r in read(source(L/'screen.csv'))}
    events=defaultdict(list)
    for r in read(source(INPUT)):
        # Keep the original atlas ID even when its batch spans two channels.
        r['selection']=str(records[r['tic_id']]['selection'])
        events[r['tic_id']].append(r)
    sectors=defaultdict(list)
    for r in read(source(S12/'sectors.csv')):
        if r['tic_id'] in records:
            sectors[r['tic_id']].append(r)
    for t,r in records.items():
        if r['selection']==3:
            for path in sorted((S/'sectors').glob(r['source_id']+'_s*.json')):
                result=load(path)
                if result['complete']:
                    sectors[t].append(result['sector'])
    labels={(str(r['tic_id']),str(r['sector'])):r['label'] for v in sectors.values() for r in v}
    loc=defaultdict(list)
    for f in sorted((CACHE/'prf').glob('*.json')):
        item=load(f)
        loc[item['tic']].append(item)
    samples=[]
    ordering=[*SLB,*VARIABLE,*sorted(events,key=lambda t:(events[t][0]['pattern'],int(t)))]
    assert len(ordering)==len(set(ordering))==124
    for t in ordering:
        r=records[t]
        data=dict(field=field_image(t))
        row=dict(tic_id=t,gaia_dr4_source_id=r['source_id'],selection=r['selection'],gaia_solution=r['solution_type'],
                 search_hypothesis={1:r.get('lens_hypothesis') or 'WD',2:r.get('lens_hypothesis',''),3:'Matched SB1 and astrometry'}[r['selection']],
                 ra_deg=float(r['ra']),dec_deg=float(r['dec']),gaia_period_days=float(r['period_days']),
                 gaia_eccentricity=float(r['eccentricity']) if r.get('eccentricity') else None,inclination_deg=float(r['inclination_deg']) if r['inclination_deg'] else None,
                 g_mag=float(r['g_mag']),t_mag=float(r['tmag']) if r.get('tmag') else None,
                 tic_match='Gaia ID' if r['tic_match']=='same Gaia ID' else 'Proper motion and magnitude',
                 teff_k=r['teff'], logg=r['logg'],star_type=star_type(r['teff']),
                 period_days=float(r['period_days']),field_url=field_url(r),events=sorted(events[t],key=lambda x:float(x['center_btjd'])))
        if t in SLB:
            slb_data(t,row,data,posterior,fig)
        elif t in VARIABLE:
            variable(t,row)
        else:
            false_events(row,data,row['events'],codes,labels)
        row['centroids']=localizations(t,data,loc)
        fold(t,row,data,sectors[t])
        path=DATA/(t+'.npz')
        np.savez_compressed(path,**data)
        row['display_sha256']=sha(path)
        samples.append(row)
        if t in SLB or t in VARIABLE:
            print(t,row['period_days'],row['height_ppm'],row['phase_samples'],len(row['centroids']),flush=True)
    curves, comparisons = study()
    np.savez_compressed(DATA/'sector105.npz',**curves)
    n=sum(len(x['events']) for x in samples)
    assert n==123 and len(curves)==31
    census='20261210/manuscript_search_selections.json'
    counts=load(MCEG/census)['selection_counts']
    groups=[counts['Selection 1'],counts['Selection 2']]
    channels=selection12()
    reviewed=Counter(channels[e['gaia_dr4_source_id']] for e in read(ROOT/'catalogs/selection12_singles/review.csv'))
    listed=Counter(r['selection'] for r in samples for e in r['events'])
    parents=[census,'20261212/lc_lookalikes.json','20261212/selection12_single_review.json','20261212/selection3_search_review_003.json',
             '20261212/selection3_search_review_001.json','20261210/tic20227700_followup.json','20261210/parent_search_vetting_007.json',
             '20261209/figure2_pointwise_medians.json','20261209/manuscript_slb_naming.json']
    record=dict(schema=1,date='2026-12-13',status='Catalog v0.1.0',paper='https://arxiv.org/abs/2612.16695',
                parents={x:sha(MCEG/x) for x in parents},
                scope='SLB5 and SLB6, four selected examples of stellar variability, and all 123 retained hard-to-distinguish FP events on 118 targets. No completeness inference.',
                units='Time in BTJD (TDB) or days unless noted. TESS amplitudes in ppm, sky offsets in arcsec, AL in mas, RV in km/s.',
                display_directory='catalogs/pulse_catalog',sources_sha256=SOURCES,
                objects=samples,sector105=comparisons,sector105_sha256=sha(DATA/'sector105.npz'))
    record.update(
        reproduction=['python docs/charts.py','python -m sphinx -W -E -b html docs docs/_build/html','python docs/verify.py'],
        selection_counts={'sources':[g['sources'] for g in groups]+[2122],
                          'usable':[g['sources_with_analyzed_photometry'] for g in groups]+[2089],
                          'single_triggers_reviewed':[reviewed[1],reviewed[2],137],
                          'fp_events_listed':[listed[i] for i in (1,2,3)]},
        localization={'method':'PRF centroid of the event difference relative to the masked sector mean. Eclipses use reversed sign.',
                      'supplemental':'Match real missing-cadence patterns to controls, minimum three samples per block. Inspect boundary flags.',
                      'control_note':'59 compatible control times in S1-1404. Other retained localizations have 67. Exclude one S72 eclipse of TIC 20227700 with no preceding window.'},
        sector105_definition='BTJD 4231.42. Mean residual within 1.5 hours relative to a linear fit 3 to 6 hours away. Repeat at minus 12 and minus 24 hours. Prepared and aperture contrasts use ppm. Background uses native units.',
        limitations=['Selected examples of variables, no systematic variability census.',
                     'The two SLBs use saved epoch astrometry and RV observations. Additional Gaia DataLink requests returned database errors and connection resets. The AIP mirror returned a maintenance page.',
                     'The plotted epoch and phase points have no model overlays. Photometric baselines and Gaia nuisance corrections remain.',
                     'Broad primary temperature bins are descriptive for the non-SLB objects.'],
        sources={'temperature_scale':'https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt',
                 'image_service':'https://alasky.cds.unistra.fr/hips-image-services/hips2fits',
                 'localization_method':'https://arxiv.org/abs/1801.07874'})
    REC.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print('Objects',len(samples),'events',n,'inputs',len(SOURCES),'stored in',REC)


if __name__=='__main__':
    main()
