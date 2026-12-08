"""Download Gaia epoch products for the fixed TIC 382044802 follow-up."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv, hashlib, json, time
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
from astropy.table import Table
from astropy.time import Time
from scripts.common.pulse_search import write_csv
from scripts.common.archive import ROOT,RAW,http,tap

SID='4763604543604790272'
RAWOUT=RAW/'candidate_382044802_epochs_20261207'
OUT=ROOT/'results/compact_pilot_20261207/tic382044802/gaia_epochs'
RAWOUT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)


def fetch(name,retrieval,fmt):
    extension='csv' if fmt=='CSV' else 'vot'
    path=RAWOUT/(name+'.'+extension)
    request=RAWOUT/(name+'.request.json')
    parameters={'ID':SID,'RELEASE':'Gaia DR4','RETRIEVAL_TYPE':retrieval,
                'LINKING_PARAMETER':'SOURCE_ID','FORMAT':fmt,'DATA_STRUCTURE':'DATAMODEL_GAIA'}
    cached=json.loads(request.read_text()) if request.exists() else {}
    if cached.get('complete') and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==cached.get('sha256'):
        return cached
    url='https://gea.esac.esa.int/data-server/data?'+urlencode(parameters)
    reply=http(url,path,max_time=90)
    result={'source_id':SID,'parameters':parameters,'requested_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'response':reply,'complete':False,'path':str(path.relative_to(ROOT))}
    try:
        assert reply['http_status']=='200' and reply['curl_exit']==0,'Archive request failed'
        if fmt=='CSV':
            with path.open() as f:
                reader=csv.DictReader(f);rows=list(reader);columns=reader.fieldnames
            assert columns and 'source_id' in columns,'Missing source_id column'
            assert rows and all(None not in r and all(v is not None for v in r.values()) for r in rows),'Empty or truncated CSV'
            assert all(r['source_id']==SID for r in rows),'Unexpected source ID'
            assert len({r['transit_id'] for r in rows})==len(rows),'Duplicate transit ID'
            table=Table.read(path,format='ascii.csv')
        else:
            table=Table.read(path,format='votable')
            assert len(table)>0 and all(str(s)==SID for s in table['source_id']),'Empty or incorrect source table'
            assert len(set(table['transit_id']))==len(table),'Duplicate transit ID'
            columns=table.colnames
        table.write(OUT/(name+'.ecsv'),format='ascii.ecsv',overwrite=True)
        result.update(complete=True,rows=len(table),columns=list(columns),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      normalized_path=str((OUT/(name+'.ecsv')).relative_to(ROOT)))
    except Exception as exc:result['error']=str(exc)
    request.write_text(json.dumps(result,indent=2)+'\n')
    return result


def summarize():
    rv=Table.read(OUT/'epoch_rv.ecsv',format='ascii.ecsv')
    valid=(np.char.lower(np.asarray(rv['rv_validity_flag'],str))=='true')&(np.asarray(rv['rv_invalid_reason'])==0)
    valid &= np.isfinite(rv['radial_velocity'])&np.isfinite(rv['radial_velocity_error'])&(rv['radial_velocity_error']>0)&np.isfinite(rv['obs_time_rv'])
    chosen=rv[valid]
    times=Time(2455197.5,np.asarray(chosen['obs_time_rv'],float),format='jd',scale='tcb')
    write_csv(OUT/'epoch_rv_valid.csv',[dict(source_id=SID,transit_id=int(r['transit_id']),
        obs_time_rv_tcb_offset_days=float(r['obs_time_rv']),btjd_tdb=float(t),
        radial_velocity_kms=float(r['radial_velocity']),radial_velocity_error_kms=float(r['radial_velocity_error']),
        radial_velocity_status=int(r['radial_velocity_status']),outlier_status=int(r['outlier_status'])) for r,t in zip(chosen,times.tdb.jd-2457000)])
    ast=Table.read(OUT/'epoch_astrometry.ecsv',format='ascii.ecsv')
    raw=Table.read(RAWOUT/'epoch_astrometry.vot',format='votable')
    for col in ['source_id','transit_id','obs_time_tcb','scan_pos_angle','centroid_pos_al','centroid_pos_error_al','used_by_agis_al']:
        for a,b in zip(raw[col],ast[col]):np.testing.assert_equal(a,b)
    ccd_rows=[];finite_count=0;used_count=0
    for row in ast:
        assert len(row['obs_time_tcb'])==10
        for j in range(10):
            pos=float(row['centroid_pos_al'][j]);error=float(row['centroid_pos_error_al'][j]);theta=float(row['scan_pos_angle'][j])
            finite=np.isfinite(pos) and np.isfinite(error) and error>0 and np.isfinite(theta)
            finite_count+=finite;used_count+=finite and bool(row['used_by_agis_al'][j])
            if j==0 or not finite or not bool(row['used_by_agis_al'][j]):continue
            ns=int(row['obs_time_tcb'][j]);corr=float(row['obs_time_bary_corr'])
            barytime=Time(2455197.5,(ns+corr)/86400e9,format='jd',scale='tcb')
            ccd_rows.append(dict(source_id=SID,transit_id=int(row['transit_id']),ccd='AF'+str(j),
                obs_time_tcb_ns_since_j2010=ns,obs_time_bary_corr_ns=corr,btjd_tdb=float(barytime.tdb.jd-2457000),
                centroid_pos_al_mas=pos,centroid_pos_error_al_mas=error,scan_pos_angle_deg=theta,
                parallax_factor_al=float(row['parallax_factor_al']),colour_factor_al=float(row['colour_factor_al'][j]),
                agis_source_excess_noise_mas=float(row['agis_source_excess_noise']),
                ipd_error_al_mas=float(row['ipd_error_al'][j]),blended=bool(row['blended']),multipeak=bool(row['multipeak'])))
    write_csv(OUT/'epoch_astrometry_af.csv',ccd_rows)
    ast_btjd=np.array([r['btjd_tdb'] for r in ccd_rows]);epoch=Time(ast_btjd+2457000,format='jd',scale='tdb')
    summary={'source_id':SID,'tic_id':'382044802','epoch_rv':{'downloaded_transits':len(rv),'valid_transits':len(chosen),
        'utc_date_range':times.utc.isot[[np.argmin(times.jd),np.argmax(times.jd)]].tolist(),
        'time_span_days':float(np.ptp(times.tdb.jd)),'median_error_kms':float(np.median(chosen['radial_velocity_error'])),
        'range_kms':[float(np.min(chosen['radial_velocity'])),float(np.max(chosen['radial_velocity']))],
        'selection':'rv_validity_flag=true; rv_invalid_reason=0; finite velocity/time and positive error.',
        'time_convention':'obs_time_rv + 2455197.5 is already barycentric JD(TCB); converted to TDB without a second barycentric correction.'},
        'epoch_astrometry':{'downloaded_fov_transits':len(ast),'finite_al_ccd_measurements':int(finite_count),
        'finite_al_ccds_used_by_agis':int(used_count),'selected_af_ccd_measurements':len(ccd_rows),
        'selected_fov_transits':len({r['transit_id'] for r in ccd_rows}),
        'utc_date_range':epoch.utc.isot[[np.argmin(epoch.jd),np.argmax(epoch.jd)]].tolist(),
        'time_span_days':float(np.ptp(ast_btjd)),'median_formal_al_error_mas':float(np.median([r['centroid_pos_error_al_mas'] for r in ccd_rows])),
        'ra0_deg':float(ast['ra0'][0]),'dec0_deg':float(ast['dec0'][0]),
        'selection':'AF1-AF9, used_by_agis_al=true, finite AL coordinate/scan angle and positive finite AL error. All original data remain in ECSV and VOTable.',
        'time_convention':'obs_time_tcb is nanoseconds since J2010.0 TCB at Gaia. Add obs_time_bary_corr once for barycentric TCB, then convert to BTJD TDB.',
        'interpretation':'AL local-plane positions with scan angles and parallax factors, not independent RA/Dec pairs. CCD measurements in a FoV transit need not be statistically independent.'},
        'validation':'HTTP 200 and successful transfer; exact source IDs and unique transit IDs; astrometry array roundtrip verified; original response hashes recorded.',
        'orbit_refit_performed':False,
        'datamodels':{'rv':'https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_single.html',
            'astrometry':'https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html'}}
    (OUT/'epoch_data_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('SUMMARY',json.dumps(summary),flush=True)

def main():
    jobs=[('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV'),('epoch_astrometry','EPOCH_ASTROMETRY','VOTABLE')]
    results={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(fetch,*job):job[0] for job in jobs}
        futures[pool.submit(tap,'candidate_382044802_epoch_flags',f'SELECT * FROM gaiadr4.all_source_flags WHERE source_id={SID}',10)]='flags'
        for future in as_completed(futures):
            name=futures[future]
            try:results[name]=future.result()
            except Exception as exc:results[name]={'complete':False,'error':str(exc)}
            print(name,json.dumps(results[name]),flush=True)
    (OUT/'retrieval_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    if all(results[name].get('complete') for name in ['epoch_rv','epoch_astrometry']):summarize()

if __name__=='__main__':main()
