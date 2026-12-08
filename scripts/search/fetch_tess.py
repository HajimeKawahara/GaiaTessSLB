"""Get TIC matches and existing TESS light curves for the first 24 priorities."""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
from scripts.common.archive import ROOT, RAW, mast, http


def geometry_window(source_id, start, stop, sample_path=None):
    with np.load(sample_path or ROOT/'data/orbit_samples'/f'{source_id}.npz') as s:
        period=s['period'];t0=s['t0'];duration=s['duration']
        epoch=t0+np.ceil((start-t0)/period)*period
        inside=s['usable']&(epoch>=start)&(epoch<=stop)
        return float(inside.mean())


def inspect(row, sample_path=None):
    sid=row['source_id'];ra=float(row['ra']);dec=float(row['dec'])
    tic_rows=mast(f'tic_{sid}','Mast.Catalogs.Tic.Cone',{'ra':ra,'dec':dec,'radius':.005})
    # TIC coordinates are at epoch J2000; Gaia DR4 NSS is at J2017.5.
    def separation(tic, propagate):
        tr=float(tic['ra']);td=float(tic['dec'])
        if propagate and tic.get('pmRA') is not None and tic.get('pmDEC') is not None:
            tr+=float(tic['pmRA'])*17.5/(3.6e6*math.cos(math.radians(td)))
            td+=float(tic['pmDEC'])*17.5/3.6e6
        dra=(tr-ra+180)%360-180
        return 3600*math.hypot(dra*math.cos(math.radians(dec)),td-dec)
    for tic in tic_rows:
        tic['_sep_arcsec']=separation(tic,False)
        tic['_epoch_sep_arcsec']=separation(tic,True)
    exact=[t for t in tic_rows if str(t.get('GAIA'))==sid and t.get('disposition')!='DUPLICATE']
    if len(exact)==1:tic=exact[0];method='same Gaia ID'
    else:
        candidates=sorted([t for t in tic_rows if t.get('disposition')!='DUPLICATE'
                           and t.get('GAIAmag') is not None
                           and abs(float(t['GAIAmag'])-float(row['g_mag']))<.75],
                          key=lambda t:t['_epoch_sep_arcsec'])
        if not candidates or candidates[0]['_epoch_sep_arcsec']>1:raise ValueError('No unambiguous TIC match after epoch correction')
        if len(candidates)>1 and candidates[1]['_epoch_sep_arcsec']<1:raise ValueError('Ambiguous TIC position match after epoch correction')
        tic=candidates[0];method='J2000 to J2017.5 proper-motion match within 1 arcsec; G difference < 0.75 mag'
    tic_id=str(tic['ID'])
    obs=mast(f'observations_tic_{tic_id}','Mast.Caom.Filtered',{'columns':'*','filters':[{'paramName':'target_name','values':[tic_id,'TIC '+tic_id]}]})
    products=[]
    for o in obs:
        uri=o.get('dataURL') or ''
        if not uri.lower().endswith(('_lc.fits','_llc.fits','-lc.fits')):continue
        # Aggregate HLSP entries are not individual observing sectors.
        if o.get('sequence_number') is None or int(o['sequence_number'])<1:continue
        start=float(o['t_min'])-56999.5;stop=float(o['t_max'])-56999.5
        prob=geometry_window(sid,start,stop,sample_path)
        products.append({'source_id':sid,'tic_id':tic_id,'sector':o.get('sequence_number'),
            'provenance':o.get('provenance_name'),'start_btjd':start,'stop_btjd':stop,
            'joint_geometry_window_fraction':prob,'uri':uri,'obsid':o.get('obsid'),
            't_exptime':o.get('t_exptime')})
    # Choose one product per sector, preferring SPOC over community products.
    per_sector={}
    priority={'SPOC':0,'TESS-SPOC':1,'TARS':2,'QLP':3}
    for p in sorted(products,key=lambda x:(priority.get(x['provenance'],9),float(x['t_exptime'] or 1e9))):
        per_sector.setdefault(p['sector'],p)
    products=list(per_sector.values())
    products.sort(key=lambda x:x['joint_geometry_window_fraction'],reverse=True)
    result={**row,'tic_id':tic_id,'tmag':tic.get('Tmag'),'tic_match':method,
            'tic_separation_arcsec':tic['_sep_arcsec'],'tic_epoch_separation_arcsec':tic['_epoch_sep_arcsec'],'available_lc_sectors':len(products),
            'best_window_fraction':max([p['joint_geometry_window_fraction'] for p in products],default=0)}
    print('TESS',sid,'TIC',tic_id,'sectors',len(products),'best probability',round(result['best_window_fraction'],3),flush=True)
    return result,products


def main():
    ranked=list(csv.DictReader((ROOT/'results/ranked_candidates.csv').open()))
    targets=[r for r in ranked if r['catalogue']!='control'][:24]
    matched=[];products=[];errors=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(inspect,r):r['source_id'] for r in targets}
        for future in as_completed(jobs):
            try:
                row,available=future.result();matched.append(row);products.extend(available)
            except Exception as exc:
                errors.append({'source_id':jobs[future],'error':str(exc)});print('ERROR',jobs[future],str(exc)[:250],flush=True)
    for name,rows in [('tess_matches.csv',matched),('tess_products.csv',products)]:
        if not rows:continue
        with (ROOT/'results'/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (ROOT/'results/tess_query_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    print('Matched',len(matched),'with',len(products),'light curve sectors; query errors',len(errors))

if __name__=='__main__':main()
