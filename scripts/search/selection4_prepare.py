"""Prepare reproducible orbit draws for all eligible systems, including null draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import fcntl
import os
import numpy as np
from scripts.search.selection4_parent import OUT, SAMPLES, ROOT, sha, read, dump, write_csv
from scripts.search.selection4_orbits import sample


def prepare(row):
    sid=row['source_id']
    path=SAMPLES/(sid+'.npz')
    receipt=OUT/'predictions'/(sid+'.json')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if path.is_file() and sha(path)==old['sample_sha256']:
            return old
    try:
        values,arrays=sample(row)
        target=dict(source_id=sid,solution_type='SB1',catalogue='main',
            orbit_key=sid+'_selection4',orbit_sample_path=str(path.relative_to(ROOT)),
            ra=row['ra'],dec=row['dec'],g_mag=row['phot_g_mean_mag'],primary_logg=row['logg'],
            primary_mass_msun=row['mass_flame'],primary_radius_rsun=row['radius_flame'],
            primary_teff_k=row['teff'],inclination_deg='',inclination_error_deg='',other_types=row['other_types'],
            lens_hypothesis='WD / NS / BH',mode='S4_RV_ONLY',**values)
        assert all(np.isfinite(x).all() for x in arrays.values())
        np.savez(path,**arrays)
        target['sample_sha256']=sha(path)
        dump(receipt,target)
        return target
    except Exception as e:
        return dict(source_id=sid,error=repr(e))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=10)
    args=parser.parse_args()
    SAMPLES.mkdir(parents=True,exist_ok=True)
    for sub in ['predictions','targets','sectors','screen','plots','queries','products']:
        (OUT/sub).mkdir(parents=True,exist_ok=True)
    lock=(OUT/'prepare.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    parent=json.loads((OUT/'parent.json').read_text())
    path=OUT/'new_sources.csv'
    assert sha(path)==parent['new_sources_sha256']
    rows=read(path)
    assert len(rows)==len(set(r['source_id'] for r in rows))==parent['counts']['new']
    rows.sort(key=lambda r:(float(r['sb1_period'])<10, -float(r['sb1_period'])))
    signature={name:sha(ROOT/name) for name in ['scripts/search/selection4_prepare.py',
        'scripts/search/selection4_orbits.py','scripts/search/selection3_orbits.py','results/'+OUT.name+'/new_sources.csv']}
    guard=OUT/'preparation_manifest.json'
    if guard.exists():
        assert signature==json.loads(guard.read_text())
    else: dump(guard,signature)
    targets=[];errors=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,t in enumerate(pool.map(prepare,rows,chunksize=24),1):
            if 'error' in t:errors.append(t)
            else:targets.append(t)
            if i%1000==0 or i==len(rows):
                print('PREPARED',i,len(rows),'errors',len(errors),errors[:1],flush=True)
    dump(OUT/'preparation_errors.json',errors)
    if errors:raise RuntimeError('Check failed predictions before searching')
    targets.sort(key=lambda r:(-r['preliminary_score'],-r['m2_min_msun'],int(r['source_id'])))
    write_csv(OUT/'targets.csv',targets)
    summary=dict(targets=len(targets),selection=parent['counts'],signature=signature,
        targets_sha256=sha(OUT/'targets.csv'),draws=4096,
        inclination='No measured astrometric inclination. Stratified uniform cos(i), independent of RV draws.',
        ranking='Positive detached transit fraction times a nominal window and approximate SNR term, used only for ordering.',
        timing='Foreground RV conjunction, Gaia TCB converted to BTJD TDB. Use nominal edge-on timing for nontransiting draws and refine conjunction for possible transits.',
        wd='Cold WD with occultation from 0.3 to 1.4 solar masses.',
        ns_bh='Point-lens hypotheses from 1.2 to 100 solar masses. The mass function alone does not identify a compact object.',
        zero_positive_draws=sum(t['duration_fallback_used'] for t in targets),
        search='No mass-function, inclination or positive-draw veto. Repeated positive search below 50 days, blind singles from 10 days, all available TESS sectors.',
        amplitude_scope='Ranking approximation only. No exclusion of below-threshold systems or systems outside adopted mass ranges.')
    dump(OUT/'selection.json',summary)
    print('FROZEN',summary,flush=True)


if __name__=='__main__':
    main()
