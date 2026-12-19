"""Refine every periodic search which reached the original grid size cap."""
import json
from math import ceil
import numpy as np
from scripts.search.selection4_parent import OUT, ROOT, dump, read
from scripts.search.selection3_review import process_target, write_table
from scripts.search.search_compact import periodic_search, PROCESSED


def run():
    entries=[]
    # Upper bound on the span of the TESS sectors in this survey.
    for row in read(OUT/'targets.csv'):
        p,e,w=[float(row[k]) for k in ('period_days','period_error_days','duration_days')]
        if p>=50 or e*24*4000/(w*p)<499:
            continue
        sid=row['source_id']
        path=OUT/'targets'/(sid+'.json')
        if not path.exists():
            continue
        result=json.loads(path.read_text())
        original=result.get('periodic_result') or {}
        if not original.get('period_grid_capped'):
            continue
        by_sector=[]
        t=[];y=[]
        keys=set(result['coverage']['footprint_sectors'])
        if len(keys)!=result['requested_sectors']:
            keys={int(f.stem.split('_s')[-1]) for f in (OUT/'sectors').glob(sid+'_s*.json')}
        for sector in sorted(keys):
            r=json.loads((OUT/'sectors'/f'{sid}_s{sector:04d}.json').read_text())
            if r['complete']:
                by_sector.append(r)
                with np.load(PROCESSED/(r['sector']['label']+'.npz')) as z:
                    t.extend(z['time']);y.extend(z['search_flux'])
        assert len(by_sector)==result['searched_sectors']
        ix=np.argsort(t);t=np.array(t)[ix];y=np.array(y)[ix]
        assert np.ptp(t)<4000
        parts=max(2,ceil(24*e*np.ptp(t)/(w*(p-3*e)*490)))
        blocks=np.linspace(p-3*e,p+3*e,parts+1)
        curves=[periodic_search(t,y,(lo+hi)/2,(hi-lo)/6,w,original['cadence_days'])
                for lo,hi in zip(blocks,blocks[1:])]
        assert not any(x['period_grid_capped'] for x in curves)
        best=max([original]+curves,key=lambda x:x['formal_depth_snr'])
        best=dict(best,tic_id=original['tic_id'],source_id=sid)
        result['periodic_result']=best
        check=process_target(dict(row=row,sample_path=ROOT/row['orbit_sample_path'],signature='full_period_grid',
            result_snapshot=result,sector_snapshots=by_sector,processed=PROCESSED))
        dump(OUT/'checks/grid'/(sid+'.json'),dict(edges=blocks.tolist(),peaks=curves,review=check))
        fit=check['periodic'] or {}
        entries.append(dict(source_id=sid,tic_id=original['tic_id'],segments=parts,
            grid_evaluations=sum(x['period_grid_points'] for x in curves),coarse_snr=original['formal_depth_snr'],
            refined_snr=best['formal_depth_snr'],refined_days=best['period_days'],
            repeat=fit.get('repeat_priority'),rv=fit.get('rv_timing_priority'),priority=fit.get('review_priority')))
    write_table(OUT/'checks/period_grid.csv',entries)
    print(len(entries),'grids refined,',sum(r['priority']=='high' for r in entries),'priority')


if __name__=='__main__':
    run()
