"""Run the original single and periodic detectors blind to the four reported epochs."""
import os
from concurrent.futures import ProcessPoolExecutor

from . import BATCH, OUT, ROOT, CONTROL, dump, load
from .pilot import WORK
os.environ['GAIA_TESS_BATCH']=BATCH
from scripts.search import search_compact as sc
from scripts.search.selection3_review import clean, process_target

sc.OUT = WORK
sc.PROCESSED = WORK / 'processed'


def control(t):
    sid = t['source_id']
    result = sc.run_target(t)
    assert result['complete'], str(result.get('error') or result.get('failures'))
    assert result['match']['tic_id']==CONTROL[int(sid)]
    records = [load(f) for f in sorted((WORK/'sectors').glob(sid+'_s*.json'))]
    details = process_target(dict(row=t, sample_path=ROOT/t['orbit_sample_path'],
        signature='pilot',result_snapshot=result,sector_snapshots=[r for r in records if r['complete']],
        processed=sc.PROCESSED))
    dump(WORK/(sid+'.json'),clean(details))
    p = details['periodic'] or {}
    r = p.get('raw_repeat_summary',{})
    return dict(source_id=sid,tic_id=t['control_tic'],sectors=result['searched_sectors'],
        period=float(t['period_days']),single_count=len(details['singles']),
        singles_at_conjunction=sum(x['rv_timing_priority'] for x in details['singles']),
        periodic_snr=p.get('formal_depth_snr'),fit_days=p.get('period_days'),
        local_snr=r.get('local_formal_snr'),cycles=r.get('local_unique_cycles'),
        positive=r.get('positive_local_fits'),contact_fraction=p.get('all_orbit_contact_fraction'))


if __name__=='__main__':
    targets = [t for t in sc.read(WORK/'stars.csv') if t['control_tic']]
    assert len(targets)==4
    for d in ['processed','targets','sectors']:
        (WORK/d).mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(control,targets))
    dump(WORK/'controls.json',clean(results))
    print(results)
