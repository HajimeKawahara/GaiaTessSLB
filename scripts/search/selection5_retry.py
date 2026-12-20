"""Retry unresolved MAST requests without overwriting the original survey."""
import json
import time
from scripts.search.selection5_run import OUT, paths, survey
from scripts.search import selection4_screen as screen
from scripts.search.selection3_review import write_table
from scripts.common import archive

http=archive.http


def patient(url,output,form=None,max_time=45):
    return http(url,output,form,max_time=180 if 'mast.stsci.edu/api/v0/invoke' in url else max_time)


def run():
    base=OUT/'late'
    for sub in ['targets','sectors','screen/targets','processed']:
        (base/sub).mkdir(exist_ok=True,parents=True)
    survey.OUT=screen.OUT=base
    survey.PROCESSED=screen.PROCESSED=base/'processed'
    screen.SCREEN=base/'screen'
    archive.http=patient
    unresolved={r['source_id'] for r in json.loads((OUT/'unresolved_targets.json').read_text())
                if r.get('error','').startswith('MAST')}
    summary=[]
    triggers=[]
    for r in paths.read(OUT/'targets.csv'):
        sid=r['source_id']
        if sid not in unresolved:continue
        for delay in [0,60,180]:
            time.sleep(delay)
            result=survey.run_target(r)
            if result['complete']:break
            print(sid,str(result.get('error',result.get('failures')))[:180],flush=True)
        basic,events=screen.analyze(r)
        summary.append(dict(basic,requested=result.get('requested_sectors'),grid_capped=bool(
            (result.get('periodic_result') or {}).get('period_grid_capped'))))
        triggers.extend(events)
    write_table(base/'coverage.csv',summary)
    write_table(base/'triggers.csv',triggers)
    print(summary)
    print('High',sum(r['review_priority']=='high' for r in triggers))


if __name__=='__main__':
    run()
