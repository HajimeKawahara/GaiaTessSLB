"""Compare high-priority SB1 periodic signals to Gaia DR4 epoch velocities."""
import json

from scripts.search.selection5_run import OUT, paths
from scripts.search.selection4_epoch import test
from scripts.search.selection3_review import write_table
from scripts.fitting import fetch_candidate_epochs as get


def run():
    pairs={}
    for name in ('priority','supplement'):
        for r in paths.read(OUT/'screen'/(name+'.csv')):
            if r['kind']=='periodic':
                pairs[r['source_id']]=r
    orbits={}
    for name in json.loads((OUT/'queries.json').read_text()):
        if name.startswith(('pair','supp_count')):continue
        for r in paths.read(OUT/'archive'/(name+'.csv')):
            sid=r['source_id']
            if sid in pairs and r['solution_type'] in ('SB1','AstroSpectroSB1'):
                orbits.setdefault(sid,r)
    for table in ('main','supp'):
        for r in paths.read(OUT/f'archive/pair_{table}_13_14.csv'):
            if r['source_id'] in pairs:
                sb1={k[4:]:v for k,v in r.items() if k.startswith('sb1_')}
                orbits.setdefault(r['source_id'],dict(sb1,ref_epoch=r['ref_epoch']))
    results=[]
    for sid,r in orbits.items():
        get.SID=sid
        get.OUT=get.RAWOUT=OUT/'followup'/sid
        get.OUT.mkdir(parents=True,exist_ok=True)
        result=dict(source_id=sid,tic_id=pairs[sid]['tic_id'])
        try:
            response=get.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')
            if not response.get('complete'):
                raise ValueError(response.get('error'))
            source=dict(source_id=sid,ref_epoch=r['ref_epoch'],**{'sb1_'+k:v for k,v in r.items()})
            if not (get.OUT/'rv_phase_check.json').is_file():test(source,pairs[sid])
            outcome=json.loads((get.OUT/'rv_phase_check.json').read_text())['results']['valid']
            result.update(n=outcome['n'],catalog_chi2=outcome['catalog']['chi2'],
                          free_chi2=outcome['free']['chi2'],phase_chi2=outcome['foreground']['chi2'],
                          max_offset_days=outcome['free']['max_abs_offset_days'])
        except Exception as e:
            result['error']=repr(e)
            print('Check',sid,result['error'])
        results.append(result)
    write_table(OUT/'followup/epoch_summary.csv',results)


if __name__=='__main__':
    run()
