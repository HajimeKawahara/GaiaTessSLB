"""A white dwarf follow-up selected by expected sensitivity, without a flux-sign cut.

Retain all unflagged sources with no checked NSS solution and a positive
WD model in the larger grid covering at least two cycles with nominal
combined S/N at least six. Keep the four comparison objects independently
of that threshold. Match prior selection by the original DR4 source ID.
Membership in the signed review affects only where data can be reused.
"""
import argparse
from collections import Counter
import numpy as np
from . import OUT,CAT,sha,dump
from .catalog import write
from .census import source
from .epoch_checks import pin

MINIMUM=6.


def census(pins):
    stars=list(source(CAT/'dense_grid.csv.gz',pins))
    signed={q['source_id'] for q in source(CAT/'pulse_panel.csv',pins)}
    prior={q['source_id'] for q in source(CAT/'gaia_predictions.csv.gz',pins)}
    path=OUT/'dense_grid/models.npz'
    pin(pins,path)
    with np.load(path) as data:
        for r in stars:
            sid=r['source_id']
            reference=bool(r['control_tic'])
            earlier=reference or int(r['window_repeat6_draws'])>0
            info={k:r[k] for k in ('source_id','tic_id','g_mag','sample','flag_bits','control_tic',
                                  'no_nss_solution','group','window_repeat6_draws','sectors','curves')}
            info.update(prior=sid in prior,opportunity=earlier,pulse=sid in signed)
            values=data[sid] if sid in data else None
            for j,model in enumerate(('wd','point')):
                q=values[(values['model']==j)&(values['count']>=2)] if values is not None else []
                high=q[q['nominal']>=MINIMUM] if len(q) else []
                info[model+'_repeat']=len(q)
                info[model+'_strong']=len(high)
                if len(q):
                    info[model+'_best']=max(q['nominal'])
                if len(high):
                    info[model+'_max_epochs']=int(max(high['count']))
            selected=reference or (int(r['flag_bits'])==0 and info['wd_strong']>0)
            assert not selected or reference or r['no_nss_solution']=='True'
            yield dict(info,selected=selected,added=selected and not earlier,
                       extra=selected and not earlier and sid not in signed)


def inputs(pins,preview=False):
    root=OUT/'smoke/wd_panel' if preview else CAT
    selected={r['source_id']:r for r in source(root/'wd_panel.csv.gz',pins) if r['selected']=='True'}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in selected}
    assert stars.keys()==selected.keys()
    stars=[stars[k] for k in sorted(stars,key=lambda sid:(
        not stars[sid]['control_tic'],selected[sid]['opportunity']=='True',
        -int(selected[sid]['wd_strong']),int(sid)))]
    return stars,selected


def run(smoke):
    pins={}
    data=list(census(pins))
    selected=[r for r in data if r['selected']]
    assert len(data)==9776 and len(selected)==282
    root=(OUT/'smoke' if smoke else OUT)/'wd_panel'
    root.mkdir(exist_ok=True,parents=True)
    file=(root if smoke else CAT)/'wd_panel.csv.gz'
    write(file,data)
    stats=dict(stars=len(data),targets=len(selected),added=sum(r['added'] for r in data),
               extra=sum(r['extra'] for r in data),references=sum(bool(r['control_tic']) for r in selected),
               sectors=sum(int(r['sectors']) for r in selected),
               unflagged=sum(r['flag_bits']=='0' and not r['control_tic'] and r['wd_repeat']>0 for r in data),
               groups=Counter(r['group'] for r in selected))
    dump(root/'checks.json',dict(inputs=pins,files={file.name:sha(file)},summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
