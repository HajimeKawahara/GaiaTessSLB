"""Choose Kepler and K2 clocks for a second photometric and timing check.

Use the same selection on the two signs. Carry both known Kepler systems
and every fixed-clock transfer that passes its empirical threshold. Keep
the directly matched single events separate from the repeated clocks.
"""
import argparse
from collections import Counter,defaultdict

from . import CAT,OUT,sha,dump
from . import kepler_light as kl
from .catalog import write
from .census import source


def choices(kind,r):
    out=[]
    z=float(r['z'] or '-inf')
    if kind=='single':
        if r['direct']=='True':
            out.append('direct')
    elif kind=='orbit':
        if r['shape_review']=='True' or r['review']=='True':
            out.append('shape')
        if z>=6 and int(r['measured'])>=2 and r['rule']=='repeat':
            out.append('strong')
        if r['reference']=='True' and r['rule']=='repeat':
            out.append('reference')
    elif kind!='archive':
        if r['strict']=='True':
            out.append('strict')
        if r['shape']==r['matched']=='True':
            out.append('direct')
        if z>=8 and float(r['tail'])<=.05 and r['winner']=='True':
            out.append('strong')
        if r['reference']==r['winner']=='True':
            out.append('reference')
    return out


def select(pins,preview):
    def read(stage,file):
        return source(kl.table(stage,preview)/file,pins)
    prior=defaultdict(set)
    for r in read('mission_transfer','mission_clocks.csv.gz'):
        if r['repeat']=='True':
            prior[r['test_id']].add(r['band'])
    selected={}
    cycles=defaultdict(set)
    for kind,stage,name in [('single','pair_kepler_review','kepler_single_review'),
                            ('orbit','kepler_orbits','kepler_winners'),
                            ('kepler','pair_kepler_review','pair_kepler_review'),
                            ('joint','pair_joint_review','pair_joint_review'),
                            ('archive','pair_archive_review','pair_archive_review')]:
        for q in read(stage,name+'.csv.gz'):
            event=kind=='single'
            key=q['event' if event else 'test_id']
            flags=choices(kind,q)
            if key in prior:
                flags.append('transfer')
            if not flags:
                continue
            assert key not in selected
            fields='source_id tic_id number reference sign no_nss_solution new_source center_btjd duration_days'
            record={k:q[k] for k in fields.split()}
            record.update(test_id=key,kind=kind,selection=' '.join(flags),transferred=' '.join(sorted(prior.get(key,set()))),
                          period_days=q['p' if event else 'period_days'],rule=q.get('rule',''),
                          train_ppm=q['amplitude_ppm' if event else 'ppm'],train_z=q['z'],train_tail=q.get('tail',''),
                          grid_epoch_offset=q['dt_a'] if event else '',seed_section=q['section'] if event else '')
            selected[key]=record
            if event:
                cycles[key].add(0)
        if kind=='single':
            continue
        job='kepler_orbits' if kind=='orbit' else 'pair_'+kind
        file='kepler_visits' if kind=='orbit' else job+'_visits'
        for r in read(job,file+'.csv.gz'):
            key=r['test_id']
            if key in selected:
                assert selected[key]['kind']==kind and selected[key]['source_id']==r['source_id']
                cycle=int(r['cycle'])
                assert cycle not in cycles[key]
                cycles[key].add(cycle)
    assert cycles.keys()==selected.keys() and prior.keys()<=selected.keys()
    stars={q['source_id']:q for q in selected.values()}
    sky={s['source_id']:s for s in source(CAT/'census.csv.gz',pins) if s['source_id'] in stars}
    assert stars.keys()==sky.keys()
    data={q['source_id']:q for q in read('kepler_light','kepler_coverage.csv')}
    path={r['source_id']:r['route'] for r in source(CAT/'pair_panel.csv',pins)}
    for r in source(CAT/'wd_panel.csv.gz',pins):
        if r['extra']=='True':
            assert path.setdefault(r['source_id'],'wd')=='wd'
    for r in source(CAT/'pulse_panel.csv',pins):
        assert path.setdefault(r['source_id'],'opportunity' if r['opportunity']=='True' else 'pulse') in ('pulse','opportunity')
    for key,r in selected.items():
        sid=r['source_id']
        s=sky[sid]
        q=data[sid]
        assert int(q['usable'])>0 and s['primary_scale']=='FLAME'
        assert r['tic_id']==s['tic_id']==q['tic_id'] and q['number']==r['number']
        assert all(q[k]==r[k] for k in ('new_source','reference','no_nss_solution'))
        route=path.get(sid,'earlier')
        if s['control_tic'] or (s['no_nss_solution']=='True' and int(s['window_repeat6_draws'])):
            route='opportunity'
        r.update(mission=q['mission'],sections=q['usable'],flag_bits=s['flag_bits'],sample=s['sample'],
                 g_mag=s['g_mag'],control_tic=s['control_tic'],total_sectors=s['total_sectors'],route=route,
                 cycles=' '.join(map(str,sorted(cycles[key]))),n_epochs=len(cycles[key]))
        yield r


def inputs(pins,preview=False):
    cases=defaultdict(list)
    for r in source(kl.table('earlier_panel',preview)/'earlier_panel.csv',pins):
        cases[r['source_id']].append(r)
    source_rows={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in cases}
    assert source_rows.keys()==cases.keys()
    stars=[]
    for sid,rows in cases.items():
        channel,={q['route'] for q in rows}
        stars.append(dict(source_rows[sid],route=channel))
    return stars,cases


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    root=kl.archive('earlier_panel',smoke)
    root.mkdir(exist_ok=True,parents=True)
    rows=list(select(pins,preview))
    ids={q['source_id']:q for q in rows}
    file=(root if smoke else CAT)/'earlier_panel.csv'
    write(file,rows)
    summary=dict(stars=len(ids),clocks=len(rows),routes=Counter(q['route'] for q in ids.values()),
                 clocks_by_kind=Counter(q['kind'] for q in rows),
                 references=sum(q['reference']=='True' for q in ids.values()),
                 no_nss=sum(q['no_nss_solution']=='True' for q in ids.values()))
    print(summary,flush=True)
    dump(root/'checks.json',dict(files={file.name:sha(file)},inputs=pins,summary=summary))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
