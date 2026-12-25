"""Join the three disjoint data origins of the WD-selected sample by DR4 ID.

The earlier timing-opportunity sample takes precedence over the smaller
signed panel. The third sample supplies the other 160 sources. These are
routing decisions only. No height, polarity or inspection label enters
the fit or the choice of an observed sector.
"""
from collections import defaultdict

from . import OUT,CAT,wd_panel,pulse_input
from .census import source
from .epoch_checks import pin

PARTS={'opportunity':('opportunity_input','opportunity_rates','opportunity_rates'),
       'pulse':('pulse_input','pulse_images','pulse_rates'),
       'wd':('wd_input','wd_images','wd_rates')}


def sample(pins):
    stars,criteria=wd_panel.inputs(pins)
    for r in stars:
        x=criteria[r['source_id']]
        r['route']='opportunity' if pulse_input.part(r) else 'wd' if x['extra']=='True' else 'pulse'
        assert (r['route']=='opportunity')==(x['opportunity']=='True')
        assert r['route']!='pulse' or x['pulse']=='True'
    assert sum(r['route']=='opportunity' for r in stars)==115
    assert sum(r['route']=='wd' for r in stars)==160
    return stars


def ready(preview,pins):
    stars=sample(pins)
    products={}
    for group,(step,_,_) in PARTS.items():
        path=(OUT/'smoke'/step if preview else CAT)/(step+'.csv')
        if preview and not path.exists():
            products[group]=set()
        else:
            products[group]={q['source_id'] for q in source(path,pins) if q['ready']=='True'}
    selected={s['source_id']:s for s in stars if s['source_id'] in products[s['route']]}
    assert preview or len(selected)==len(stars)
    return selected


def product(star,kind,preview,pins):
    if preview and star['route']=='opportunity':
        return pulse_input.oe.lookup(star,kind,OUT/'smoke/opportunity_input',pins)
    return pulse_input.product(star,kind,preview,pins,wd_extra=star['route']=='wd')


def rates(preview,pins):
    base=OUT/'smoke' if preview else OUT
    stars=sample(pins)
    route={s['source_id']:s['route'] for s in stars}
    stamps=defaultdict(dict)
    paths={}
    for group,(_,stage,stem) in PARTS.items():
        path=(base/stage if preview else CAT)/(stem+'.csv.gz')
        if preview and not path.exists():
            continue
        for q in source(path,pins):
            sid=q['source_id']
            if route.get(sid)!=group:
                continue
            sector=int(q['sector'])
            assert sector not in stamps[sid]
            stamps[sid][sector]=q
            paths[sid]=base/stage/'series'/(sid+'.npz')
    assert preview or paths.keys()==route.keys()
    for s in stars:
        sid=s['source_id']
        if sid in paths:
            assert len(stamps[sid])==int(s['total_sectors'])
            pin(pins,paths[sid])
    return stars,stamps,paths
