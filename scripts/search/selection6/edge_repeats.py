"""Run the visit, stellar image and epoch orbit checks on boundary stars.

This sample includes previously targeted stars. Each row retains its
own sample identifier and previous selection membership.
"""
import argparse
from collections import defaultdict

from . import ROOT, load, dump, sha
from .faint_repeats import images, orbits


def profiles(dest,root,events,pins,outputs):
    from . import opposition as opp
    from .epoch_checks import pin
    from .catalog import write
    opp.DEST = dest
    (dest/'targets').mkdir(parents=True,exist_ok=True)
    pin(pins,opp.ASTEROID)
    epoch = load(opp.ASTEROID)['center_btjd']
    grouped = defaultdict(list)
    for r in events.values():
        assert r['sample']=='edge' and r['kind']!='single' and r['tic_id']!=opp.MASKED_TIC
        grouped[r['source_id']].append(r)
    visits,rows = [],[]
    for sid,group in grouped.items():
        opp.job((sid,group,epoch))
        path = dest/'targets'/(sid+'.json')
        v = load(path)
        assert v['source_id']==sid
        for f,h in v['sources'].items():
            pin(pins,ROOT/f,h)
        outputs['targets/'+path.name] = sha(path)
        visits.extend(v['visits'])
        rows.extend(v['rows'])
    assert len(rows)==2*len(events)
    assert {r['event_id'] for r in rows if r['preferred']}==events.keys()
    write(root/'opposition.csv',rows)
    write(root/'visits.csv.gz',visits)
    for fn in ('opposition.csv','visits.csv.gz'):
        outputs[fn] = sha(root/fn)
    return dict(events=len(events),sources=len(grouped),visits=len(visits),tests=len(rows),
                paired=sum(bool(r.get('paired')) for r in rows),
                paired_scale=sum(bool(r.get('paired_scale')) for r in rows))


def run(stage,smoke,preview):
    from .edge_context import paths
    paths()
    from .edge_audit import activate
    activate()
    from . import CAT,OUT
    from .epoch_checks import pin
    from .roster import index
    if preview and not smoke:
        raise ValueError('Preview requires smoke mode')
    root = OUT/'smoke/catalog' if preview else CAT
    dest = (OUT/'smoke' if smoke else OUT)/'edge_repeats'
    dest.mkdir(exist_ok=True,parents=True)
    # Smoke runs reading the release catalog write tables only in a temporary folder.
    pins,outputs = {},{}
    path = root/'repeated.csv'
    pin(pins,path)
    events = index(path,'event_id')
    assert events and all(r['sample']=='edge' for r in events.values())
    if smoke and not preview:
        import shutil
        folder = dest/'tables'
        folder.mkdir(exist_ok=True,parents=True)
        needs = {'profiles':[], 'images':['visits.csv.gz'],'fetch':['visits.csv.gz'],
                 'orbits':['image_visits.csv.gz','repeat_images.csv']}[stage]
        for f in needs:
            shutil.copyfile(root/f,folder/f)
        root = folder
    if stage=='profiles':
        stats = profiles(dest,root,events,pins,outputs)
    elif stage=='orbits':
        stats = orbits(dest,root,events,pins,outputs)
    else:
        stats = images(dest,root,events,pins,outputs,stage=='fetch')
        if stage=='fetch':
            return
    if smoke and not preview:
        for k in list(pins):
            if (ROOT/k).parent==root:
                value = pins.pop(k)
                pin(pins,CAT/(ROOT/k).name,value)
    print(stats,flush=True)
    dump(dest/(stage+'.json'),dict(inputs=pins,files=outputs,summary=stats))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['profiles','fetch','images','orbits'])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    run(**vars(parser.parse_args()))
