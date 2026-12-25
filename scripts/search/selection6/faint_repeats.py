"""Repeat checks on the faint extension with the original image and orbit fits."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json

from . import ROOT,load,dump,sha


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
        assert r['sample']=='faint' and r['kind']!='single' and r['tic_id']!=opp.MASKED_TIC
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


def groups(root,events,images):
    keep = defaultdict(list)
    file = 'image_visits.csv.gz' if images else 'visits.csv.gz'
    with gzip.open(root/file,'rt',newline='') as stream:
        for r in csv.DictReader(stream):
            e = events[r['event_id']]
            assert e['tic_id']==r['tic_id'] and e['source_id']==r['source_id']
            if r['width']==e['preferred_width']:
                assert r['omitted_asteroid']=='False' and r['series']=='raw'
                keep[r['event_id']].append(r)
    assert keep.keys()==events.keys()
    for group in keep.values():
        assert len(set(r['cycle'] for r in group))==len(group)
    return keep


def images(dest,root,events,pins,outputs,fetch):
    from . import imaging,repeat_images
    from .epoch_checks import pin
    from .catalog import write
    keep = groups(root,events,False)
    if fetch:
        work = defaultdict(set)
        for v in keep.values():
            for r in v:
                work[r['source_id']].add(int(r['sector']))
        for sid,sectors in work.items():
            imaging.collect(sid,sectors=sorted(sectors))
        return
    pin(pins,root/'visits.csv.gz')
    (dest/'fits').mkdir(exist_ok=True,parents=True)
    rows,visits = [],[]
    for k,r in events.items():
        d = repeat_images.check((r,keep[k]))
        item = d['summary']
        for f,h in d['inputs'].items():
            pin(pins,ROOT/f,h)
        fn = 'fits/'+k+'.json.gz'
        blob = json.dumps(d,allow_nan=False,separators=(',',':')).encode()
        (dest/fn).write_bytes(gzip.compress(blob,compresslevel=5,mtime=0))
        outputs[fn] = sha(dest/fn)
        rows.append(item)
        visits.extend(d['visits'])
        print(k,item['tic_id'],item['wanted'],item['measured'],
              *[round(item[q+'_snr'],3) if item.get(q+'_snr') is not None else None
                for q in ('survey','native','pc4','pc8')],item['failures'],flush=True)
    write(root/'repeat_images.csv',rows)
    write(root/'image_visits.csv.gz',visits)
    for fn in ('repeat_images.csv','image_visits.csv.gz'):
        outputs[fn] = sha(root/fn)
    return dict(events=len(rows),visits=len(visits),status=Counter(v['status'] for v in visits))


def orbits(dest,root,events,pins,outputs):
    from . import CAT,FITS,epoch_checks as ep,repeat_orbits
    from .roster import index
    from .epoch_inputs import locate,PRODUCTS
    from .catalog import write
    for f in [FITS,ep.ASTEROID,CAT/'targets.csv',root/'repeat_images.csv',root/'image_visits.csv.gz']:
        ep.pin(pins,f)
    stars = index(CAT/'targets.csv')
    keep = groups(root,events,True)
    prior = index(root/'repeat_images.csv','event_id')
    assert prior.keys()==events.keys()
    rows,probes,fits = [],[],{}
    for k,r in events.items():
        sid = r['source_id']
        have = {z:locate(sid,z) for z in PRODUCTS}
        for z,(_,_,flag) in PRODUCTS.items():
            assert have[z] or stars[sid][flag].lower()=='false',(z,sid)
        if not all(have.values()):
            print('No epoch flag',sid)
            rows.append(dict(source_id=sid,event_id=k,tic_id=r['tic_id'],status='incomplete flags'))
            continue
        d = repeat_orbits.examine((r,prior[k],keep[k]))
        for f,h in d['inputs'].items():
            ep.pin(pins,ROOT/f,h)
        row = d['row']
        rows.append(dict(row,status='measured'))
        probes.extend(d['probes'])
        fits[k] = d['orbits']
        print(k,row['transits'],row['valid_rv'],row['mass_scale'],row['fixed_delta'],row['central_delta'],flush=True)
    write(root/'repeat_epochs.csv',rows)
    write(root/'repeat_probes.csv.gz',probes)
    for name in ('repeat_epochs.csv','repeat_probes.csv.gz'):
        outputs[name] = sha(root/name)
    dump(dest/'fits.json',fits)
    outputs['fits.json'] = sha(dest/'fits.json')
    return dict(events=len(rows),measured=len(fits),probes=len(probes))


def run(stage,smoke,preview):
    from .faint_context import paths
    paths()
    from .faint_checks import activate
    activate()
    from . import CAT,OUT
    from .epoch_checks import pin
    from .roster import index
    if preview and not smoke:
        raise ValueError('Preview requires smoke mode')
    root = OUT/'smoke/catalog' if preview else CAT
    dest = (OUT/'smoke' if smoke else OUT)/'faint_repeats'
    dest.mkdir(exist_ok=True,parents=True)
    # Smoke runs reading the release catalog write tables only in a temporary folder.
    pins,outputs = {},{}
    path = root/'repeated.csv'
    pin(pins,path)
    events = index(path,'event_id')
    assert events and all(r['sample']=='faint' and r['new_source']=='True' for r in events.values())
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
