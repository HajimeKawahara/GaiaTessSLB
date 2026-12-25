"""Acquire DR4 astrometry, velocities and TESS pixels for the wider panel.

An optional list of completed groups permits early caching of public
files. Only a formally matched panel can produce the normalized tables.
All existing inputs have priority and remain in their original folders.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import OUT,CAT,ROOT,dump,sha,load
from . import wide_panel as panel,pair_data as pd,earlier_gaia as eg
from . import opportunity_images as im,opportunity_input as oi,opportunity_epochs as oe,arc_rates
from .catalog import write
from .census import source
from .epoch_checks import pin,ASTEROID

DATA=OUT/'wide_data'
STORE=DATA/'imaging'
STORES=dict(pd.STORES,wide=STORE)
PARTS=dict(pd.PARTS,wide=('wide_input','wide_images','wide_rates'))


def images(stars,pins,options):
    with patch.object(im,'STORE',STORE):
        root=(OUT/'smoke' if options.smoke else OUT)/'wide_images'
        folder=root/'series'
        folder.mkdir(exist_ok=True,parents=True)
        pin(pins,ASTEROID)
        asteroid=float(load(ASTEROID)['center_btjd'])
        from . import detector_inputs
        detector_inputs.grid(pins)
        sections=defaultdict(list)
        index=[]
        for r,q in im.inventory(stars,pins):
            pin(pins,ROOT/q['file'],q['raw_sha256'])
            if q.get('metadata'):
                info=load(ROOT/q['metadata'])
                if info.get('offset_sources'):
                    pin(pins,OUT/'pointing/reader/tess_stars2px.py')
                    for path,digest in info['offset_sources'].items():
                        pin(pins,ROOT/path,digest)
                    q.update(request_x=info['offset_requested'][0],request_y=info['offset_requested'][1],
                             target_x=info['target_xy'][0],target_y=info['target_xy'][1])
            sections[q['source_id']].append(q)
        tasks=[]
        for r in stars:
            sid=r['source_id']
            stamps=sections[sid]
            assert len({q['sector'] for q in stamps})==len(stamps)==int(r['total_sectors'])
            neighbors=im.neighbors(r,pins)
            level,={float(q['nominal_eps']) for q in stamps}
            for q in stamps:
                index.append(dict(q,field=len(neighbors)))
            tasks.append((r,level,stamps,neighbors,asteroid,folder/(sid+'.npz')))
    rates=[]
    files={}
    with ProcessPoolExecutor(options.workers) as pool:
        for i,(items,refs,checksum) in enumerate(pool.map(arc_rates.process,tasks),1):
            for k,h in refs.items():
                assert pins[k]==h
            sid=items[0]['source_id']
            assert tasks[i-1][0]['source_id']==sid
            files['series/'+sid+'.npz']=checksum
            rates.extend(items)
            print(i,items[0]['tic_id'],len(items),flush=True)
    assert len(rates)==len(index)
    for name,table in [('images',index),('rates',rates)]:
        p=(root if options.smoke else CAT)/('wide_'+name+'.csv.gz')
        write(p,table)
        files[p.name]=sha(p)
    stats=dict(stars=len(tasks),sectors=len(index),status=Counter(v['status'] for v in rates),
               samples=sum(q.get('n',0) for q in rates),masked=sum(q.get('masked',0) for q in rates))
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


def normalize(stars,pins,options):
    assert not (options.fields or options.queue)
    with patch.object(oi,'DATA',DATA):
        if options.check or options.fetch:
            assert not options.smoke
            return oi.fetch(stars,options.check,options.passes)
        folder=(OUT/'smoke' if options.smoke else OUT)/'wide_input'
        folder.mkdir(parents=True,exist_ok=True)
        files={}
        with oi.directory(folder):
            assert not oi.tasks(stars)
            oi.eb.normalize(False)
            meta=load(folder/'checks.json')
            pins.update(meta['inputs'])
            files.update(meta['outputs'])
        rows=[]
        status=Counter()
        for r in stars:
            sid=r['source_id']
            item=dict(source_id=sid,tic_id=r['tic_id'],ready=True)
            for kind,_ in oi.PRODUCTS:
                flag=r[oi.ei.PRODUCTS[kind][2]]=='true'
                hit=oi.locate(r,kind,folder)
                assert bool(hit)==flag
                if not hit:
                    status['not public']+=1
                    continue
                base,request,path=hit
                record=load(request)
                assert record['source_id']==sid and record['complete'] and record['rows']
                if base!=folder:
                    pin(pins,request)
                    pin(pins,path,record['sha256'])
                else:
                    assert files[str(path.relative_to(folder))]==record['sha256']
                item[kind]=record['rows']
                item[kind+'_added']=base==folder
                status['added' if base==folder else 'reused']+=1
            rows.append(item)
    table=(folder if options.smoke else CAT)/'wide_input.csv'
    write(table,rows)
    files[table.name]=sha(table)
    stats=dict(stars=len(rows),status=status)
    dump(folder/'checks.json',dict(files=files,inputs=pins,summary=stats))
    print(stats,flush=True)


def product(star,kind,preview,pins):
    group=star['epoch_route']
    if group!='wide':
        return eg.product(dict(star,route=group),kind,False,pins)
    with patch.object(oi,'DATA',DATA):
        return oe.lookup(star,kind,(OUT/'smoke' if preview else OUT)/'wide_input',pins)


def field(star,pins):
    with patch.object(im,'STORE',STORES[star['route']]):
        return im.neighbors(star,pins)


def rates(pins,preview=False):
    stars,clocks=panel.inputs(pins)
    route={s['source_id']:s['route'] for s in stars}
    readings=defaultdict(dict)
    stamps=defaultdict(dict)
    paths={}
    for group,(_,stage,stem) in PARTS.items():
        if group not in route.values():
            continue
        partial=preview and group=='wide'
        base=OUT/'smoke' if partial else OUT
        folder=base/stage if partial else CAT
        layer='opportunity_images' if group=='opportunity' else stage
        for name,lookup in ((layer,stamps),(stem,readings)):
            for q in source(folder/(name+'.csv.gz'),pins):
                sid=q['source_id']
                if route.get(sid)!=group:
                    continue
                sector=int(q['sector'])
                assert sector not in lookup[sid]
                lookup[sid][sector]=q
                paths[sid]=base/stage/'series'/(sid+'.npz')
    assert paths.keys()==route.keys()
    for r in stars:
        sid=r['source_id']
        assert readings[sid].keys()==stamps[sid].keys() and len(stamps[sid])==int(r['total_sectors'])
        pin(pins,paths[sid])
    return stars,clocks,readings,stamps,paths


def main(options):
    pins={}
    if options.parts:
        assert (options.check or options.fetch or options.fields or options.queue) and not options.smoke
        stars=panel.prefetch(options.parts)
    else:
        stars,_=panel.inputs(pins)
    if options.mode=='input':
        return normalize([r for r in stars if r['epoch_route']=='wide'],pins,options)
    outside=[s for s in stars if s['route']=='wide']
    if options.check or options.fetch or options.fields or options.queue:
        with patch.multiple(pd,STORE=STORE,STORES=STORES),patch.object(im,'STORE',STORE):
            return pd.raw(outside,options)
    return images(outside,pins,options)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['images','input'])
    cli.add_argument('--passes',type=int,default=4)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--parts',nargs='+',type=int,choices=range(8))
    mode=cli.add_mutually_exclusive_group()
    for flag in ('check','fetch','fields','queue','smoke'):
        mode.add_argument('--'+flag,action='store_true')
    main(cli.parse_args())
