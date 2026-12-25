"""Retrieve only the missing images and Gaia epochs for the peak-pair check.

Reuse detector and archive products by source. Record all source, field
and section receipts. Measure all available sections on the same flux
scale and with the same operator used for the other clock tests.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import OUT,CAT,ROOT,dump,sha,load
from . import pair_panel,arc_rates,opportunity_images as im,opportunity_input as oi
from . import opportunity_epochs as oe,wd_follow as wd,pulse_input as pi,queued_fields as qf
from .catalog import write
from .census import source
from .epoch_checks import pin,ASTEROID

DATA=OUT/'pair_data'
STORE=DATA/'imaging'
PARTS=dict(wd.PARTS,pair=('pair_input','pair_images','pair_rates'))
STORES={'opportunity':im.STORE,'pulse':pi.DATA/'imaging','wd':pi.WD/'imaging','pair':STORE}


def field(star,pins):
    with patch.object(im,'STORE',STORES[star['route']]):
        return im.neighbors(star,pins)


def raw(stars,options):
    if options.queue:
        with patch.object(qf,'roster',lambda _: (STORE,stars)):
            return qf.run('pair',None,False)
    if options.fields:
        return im.region(stars,options.passes)
    pins={}
    todo=[]
    index=[]
    for r,q in im.inventory(stars,pins):
        if q.get('file'):
            index.append(q)
        else:
            todo.append((r,q['sector']))
    print('Cached',len(index),'missing',len(todo),flush=True)
    if options.fetch:
        with patch.object(im.af,'PLACE',STORE):
            return im.af.fetch(todo,options.passes)
    need=0
    for r in stars:
        try:
            field(r,pins)
        except FileNotFoundError:
            need+=1
    print('Stars',len(stars),'Fields missing',need,flush=True)


def images(stars,pins,options):
    with patch.object(im,'STORE',STORE):
        if any((options.check,options.fetch,options.fields,options.queue)):
            assert not options.smoke
            return raw(stars,options)
        root=(OUT/'smoke' if options.smoke else OUT)/'pair_images'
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
            sections[q['source_id']].append(q)
        tasks=[]
        for r in stars:
            sid=r['source_id']
            stamps=sections[sid]
            assert len({q['sector'] for q in stamps})==len(stamps)==int(r['total_sectors'])
            neighbors=field(r,pins)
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
        p=(root if options.smoke else CAT)/('pair_'+name+'.csv.gz')
        write(p,table)
        files[p.name]=sha(p)
    stats=dict(stars=len(tasks),sectors=len(index),status=Counter(v['status'] for v in rates),
               samples=sum(q.get('n',0) for q in rates),masked=sum(q.get('masked',0) for q in rates))
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


def rates(pins,preview=False):
    stars,clocks=pair_panel.inputs(pins)
    route={s['source_id']:s['route'] for s in stars}
    rates=defaultdict(dict)
    stamps=defaultdict(dict)
    paths={}
    for group,(_,stage,stem) in PARTS.items():
        partial=preview and group=='pair'
        base=OUT/'smoke' if partial else OUT
        folder=base/stage if partial else CAT
        layer='opportunity_images' if group=='opportunity' else stage
        for q in source(folder/(layer+'.csv.gz'),pins):
            sid=q['source_id']
            if route.get(sid)==group:
                s=int(q['sector'])
                assert s not in stamps[sid]
                stamps[sid][s]=q
        for q in source(folder/(stem+'.csv.gz'),pins):
            sid=q['source_id']
            if route.get(sid)==group:
                s=int(q['sector'])
                assert s not in rates[sid]
                rates[sid][s]=q
                paths[sid]=base/stage/'series'/(sid+'.npz')
    assert paths.keys()==route.keys()
    for r in stars:
        sid=r['source_id']
        assert rates[sid].keys()==stamps[sid].keys() and len(stamps[sid])==int(r['total_sectors'])
        pin(pins,paths[sid])
    return stars,clocks,rates,stamps,paths


def normalize(stars,pins,options):
    assert not (options.fields or options.queue)
    with patch.object(oi,'DATA',DATA):
        if options.check or options.fetch:
            assert not options.smoke
            return oi.fetch(stars,options.check,options.passes)
        folder=(OUT/'smoke' if options.smoke else OUT)/'pair_input'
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
    table=(folder if options.smoke else CAT)/'pair_input.csv'
    write(table,rows)
    files[table.name]=sha(table)
    stats=dict(stars=len(rows),status=status)
    dump(folder/'checks.json',dict(files=files,inputs=pins,summary=stats))
    print(stats,flush=True)


def product(star,kind,preview,pins):
    if star['route']!='pair':
        return wd.product(star,kind,False,pins)
    with patch.object(oi,'DATA',DATA):
        return oe.lookup(star,kind,(OUT/'smoke' if preview else OUT)/'pair_input',pins)


def main(options):
    pins={}
    stars,clocks=pair_panel.inputs(pins)
    outside=[s for s in stars if s['route']=='pair']
    assert len(outside)==46
    (normalize if options.mode=='input' else images)(outside,pins,options)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['images','input'])
    cli.add_argument('--passes',type=int,default=4)
    cli.add_argument('--workers',type=int,default=3)
    mode=cli.add_mutually_exclusive_group()
    for flag in ('check','fetch','fields','queue','smoke'):
        mode.add_argument('--'+flag,action='store_true')
    main(cli.parse_args())
