"""Check public Gaia epoch astrometry and velocity files at the sampled clocks.

Use only existing products for the stars in the separate coverage study.
Obtain the remaining public observations by Gaia source identifier.
Keep the new split files separate from the earlier selections.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from . import OUT,CAT,load,dump,sha
from . import pulse_panel,wd_panel,opportunity_input as oi,opportunity_epochs as oe
from .catalog import write
from .epoch_checks import pin

DATA=OUT/'pulse_data'
WD=OUT/'wd_data'


def sample(pins,preview,wd_extra):
    if wd_extra:
        stars,selected=wd_panel.inputs(pins)
        extra=[q for q in stars if selected[q['source_id']]['extra']=='True']
        assert len(extra)==160 and not any(part(s) for s in extra)
        return extra,{}
    return pulse_panel.inputs(pins,preview)


def part(star):
    return bool(star['control_tic'] or int(star['window_repeat6_draws']))


def locate(r,kind,folder,wd_extra=False):
    if part(r):
        return oi.locate(r,kind,OUT/'opportunity_input')
    with patch.object(oi,'DATA',WD if wd_extra else DATA):
        return oi.locate(r,kind,folder)


def product(r,kind,preview,pins,wd_extra=False):
    folder=(OUT/'smoke' if preview else OUT)/('wd_input' if wd_extra else 'pulse_input')
    if part(r):
        folder=OUT/'opportunity_input'
        return oe.lookup(r,kind,folder,pins)
    with patch.object(oi,'DATA',WD if wd_extra else DATA):
        return oe.lookup(r,kind,folder,pins)


def run(smoke,preview,check,fetch,passes,wd_extra=False):
    assert smoke or not preview
    pins={}
    stars,tests=sample(pins,preview,wd_extra)
    outside=[r for r in stars if not part(r)]
    root=(OUT/'smoke' if smoke else OUT)/('wd_input' if wd_extra else 'pulse_input')
    if check or fetch:
        assert not (preview or smoke)
        with patch.object(oi,'DATA',WD if wd_extra else DATA):
            return oi.fetch(outside,check,passes)
    root.mkdir(parents=True,exist_ok=True)
    files={}
    output=root/'checks.json'
    if not preview:
        if not wd_extra:
            pin(pins,CAT/'opportunity_input.csv')
        with patch.object(oi,'DATA',WD if wd_extra else DATA),oi.directory(root):
            assert not oi.tasks(outside)
            if list(oi.eb.files()):
                oi.eb.normalize(False)
                meta=load(output)
                files=meta['outputs']
                pins.update(meta['inputs'])
    rows=[]
    status=Counter()
    for r in stars:
        sid=r['source_id']
        entry=dict(source_id=sid,tic_id=r['tic_id'],opportunity=part(r),ready=True,clocks=len(tests.get(sid,[])))
        for kind,_ in oi.PRODUCTS:
            flag=r[oi.ei.PRODUCTS[kind][2]]=='true'
            hit=locate(r,kind,root,wd_extra)
            if not hit:
                assert not flag or preview
                entry['ready']&=not flag
                status['pending' if flag else 'not public']+=1
                continue
            base,request,path=hit
            meta=load(request)
            assert flag and meta['complete'] and meta['source_id']==sid
            if base!=root:
                pin(pins,request)
                pin(pins,path,meta['sha256'])
            else:
                assert not preview and files[str(path.relative_to(root))]==meta['sha256']
            status['added' if base==root else 'reused']+=1
            entry[kind]=meta['rows']
            entry[kind+'_added']=base==root
        rows.append(entry)
    table=(root if smoke else CAT)/('wd_input.csv' if wd_extra else 'pulse_input.csv')
    write(table,rows)
    files[table.name]=sha(table)
    stats=dict(stars=len(stars),outside=len(outside),ready=sum(q['ready'] for q in rows),status=status)
    print(stats,flush=True)
    dump(output,dict(files=files,inputs=pins,summary=stats))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wd-extra',action='store_true',
                        help='only WD-selected stars outside both earlier groups')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--fetch',action='store_true')
    parser.add_argument('--passes',type=int,default=4)
    run(**vars(parser.parse_args()))
