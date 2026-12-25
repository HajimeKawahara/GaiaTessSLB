"""Acquire image and epoch inputs for triggers surviving the added-sector tests."""
import argparse
from . import CAT,OUT,ROOT,load,sha
from . import imaging,epoch_inputs as epochs
from .roster import index,BATCHES


def directories(sample):
    base = OUT if sample=='main' else ROOT/'results/selection6_faint_20261223'
    BATCHES['faint'] = ROOT/'results/selection6_faint_20261223'
    table = CAT if sample=='main' else CAT/'faint'
    local = base/'field_follow'
    return base,table,local


def configure(sample):
    base,table,folder = directories(sample)
    folder.mkdir(parents=True,exist_ok=True)
    imaging.FIELDS = folder/'imaging'
    epochs.DEST = folder
    epochs.CACHE = folder/'followup'
    return base,table,folder


def collect(sample,ids,preview,check,passes):
    base,table,folder = configure(sample)
    loc = base/'smoke/field_search' if preview else table
    stars = index(table/'targets.csv')
    selected = index(loc/'field_combined.csv')
    assert ids and set(ids)<=selected.keys()
    todo = []
    for sid in ids:
        star = stars[sid]
        path = BATCHES[star['sample']]
        saved = load(path/'targets'/(sid+'.json'))
        assert saved['source_id']==sid and saved['match']['tic_id']==selected[sid]['tic_id']
        ledger = load(base/'ledger/targets'/(sid+'.json'))
        sectors = [int(r['sector']) for r in ledger['sectors'] if r['usable']]
        sectors.extend(int(k) for k in selected[sid]['added'].split())
        assert len(set(sectors))==len(sectors)==int(selected[sid]['searched'])
        if not check:
            imaging.collect(sid,base=path,sectors=sectors)
        for z in ['field']+[f's{s:04d}' for s in sectors]:
            p = imaging.FIELDS/sid/(z+'.json')
            r = load(p)
            f = p.with_suffix('.csv') if z=='field' else ROOT/r['path']
            assert r['sha256']==sha(f)
        for kind,(_,_,flag) in epochs.PRODUCTS.items():
            if star[flag].lower()=='true' and not epochs.locate(sid,kind):
                todo.append(dict(star,tic_id=selected[sid]['tic_id'],kind=kind))
    print('Pending Gaia products',len(todo),flush=True)
    if todo and not check:
        epochs.request(todo,passes)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample',choices=['main','faint'])
    parser.add_argument('ids',nargs='+')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--passes',type=int,default=8)
    collect(**vars(parser.parse_args()))
