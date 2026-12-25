"""Test the additional clocks on the target alone and with its neighbors.

Keep the physical direction of the fitted signal for both the brightening
and the dimming. A positive amplitude in the scene tables is a brightening.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from . import CAT,OUT,dump,sha
from . import rank_follow,direct_scene as scene
from .catalog import write
from .epoch_checks import pin
from . import ROOT


def tasks(preview,pins):
    scene.detector_inputs.grid(pins)
    for star,flux,events,epochs,images in rank_follow.groups('rank',pins,preview):
        by_key={q['test_id']:defaultdict(list) for q in events}
        for q in events:
            q['branch']='rank_rise' if q['sign']==1 else 'rank_dip'
        for s,block in epochs.items():
            pin(pins,ROOT/images[s]['file'],images[s]['raw_sha256'])
            for q,n,t in block:
                by_key[q['test_id']][s].append((n,t))
        field=scene.fields.read(star,pins)
        yield star,flux,events,images,field,by_key


def run(preview,smoke,workers,limit):
    assert smoke or not (preview or limit)
    root=(OUT/'smoke' if smoke else OUT)/'rank_scene'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(tasks(preview,pins))
    print('Stars',len(jobs),flush=True)
    results=[]
    visits=[]
    members=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(r,v,m,inputs) in enumerate(pool.map(scene.evaluate,jobs[:limit]),1):
            assert all(pins[k]==h for k,h in inputs.items())
            results+=r
            visits+=v
            members+=m
            if j<=3 or j%20==0:
                print('Completed',j,len(results),len(visits),len(members),flush=True)
    assert len(results)==len({(r['test_id'],r['model']) for r in results})
    assert len(results)==6*len(jobs[:limit])
    assert sum(q['visits'] for q in results)==len(visits)
    assert sum(q['n_stars'] for q in visits if q['status']=='measured')==len(members)
    files={}
    for k,a in [('models',results),('visits',visits),('members',members)]:
        path=(root if smoke else CAT)/('rank_scene_'+k+'.csv.gz')
        write(path,a)
        files[path.name]=sha(path)
    counts=dict(stars=len(jobs[:limit]),tests=len(results)//3,models=len(results),
                visits=len(visits),members=len(members),status=Counter(q['status'] for q in visits))
    dump(root/'checks.json',dict(inputs=pins,summary=counts,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
