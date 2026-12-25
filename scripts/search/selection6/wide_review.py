"""Combine the disjoint TESS pulse searches without double counting sources.

For each statistic compare the largest signed value at fixed timing
with the maxima after shifting all observing sections, including those
of stars without a detected pair. Keep the separate calibrations for
gravity-only models, the free-phase pair search, and the FLAME grid.
The per-source and population comparisons answer different questions.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import json

import numpy as np

from . import CAT,OUT,dump,sha
from . import pair_kernel as pk,wide_scan as ws,kepler_light as kl
from .catalog import write
from .census import source
from .epoch_checks import pin

SUBJECT=('source_id tic_id sample g_mag flag_bits control_tic primary_scale new_source '
         'no_astro_two_body no_nss_solution no_nss_solution_or_multiplicity '
         'previous_selection total_sectors window_positive_draws window_repeat_draws '
         'window_repeat6_draws n_review n_caution positive_single positive_bls positive_stack '
         'positive_window').split()
RULES=('all','repeat','free')
GRID_FIELDS='selected repeat_selected sectors curves best best_repeat'.split()
PAIR_FIELDS='sections used tests pairs rise_score rise_test_id dip_score dip_test_id'.split()
FLAGS='has_test shaped ranked sampled pass_cuts away_pass retained'.split()


def groups(q):
    if q['control_tic']:
        yield 'reference'
        return
    yield 'all'
    yield 'new' if q['new_source']=='True' else 'previous'
    if q['no_astro_two_body']=='True':
        yield 'no_astrometry'
        if q['no_nss_solution']=='True':
            yield 'no_nss'
            if q['no_nss_solution_or_multiplicity']=='True':
                yield 'no_multiplicity'
        else:
            yield 'other_nss'
    else:
        yield 'astrometry'


def flags(r,rule):
    def yes(k):
        return r.get(k)=='True'
    if rule=='pair':
        shape,ranked,hit=yes('shape'),yes('ranked'),yes('strict')
        match=yes('matched')
        away=yes('elsewhere')
        retained=ranked or (shape and match)
    else:
        shape=all(yes(k) for k in ('complete','light','sides'))
        ranked,hit=yes('shape_review'),yes('review')
        match=yes('scale')
        away=hit and yes('other_sectors')
        retained=ranked
    assert not hit or ranked
    return dict(has_test=True,shaped=shape,ranked=ranked,sampled=match and ranked,pass_cuts=hit,
                away_pass=away,retained=retained)


def objects(pins):
    result={}
    for r in source(CAT/'census.csv.gz',pins):
        if int(r['total_sectors']):
            result[r['source_id']]={k:r[k] for k in SUBJECT}
    assert len(result)==73567
    return result


class Pool:
    def __init__(self,stars,trials):
        self.stars=stars
        self.n=trials+1
        self.maximum={}
        self.counts=defaultdict(Counter)
        self.observed={}
        self.selected={}
        self.events=[]
        self.active=Counter()
        self.loaded=set()
        self.identities=set()

    def star(self,q,tag,route):
        sid=q['source_id']
        r=self.stars[sid]
        assert q['tic_id']==r['tic_id'] and (sid,tag) not in self.loaded
        self.loaded.add((sid,tag))
        r[tag+'_origin']=route
        names=PAIR_FIELDS if tag=='pair' else GRID_FIELDS
        r.update({tag+'_'+k:q.get(k,'') for k in names})
        if tag=='grid':
            assert int(q['sectors'])==int(r['total_sectors'])
        else:
            assert int(q['sections'])==int(r['total_sectors'])

    def assess(self,sid,rule,values,tests):
        star=self.stars[sid]
        assert (sid,rule) not in self.identities
        self.identities.add((sid,rule))
        assert values.shape[1:]==(2,) and len(values)>=self.n
        a=values[:self.n]
        assert np.isfinite(a).all()
        bins=tuple(groups(star))
        for g in bins:
            key=g,rule
            self.active[key]+=1
            if key not in self.maximum:
                self.maximum[key]=a.copy()
            else:
                np.maximum(self.maximum[key],a,out=self.maximum[key])
        retained=set()
        for j,(sig,tag) in enumerate([('1','rise'),('-1','dip')]):
            records=[r for r in tests if r['sign']==sig]
            if rule!='pair':
                assert len(records)==1
            assert all(r['source_id']==sid for r in records)
            criteria=[flags(r,rule) for r in records]
            counter=Counter(tests=len(records))
            for name in FLAGS:
                m=sum(v[name] for v in criteria)
                counter[name]=m
                counter[name+'_stars']=int(m>0)
            best=max(records,key=lambda r:float(r['score']),default=None)
            score=pk.FLOOR if best is None else float(best['score'])
            assert abs(score-a[0,j])<1.e-8
            for g in bins:
                key=g,rule,sig
                self.counts[key].update(counter)
                if best and (key not in self.observed or score>float(self.observed[key]['score'])):
                    self.observed[key]=best
            prefix=rule+'_'+tag+'_'
            star.update({prefix+k:counter[k] for k in ('ranked','pass_cuts','away_pass')})
            if best:
                star.update({prefix+k:best.get(k,'') for k in ('test_id','score','tail','z')})
            for item,read in zip(records,criteria,strict=True):
                if not read['retained']:
                    continue
                event=item['test_id']
                assert event not in self.selected
                out={k:v for k,v in item.items() if v!='' and not k.startswith('family_') and k!='either_tail'}
                out.update({k:star[k] for k in SUBJECT})
                out.update(statistic=rule,**read)
                self.selected[event]=out
                retained.add(event)
        return retained

    def save(self,visits):
        for r in visits:
            event=r['test_id']
            if event in self.selected:
                assert self.selected[event]['source_id']==r['source_id']
                self.events.append(r)

    def read_base(self,pins):
        stars={}
        for q in source(CAT/'pair_tess_stars.csv.gz',pins):
            self.star(q,'pair','pair_tess')
            stars[q['source_id']]=q
        grouped=defaultdict(list)
        for r in source(CAT/'pair_tess_review.csv.gz',pins):
            grouped[r['source_id']].append(r)
        assert grouped.keys()<=stars.keys()
        path=OUT/'pair_tess/scores.npz'
        pin(pins,path)
        with np.load(path) as obj:
            ids=list(map(str,obj['source_id']))
            assert set(ids)==stars.keys()
            for sid,x in zip(ids,obj['scores'],strict=True):
                assert int(stars[sid]['tests'])==len(grouped[sid])
                self.assess(sid,'pair',x,grouped[sid])
        self.save(source(CAT/'pair_tess_visits.csv.gz',pins))
        grouped.clear()
        stars.clear()
        for q in source(CAT/'dense_grid.csv.gz',pins):
            self.star(q,'grid','dense_grid')
            stars[q['source_id']]=q
        for r in source(CAT/'dense_review.csv.gz',pins):
            grouped[r['source_id'],r['rule']].append(r)
        for rule in RULES:
            path=OUT/'dense_search'/(rule+'.npz')
            pin(pins,path)
            with np.load(path) as obj:
                ids=list(map(str,obj['source_id']))
                for sid,x in zip(ids,obj['scores'],strict=True):
                    assert sid in stars
                    self.assess(sid,rule,x,grouped.pop((sid,rule)))
        assert not grouped
        self.save(source(CAT/'dense_visits.csv.gz',pins))
        print('Baseline',len(self.loaded),len(self.selected),len(self.events),flush=True)

    def gravity(self,pins):
        for stage,prefix in [('gravity_grid','gravity_'),('gravity_extra','gravity_extra_')]:
            active=set()
            for q in source(CAT/(prefix+'stars.csv.gz'),pins):
                if not q['control_tic']:
                    self.star(q,'grid',stage)
                    active.add(q['source_id'])
            grouped=defaultdict(list)
            for r in source(CAT/(prefix+'winners.csv.gz'),pins):
                if r['source_id'] in active:
                    grouped[r['source_id'],r['rule']].append(r)
            path=OUT/stage/'rotations.npz'
            pin(pins,path)
            with np.load(path) as arr:
                for (sid,rule),r in grouped.items():
                    self.assess(sid,'gravity_'+rule,arr[rule+'.'+sid],r)
            # Do not reuse a reference visit with a matching dense ID.
            self.save(r for r in source(CAT/(prefix+'visits.csv.gz'),pins) if r['source_id'] in active)
        print('Gravity',len(self.loaded),len(self.selected),len(self.events),flush=True)

    def block(self,pins,i,preview):
        name=ws.label(i)
        base=kl.archive(name,preview)
        f=base/'measurements.jsonl.gz'
        path=base/'rotations.npz'
        pin(pins,f)
        pin(pins,path)
        stage=set()
        with gzip.open(f,'rt') as stream,np.load(path) as archive:
            for line in stream:
                entry=json.loads(line)
                sid=entry['source_id']
                if 'pair' in entry:
                    pair=entry['pair']
                    self.star(pair['info'],'pair',name)
                    key=sid+'.pair'
                    stage.add(key)
                    keep=self.assess(sid,'pair',archive[key],[ws.string(v) for v in pair['review']])
                    if keep:
                        self.save(pair['visits'])
                if 'grid' in entry:
                    self.star(entry['grid'],'grid',name)
                    if not entry['grid']['selected']:
                        continue
                    grouped=defaultdict(list)
                    for r in entry['tests']:
                        grouped[r['rule']].append(ws.string(r))
                    keep=set()
                    for rule,values in grouped.items():
                        key=sid+'.'+rule
                        stage.add(key)
                        keep.update(self.assess(sid,rule,archive[key],values))
                    if keep:
                        self.save(entry['visits'])
            assert set(archive.files)==stage
        print('Added',name,len(self.loaded),len(self.selected),len(self.events),flush=True)


    def evaluate(self,g,rule,j,score):
        maxima=self.maximum[g,rule][1:]
        tol=1.e-9 if rule=='pair' else 1.e-10
        ge=int((maxima[:,j]>=score-tol).sum())
        either=int((np.max(maxima,axis=1)>=score-tol).sum())
        return dict(ge=ge,tail=(1.+ge)/self.n,either_ge=either,either_tail=(1.+either)/self.n)

    def summarize(self):
        result=[]
        extremes=[]
        for (g,rule,sign),data in sorted(self.counts.items()):
            n=self.active[g,rule]
            result.append(dict(group=g,statistic=rule,sign=sign,sources=n,**data))
            top=self.observed.get((g,rule,sign))
            j=int(sign=='-1')
            v=dict(group=g,statistic=rule,sign=sign,sources=n,trials=self.n-1)
            if top is not None:
                s=float(top['score'])
                assert abs(self.maximum[g,rule][0,j]-s)<1.e-8
                v.update({k:top[k] for k in ('source_id','tic_id','score','test_id','tail')})
                v['source_tail']=v.pop('tail')
                v.update(self.evaluate(g,rule,j,s))
            extremes.append(v)
        expected=Counter({k:int(r['selected']) for k,r in self.selected.items()})
        assert expected==Counter(r['test_id'] for r in self.events)
        for v in self.selected.values():
            rule=v['statistic']
            for g in groups(v):
                margin=self.evaluate(g,rule,int(v['sign']=='-1'),float(v['score']))
                v.update({g+'_'+k:x for k,x in margin.items()})
        return result,extremes


def run(smoke,preview):
    assert smoke or not preview
    root=kl.archive('wide_review',smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    pool=Pool(objects(pins),31 if preview else ws.TRIALS)
    pool.read_base(pins)
    pool.gravity(pins)
    for i in range(ws.PARTS):
        path=kl.archive(ws.label(i),preview)
        if not preview or (path/'checks.json').is_file():
            pool.block(pins,i,preview)
    totals,maxima=pool.summarize()
    stars=list(pool.stars.values())
    ready=[r for r in stars if r.get('grid_origin') and r.get('pair_origin')]
    if not preview:
        assert len(ready)==len(stars)==73567
        assert len(pool.loaded)==2*len(stars)
        assert sum(int(q['total_sectors']) for q in ready)==455353
        assert all(int(q['pair_sections'])==int(q['grid_sectors']) for q in ready)
    path=root/'maxima.npz'
    np.savez_compressed(path,**{g+'.'+rule:x for (g,rule),x in pool.maximum.items()})
    files={path.name:sha(path)}
    clocks=list(pool.selected.values())
    kept=[q for q in stars if q.get('grid_origin') or q.get('pair_origin')]
    for name,ext,data in [('targets','.csv.gz',kept),('counts','.csv',totals),('extremes','.csv',maxima),
                          ('clocks','.csv.gz',clocks),('visits','.csv.gz',pool.events)]:
        file=(root if smoke else CAT)/('wide_'+name+ext)
        write(file,data)
        files[file.name]=sha(file)
    stats=dict(stars=len(kept),both=len(ready),sectors=sum(int(r['total_sectors']) for r in ready),
               trials=pool.n-1,comparisons=len(maxima),clocks=len(clocks),visits=len(pool.events),
               passes=Counter(q['statistic']+'_'+q['sign'] for q in clocks if q['pass_cuts'] and not q['control_tic']),
               repeat_stars=len({q['source_id'] for q in clocks if q['away_pass'] and q['sign']=='1'
                                 and not q['control_tic']}))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
