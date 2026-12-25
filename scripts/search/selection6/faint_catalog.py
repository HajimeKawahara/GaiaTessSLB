"""Reconcile each extension sample separately against the same trigger, image and RV checks.

Run under faint_context or edge_context. The BH-table-only search and
controls were already evaluated in the main survey. Keep the complete one-to-one follow-up accounting,
including velocity eligibility and CCD flags, with no leftover reference rows.
"""
import argparse
from collections import Counter,defaultdict

from . import OUT,CAT,load,dump,sha
if CAT.name=='edge':
    from .edge_audit import activate
    N, NEW, NO_SOLUTION = 380, 269, 172
else:
    from .faint_checks import activate
    N, NEW, NO_SOLUTION = 4021, 4021, 3104
from .roster import BATCHES,records
from .triage import REF,WINDOW,IMAGES,comparisons,classify,order
from .follow import selected
from .window_rv import eligible
from .catalog import source,summary,groups,write


def assemble(final=False,subset=None):
    available=set()
    for base in BATCHES.values():
        available.update(f.stem for f in (base/'review/targets').glob('*.json'))
    checks=comparisons(final)
    rv_files={f.stem:f for d in (*BATCHES.values(),WINDOW) for f in (d/'velocity/events').glob('*.json')}
    images={p.stem:p for p in IMAGES.glob('*.json') if not p.stem.startswith('table_')}
    seen=set()
    for target in records(CAT/'targets.csv'):
        sid=target['source_id']
        if subset is not None and sid not in subset:
            continue
        assert target['sample']==CAT.name
        if CAT.name=='faint':
            assert target['prior']=='0' and target['new_source']=='True'
            assert target['no_astro_two_body']=='True' and target['prior_photometry']=='False'
        else:
            assert (target['prior']=='0')==(target['previous_selection']=='0')
            assert (target['new_source']=='True')==(target['prior']=='0')
            assert (target['prior_photometry']=='True')==(int(target['prior_searched'])>0)
        assert sid not in REF and not target['bh_table_name']
        if not final and sid not in available:
            continue
        base=BATCHES[target['sample']]
        fn=sid+'.json'
        path=base/'screen/targets'/fn
        review=load(base/'review/targets'/fn)
        if final:
            assert review['input']==sha(path)
        source=load(path)
        pairs=list(zip(source['events'],review['measurements'],strict=True))
        details={v['key']:v for v in source['detail']}
        pred=WINDOW/'targets'/fn
        if final or pred.exists():
            a=load(pred)
            if 'event' in a:
                assert a['signature']==source['signature']
                pairs.append((a['event'],a['review']))
                details[a['event']['event_id']]=a['detail']
        rec={}
        if source['coverage']['singles']:
            out=OUT/'recurrence/targets'/fn
            if final or out.exists():
                tests=load(out)
                assert tests['signature']==sha(path)
                rec={r['stats']['event_id']:r['stats'] for r in tests['checks']}
        items=[]
        for e,x in pairs:
            key=e['event_id']
            assert key not in seen and e['source_id']==sid
            seen.add(key)
            rv=load(rv_files.pop(key)) if key in rv_files else None
            image=load(images.pop(key)) if key in images else None
            check=checks.pop(key,[])
            if final:
                wants=eligible(a) if e['kind']=='window' else selected(e,x)
                assert bool(rv)==wants,(key,wants)
                if rv:
                    assert rv['event_id']==key and rv['source_id']==sid
                if e['kind']=='single':
                    need=e['inspect'] or x['follow'] or (x['native_shape'] and x['plausible'])
                    assert bool(image)==bool(need)==(len(check)==1),(key,need)
                    assert key in rec
                    if image:
                        assert image['event_id']==key and image['source_id']==sid
                else:
                    measured=(eligible(a) if e['kind']=='window' else
                              e['shared'] or x['two_or_more'] or x['focus'] or sid in REF)
                    pred=e['diagnostic']!='compatible' and e['pred_diagnostic']=='compatible'
                    cycles=details[key]['expected' if pred else 'measured']['fits']
                    assert len(check)==(len(cycles) if measured else 0),(key,len(check),len(cycles))
            items.append(classify(target,e,x,rv,rec.get(key,{}),image,check))
        yield target,items
    if final:
        assert not images and not rv_files
        assert not checks and len(available)==N


def verify(totals,events):
    counts=totals['full']
    selection=load(OUT/'membership.json')['counts']
    assert counts['targets']==selection['targets']==N
    assert totals['new']['targets']==selection['new_source']==NEW
    assert totals['no_nss_solution']['targets']==selection['no_nss_solution']==NO_SOLUTION
    assert counts['triggers']==len(events)==len({e['event_id'] for e in events})
    assert counts['searched']+counts['unavailable']==counts['requested']
    assert counts['targets']==counts['searched_sources']+counts['no_sector']+counts['empty']
    archive=load(OUT/'ledger/summary.json')['counts']
    for a,b in [('requested','requested'),('searched','searched'),('unavailable','unavailable'),
                ('searched_sources','with_photometry'),('positive_single','singles'),
                ('negative_single','negative_singles'),('positive_bls','periodic_positive'),
                ('negative_bls','periodic_negative'),('bls','periodic_evaluated'),('blind_single','searched_singles')]:
        assert counts[a]==archive[b],(a,b)
    image=load(OUT/'image_checks/summary.json')
    assert counts['n_images']==image['events']
    assert counts['n_rv_checks']==sum(load(d/'velocity/summary.json')['events']
                                     for d in (*BATCHES.values(),WINDOW))
    assert counts['positive_single']==load(OUT/'recurrence/summary.json')['total']
    assert counts['positive_window']==load(WINDOW/'summary.json')['sources']['pos_pass']
    for name,d in BATCHES.items():
        assert load(d/'progress.json')['stage']=='complete' and load(d/'unresolved.json')==[]
        c=totals[name]
        r=load(d/'screen/summary.json')
        assert all(c[a]==r[b]['events'] for a,b in [('positive_single','single'),
                                      ('positive_bls','periodic'),('positive_stack','stack')])
        assert c['targets']==r['complete_targets']
        assert c['s5_compatible']==sum(r[k]['shared'] for k in ('periodic','stack'))
    for t in totals.values():
        assert t['n_review']>=t['n_review_sources'] and t['n_caution']>=t['n_caution_sources']


def run(smoke):
    activate()
    assert sha(CAT/'targets.csv')==load(OUT/'membership.json')['table']
    final=not smoke
    dest=CAT if final else OUT/'smoke/catalog'
    dest.mkdir(exist_ok=True,parents=True)
    events=[]
    rows=[]
    totals=defaultdict(Counter)
    selected=None
    if smoke:
        selected={p.stem for p in (OUT/'ledger/targets').glob('*.json') if (WINDOW/'targets'/p.name).exists() and (OUT/'review/targets'/p.name).exists()}
    for t,items in assemble(final,selected):
        info=source(t,items,final)
        for r in [info,*items]:
            r['previous_selection']=int(t.get('previous_selection',0))
        events.extend(items)
        rows.append(info)
        counts=summary(info,items)
        for k in sorted(set(groups(t))):
            totals[k].update(counts)
        if len(rows)%5000==0:
            print('Reconciled',len(rows),'events',len(events),flush=True)
    if final:
        verify(totals,events)
    events.sort(key=order)
    review=[e for e in events if e['priority']!='screen']
    repeat=[e for e in events if e['kind']!='single' and (e.get('shared') or e['priority']!='screen')]
    assert rows and not any(r['priority']=='reference' for r in events)
    assert totals['full']==totals[CAT.name]
    if CAT.name=='faint':
        assert totals['full']==totals['new']==totals['no_astro_two_body']
    write(dest/'coverage.csv',rows)
    write(dest/'events.csv.gz',events)
    write(dest/'review.csv',review)
    write(dest/'repeated.csv',repeat)
    if final:
        write(dest/'recovery.csv',list(records(OUT/'injections/recovery.csv')))
    stats=dict(preliminary=bool(smoke),groups=totals,
               priority=Counter(r['priority'] for r in events),
               kinds=Counter(r['kind'] for r in events),
               review_events=len(review),review_stars=len({r['source_id'] for r in review}),
               priority_stars={k:len({e['source_id'] for e in events if e['priority']==k})
                               for k in ('review','caution','reference')},
               image_status=Counter(r['image_status'] for r in events if r['kind']=='single'),
               rv=Counter(r['rv_outcome'] for r in events))
    if final:
        stats.update(archive=load(OUT/'ledger/summary.json'),
                     recurrence=load(OUT/'recurrence/summary.json'),
                     comparison=load(OUT/'comparison/summary.json'),
                     injections=load(OUT/'injections/summary.json'))
    dump(dest/'summary.json',stats)
    print('Reconciled',len(rows),len(events),stats['priority'],flush=True)
    print('Review',len(review),'events',stats['review_stars'],'stars',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    run(args.smoke)
