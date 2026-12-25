"""Compile Selection 6 tables after reconciling the input, survey and follow-up keys."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import io

from . import OUT,CAT,EVIDENCE,load,dump,sha
from .roster import BATCHES,index,records
from .triage import REF,WINDOW,IMAGES,assemble,order,image_summary,camera_summary
from .extra import bh_table

TARGET_FIELDS=('source_id sample prior prior_photometry prior_tic new_source g_mag channel flag_bits '
               'nss_class nss_two_body no_astro_two_body no_nss_solution '
               'no_nss_solution_or_multiplicity control_tic bh_table_name period_days '
               'primary_scale duration_fallback').split()
CONTROL_FIELDS=('tic_id source_id event_id prior g_mag kind period_days center_btjd duration_days '
                'score raw_snr other_snr cycles positive raw_ppm err sap_snr rv_n rv_delta_chi2 '
                'negative_flag warnings').split()
FILES=('coverage.csv','events.csv.gz','review.csv','controls.csv','repeated.csv',
       'bh45.csv','bh_outside_events.csv','recovery.csv','summary.json')


def write(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row)) or ['source_id']
    def emit(stream):
        obj=csv.DictWriter(stream,fieldnames=keys)
        obj.writeheader()
        obj.writerows(rows)
    if path.suffix=='.gz':
        with gzip.GzipFile(filename=path,mode='wb',mtime=0) as container,io.TextIOWrapper(container,newline='') as f:
            emit(f)
    else:
        with path.open('w',newline='') as f:
            emit(f)


def groups(t):
    yield 'full'
    yield t['sample']
    yield 'previous_list' if t['prior']!='0' else 'new'
    if t['prior']!='0':
        yield 'selection_'+t['prior']
        yield 'previous_photometry' if t['prior_photometry']=='True' else 'previous_no_photometry'
    if t['prior_photometry']=='False':
        yield 'without_previous_photometry'
    for group in ('no_astro_two_body','no_astro_multiple_or_acceleration','no_nss_solution',
                  'no_nss_solution_or_multiplicity','bright_edge_no_astro'):
        if t[group]=='True':
            yield group
    if t['nss_class']=='none':
        yield 'absent_six_tables'
    if t['non_single_star']=='0':
        yield 'nss_flag_zero'
    if t['bh_table_name']:
        yield 'bh_in_fits'
    if t['control_tic']:
        yield 'controls'
    yield 'flagged' if int(t['flag_bits']) else 'unflagged'
    if float(t['g_mag'])>=14:
        yield 'faint'
    if abs(float(t.get('relative_period_change') or 0))>.01:
        yield 'period_change_over_1pct'


def source(t,events,final):
    sid=t['source_id']
    name=sid+'.json'
    archive=OUT/'ledger/targets'/name
    snapshot=load(archive)
    ledger=snapshot['coverage']
    assert ledger['source_id']==sid and ledger['sample']==t['sample']
    w=load(WINDOW/'targets'/name)
    survey=load(BATCHES[t['sample']]/'screen/targets'/name)
    assert snapshot['source_sha256']==survey['signature']==w['signature']
    assert w['counts']['sectors']==ledger['searched']==survey['coverage']['searched']
    assert ledger['searched']+ledger['unavailable']==ledger['requested']
    kinds=Counter(r['kind'] for r in events)
    assert kinds['single']==ledger['singles']
    assert kinds['periodic']==int(ledger.get('periodic_positive',False))
    assert kinds['window']==int(w['counts']['pos_pass'])
    assert all(r['source_id']==sid and r['tic_id']==ledger['tic_id'] for r in events)
    out={key:t[key] for key in TARGET_FIELDS}
    out.update(tic_id=ledger['tic_id'],tic_match=ledger['tic_match'],offset_arcsec=ledger['offset_arcsec'],
               requested=ledger['requested'],searched=ledger['searched'],unavailable=ledger['unavailable'],
               usable_sectors=' '.join(str(v['sector']) for v in snapshot['sectors'] if v['usable']),
               no_data='no_sector' if not ledger['requested'] else
                       'no_usable_photometry' if not ledger['searched'] else '',
               blind_single=bool(ledger['searched'] and ledger['nominal_single']),
               bls=ledger['periodic_evaluated'],bls_grid_refined=bool(ledger.get('grid_refined')),
               bls_trials=ledger.get('trials'),bls_peak=ledger.get('periodic_snr'),
               dip_peak=ledger.get('periodic_min_snr'),dip_period=ledger.get('dip_period'),
               negative_single=ledger['negative_singles'],positive_single=kinds['single'],
               positive_bls=kinds['periodic'],negative_bls=int(ledger.get('periodic_negative',False)),
               positive_stack=kinds['stack'],positive_window=kinds['window'])
    stack=survey['stack']
    out.update(stack_draws=stack.get('measured',0),stack_geometry_draws=stack.get('geometry_measured',0))
    for k in ('positive','negative'):
        for h in ('geometry','all'):
            score=stack.get(k+'_'+h,{})
            out['stack_'+k+'_'+h]=score.get('score')
            out['stack_'+k+'_'+h+'_pass']=score.get('strength',0)>=1.
    for k,v in w['counts'].items():
        if k not in ('source_id','tic_id','sample','sectors'):
            out['window_'+k]=v
    out.update(s5_compatible=sum(bool(r.get('shared')) for r in events if r['kind']!='window'),
               n_review=sum(r['priority']=='review' for r in events),
               n_caution=sum(r['priority']=='caution' for r in events),
               n_images=sum('image_status' in r and r['image_status']!='not_selected' for r in events),
               n_rv_checks=sum(r['rv_outcome']!='not_selected' for r in events))
    if final:
        assert snapshot['source_sha256']==sha(BATCHES[t['sample']]/'targets'/name)
    return out


def summary(r,items):
    counts=Counter(targets=1)
    for k in ['requested','searched','unavailable','blind_single','bls','bls_grid_refined',
              'negative_single','positive_single','positive_bls','negative_bls','positive_stack',
              'positive_window','window_neg_pass','n_images','n_rv_checks','s5_compatible','n_review','n_caution']:
        counts[k]=int(r[k])
    for k in ['searched','positive_single','negative_single','positive_stack','positive_window',
              'stack_draws','s5_compatible','n_images','n_rv_checks','n_review','n_caution',
              'window_positive_draws','window_observable_draws','window_repeat_draws','window_strength6_draws']:
        counts[k+'_sources']=int(bool(r[k]))
    counts.update(dict(no_sector=int(r['requested']==0),empty=int(not r['searched'] and r['requested']>0),
                        missing_tic=int(not r['tic_id']),
                        stack_neg=int(r['stack_negative_geometry_pass'] or r['stack_negative_all_pass']),
                        triggers=len(items),trigger_sources=int(bool(items)),
                        rv_sources=int(any(e['rv_outcome']=='measured' for e in items)),
                        any_priority=int(any(e['priority'] in ('caution','review') for e in items))))
    if r['prior_tic'] and r['tic_id'] and r['prior_tic']!=r['tic_id']:
        counts['changed_tic']=1
    return counts


def black_holes(source_rows):
    by_id={r['source_id']:r for r in source_rows if r['bh_table_name']}
    supplementary=load(OUT/'bh_outside_fits/results.json')
    extra_events=[]
    objects=[]
    outside=defaultdict(list)
    for file in (OUT/'comparison/epochs').glob('table_*.json'):
        r=load(file)['summary']
        outside[r['event_id']].append(r)
    for sid,b in bh_table().items():
        r={k:b[k] for k in ('source_id','name','sample','in_catalog','period_days','M2_msun','flag_bits')}
        r['author_period_days']=r.pop('period_days')
        if b['in_catalog']=='0':
            u=supplementary[sid]
            t=u['target']
            r.update(prior=t['prior'],tic_id=t['tic_id'],searched=len(u['measurements']),unavailable=len(u['unusable']),
                     positive_single=len(u['events']),phase_available=False)
            for e in u['events']:
                key=f"table_{sid}_s{e['sector']:04d}_t{e['center_btjd']:.6f}"
                img=load(IMAGES/(key+'.json'))
                assert img['source_id']==sid and len(outside[key])==1
                extra_events.append(dict(event_id=key,source_id=sid,name=b['name'],tic_id=t['tic_id'],
                       sector=e['sector'],btjd=e['center_btjd'],duration_days=e['duration_days'],
                       score=e['score'],height=e['amplitude_ppm'],
                       **image_summary(img),**camera_summary(outside[key])))
        else:
            a=by_id[sid]
            assert a['bh_table_name']==b['name']
            r.update({k:a[k] for k in ('prior','tic_id','searched','unavailable','positive_single','positive_bls',
                    'positive_stack','positive_window','n_images','n_review','n_caution','no_nss_solution')})
            r.update(phase_available=True,release_period_days=a['period_days'])
        objects.append(r)
    assert len(objects)==45 and len(by_id)==41 and len(extra_events)==5
    return objects,extra_events


def verify(totals,events):
    counts=totals['full']
    selection=load(EVIDENCE/'selection.json')
    assert counts['targets']==selection['total']['targets']==70219
    assert totals['new']['targets']==selection['total']['new_source']
    assert totals['no_nss_solution']['targets']==selection['total']['no_nss_solution']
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
    assert counts['n_images']+5==image['events']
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
    final=not smoke
    dest=CAT if final else OUT/'smoke/catalog'
    dest.mkdir(exist_ok=True,parents=True)
    events=[]
    rows=[]
    totals=defaultdict(Counter)
    selected=None
    if smoke:
        selected={p.stem for p in (OUT/'ledger/targets').glob('*.json') if (WINDOW/'targets'/p.name).exists()}
    for t,items in assemble(final,selected):
        info=source(t,items,final)
        events.extend(items)
        rows.append(info)
        counts=summary(info,items)
        for k in groups(t):
            totals[k].update(counts)
        if len(rows)%5000==0:
            print('Reconciled',len(rows),'events',len(events),flush=True)
    if final:
        verify(totals,events)
    events.sort(key=order)
    review=[e for e in events if e['priority']!='screen']
    repeat=[e for e in events if e['kind']!='single' and (e.get('shared') or e['priority']!='screen')]
    known=[]
    for sid,tic in REF.items():
        kind='stack' if tic=='272090787' else 'periodic'
        hits=[r for r in repeat if r['source_id']==sid and r['kind']==kind and r['shared']]
        assert hits
        best=max(hits,key=lambda r:r['snr'])
        assert best['tic_id']==tic
        known.append({k:best[k] for k in CONTROL_FIELDS})
    write(dest/'coverage.csv',rows)
    write(dest/'events.csv.gz',events)
    write(dest/'review.csv',review)
    write(dest/'controls.csv',known)
    write(dest/'repeated.csv',repeat)
    if final:
        bh,extra=black_holes(rows)
        write(dest/'bh45.csv',bh)
        write(dest/'bh_outside_events.csv',extra)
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
                     bh=dict(author_table=45,outside_catalog=4,
                         searched=sum(r['searched']>0 for r in bh),
                         sectors=sum(r['searched'] for r in bh),
                         singles=sum(r['positive_single'] for r in bh)),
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
