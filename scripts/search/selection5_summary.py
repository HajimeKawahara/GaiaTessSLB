"""Build a final source ledger for the faint search, including aperture rechecks."""
from collections import Counter
import json
import sys
from scripts.search.selection5_run import OUT, paths
from scripts.search.selection3_review import write_table
from scripts.search.selection4_summary import get, index
from scripts.search.selection4_parent import read, dump, sha


def table(filename):
    return read(OUT/filename)


def by_source(filename):
    return index(table(filename),'source_id')


def record(star,folder,method):
    sid=star['source_id']
    t=get(folder+'targets/'+sid+'.json')
    n=t.get('searched_sectors',0)
    m=t.get('requested_sectors',0)
    assert n+len(t.get('unusable_sectors',[]))+len(t.get('failures',[]))==m
    if t['complete']:assert not t.get('failures')
    return dict(source_id=sid,tic_id=t.get('match',{}).get('tic_id',''),channels=star['channels'],
        primary_channel=int(star['channel']),solution_type=star['solution_type'],g_mag=float(star['g_mag']),
        period_days=float(star['period_days']),method=method,complete=t['complete'],searched=n,
        requested=m,unavailable=m-n,singles=t.get('positive_single_triggers',0),
        periodic=int((t.get('periodic_result') or {}).get('formal_depth_snr',0)>=6))


def primary():
    status=get('progress.json')
    assert status['stage']=='search_passes_finished' and get('screen/summary.json')['automated_diagnostics_complete']
    assert sha(OUT/'targets.csv')==get('selection.json')['targets_sha256']
    stars=by_source('targets.csv')
    ledger=by_source('screen/coverage.csv')
    assert ledger.keys()==stars.keys() and len(stars)==status['targets']
    rows=[]
    for sid,star in stars.items():
        r=record(star,'','primary')
        assert str(r['complete'])==ledger[sid]['complete']
        assert all(r[k]==int(ledger[sid][k]) for k in ('searched','singles','periodic'))
        rows.append(r)
    for k,name in [('searched','searched_target_sectors'),('singles','single_triggers'),('periodic','periodic_triggers')]:
        assert sum(r[k] for r in rows)==status[name]
    write_table(OUT/'primary_coverage.csv',rows)
    print('Cross-checked',len(rows),'primary records',flush=True)


def totals(rows):
    return dict(sources=len(rows),with_photometry=sum(r['searched']>0 for r in rows),
        no_coverage=sum(r['requested']==0 for r in rows),no_usable_data=sum(0==r['searched']<r['requested'] for r in rows),
        **{k:sum(r[k] for r in rows) for k in ['requested','searched','unavailable','singles','periodic']})


def finish():
    status=get('progress.json')
    assert get('checks/sector_diagnostic.json')['n']==status['searched_target_sectors']
    assert get('checks/summary.json')['screen_complete']
    stars=by_source('targets.csv')
    rows=by_source('primary_coverage.csv')
    assert stars.keys()==rows.keys()
    late=by_source('late/coverage.csv')
    replace=by_source('aperture_review/summary.csv')
    assert not late.keys() & replace.keys()
    assert {r['source_id'] for r in get('unresolved_targets.json')}<=late.keys()|replace.keys()
    for sid,r in rows.items():
        if sid in late or sid in replace:
            old=r
            if sid in late:
                a=late[sid]
                r=record(stars[sid],'late/','late archive response')
            else:
                a=replace[sid]
                r=record(stars[sid],'aperture_review/','aperture recheck')
                if r['searched']:
                    screen=get('aperture_review/screen/'+sid+'.json')
                    assert len(screen['singles'])==r['singles'] and int(screen['periodic'] is not None)==r['periodic']
            assert int(old['searched'])<=r['searched']
            assert r['complete'] and r['searched']==int(a['searched']) and r['requested']==int(a['requested']),a
            rows[sid]=r
        else:
            assert r['complete']=='True'
            r['complete']=True
            for k in ['requested','searched','unavailable','singles','periodic','primary_channel']:r[k]=int(r[k])
            for k in ['g_mag','period_days']:r[k]=float(r[k])
    grids=table('checks/period_grid.csv')
    assert len(grids)==status['capped_periodic_grids']
    for g in grids:
        assert g['priority']!='high'
        if float(g['coarse_snr'])<6<=float(g['refined_snr']):rows[g['source_id']]['periodic']=1
    rows=list(rows.values())
    write_table(OUT/'final_coverage.csv',rows)
    alt=table('alternatives/coverage.csv')
    assert len(alt)==len(table('hypotheses.csv'))-len(rows)
    assert all(r['complete']=='True' and r['grid_capped']=='False' for r in alt)
    ev=index(table('checks/priority_checks.csv')+table('checks/supplement.csv'))
    assert ev.keys()==index(table('screen/priority.csv')+table('screen/supplement.csv')).keys()
    assert not any(r.get('pixel_error') for r in ev.values())
    summary=dict(selection=get('selection.json'),coverage=totals(rows),by_primary_channel={
        str(i):totals([r for r in rows if r['primary_channel']==i]) for i in [1,2,3]},
        by_period={label:totals([r for r in rows if lo<=r['period_days']<hi]) for label,lo,hi in
                   [('under_10',0,10),('10_to_50',10,50),('50_to_3000',50,3000)]},
        methods=Counter(r['method'] for r in rows),unresolved_requests=0,
        alternate_orbits=len(alt),alternate_priority=len(table('alternatives/priority.csv')),
        initial_incomplete=len(get('unresolved_targets.json')),grids_refined=len(grids),
        primary_review=Counter(r['kind'] for r in ev.values()),
        extra_aperture_priority=sum(len(json.loads(r['priority'])) for r in replace.values()),
        late_priority=sum(r['review_priority']=='high' for r in table('late/triggers.csv')),
        injection=[get(f'injection/bin{i}.json') for i in range(3)],
        candidates=['52869343','63082902'],
        scope='Count one primary search per source after photometry replacements. Alternate hypotheses do not add targets. Trigger scores are exploratory. No completeness or physical exclusion claim.')
    dump(OUT/'summary.json',summary)
    print(summary['coverage'],summary['methods'],summary['primary_review'],summary['extra_aperture_priority'])


if __name__=='__main__':
    if '--finish' not in sys.argv:primary()
    if '--primary' not in sys.argv:finish()
