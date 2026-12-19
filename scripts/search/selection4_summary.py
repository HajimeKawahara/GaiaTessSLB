"""Merge Selection 4 coverage, aperture replacements and the two local FP reviews."""
from collections import Counter
import json

from scripts.common.archive import RAW
from scripts.search.selection4_parent import OUT, ROOT, read, dump, sha
from scripts.search.selection3_review import write_table


def get(path):
    return json.loads((OUT/path).read_text())


def index(rows, key='event_id'):
    result = {r[key]: r for r in rows}
    assert len(result) == len(rows)
    return result


def coverage():
    status = get('progress.json')
    stats = get('screen/summary.json')
    assert status['stage'] == 'search_passes_finished' and stats['automated_diagnostics_complete']
    assert get('checks/summary.json')['screen_complete']
    assert sha(OUT/'targets.csv') == get('selection.json')['targets_sha256']
    stars = index(read(OUT/'targets.csv'), 'source_id')
    ledger = index(read(OUT/'screen/coverage.csv'), 'source_id')
    assert ledger.keys() == stars.keys() and len(stars) == status['targets']
    for k, name in [('searched','searched_target_sectors'), ('singles','single_triggers'),
                    ('periodic','periodic_triggers')]:
        assert sum(int(r[k]) for r in ledger.values()) == status[name]
    assert get('checks/sector_diagnostic.json')['n'] == status['searched_target_sectors']
    alt = index(read(OUT/'aperture_review/summary.csv'), 'source_id')
    grids = read(OUT/'checks/period_grid.csv')
    assert len(grids) == status['capped_periodic_grids']
    assert all(r['priority'] != 'high' for r in grids)
    direct = {r['source_id'] for r in grids if float(r['coarse_snr']) < 6 <= float(r['refined_snr'])}
    unresolved = {r['source_id'] for r in get('unresolved_targets.json')}
    assert unresolved == {sid for sid,r in ledger.items() if r['complete'] != 'True'}
    no_ffi = []
    rows = []
    for sid, star in stars.items():
        r = ledger[sid]
        a = alt.get(sid)
        original = get('targets/'+sid+'.json')
        assert original.get('searched_sectors',0) == int(r['searched'])
        result = get('aperture_review/targets/'+sid+'.json') if a else original
        n = result['searched_sectors']
        m = result['requested_sectors']
        # The archive sometimes returns a JSON message with HTTP 200 instead of a ZIP.
        for f in result['failures']:
            assert f['error']=='TESScut response is not a ZIP archive', f
            path = RAW/'tesscut'/f"tic{f['tic_id']}_s{f['sector_number']:04d}.zip"
            response = json.loads(path.read_text())
            assert response == dict(results=[],msg='No FFIs found for input target. Cutout not performed.')
            no_ffi.append(dict(source_id=sid,sector=f['sector_number'],message=response['msg'],
                               path=str(path.relative_to(ROOT)),sha256=sha(path)))
        assert n + len(result['unusable_sectors']) + len(result['failures']) == m
        assert result['complete'] or result['failures']
        singles = result['positive_single_triggers']
        periodic = int((result['periodic_result'] or {}).get('formal_depth_snr',0) >= 6)
        method = 'no FFI for one sector' if result['failures'] else 'original'
        if a:
            assert a['complete']=='True' and n==int(a['searched']) and m==int(a['requested'])
            method = ('Gaia position only' if a['unassociated']=='True' else
                      'low scatter recheck' if a['quiet']!='[]' else 'short series recheck')
            if n:
                s = get('aperture_review/screen/'+sid+'.json')
                assert len(s['singles'])==singles and int(s['periodic'] is not None)==periodic
        elif sid in direct:
            periodic = 1
            method = 'refined grid'
        p = float(star['period_days'])
        rows.append(dict(source_id=sid,tic_id=result['match']['tic_id'],period_days=p,
            period_bin='0_10' if p<10 else '10_50' if p<50 else '50_1000',
            method=method,requested=m,searched=n,unavailable=m-n,singles=singles,periodic=periodic))
    assert unresolved <= alt.keys() | {r['source_id'] for r in no_ffi}
    assert not (set(alt) & direct)
    write_table(OUT/'final_coverage.csv',rows)
    def totals(subset):
        return dict(sources=len(subset),with_photometry=sum(r['searched']>0 for r in subset),
                    no_coverage=sum(r['requested']==0 for r in subset),
                    no_usable_data=sum(0==r['searched']<r['requested'] for r in subset),
                    **{k:sum(r[k] for r in subset) for k in
                       ['requested','searched','unavailable','singles','periodic']})
    return dict(all=totals(rows),by_period={b:totals([r for r in rows if r['period_bin']==b])
        for b in ['0_10','10_50','50_1000']},methods=Counter(r['method'] for r in rows),
        primary_incomplete=len(unresolved),remaining_requests=0,no_ffi=no_ffi,
        refined_grids=len(grids),new_grid_triggers=len(direct),
        alternate_priorities=sum(len(json.loads(a['priority'])) for a in alt.values()))


def followup():
    rows=read(OUT/'checks/priority_checks.csv')+read(OUT/'checks/supplement.csv')
    tests=index(rows)
    manual=index(read(OUT/'followup/manual.csv'))
    earlier=index(read(ROOT/'catalogs/selection4_review/false_positives.csv'))
    assert manual.keys() <= tests.keys() and earlier.keys() <= tests.keys()
    direct = {k for k,r in manual.items() if r['decision']=='FP'}
    fp = []
    for k in earlier.keys()|direct:
        r=tests[k]
        assert r['kind']=='single'
        if k in earlier:
            e=earlier[k]
            assert e['disposition']=='FP' and e['tic_id']==r['tic_id'] and e['sector']==r['sector']
            assert abs(float(e['center_btjd'])-float(r['discovery_btjd']))<1e-5
        why=manual[k] if k in direct else earlier[k]
        fp.append(dict(tic_id=r['tic_id'],source_id=r['source_id'],sector=r['sector'],
            center_btjd=r['discovery_btjd'],duration_hours=r['hours'],local_ppm=r['local_ppm'],
            native_pass=r['native_pass']=='True',pattern=why['pattern'],
            evidence=why.get('comment') or why.get('evidence'),event_id=k,
            review='both' if k in earlier and k in direct else 'survey' if k in direct else 'interim catalog'))
    fp.sort(key=lambda r:(not r['native_pass'],int(r['sector']),float(r['center_btjd']),r['tic_id']))
    write_table(OUT/'followup/false_positives.csv',fp)
    joint=read(OUT/'checks/coherence.csv')
    matched={r['event_id'] for r in joint if int(r['point_joint_scale'])}
    native={k for k,r in tests.items() if r['native_pass']=='True'}
    var={r['source_id'] for r in manual.values() if r['decision']=='variable'}
    covered=manual.keys()|earlier.keys()|{k for k in native if tests[k]['source_id'] in var}
    assert native <= covered, native-covered
    flagged=read(OUT/'checks/quality_2048/summary.csv')
    assert {r['event_id'] for r in flagged} == {k for k,r in tests.items() if r.get('pixel_error')}
    assert matched <= manual.keys(), matched-manual.keys()
    def count(seq):
        return dict(events=len(seq),sources=len({r['source_id'] for r in seq}),
                    tics=len({r['tic_id'] for r in seq}),patterns=Counter(r['pattern'] for r in seq))
    rv = read(OUT/'followup/rv_checks.csv')
    assert {r['gaia_dr4_source_id'] for r in rv if r['interpretation']=='heartbeat candidate'}==var
    return dict(epoch_rv=Counter(r['interpretation'] for r in rv),priority=len(read(OUT/'checks/priority_checks.csv')),
        supplement=len(read(OUT/'checks/supplement.csv')),native_passes=len(native),
        images_attempted=sum(r['kind']=='single' for r in rows),
        flags_only=len(flagged),image_errors=[k for k,r in tests.items() if r.get('pixel_error')],
        joint_tests=len(joint),joint_matches=len(matched),
        manual=Counter(r['decision'] for r in manual.values()),heartbeat_candidates=len(var),
        fp_interim=len(earlier),fp_survey=len(direct),fp_overlap=len(direct&earlier.keys()),
        fp_union=count(fp),fp_native=count([r for r in fp if r['native_pass']]))


if __name__=='__main__':
    summary=dict(parent=get('selection.json')['selection'],coverage=coverage(),followup=followup())
    dump(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))
