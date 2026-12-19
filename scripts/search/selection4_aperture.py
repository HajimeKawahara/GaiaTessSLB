"""Supplemental TESS aperture search. Preserve the initial survey checkpoints."""
import argparse
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
from scripts.search.selection4_parent import ROOT, OUT, BATCH, read, dump
os.environ['GAIA_TESS_BATCH']=BATCH
from scripts.search import search_compact as survey
from scripts.search.selection3_review import write_table, process_target
from scripts.search.fetch_tess import inspect as original_inspect

BASE = OUT/'aperture_review'
LOW = 'Fewer than 50 usable photometric samples'
NOMATCH = ('No unambiguous TIC match after epoch correction',
           'Ambiguous TIC position match after epoch correction')


def audit():
    collected = defaultdict(list)
    gaps = Counter()
    quiet = []
    for path in (OUT/'sectors').glob('*.json'):
        item = json.loads(path.read_text())
        if not item.get('complete'):
            gaps[item.get('error','')[:20]] += 1
            continue
        m = item['sector']
        y = m['point_to_point_ppm']
        if y is not None and np.isfinite(y):
            collected[m['provenance']].append(y)
        if y is None or not np.isfinite(y) or y<5.:
            quiet.append({k:m.get(k) for k in ['source_id','tic_id','sector','path','label','point_to_point_ppm','provenance']})
    counts = {k:len(v) for k,v in collected.items()}
    summary = dict(n=sum(counts.values()),counts=counts,anomalous=len(quiet),sid=len({r['source_id'] for r in quiet}),
        by_prod=Counter(r['provenance'] for r in quiet),
        ranges={k:np.quantile(v,[0,.001,.01,.1,.5,.95]).tolist() for k,v in collected.items()},
        gaps=gaps,utc=datetime.now(timezone.utc).isoformat())
    dump(OUT/'checks/sector_diagnostic.json',summary)
    write_table(OUT/'checks/quiet_sectors.csv',quiet)
    print('Surveyed',summary['n'],'sectors, quiet',len(quiet),flush=True)


def run():
    quiet=defaultdict(set)
    for r in read(OUT/'checks/quiet_sectors.csv'):
        quiet[r['source_id']].add(int(r['sector']))
    failed=set()
    for file in [OUT/'full_run.log']:
        with file.open(errors='ignore') as stream:
            for line in stream:
                if line.startswith('UNRESOLVED ') and (LOW in line or any(msg in line for msg in NOMATCH)):
                    failed.add(line.split()[1])
    if (OUT/'unresolved_targets.json').is_file():
        failed.update(t['source_id'] for t in json.loads((OUT/'unresolved_targets.json').read_text()))
    survey.OUT=BASE
    survey.PROCESSED=BASE/'processed'
    survey.PROCESSED.mkdir(exist_ok=True,parents=True)
    records = []
    original_cutout=survey.get_cutout
    for row in read(OUT/'targets.csv'):
        sid = row['source_id']
        if sid not in quiet and sid not in failed:
            continue
        target=json.loads((OUT/'targets'/(sid+'.json')).read_text())
        unmatched = target.get('error') in NOMATCH
        short = {int(v['sector_number']) for v in target.get('failures',[]) if v.get('error')==LOW}
        excluded = short|quiet[sid]
        if not (unmatched or excluded):
            continue
        # Restore all surveyed sectors even if a replaced product is outside the nominal footprint.
        def inspect(star, sample_path):
            if unmatched:
                return dict(star,tic_id='',tic_match='No unique TIC. Aperture at Gaia coordinates only.'),[]
            matched,products=original_inspect(star,sample_path)
            return matched,[dict(v,aperture_only=True) if v['sector'] in excluded else v for v in products]
        def download(product):
            if product.get('aperture_only'):
                raise ValueError('Independent aperture requested for supplemental test')
            return original_download(product)
        def cutout(star, number):
            # Only the ZIP cache key needs an identifier. Keep the actual TIC field empty.
            if unmatched:
                star=dict(star,tic_id='unmatched_gaia'+sid)
            return original_cutout(star,number)
        from scripts.search.download_lcs import download as original_download
        survey.inspect=inspect
        survey.get_cutout=cutout
        survey.download=download
        result=survey.run_target(row)
        out=dict(source_id=sid,tic_id=(result.get('match') or {}).get('tic_id'),
            unassociated=unmatched,short=sorted(short),quiet=sorted(quiet[sid]),
            complete=result.get('complete'),searched=result.get('searched_sectors',0),
            requested=result.get('requested_sectors',0),replacement_sectors=[],priority=[])
        if out['searched']:
            sectors=set(result['coverage']['footprint_sectors'])
            if len(sectors)!=out['requested']:
                sectors={int(path.stem.split('_s')[-1]) for path in (BASE/'sectors').glob(sid+'_s*.json')}
            meta=[json.loads((BASE/'sectors'/f'{sid}_s{n:04d}.json').read_text()) for n in sectors]
            good=[m for m in meta if m['complete']]
            assert len(good)==out['searched']
            for m in good:
                v=m['sector']
                if int(v['sector']) in excluded:
                    assert v['provenance']=='TESScut aperture'
                    out['replacement_sectors'].append(int(v['sector']))
            review=process_target(dict(row=row,sample_path=ROOT/row['orbit_sample_path'],result_snapshot=result,
                sector_snapshots=good,signature='supplemental_aperture',processed=survey.PROCESSED))
            dump(BASE/'screen'/(sid+'.json'),review)
            triggers=review['singles']+([review['periodic']] if review['periodic'] else [])
            out['priority']=[t['event_id'] for t in triggers if t['review_priority']=='high']
            out['triggers']=len(triggers)
        records.append(out)
    write_table(BASE/'summary.csv',records)
    print(len(records),'supplemental targets,',sum(len(t['priority']) for t in records),'review events')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    if parser.parse_args().audit:
        audit()
    run()
