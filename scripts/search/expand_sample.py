"""Select all new candidates from one uncapped, same-criteria Gaia query."""
import csv
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from scripts.common.archive import ROOT,RAW,tap
from scripts.search.fetch_gaia import QUERY
from scripts.search.rank_candidates import rank_rows
from scripts.common.pulse_search import write_csv

OUT=ROOT/'results/full_sample'
OUT.mkdir(parents=True,exist_ok=True)


def fetch_main():
    id_query='SELECT n.source_id '+QUERY[QUERY.index('FROM '):]
    id_query=id_query.replace('LEFT OUTER JOIN gaiadr4.ap_xp AS x ON n.source_id = x.source_id\n','').replace('ORDER BY g.phot_g_mean_mag ASC','ORDER BY n.source_id ASC').format(table='nss_two_body_orbit')
    ids=[r['source_id'] for r in tap('full_main_ids',id_query,maxrec=50000)]
    assert len(ids)==len(set(ids))==20766
    path=RAW/'full_main_assembled.csv'
    if path.exists():
        rows=list(csv.DictReader(path.open()))
        assert len(rows)==len(ids) and {r['source_id'] for r in rows}==set(ids)
        return rows
    known={};sources=[]
    for name in ['pilot_main','full_main_top1000_g93_95']:
        source=RAW/(name+'.csv')
        if not source.exists():continue
        sources.append(str(source.relative_to(ROOT)))
        for row in csv.DictReader(source.open()):
            if row['source_id'] not in ids:continue
            if row['source_id'] in known:
                for key in ['period','inclination','mass_flame']:assert known[row['source_id']][key]==row[key]
            known[row['source_id']]=row
    missing=[sid for sid in ids if sid not in known]
    chunks=[missing[i:i+500] for i in range(0,len(missing),500)]
    def retrieve(item):
        i,chunk=item;name=f'full_main_ids_part_{i:03d}'
        query=QUERY.replace('SELECT TOP 2000','SELECT').replace('ORDER BY g.phot_g_mean_mag ASC','AND n.source_id IN ('+','.join(chunk)+')').format(table='nss_two_body_orbit')
        rows=tap(name,query,maxrec=50000)
        assert len(rows)==len(chunk) and {r['source_id'] for r in rows}==set(chunk)
        return name,rows
    print('Reuse',len(known),'Gaia rows; retrieving',len(missing),'in',len(chunks),'ID chunks',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs=[pool.submit(retrieve,item) for item in enumerate(chunks)]
        for count,future in enumerate(as_completed(jobs),1):
            name,rows=future.result();sources.append('data/raw/'+name+'.csv')
            known.update({r['source_id']:r for r in rows})
            print('PARAMETERS',count,'/',len(chunks),'total',len(known),flush=True)
    assert set(known)==set(ids)
    rows=[known[sid] for sid in ids];write_csv(path,rows)
    record={'complete':True,'rows':len(rows),'query_id_list':'full_main_ids','source_files':sources,
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'note':'Same selection as the aborted one-step full_main query; full ID set plus indexed parameter lookups.'}
    (RAW/'full_main_assembled.request.json').write_text(json.dumps(record,indent=2)+'\n')
    return rows


def main():
    query=QUERY.replace('SELECT TOP 2000','SELECT').format(table='nss_two_body_orbit')
    main_rows=fetch_main()
    supp_rows=list(csv.DictReader((RAW/'pilot_supp.csv').open()))
    assert len(main_rows)==20766 and len(supp_rows)==437
    prior={r['source_id'] for r in csv.DictReader((ROOT/'results/all250_status.csv').open())}
    assert len(prior)==250
    rows={}
    for catalogue,group in [('main',main_rows),('supp',supp_rows)]:
        for row in group:
            if row['source_id'] not in rows:rows[row['source_id']]={**row,'catalogue':catalogue}
    ranked,skipped=rank_rows(list(rows.values()),keep_cached=True)
    control=json.loads((RAW/'control_orbit.json').read_text())['source_id']
    new=[r for r in ranked if r['source_id'] not in prior and r['source_id']!=str(control)]
    target_path=OUT/'targets.csv'
    if target_path.exists():
        old=list(csv.DictReader(target_path.open()));assert [r['source_id'] for r in old]==[r['source_id'] for r in new]
    write_csv(OUT/'ranked_candidates.csv',ranked);write_csv(target_path,new)
    info={'retrieval_date':'2026-12-06','query_name':'full_main_ids plus indexed lookups','anonymous_tap_output_limit':50000,
        'main_rows':len(main_rows),'supplementary_rows':len(supp_rows),'unique_sources':len(rows),
        'ranked_candidates':len(ranked),'previously_assessed_targets':len(prior),
        'previously_assessed_still_in_ranking':sum(r['source_id'] in prior for r in ranked),
        'new_targets':len(new),'selection':'Same orbital, stellar, dark-companion mass and positive sampled-transit cuts as the pilot; no TOP cap or target-count truncation.',
        'ranking_rejections':skipped,'raw_source_files':['data/raw/full_main_assembled.csv','data/raw/pilot_supp.csv']}
    (OUT/'selection.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:v for k,v in info.items() if k!='ranking_rejections'},indent=2),flush=True)
    print('Rejected covariance/draws',len(skipped),flush=True)

if __name__=='__main__':main()
