"""Freeze the Gaia DR4 RV-only parent. No inclination or mass cut."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from scripts.common.archive import ROOT
from scripts.search.expand_compact import read, dump
from scripts.common.pulse_search import write_csv

BATCH = 'selection4_search_20261213'
OUT = ROOT/'results'/BATCH
ARC = OUT/'archive'
SAMPLES = ROOT/'data/selection4_orbit_samples_20261213'
ASTRO = {'Orbital','OrbitalAlternative','OrbitalPoorlyConstrained','AstroSpectroSB1','AstroSpectroSB2','VIMO'}
PREVIOUS = ['compact_remaining_20261210/prior_assessed_status.csv',
            'compact_remaining_20261210/targets.csv','selection3_search_20261212/targets.csv']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inputs={}
    def load(path):
        value=read(path)
        inputs[str(path.relative_to(ROOT))]=sha(path)
        return value
    def fetch(key):
        receipt=json.loads((ARC/(key+'.json')).read_text())
        path=ARC/(key+'.csv')
        assert receipt['complete'] and sha(path)==receipt['sha256']
        rows=load(path)
        assert len(rows)==receipt['row_count']
        return rows
    assert fetch('rv_count_supp')[0]['source_count']=='0'
    previous=[load(ROOT/'results'/name) for name in PREVIOUS]
    old={r['source_id'] for batch in previous for r in batch}
    assert len(old)==sum(map(len,previous))==16669
    modes={r['source_id']:r.get('mode') or 'WD' for batch in previous for r in batch}
    astro=defaultdict(set)
    other=defaultdict(set)
    by_table={}
    groups={}
    sb1={}
    for lo,hi in [(0,10),(10,50),(50,1000)]:
        key=f'{lo}_{hi}'
        parts=json.loads((ARC/f'group_{key}.json').read_text())
        ids=set()
        for name in parts['rv']:
            for r in fetch(name):
                sid=r['source_id']
                assert sid not in sb1 and lo<=float(r['sb1_period'])<hi
                assert r['sb1_solution_type']=='SB1'
                sb1[sid]=r
                ids.add(sid)
        groups[key]=ids
        for table in ('main','supp'):
            stats=Counter()
            for name in parts[table]:
                for r in fetch(name):
                    sid,typ=r['source_id'],r['other_type']
                    assert sid in ids and typ in ASTRO|{'SB2','EclipsingBinary'}
                    (astro if typ in ASTRO else other)[sid].add(table+':'+typ)
                    stats[typ]+=1
            by_table[table+'_'+key]=dict(stats)
    assert len(groups['0_10'])==int(fetch('rv_count_p0_10')[0]['source_count'])
    def census(ids):
        rvonly=ids-astro.keys()
        return dict(sb1=len(ids),with_astrometric_orbit=len(ids)-len(rvonly),
                    rv_only=len(rvonly),prior_search=len(rvonly&old),new=len(rvonly-old),
                    new_with_photometric_solution=sum(s in other for s in rvonly-old))
    summary=dict(conditions='Same RV, stellar and quality cuts as Selection 3, 0 < P < 1000 d, G < 13. Reject any astrometric orbit for the same Gaia source across both NSS tables, without period or quality cuts on that orbit.',
        excluded_types=sorted(ASTRO),other_type_rows=by_table,
        prior_sources=len(old),prior_overlap_by_mode=dict(Counter(modes[k] for k in (set(sb1)-astro.keys())&old)),
        period_intervals={k:census(ids) for k,ids in groups.items()},counts=census(set(sb1)),inputs_sha256=inputs,
        reference='https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html')
    ledger=[];new=[]
    for sid in sorted(sb1,key=int):
        row=sb1[sid]
        status='astrometry' if sid in astro else 'prior' if sid in old else 'new'
        flags='|'.join(sorted(other.get(sid,())))
        ledger.append(dict(source_id=sid,period_days=row['sb1_period'],status=status,prior_mode=modes.get(sid,''),
                           astrometric_types='|'.join(sorted(astro.get(sid,()))),other_types=flags))
        if status=='new':
            new.append(dict(row,other_types=flags))
    assert len(new)==summary['counts']['new']
    write_csv(OUT/'parent.csv',ledger)
    write_csv(OUT/'new_sources.csv',new)
    summary['new_sources_sha256']=sha(OUT/'new_sources.csv')
    dump(OUT/'parent.json',summary)
    print(json.dumps(summary['period_intervals'],indent=2),summary['counts'],summary['prior_overlap_by_mode'])


if __name__=='__main__':
    main()
