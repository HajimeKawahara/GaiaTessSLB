"""Gaia DR4 SB1 parent and all other two-body solutions at the same source."""
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json

OUT = Path(__file__).resolve().parents[2]/'results/selection4_search_20261213'
os.environ['GAIA_SELECTION3_OUTPUT'] = str(OUT/'archive')
from scripts.search import selection3_edgeon_fetch as a

cols=', '.join([k for k in a.COLUMNS if not k.startswith('a.')]+['g.ref_epoch'])


def query(name,select,lo,hi,join='',extra='',s='main',count=False):
    sql=(f"SELECT {select} FROM gaiadr4.{a.TABLES[s]} AS n "
         "JOIN gaiadr4.gaia_source AS g ON n.source_id=g.source_id "
         f"JOIN gaiadr4.ap_xp AS x ON n.source_id=x.source_id {join} WHERE "
         +a.BASE.format(lo=lo,hi=hi)+extra)
    result=a.query_record(name,sql,dict(source=s,period_lower=lo,period_upper=hi),is_count=count)
    if not result.get('complete'):
        print(result.get('error','error')[:200])
    return result


def part(kind,lo,hi,depth=0):
    name=f'{kind}_p{lo}_{hi}'
    if kind=='rv':
        sel,join,extra=cols,'',''
    else:
        sel='n.source_id, a.solution_type AS other_type, a.inclination AS other_inclination'
        join=f'JOIN gaiadr4.{a.TABLES[kind]} AS a ON n.source_id=a.source_id'
        extra=" AND a.solution_type<>'SB1'"
    path=a.OUT/(name+'.json')
    prev=json.loads(path.read_text()) if path.exists() else {}
    if prev.get('phase') in ('ERROR','ABORTED') or 'MAXREC' in prev.get('error',''):
        r=prev
    else:
        r=query(name,sel,lo,hi,join,extra)
    if r.get('complete'):
        return [name]
    if r.get('phase')=='ABORTED' or 'MAXREC' in r.get('error',''):
        mid={(50,1000):150,(0,10):4,(10,50):22,(150,1000):380}.get((lo,hi),(lo+hi)/2)
        if depth<5:
            return part(kind,lo,mid,depth+1)+part(kind,mid,hi,depth+1)
    raise RuntimeError(name+' requires retry')

def main():
    checks=[query('rv_count_supp','COUNT(*) AS source_count',0,1000,s='supp',count=True),
            query('rv_count_p0_10','COUNT(*) AS source_count',0,10,count=True)]
    assert checks[0]['count']==0
    errors=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={(lo,hi,kind):pool.submit(part,kind,lo,hi)
               for lo,hi in [(10,50),(50,1000),(0,10)] for kind in ('main','supp','rv')}
        for lo,hi in [(10,50),(50,1000),(0,10)]:
            try:
                parts={k:tasks[lo,hi,k].result() for k in ('main','supp','rv')}
                if lo==0:
                    assert sum(json.loads((a.OUT/(name+'.json')).read_text())['row_count'] for name in parts['rv'])==checks[1]['count']
                (a.OUT/f'group_{lo}_{hi}.json').write_text(json.dumps(parts,indent=2)+'\n')
                print('READY',lo,hi,parts,flush=True)
            except Exception as exc:
                errors.append((lo,hi,repr(exc)))
    if errors:raise RuntimeError(errors)

if __name__=='__main__':
    main()
