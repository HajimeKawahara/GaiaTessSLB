"""Resolve non-orbital DR4 entries among systems absent from the six orbit tables."""
from collections import Counter,defaultdict
import csv
import io
import time

from astropy.table import Table
import numpy as np
import requests

from . import OUT,dump,load,sha
from .fetch import TAP
from scripts.search.selection3_review import write_table

QUERY="""SELECT u.source_id,
n.solution_type AS trend,v.solution_type AS vim,m.number_of_pairs,
a.source_id_secondary AS paired_with,b.source_id_secondary AS paired_with_supp,
c.source_id AS secondary_of,d.source_id AS secondary_of_supp
FROM tap_upload.sel AS u
LEFT OUTER JOIN gaiadr4.nss_non_linear_spectro AS n ON u.source_id=n.source_id
LEFT OUTER JOIN gaiadr4.nss_vim_fl AS v ON u.source_id=v.source_id
LEFT OUTER JOIN gaiadr4.nss_multiplicity AS m ON u.source_id=m.source_id
LEFT OUTER JOIN gaiadr4.nss_resolved_pair AS a ON u.source_id=a.source_id
LEFT OUTER JOIN gaiadr4.nss_resolved_pair_supp AS b ON u.source_id=b.source_id
LEFT OUTER JOIN gaiadr4.nss_resolved_pair AS c ON u.source_id=c.source_id_secondary
LEFT OUTER JOIN gaiadr4.nss_resolved_pair_supp AS d ON u.source_id=d.source_id_secondary"""


def run():
    with (OUT/'targets.csv').open() as f:
        missing={r['source_id'] for r in csv.DictReader(f) if r['nss_class']=='none'}
    with (OUT/'flags.csv').open() as f:
        flags={r['source_id']:int(r['non_single_star']) for r in csv.DictReader(f)}
    assert len(missing)==load(OUT/'selection.json')['selection']['nss']['none']
    stream=io.BytesIO()
    Table({'source_id':np.asarray(sorted(missing,key=int),dtype=np.int64)}).write(
        stream,format='votable',tabledata_format='tabledata')
    for attempt in range(3):
        try:
            res=requests.post(TAP,data=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=QUERY,
                    UPLOAD='sel,param:sel',MAXREC=30000),files={'sel':('sel.xml',stream.getvalue(),
                    'application/x-votable+xml')},timeout=(20,360))
            res.raise_for_status()
            break
        except requests.RequestException as exc:
            print(repr(exc),flush=True)
            if attempt==2:
                raise
            time.sleep(15)
    grouped=defaultdict(list)
    for row in csv.DictReader(io.StringIO(res.content.decode('utf-8-sig'))):
        assert None not in row and None not in row.values()
        grouped[row['source_id']].append(row)
    assert missing==set(grouped) and sum(map(len,grouped.values()))<30000
    raw=OUT/'flags/other_tables.csv'
    raw.write_bytes(res.content)
    rows=[]
    for sid in sorted(missing,key=int):
        others={k:'|'.join(sorted({r[k] for r in grouped[sid] if r[k]}))
                for k in grouped[sid][0] if k!='source_id'}
        rows.append(dict(source_id=sid,non_single_star=flags[sid],**others,extra_entry=any(others.values()),
                         quiet=(not flags[sid] and not any(others.values()))))
    write_table(OUT/'other_nss.csv',rows)
    summary=dict(total=len(rows),by_flag=Counter(str(r['non_single_star']) for r in rows),
            any_extra=sum(r['extra_entry'] for r in rows),no_entries_and_zero_flag=sum(r['quiet'] for r in rows),
            fields={k:sum(bool(r[k]) for r in rows) for k in others},
            query=QUERY,tap_sha256=sha(raw),output_sha256=sha(OUT/'other_nss.csv'))
    dump(OUT/'other_nss.json',summary)
    print({k:v for k,v in summary.items() if k!='query'})


if __name__=='__main__':
    run()
