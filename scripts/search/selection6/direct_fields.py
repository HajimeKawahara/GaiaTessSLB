"""Cache Gaia DR4 positions for the direct detector follow-up.

Use the same 180 arcsec radius and reference epoch as the first search.
The local files accompany the later simultaneous-source fits.
"""
import argparse
import time

from . import ROOT,OUT,CAT,sha,load
from . import imaging
from .census import BATCH,source
from .epoch_checks import pin
from .period_tables import locate

PLACE=OUT/'direct_fields/imaging'


def position_file(star,pins):
    sid=star['source_id']
    label=star['sample']
    _,base,_=BATCH.get(label,BATCH['main'])
    try:
        path=locate(base,label,sid)
    except FileNotFoundError:
        path=PLACE/sid/'field.csv'
    receipt=path.with_suffix('.json')
    entry=load(receipt)
    pin(pins,receipt)
    pin(pins,path,entry['sha256'])
    return path


def read(star,pins):
    path=position_file(star,pins)
    rows=list(source(path,pins))
    ids={r['source_id'] for r in rows}
    assert len(ids)==len(rows)==load(path.with_suffix('.json'))['rows']
    assert star['source_id'] in ids
    rows.sort(key=lambda r:(r['source_id']!=star['source_id'],float(r['separation_deg'])))
    assert float(rows[0]['separation_deg'])*3600<1.
    return rows


def run(tic,check,table):
    if tic:
        tests=set(tic)
        stars=[r for r in source(CAT/'census.csv.gz',{}) if r['tic_id'] in tests]
        assert len(stars)==len(tests)
        stars.sort(key=lambda r:tic.index(r['tic_id']))
    else:
        ids={v['source_id'] for v in source(CAT/table,{})}
        stars=[r for r in source(CAT/'census.csv.gz',{}) if r['source_id'] in ids]
        assert len(stars)==len(ids)
    missing=[]
    for star in stars:
        try:
            read(star,{})
        except FileNotFoundError:
            missing.append(star)
    print('Required',len(stars),'pending',len(missing),flush=True)
    if check:
        return
    imaging.FIELDS=PLACE
    for i,star in enumerate(missing,1):
        for trial in range(5):
            try:
                imaging.field(star)
                rows=read(star,{})
            except Exception as exc:
                print('Retry',i,star['tic_id'],trial,str(exc)[:180],flush=True)
                if trial==4:
                    raise
                time.sleep((trial+1)*30)
            else:
                print('Field',i,star['tic_id'],len(rows),flush=True)
                break
        time.sleep(4.)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--table',choices=['direct_targets.csv','lia_follow.csv'],default='direct_targets.csv')
    run(**vars(cli.parse_args()))
