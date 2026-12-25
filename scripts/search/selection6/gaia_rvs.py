"""Cache individual DR4 transit spectra for tests at external pulse periods.

An epoch spectrum is not a velocity measurement. In particular, flag 1 in
all_source_flags.has_epoch_rvs denotes faint spectra for which the pipeline
did not measure a radial velocity. We compare only coadded line information.
"""
import argparse
from datetime import datetime,timezone
import time

from astropy.table import Table
import numpy as np

from scripts.common.archive import http
from . import CAT,OUT,ROOT,sha,dump,load
from .epoch_checks import pin
from .census import source

ENDPOINT='https://gea.esac.esa.int/data-server/data'
DEST=OUT/'gaia_rvs'/'bundles'
PANEL=('193869596','382302753','63082902','232617745','274625582','425703690',
       '255546835','440909981','408388950','337181672','7415956','176040805',
       '52869343','272090787','382044802','47641816','332914134')
WAVE=846.+.025*np.arange(961)


def panel(pins,preview=False):
    # Begin with the 17 named cases, then include every direct positive
    # crossing z=3 in both image fits. No filter on Gaia timing or RVS K.
    area=OUT/'smoke/follow_review' if preview else CAT
    extra={r['source_id'] for r in source(area/'follow_review.csv.gz',pins)
           if r['stage']=='direct' and r['sign']=='1' and r['joint3']=='True'}
    chosen=[v for v in source(CAT/'census.csv.gz',pins)
            if v['tic_id'] in PANEL or v['source_id'] in extra]
    lookup={v['tic_id']:v for v in chosen if v['tic_id'] in PANEL}
    assert len(lookup)==sum(v['tic_id'] in PANEL for v in chosen)
    assert set(PANEL)==lookup.keys() and extra<={v['source_id'] for v in chosen}
    chosen.sort(key=lambda q:PANEL.index(q['tic_id']) if q['tic_id'] in PANEL else len(PANEL))
    cols={q['source_id']:q for q in source(OUT/'gaia_light'/'flags.csv',pins)}
    for s in chosen:
        row=cols[s['source_id']]
        assert row['non_single_star']==s['non_single_star']
        yield dict(s,has_epoch_rvs=int(row['has_epoch_rvs']))


def parameters(ids):
    assert len(set(ids))==len(ids) and 0<len(ids)<=10
    return dict(ID=','.join(ids),RELEASE='Gaia DR4',RETRIEVAL_TYPE='EPOCH_SPECTRUM_RVS',
                LINKING_PARAMETER='SOURCE_ID',FORMAT='VOTABLE',DATA_STRUCTURE='DATAMODEL_GAIA')


def read(p,ids):
    t=Table.read(p,format='votable')
    assert len(t)>0 and len(t)==len(set(zip(t['source_id'],t['transit_id'],strict=True)))
    assert set(map(str,t['source_id']))==set(ids)
    assert all(k in t.colnames for k in ('obs_time_rv','is_contaminated','combined_ccds','deblended_ccds'))
    for name in ('flux','flux_error'):
        # A VOTable variable-length array is read as a 1D object column.
        assert all(len(row)==len(WAVE) for row in t[name])
        t.replace_column(name,np.ma.vstack([np.ma.asarray(row,float) for row in t[name]]))
    return t


def bundles(pins):
    seen=set()
    for req in sorted(DEST.glob('*.request.json')):
        r=load(req)
        if not r.get('complete'):
            # Re-verify the initial VOTable, whose variable-length array
            # descriptor prevented accepting a dimension in the first check.
            p=req.with_suffix('').with_suffix('.vot')
            legacy=p.with_suffix('.verified.json')
            if not (r['response']['http_status']=='200' and r['response']['curl_exit']==0
                    and p.exists() and legacy.exists()):
                continue
            pin(pins,legacy)
            r=dict(r,**load(legacy))
        ids=r['parameters']['ID'].split(',')
        assert seen.isdisjoint(ids) and parameters(ids)==r['parameters']
        assert r['response']['http_status']=='200' and r['response']['curl_exit']==0
        assert r['response']['url']==ENDPOINT
        seen.update(ids)
        p=ROOT/r['path']
        assert req==p.with_suffix('.request.json') and p.parent==DEST
        pin(pins,req)
        pin(pins,p,r['sha256'])
        t=read(p,ids)
        assert len(t)==r['rows']
        for sid in ids:
            yield sid,t[t['source_id']==int(sid)]


def fetch(ids):
    form=parameters(ids)
    when=datetime.now(timezone.utc)
    p=DEST/(when.strftime('%Y%m%dT%H%M%S%f')+'.vot')
    response=http(ENDPOINT,p,form=form,max_time=730)
    r=dict(time_utc=when.isoformat(),parameters=form,response=response,method='POST',
           complete=False,duration_s=(datetime.now(timezone.utc)-when).total_seconds())
    try:
        if response['http_status']=='200' and response['curl_exit']==0:
            t=read(p,ids)
            r.update(complete=True,path=str(p.relative_to(ROOT)),rows=len(t),sha256=sha(p))
            print('Columns',t.colnames,flush=True)
    finally:
        dump(p.with_suffix('.request.json'),r)
        print('Spectra',len(ids),r.get('rows'),r['duration_s'],response['http_status'],flush=True)
    if not r['complete']:
        raise RuntimeError('failed RVS bundle')


def reverify():
    for req in sorted(DEST.glob('*.request.json')):
        r=load(req)
        p=req.with_suffix('').with_suffix('.vot')
        receipt=p.with_suffix('.verified.json')
        if (r['complete'] or not p.exists() or receipt.exists() or
                r['response']['http_status']!='200' or r['response']['curl_exit']):
            continue
        ids=r['parameters']['ID'].split(',')
        assert r['parameters']==parameters(ids)
        t=read(p,ids)
        dump(receipt,dict(path=str(p.relative_to(ROOT)),sha256=sha(p),rows=len(t)))


def acquire(download=False,limit=None,verify=False,preview=False):
    assert not (download and preview)
    if verify:
        reverify()
    got=dict(bundles({}))
    sel=list(panel({},preview))
    assert got.keys()<={q['source_id'] for q in sel if q['has_epoch_rvs']}
    for q in sel:
        print(q['tic_id'],q['has_epoch_rvs'],len(got.get(q['source_id'],[])),flush=True)
    missing=[v['source_id'] for v in sel if v['has_epoch_rvs'] and v['source_id'] not in got]
    print('Remaining',len(missing),flush=True)
    if download:
        for i in range(0,len(missing[:limit]),5):
            if i:
                time.sleep(20.)
            fetch(missing[:limit][i:i+5])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--limit',type=int)
    acquire(**vars(cli.parse_args()))
