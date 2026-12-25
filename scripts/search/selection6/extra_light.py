"""Join the signed follow-up and WD opportunity cohorts to Gaia DR4 FoV observations.

Import each source only once. Existing files for the earlier Gaia FoV
analysis are read from the pinned data product. For the rest, verify
photometry and RVS availability by DR4 ID and obtain the time series
independently of the TESS sign or the Gaia measurement values.
"""
import argparse
from collections import Counter,defaultdict
from unittest.mock import patch

from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import pulse_panel,wd_panel,flags,gaia_light as light
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'extra_light'
AREA=STORE/'bundles'


def list_all(pins):
    signed,clocks=pulse_panel.inputs(pins,False)
    stars,wd=wd_panel.inputs(pins)
    roster={s['source_id']:s for s in signed+stars}
    old={q['source_id']:q for q in light.requested(pins)}
    for sid,q in roster.items():
        q.update(pulse=sid in clocks,wd=sid in wd,earlier=sid in old)
        assert sid in clocks or sid in wd
    return roster,old


def requested(pins,fetch=False):
    roster,old=list_all(pins)
    ids=[sid for sid in roster if sid not in old]
    f=STORE/'flags.csv'
    if fetch:
        AREA.mkdir(exist_ok=True,parents=True)
    elif not f.exists() or not f.with_suffix('.json').exists():
        raise FileNotFoundError(f)
    with patch.multiple(flags,QUERY=light.QUERY,FOLDER=STORE):
        rows=flags.collect(('flags',ids))
    pin(pins,f)
    pin(pins,f.with_suffix('.json'))
    extra={r['source_id']:r for r in rows}
    assert len(extra)==len(ids)
    for sid,q in roster.items():
        if sid in old:
            v=old[sid]
            assert q['tic_id']==v['tic_id']
        else:
            v=extra[sid]
            assert v['has_epoch_rv'].lower()==q['epoch_rv_flag'].lower()
        assert q['non_single_star']==v['non_single_star']
        for key in ('has_epoch_photometry','has_epoch_rvs','has_rvs'):
            if key=='has_epoch_photometry':
                assert v[key].lower() in ('false','true')
            else:
                assert v[key].isdigit()
            q[key]=v[key]
    return roster


def acquire(options):
    stars=requested({},True)
    extra=[r for r in stars.values() if not r['earlier']]
    print('Count',len(stars),'new',len(extra),'flags',
          Counter((q['has_epoch_photometry'],q['has_epoch_rvs']) for q in extra),flush=True)
    print('Signed',[(v['tic_id'],v['has_epoch_rvs'],v['earlier']) for v in stars.values() if v['pulse']],flush=True)
    if options.fetch:
        with patch.multiple(light,STORE=STORE,AREA=AREA,requested=lambda *_:extra):
            light.acquire(True,options.limit,12,4)


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    stars=requested(pins)
    old={sid for sid,s in stars.items() if s['earlier']}
    need={sid for sid,q in stars.items() if q['has_epoch_photometry'].lower()=='true' and sid not in old}
    with patch.multiple(light,STORE=STORE,AREA=AREA):
        received={sid:(raw,file) for sid,raw,file in light.bundles(pins)}
    assert received.keys()<=need and (preview or received.keys()==need)
    existing=defaultdict(list)
    imported={}
    if not preview:
        for r in source(CAT/'gaia_light_samples.csv.gz',pins):
            if r['source_id'] in old:
                for key in ['source_outlier','use','strict']:
                    assert r[key] in ('True','False')
                    r[key]=r[key]=='True'
                existing[r['source_id']].append(r)
        imported={r['source_id']:r for r in source(CAT/'gaia_light_targets.csv.gz',pins) if r['source_id'] in old}
    else:
        for sid,raw,file in light.bundles(pins):
            if sid not in old:
                continue
            existing[sid]=light.samples(sid,stars[sid]['tic_id'],raw)
            imported[sid]=dict(bundle=file,transits=len(raw))
    assert imported.keys()==old or preview
    output=(OUT/'smoke' if smoke else OUT)/'extra_light'
    output.mkdir(exist_ok=True,parents=True)
    targets=[]
    samples=[]
    for sid,q in stars.items():
        tic=q['tic_id']
        if sid in old:
            if sid not in imported:
                assert preview
                continue
            r=imported[sid]
            n,bundle=int(r['transits']),r['bundle']
            pts=existing[sid]
        else:
            if sid in need and sid not in received:
                assert preview
                continue
            raw,bundle=received.get(sid,([],''))
            n=len(raw)
            pts=light.samples(sid,tic,raw)
        assert bool(n)==(q['has_epoch_photometry'].lower()=='true')
        assert all(r['tic_id']==tic and r['source_id']==sid for r in pts)
        info={k:q[k] for k in ('source_id','tic_id','new_source','no_nss_solution','has_epoch_photometry',
                                 'has_epoch_rvs','has_rvs','pulse','wd','earlier')}
        info.update(bundle=bundle,transits=n,samples=len(pts))
        for b in light.BANDS:
            for mask in ('use','strict'):
                key=b+'_'+mask
                info[key]=sum(r['band']==b and r[mask] for r in pts)
                if sid in old and not preview:
                    assert int(imported[sid][key])==info[key]
        targets.append(info)
        samples.extend(pts)
    assert targets and samples
    files={}
    for key,data in [('targets',targets),('samples',samples)]:
        p=(output if smoke else CAT)/('extra_light_'+key+'.csv.gz')
        write(p,clean(data))
        files[p.name]=sha(p)
    summary=dict(stars=len(targets),samples=len(samples),transits=sum(q['transits'] for q in targets),
                 earlier=sum(q['earlier'] for q in targets),extra=len(received),
                 missing=len(stars)-len(targets))
    dump(output/'checks.json',dict(summary=summary,inputs=pins,files=files))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--flags-only',action='store_true')
    group.add_argument('--fetch',action='store_true')
    group.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--preview',action='store_true')
    options=cli.parse_args()
    if options.flags_only or options.fetch:
        acquire(options)
    else:
        run(options.smoke,options.preview)
