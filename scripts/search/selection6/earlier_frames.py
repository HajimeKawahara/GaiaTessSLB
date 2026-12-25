"""Acquire and check original MAST long-cadence pixels at earlier rising events.

The panel and clock selections precede inspection of the frames. Retain
only the exact target identifier, section and time label of the matching
light curve. A non-detection can also reflect a truncated pixel footprint.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import io
import re
from unittest.mock import patch

import numpy as np
import requests
from astropy.io import fits

from . import CAT,OUT,ROOT,sha,dump
from . import kepler_raw as raw,kepler_light as kl
from .catalog import write
from .census import source
from .epoch_checks import pin


def selected(q):
    reasons=set(q['selection'].split())
    return q['sign']=='1' and (q['reference']=='True' or q['kind']=='single' or
                              bool({'strict','transfer','direct','shape'}&reasons))


def panels(pins):
    chosen={r['test_id']:r for r in source(CAT/'earlier_panel.csv',pins) if selected(r)}
    assert len(chosen)==115
    return chosen


def address(q):
    root,part,idx=q['mission'],q['part'],q['file']
    number=q['number'].zfill(9)
    assert idx.endswith('_llc.fits') and number in idx
    key=idx[:-9]+'_lpd-targ.fits.gz'
    if root=='Kepler':
        assert part=='all' and key.startswith('kplr'+number+'-')
        return 'kepler/target_pixel_files/'+number[:4]+'/'+number+'/',key
    assert root=='K2' and key.startswith('ktwo'+number+'-')
    return 'k2/target_pixel_files/c'+part+'/'+number[:4]+'00000/'+number[4:6]+'000/',key


def jobs(pins):
    clocks=panels(pins)
    groups=defaultdict(list)
    for v in source(CAT/'earlier_epochs.csv.gz',pins):
        name=v['test_id']
        if name not in clocks:
            continue
        # A single-event match alone has no observed repetition.
        if clocks[name]['kind']=='single' and int(v['cycle'])!=0:
            continue
        assert v['source_id']==clocks[name]['source_id']
        groups[v['source_id'],v['sector']].append(v)
    files={(r['source_id'],r['section']):r for r in source(CAT/'kepler_files.csv.gz',pins)
           if r['status']=='usable'}
    assert groups.keys()<=files.keys()
    def key(k):
        q=files[k]
        return (q['number'] not in ('7190639','9268283','212687542','3835482'),
                q['mission']!='K2',q['no_nss_solution']!='True',int(q['number']),int(q['section']))
    for k in sorted(groups,key=key):
        yield files[k],groups[k]


def product(data,q):
    with fits.open(io.BytesIO(gzip.decompress(data)),memmap=False) as d:
        h=d[0].header
        assert h['KEPLERID']==int(q['number'])
        assert h['OBSMODE'].lower().strip()=='long cadence'
        head=d[1].header
        assert head['TIMESYS'].upper().strip()=='TDB' and head['BJDREFI']==2454833
        assert {'FLUX','TIME','QUALITY','CADENCENO','FLUX_ERR'}<=set(d[1].columns.names)
        assert d[2].data.shape==d[1].data['FLUX'].shape[1:]


def listed(entries,key):
    return re.search(r'href="'+re.escape(key)+'"',entries) is not None


def fetch(limit,check):
    tasks=list(jobs({}))
    print('Tasks',len(tasks),'stars',len({v[0]['source_id'] for v in tasks}),
          'epochs',sum(len(g) for q,g in tasks),flush=True)
    stats=Counter()
    with requests.Session() as session,patch.object(raw,'product',product):
        for i,(q,epochs) in enumerate(tasks[:limit],1):
            directory,key=address(q)
            if check:
                uri=raw.DEST/directory/key
                stats['cached' if uri.with_suffix(uri.suffix+'.json').is_file() else 'pending']+=1
                continue
            try:
                listing,status=raw.read(directory,session)
                if status==200 and listed(listing.read_text(errors='replace'),key):
                    path,status=raw.read(directory+key,session,q)
                    assert status==200 and path.is_file()
                    stats['fetched']+=1
                else:
                    stats['unlisted']+=1
                print('Pixels',i,q['number'],q['section'],stats['fetched'],flush=True)
            except RuntimeError as exc:
                print('Pending',q['number'],q['section'],str(exc)[:160],flush=True)
                stats['pending']+=1
                if stats['pending']>=4:
                    break
    print('Products',dict(stats),flush=True)
    if not check and stats['pending']:
        raise SystemExit(1)


def join(pins,preview):
    for r,epochs in jobs(pins):
        directory,key=address(r)
        listing,status=raw.record(directory,pins,preview)
        if listing is None:
            continue
        path=None
        if status==200 and listed(listing.read_text(errors='replace'),key):
            path,status=raw.record(directory+key,pins,preview)
            if path is None:
                continue
            assert status==200
        yield r,epochs,path


def run(smoke,preview):
    assert smoke or not preview
    root=kl.archive('earlier_frames',smoke)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    result=[]
    epochs=[]
    for q,group,path in join(pins,preview):
        sid,s=q['source_id'],q['section']
        info={k:q[k] for k in ('source_id','tic_id','number','mission','section','part','reference','file')}
        info.update(anchors=len(group),status='listed' if path else 'unlisted')
        if path is not None:
            light=OUT/'kepler_light/series'/(sid+'.npz')
            pin(pins,light)
            data=kl.read(light,{int(s):q},True)[int(s)]
            with fits.open(path,memmap=False) as hdus:
                h=hdus[0].header
                assert h['KEPLERID']==int(q['number'])
                d=hdus[1].data
                j=np.searchsorted(d['CADENCENO'],data['cadence'])
                assert len(j)==int(q['retained']) and np.array_equal(d['CADENCENO'][j],data['cadence'])
                head=hdus[1].header
                t=d['TIME'][j]+(head['BJDREFI']-2457000)+head['BJDREFF']
                delta=np.abs(data['time']-t)
                assert np.max(delta)<1.e-5
                mask=hdus[2].data
                info.update(filename=str(path.relative_to(ROOT)),sha256=pins[str(path.relative_to(ROOT))],
                            samples=len(j),seconds=float(np.max(delta)*86400),width=mask.shape[1],height=mask.shape[0],
                            optimal=int(((mask&2)>0).sum()),collected=int(((mask&1)>0).sum()),
                            clean=int((d['QUALITY'][j]==0).sum()),channel=int(h['CHANNEL']))
        result.append(info)
        epochs+=group
    files={}
    for name,records in [('earlier_frames.csv',result),('earlier_anchors.csv.gz',epochs)]:
        file=(root if smoke else CAT)/name
        write(file,records)
        files[name]=sha(file)
    stats=dict(stars=len({x['source_id'] for x in result}),epochs=len(epochs),
               frames=len(result),tests=len({x['test_id'] for x in epochs}),
               measured=sum(q['status']=='listed' for q in result),samples=sum(q.get('samples',0) for q in result))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    for name in ('check','fetch','smoke'):
        mode.add_argument('--'+name,action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--preview',action='store_true')
    o=cli.parse_args()
    if o.fetch or o.check:
        fetch(o.limit,o.check)
    else:
        run(o.smoke,o.preview)
