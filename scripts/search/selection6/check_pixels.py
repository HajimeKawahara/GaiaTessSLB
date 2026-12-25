"""Verify earlier image coverage, pixel contrasts and stacks independently."""
from collections import Counter,defaultdict
import math

import numpy as np

from . import ROOT,OUT,CAT,sha
from .validate import rows,table,yes,close
from .rechecks import by_columns
from .check_earlier import base


def token(v):
    return v['test_id'],v['cycle']


def frames(preview=False):
    path=base('earlier_frames',preview)
    panel={q['test_id']:q for q in rows(CAT/'earlier_panel.csv')
           if q['sign']=='1' and (yes(q['reference']) or q['kind']=='single' or
           set(q['selection'].split())&{'direct','shape','transfer','strict'})}
    assert len(panel)==115
    expect={token(v):v for v in rows(CAT/'earlier_epochs.csv.gz')
            if v['test_id'] in panel and (v['kind']!='single' or int(v['cycle'])==0)}
    stars=by_columns(path/'earlier_frames.csv','source_id section')
    available={}
    for r in rows(CAT/'kepler_files.csv.gz'):
        if r['status']=='usable':
            available[r['source_id'],r['section']]=r
    anchors=by_columns(path/'earlier_anchors.csv.gz','test_id cycle')
    assert len(expect)==1054
    assert anchors.keys()<=expect.keys() if preview else anchors.keys()==expect.keys()
    counts=Counter()
    for key,v in anchors.items():
        assert v==expect[key]
        q=panel[key[0]]
        assert q['source_id']==v['source_id'] and q['number']==v['number']
        close(float(q['center_btjd'])+int(v['cycle'])*float(q['period_days']),v['center_btjd'])
        counts[v['source_id'],v['sector']]+=1
    assert counts.keys()==stars.keys()
    totals=Counter()
    for k,v in stars.items():
        assert counts[k]==int(v['anchors'])
        q=available[k]
        assert all(v[n]==q[n] for n in ('file','number','mission','source_id','tic_id','reference'))
        totals[v['status']]+=1
        if v['status']=='unlisted':
            assert not v['filename']
            continue
        assert v['status']=='listed' and q['file'].endswith('_llc.fits')
        assert v['filename'].endswith('/'+q['file'][:-9]+'_lpd-targ.fits.gz')
        assert sha(ROOT/v['filename'])==v['sha256']
        assert 0<=float(v['seconds'])<.864 and int(v['samples'])==int(q['retained'])
        assert int(v['clean'])<=int(q['retained']) and int(v['channel'])==int(q['channel'])
        assert 0<int(v['optimal'])<=int(v['collected'])<=int(v['width'])*int(v['height'])
        totals['samples']+=int(v['samples'])
    n=len({s for s,k in stars})
    assert preview or (n==56 and len(stars)==249 and {k for k,j in anchors}==panel.keys())
    return dict(stars=n,sections=len(stars),epochs=len(anchors),clocks=len({k for k,j in anchors}),**totals)


def image(data,v):
    mask,median,profile,diff,bias,error,scatter=data
    assert mask.shape==median.shape and np.isin(mask,[0.,1.]).all()
    keep=np.isfinite(median)
    assert keep.sum()==int(v['pixels']) and (mask>0).sum()==int(v['optimal'])
    assert np.all((mask==0)|keep)
    assert np.isfinite(data[1:,keep]).all() and np.isnan(data[1:,~keep]).all()
    assert np.all(scatter[keep]>=error[keep]) and (error[keep]>0).all()
    light=median[mask>0]
    close(np.sum(light),v['scale'])
    expected=np.zeros_like(mask)
    expected[mask>0]=np.maximum(0.,light)/np.maximum(light,0.).sum()
    assert np.allclose(profile[keep],expected[keep],rtol=1.e-11,atol=1.e-14)
    y,x=np.indices(mask.shape)
    xc,yc=np.sum(expected*x),np.sum(expected*y)
    close(xc,v['xc'])
    close(yc,v['yc'])
    kernels=dict(profile=expected/np.sum(expected**2),sum=mask,halo=1.-mask,
                 mx=mask*(x-xc),my=mask*(y-yc))
    comparisons=int(v['comparisons'])
    assert 20<=comparisons<=125 and .85<=float(v['coverage'])<=1.15 and .05<=float(v['efficiency'])<=1.000001
    for k,g in kernels.items():
        def get(suffix):
            return float(v[k+'_'+suffix])
        err=np.sqrt(np.sum((g[keep]*error[keep])**2))
        if err<=0:
            assert not v[k+'_ppm']
            continue
        raw=np.sum(g[keep]*diff[keep])
        close(raw,get('raw'))
        close(err,get('formal'))
        close(max(err,get('scatter')),get('error'))
        close(raw-get('offset'),get('ppm'))
        close(get('ppm')/get('error'),get('z'))
        close((1.+get('ge'))/(1.+comparisons),get('tail'))
    if v['radius']:
        close(math.hypot(float(v['mx_z']),float(v['my_z'])),v['radius'])
        close((1+int(v['location_ge']))/(1+comparisons),v['location_tail'])
        if float(v['sum_z'])>=3:
            close(float(v['mx_ppm'])/float(v['sum_ppm']),v['dx'])
            close(float(v['my_ppm'])/float(v['sum_ppm']),v['dy'])
            close(math.hypot(float(v['dx']),float(v['dy'])),v['delta'])


def difference(preview=False):
    where=base('earlier_difference',preview)
    loc=base('earlier_frames',preview)
    anchors=by_columns(loc/'earlier_anchors.csv.gz','test_id cycle')
    dips={token(v):v for v in rows(CAT/'earlier_local.csv.gz') if v['mode']=='pdc' and token(v) in anchors}
    tests=table(where/'earlier_differences.csv','test_id')
    visits=by_columns(where/'earlier_contrasts.csv.gz','test_id cycle')
    assert anchors.keys()==visits.keys()==dips.keys()
    grouped=defaultdict(list)
    seen=set()
    with np.load((OUT/'smoke' if preview else OUT)/'earlier_difference/pixels.npz') as cache:
        for k,r in visits.items():
            a=anchors[k]
            assert all(r[j]==a[j] for j in ('number','sector','original','source_id','mission','center_btjd'))
            assert r['masked']==dips[k]['masked']
            grouped[k[0]].append(r)
            if r['status']!='measured':
                assert not r['image'] and r['status'] in ('pixels','sampling','controls','unlisted')
                continue
            assert r['image'] not in seen
            seen.add(r['image'])
            image(cache[r['image']],r)
        assert seen==set(cache.files)
    assert grouped.keys()==tests.keys()
    for k,q in tests.items():
        all_rows=grouped[k]
        use=[r for r in all_rows if r['status']=='measured']
        assert int(q['masked'])==sum(yes(r['masked']) for r in all_rows)
        assert int(q['epochs'])==len(all_rows) and int(q['measured'])==len(use)
        assert len({r['sector'] for r in use})==int(q['sectors'])
        assert int(q['shifts'])==sum(float(r['location_tail'] or '1')<=.01 for r in use)
        for method in ['profile','sum','halo']:
            prefix=method+'_'
            pairs=[r for r in use if r[prefix+'ppm']]
            if not pairs:
                assert not q[prefix+'ppm']
                continue
            def estimate(sub):
                d=math.fsum(1/float(r[prefix+'error'])**2 for r in sub)
                u=math.fsum(float(r[prefix+'ppm'])/float(r[prefix+'error'])**2 for r in sub)
                return u/d,1/math.sqrt(d),u/math.sqrt(d)
            a,e,z=estimate(pairs)
            assert len(pairs)==int(q[prefix+'n'])
            close(a,q[prefix+'ppm'])
            close(e,q[prefix+'error'])
            close(z,q[prefix+'z'])
            assert int(q[prefix+'positive'])==sum(float(r[prefix+'ppm'])>0 for r in pairs)
            close(sum(((float(r[prefix+'ppm'])-a)/float(r[prefix+'error']))**2 for r in pairs),q[prefix+'chi2'])
            high=max(pairs,key=lambda r:float(r[prefix+'z']))
            assert high['cycle']==q[prefix+'peak_cycle']
            if len(pairs)>1:
                close(estimate([v for v in pairs if v is not high])[2],q[prefix+'drop1'])
    return dict(stars=len({r['source_id'] for r in tests.values()}),tests=len(tests),epochs=len(visits),
                images=len(seen),shifts=sum(int(q['shifts']) for q in tests.values()))
