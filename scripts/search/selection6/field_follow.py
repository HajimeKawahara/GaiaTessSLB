"""Interpret coherent triggers in the expanded sector ledgers.

Compare to the original clock and phase controls. Retain visits actually
contributing to the expanded test. Check image flux at those times, and
measure all usable sectors at the unconstrained Gaia solution.
"""
import argparse
from unittest.mock import patch

import numpy as np
from scripts.search.selection3_review import clean

from . import ROOT,FITS,dump,load,sha
from . import epoch_checks as ep,epoch_inputs,field_data,image_visits,repeat_images,repeat_orbits
from .catalog import write
from .roster import BATCHES,index


def controls(path,store):
    ep.pin(store,path)
    return index(path)


def extend(base,fresh,star,tic,new,store):
    sid = star['source_id']
    ep.OUT = base
    pairs = ep.lightcurves(sid,star['sample'],tic,store)
    seen = {m['sector'] for m,z in pairs}
    for s in sorted(new):
        assert s not in seen
        seen.add(s)
        meta = fresh/'sectors'/f'{sid}_s{s:04d}.json'
        ep.pin(store,meta)
        data = load(meta)
        m = data['sector']
        lc = fresh/'processed'/(m['label']+'.npz')
        ep.pin(store,lc)
        assert data['complete'] and m['source_id']==sid and m['sector']==s
        with np.load(lc) as a:
            pairs.append((m,dict(a)))
    return sorted(pairs,key=lambda x:x[0]['sector'])


def visits(star,row,detail):
    sid = star['source_id']
    c,p,w = [float(row[k]) for k in ['up_center','up_period','up_width']]
    key = sid+'_field_coherent'
    e = {k:star[k] for k in ('source_id','sample','no_nss_solution','no_astro_two_body','new_source')}
    e.update(event_id=key,tic_id=row['tic_id'],center_btjd=c,period_days=p,fit_duration_days=w,kind='coherent',
             priority='inspect',preferred_width='coherent',fit_snr=float(row['raw_snr']),fit_cycles=int(row['up_cycles']),
             warnings='dip' if row['dip_warning']=='True' else '')
    use = []
    for a in detail['visits']:
        if a['sign']!='up':
            continue
        cycle = int(np.rint((a['tc']-c)/p))
        assert abs(a['tc']-c-cycle*p)<1.e-7 and a['source_id']==sid
        use.append(dict(event_id=key,source_id=sid,tic_id=e['tic_id'],sector=a['sector'],
                   cycle=cycle,center_btjd=a['tc'],duration_days=w,width='coherent',
                   amplitude_ppm=a['ppm'],error_ppm=a['error_ppm'],strongest_term=a['removed']))
    # removed marks the largest term in the trimmed score. Retain it in the visit set.
    assert sum(v['strongest_term'] for v in use)==1
    assert len(use)==len({a['cycle'] for a in use})==int(row['up_cycles'])
    return e,use


def check(star,previous,row,base,fresh,record,inputs,images_only):
    sid = star['source_id']
    ep.pin(inputs,fresh/'fits'/(sid+'.json'))
    data = load(fresh/'fits'/(sid+'.json'))
    for k in ['up_period','up_width','up_center','up_score','raw_snr','inspect']:
        assert str(data['lower'][k])==row[k]
    extra = set(map(int,record['added'].split()))
    pairs = extend(base,fresh,star,row['tic_id'],extra,inputs)
    assert len(pairs)==int(record['searched'])
    event,wanted = visits(star,row,data['coherent'])
    earlier = base/'coherent/targets'/(sid+'.json')
    ep.pin(inputs,earlier)
    old = load(earlier)
    original = [(v['sector'],v['tc']) for v in old.get('visits',[]) if v['sign']=='up']
    same = original==[(v['sector'],v['center_btjd']) for v in wanted]
    repeat_images.OUT = BATCHES[star['sample']]
    image = repeat_images.check((event,wanted))
    for f,h in image['inputs'].items():
        ep.pin(inputs,ROOT/f,h)
    info = dict(image['summary'],added=record['added'],searched=record['searched'],same_visits=same,
             new_visits=sum(r['sector'] in extra for r in wanted),old_inspect=previous.get('inspect',''),
             prior_snr=previous.get('raw_snr',''),old_side=previous.get('side_relative',''),
             old_shift_ge=previous.get('up_shift_ge',''),shift_ge=row['up_shift_ge'],side=row['side_relative'],
             side_controls=row['side_controls'],old_controls=previous.get('side_controls',''))
    print(event['tic_id'],info['same_visits'],info['new_visits'],info['pc4_snr'],info['pc4_other_snr'],flush=True)
    result = dict(images=image)
    if not images_only:
        for kind in epoch_inputs.PRODUCTS:
            assert epoch_inputs.locate(sid,kind),(sid,kind)
        def union(sid0,part,tic,pins):
            assert (sid0,part,tic)==(sid,star['sample'],event['tic_id'])
            return pairs
        with patch.object(ep,'lightcurves',union):
            fit = repeat_orbits.examine((event,image['summary'],image['visits']))
        for f,h in fit['inputs'].items():
            ep.pin(inputs,ROOT/f,h)
        info.update(fit['row'])
        result.update(orbit=fit['orbits'],gaia_probes=fit['probes'])
        print(event['tic_id'],info['valid_rv'],info['free_b'],info['fixed_delta'],info['gaia_snr'],flush=True)
    result.update(summary=info)
    return clean(result)


def run(sample,ids,smoke,preview,images_only):
    assert smoke or not (preview or images_only)
    base,table,folder = field_data.configure(sample)
    image_visits.SOURCES = (folder/'imaging',)
    fresh = base/('smoke/field_search' if preview else 'field_search')
    catalog = fresh if preview else table
    dest = base/'smoke/field_follow' if smoke else folder
    dest.mkdir(exist_ok=True,parents=True)
    inputs = {}
    for f in [FITS,ep.ASTEROID,fresh/'combined.json']:
        ep.pin(inputs,f)
    stars = controls(table/'targets.csv',inputs)
    current = controls(catalog/'field_coherent.csv',inputs)
    summary = controls(catalog/'field_combined.csv',inputs)
    previous = controls(table/'coherent_review.csv',inputs)
    assert set(ids)<=current.keys()
    measurements,rows = {},[]
    for sid in ids:
        assert current[sid]['inspect']=='True'
        item = check(stars[sid],previous.get(sid,{}),current[sid],base,fresh,summary[sid],inputs,images_only)
        rows.append(item['summary'])
        measurements[sid] = item
    output = (dest if smoke else table)/'field_follow.csv'
    write(output,rows)
    dump(dest/'results.json',measurements)
    dump(dest/'checks.json',dict(inputs=inputs,stars=ids,table=sha(output),results=sha(dest/'results.json')))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample',choices=['main','faint'])
    parser.add_argument('ids',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--images-only',action='store_true')
    run(**vars(parser.parse_args()))
