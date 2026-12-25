"""Check pairings of the 70 targeted images with another blind pulse.

Select on the catalog clock within three formal period uncertainties plus
a width allowance. Require positive comparable durations and heights in
the two different reductions. Re-image the second event at its original
center with no width or time adjustment. This is a conditional test.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import numpy as np

from scripts.search.selection3_review import clean
from . import ROOT, OUT, CAT, FITS, load, dump, sha
from . import rv, dynamics, ccd, epoch_checks as ep, repeat_orbits, crossings, image_visits
from . import single_fields, single_images
from .catalog import write
from .roster import index,records,BATCHES
from .reselect import pin
from .faint_scores import references

PLACE = OUT/'single_pair'


def select(epochs,stars,rows):
    pairs = []
    for q in rows:
        if q['kind']!='single':
            continue
        for r in epochs.get(q['source_id'],[]):
            t,c = [float(x['center_btjd']) for x in (r,q)]
            w,v = [float(x['duration_days']) for x in (r,q)]
            p = float(r['period_days'])
            dp = float(stars[r['source_id']]['period_error_days'])
            cycles = round((c-t)/p)
            if not cycles or abs((c-t)/cycles-p)>3*dp+(w+v)/2/abs(cycles):
                continue
            a,b = float(r['pc4_ppm'] or 0.),float(q['raw_ppm'] or 0.)
            if (min(a,b)<=0 or max(a/b,b/a)>4 or max(w/v,v/w)>3 or
                    float(r['pc4_snr'] or 0.)<2):
                continue
            pairs.append((r,q,cycles))
    return pairs


def sample():
    stars = index(CAT/'targets.csv')
    epochs = defaultdict(list)
    for r in records(CAT/'single_epochs.csv'):
        epochs[r['source_id']].append(r)
    with gzip.open(CAT/'events.csv.gz','rt') as f:
        pairs = select(epochs,stars,csv.DictReader(f))
    assert len(pairs)==3 and len({a['source_id'] for a,b,n in pairs})==3
    return pairs,stars


def compare(pairs,stars,pins,dest):
    ccd.DEST = dest/'comparisons'
    groups = defaultdict(list)
    for a,b,n in pairs:
        sid = a['source_id']
        ledger = OUT/'ledger/targets'/(sid+'.json')
        ep.pin(pins,ledger)
        meta = {int(x['sector']):x for x in load(ledger)['sectors']}
        for r in (a,b):
            s = int(r['sector'])
            q = meta[s]
            assert q['usable']
            key = s,int(q['camera']),int(q['ccd'])
            groups[key].append(dict(key=r['event_id'],event_id=r['event_id'],source_id=sid,
                   tic_id=a['tic_id'],provenance=q['provenance'],xyz=ccd.vector(stars[sid]),
                   btjd=float(r['center_btjd']),width=float(r['duration_days'])))
    refs = references(OUT,CAT/'targets.csv',set(groups))
    outputs,results = {},{}
    for key,entries in groups.items():
        path,h,count = ccd.detector((key,entries,sorted(refs[key],key=lambda r:r['source_id'])))
        assert sha(ROOT/path)==h and count==len(entries)
        x = load(ROOT/path)
        for name,checksum in x['inputs'].items():
            ep.pin(pins,ROOT/name,checksum)
        results.update({r['key']:r for r in x['rows']})
        outputs[str((ROOT/path).relative_to(dest))] = h
    return results,outputs


def new_image(b,planets,pins):
    event = {k:b[k] for k in crossings.COLUMNS}
    info,close,files = crossings.inspect(event,False)
    planets.append(dict(info,matched='|'.join(x['object'] for x in close)))
    event['within_radius'] = info['within_radius']
    trial = single_images.evaluate(('paired',event))
    row = trial['row']
    fields = []
    if row['status']=='measured':
        details,_,extra = single_fields.measure(row,2000)
        fields = details
        for f,v in extra.items():
            assert files.setdefault(f,v)==v
    for mapping in [trial['inputs'],files]:
        for f,v in mapping.items():
            ep.pin(pins,ROOT/f,v)
    return row,fields


def joint(a,b,n,pins):
    sid = a['source_id']
    base = BATCHES[a['sample']]
    target = base/'targets'/(sid+'.json')
    star = load(target)['match']
    ep.pin(pins,target)
    assert star['source_id']==sid and star['tic_id']==a['tic_id']
    rv.FOLDER = dynamics.FOLDER = base/'followup'
    for k in ('epoch_astrometry','epoch_rv'):
        path = rv.FOLDER/sid/(k+'.request.json')
        meta = load(path)
        ep.pin(pins,path)
        ep.pin(pins,ROOT/meta['path'],meta['sha256'])
    v = rv.read_velocity(sid)
    al = dynamics.astrometric_epochs(sid)
    t,c = [float(r['center_btjd']) for r in (a,b)]
    period = (c-t)/n
    e = dict(event_id=a['event_id']+'_pair',kind='pair',duration_days=float(a['duration_days']),
             period_days=period,center_btjd=t)
    record = rv.check(star,e,[],[t,c])
    x,m,z = repeat_orbits.solve(star,record,al,v)
    result = {}
    ep.orbit_check(x,result)
    if 'fixed_clock' in x:
        fixed = x['fixed_clock']
        result['ordered'] = repeat_orbits.ordered(dict(free=m['fits']['free'],**fixed))
    else:
        result['ordered'] = m['ordered']
    result['period_pair'] = period
    result['period_catalog'] = float(star['period_days'])
    result['period_pull'] = (period-result['period_catalog'])/float(star['period_error_days'])
    x['record'] = record
    return result,x


def run(smoke,fetch):
    pairs,stars = sample()
    crossings.DEST = PLACE
    image_visits.SOURCES += (PLACE/'imaging',)
    if fetch:
        for a,b,n in pairs:
            info,close,_ = crossings.inspect({k:b[k] for k in crossings.COLUMNS},True)
            print(b['tic_id'],b['sector'],info['nearest'],close,flush=True)
        return
    dest = OUT/'smoke/single_pair' if smoke else PLACE
    dest.mkdir(parents=True,exist_ok=True)
    files = pin([FITS,CAT/'single_epochs.csv',CAT/'targets.csv',CAT/'events.csv.gz',
                 OUT/'ledger/summary.json',OUT/'ledger/sectors.csv.gz'])
    other,outputs = compare(pairs,stars,files,dest)
    rows,visits,planets,orbits = [],[],[],{}
    for a,b,n in pairs:
        x,fields = new_image(b,planets,files)
        key = a['event_id']
        jointfit,orbits[key] = joint(a,b,n,files)
        row = {k:a[k] for k in ['event_id','source_id','tic_id','sector','duration_days','center_btjd',
                               'pc4_ppm','pc4_error','pc4_snr','objects_42_arcsec']}
        row.update(jointfit,second=b['event_id'],cycles=n,status=x['status'],second_raw_ppm=b['raw_ppm'],
                   second_raw_snr=b['raw_snr'],second_warnings=b['warnings'])
        for label,r in [('first_',a),('second_',x)]:
            q = other[r['event_id']]
            for k in ['ccd_n','ccd_median','ccd_pos','bright','dim']:
                row[label+k] = q[k]
        for k,v in x.items():
            if k not in ('source_id','tic_id'):
                row['second_'+k] = v
        if x['status']=='measured':
            row['difference_sigma'] = ((float(x['pc4_ppm'])-float(a['pc4_ppm']))/
                      np.hypot(float(x['pc4_error']),float(a['pc4_error'])))
        for field in fields:
            visits.append(dict(source_id=x['source_id'],tic_id=x['tic_id'],event_id=x['event_id'],**field))
        rows.append(clean(row))
        print(a['tic_id'],x['status'],row.get('second_pc4_snr'),row['second_bright'],
              jointfit['fixed_delta'],jointfit['central_delta'],jointfit.get('fixed_point_ppm'),flush=True)
    target = dest if smoke else CAT
    for tag,content in [('single_pairs',rows),('single_pair_fields',visits),('single_pair_objects',planets)]:
        file = target/(tag+'.csv')
        write(file,clean(content))
        outputs[file.name] = sha(file)
    dump(dest/'fits.json',clean(orbits))
    outputs['fits.json'] = sha(dest/'fits.json')
    dump(dest/'checks.json',dict(inputs=files,files=outputs,pairs=len(rows)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
