"""Extend the bright-first astrometric and neighbor check to targeted repeats.

Include failures and the measurements from other apertures. For an
unresolved faint target next to a bright source, do not derive a PRF
amplitude if its fitted reference level is nonpositive.
"""
import argparse
from collections import defaultdict, Counter

from . import OUT, CAT, dump, load, sha
from .epoch_checks import pin
from .crowded import examine, TRIALS
from .image_visits import find
from .faint_repeats import groups
from .roster import records, index
from .catalog import write
from scripts.search.selection3_review import clean

TICS = ('43049934','92442500','8919204','157250996','142614330','422679971','165736861')


def run(smoke,draws):
    assert smoke or draws==TRIALS
    dest = OUT/('smoke/scene_recheck' if smoke else 'scene_recheck')
    dest.mkdir(exist_ok=True,parents=True)
    table = dest if smoke else CAT
    pins,files = {},{}
    for name in ['repeated.csv','image_visits.csv.gz','image_gaps.csv']:
        pin(pins,CAT/name)
    events = index(CAT/'repeated.csv','event_id')
    visits = groups(CAT,events,True)
    info = defaultdict(list)
    inputs = []
    for key,e in events.items():
        tic = e['tic_id']
        if tic not in TICS:
            continue
        sid = e['source_id']
        field = find(sid,'field.json')
        pin(pins,field)
        pin(pins,field.with_suffix('.csv'),load(field)['sha256'])
        peers = sorted(records(field.with_suffix('.csv')),key=lambda x:float(x['separation_deg']))
        primary = peers[0]
        assert primary['source_id']==sid
        bright = [r for r in peers[1:] if float(r['separation_deg'])*3600<=42. and r['phot_rp_mean_mag']]
        meta = dict(event_id=key,source_id=sid,tic_id=tic,visits=len(visits[key]),rp=primary['phot_rp_mean_mag'])
        if bright:
            b = min(bright,key=lambda x:float(x['phot_rp_mean_mag']))
            meta.update(brightest=b['source_id'],bright_rp=b['phot_rp_mean_mag'],
                        distance_arcsec=float(b['separation_deg'])*3600)
        if tic=='43049934':
            # The original and expanded scene both failed. Retain the
            # strictly quality-zero fallback and characterize the blend.
            assert float(meta['rp'])-float(meta['bright_rp'])>3.9 and meta['distance_arcsec']<14.
            q, = [r for r in records(CAT/'image_gaps.csv') if r['event_id']==key and r['allowed']=='0']
            assert q['prf_status']=='scene fit failed' and q['reason']=='measured'
            inputs.append(dict(meta,status='aperture only',aperture_snr=q['median_snr'],fixed_snr=q['fixed_snr']))
            continue
        result = examine(e,visits[key],pins,draws)
        full = result.pop('detail')
        info['summary'].extend(full.pop('summaries'))
        for kind,rows in result.items():
            info[kind].extend(rows)
        inputs.append(dict(meta,status='scene tested'))
        fn = key+'.json'
        dump(dest/fn,full)
        files[fn] = sha(dest/fn)
    assert {r['tic_id'] for r in inputs}==set(TICS)
    info['sources'] = inputs
    for name,rows in info.items():
        fn = 'scene_'+name+'.csv'
        write(table/fn,clean(rows))
        files[fn] = sha(table/fn)
    stats = dict(sources=len(TICS),events=len(inputs),visits=sum(r['visits'] for r in inputs),draws=draws,
                 methods=len(info['positions']),status=Counter(r['status'] for r in inputs))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--draws',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
