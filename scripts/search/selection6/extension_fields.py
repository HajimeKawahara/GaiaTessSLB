"""Test the position and aperture of each extension single in native frames."""
import argparse
from collections import Counter,defaultdict
import traceback
from scripts.search.selection3_review import clean
from . import ROOT,dump,sha,load
from .extension_singles import configure


def run(sample,smoke,preview):
    assert smoke or not preview
    configure(sample)
    from . import OUT,CAT,crowded,image_gaps
    from .roster import records
    from .catalog import write
    from .epoch_checks import pin
    from .image_visits import find
    dest = OUT/('smoke/extension_fields' if smoke else 'extension_fields')
    table = dest if smoke else CAT
    dest.mkdir(exist_ok=True,parents=True)
    src = OUT/('smoke/extension_singles' if preview else 'extension_singles')
    path = (src if preview else CAT)/'single_images.csv'
    pins,files = {},{}
    pin(pins,src/'checks.json')
    initial = load(src/'checks.json')
    pin(pins,path,initial['files'][path.name])
    data = list(records(path))
    result = defaultdict(list)
    for v in data:
        sid,k = v['source_id'],v['event_id']
        t = dict(v,fit_duration_days=v['duration_days'])
        meta = {key:v[key] for key in ['event_id','source_id','tic_id','sector','group']}
        source = find(sid,'field.json')
        pin(pins,source)
        pin(pins,source.with_suffix('.csv'),load(source)['sha256'])
        peers = sorted(records(source.with_suffix('.csv')),key=lambda r:float(r['separation_deg']))
        assert peers[0]['source_id']==sid
        meta.update(rp=peers[0]['phot_rp_mean_mag'],original=v['status'])
        rivals = [r for r in peers[1:] if r['phot_rp_mean_mag'] and float(r['separation_deg'])*3600<42.]
        if rivals:
            b = min(rivals,key=lambda r:float(r['phot_rp_mean_mag']))
            meta.update(brightest=b['source_id'],bright_rp=b['phot_rp_mean_mag'],
                        distance_arcsec=float(b['separation_deg'])*3600)
        rows,inputs = image_gaps.examine(('single',v,float(v['period_days'])))
        result['apertures'].extend(rows)
        for f,h in inputs.items():
            pin(pins,ROOT/f,h)
        try:
            computed = crowded.examine(t,[v],pins,crowded.TRIALS)
        except (AssertionError,ValueError) as exc:
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            if frame.name not in ('scene','offsets','prepare'):
                raise
            # A rejected reference solution cannot support a localization.
            # Retain strict and relaxed quality aperture tests in all cases.
            meta.update(status='failed reference',where=frame.name,reason=str(exc))
            print(v['tic_id'],'failed',frame.name,str(exc),flush=True)
        else:
            details = computed.pop('detail')
            result['summaries'].extend(details.pop('summaries'))
            assert len(computed.pop('apertures'))==2
            for name,entries in computed.items():
                result[name].extend(entries)
            meta.update(status='localized' if computed['positions'] else 'no usable contrast')
            fn = k+'.json'
            dump(dest/fn,details)
            files[fn] = sha(dest/fn)
        result['sources'].append(meta)
    assert len(result['sources'])==len(data) and len(result['apertures'])==2*len(data)
    for name in ('sources','apertures','positions','visits','blend','summaries'):
        f = table/('single_scene_'+name+'.csv')
        write(f,clean(result[name]))
        files[f.name] = sha(f)
    stats = dict(events=len(data),stars=len({r['source_id'] for r in data}),
                 methods=len(result['positions']),draws=crowded.TRIALS,
                 status=Counter(r['status'] for r in result['sources']))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['faint','edge'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
