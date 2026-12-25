"""Join bilingual comments and diagnostics on each extension review event."""
import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path

from . import CAT, OUT, ROOT, dump, sha
from .catalog import write
from .dispositions import combine,ACTIONS
from .epoch_checks import pin
from .roster import index


def run(sample,smoke,preview):
    assert not preview or smoke
    batch = ROOT/f'results/selection6_{sample}_20261223'
    base = CAT/sample
    dest = batch/('smoke/decisions' if smoke else 'decisions')
    dest.mkdir(exist_ok=True,parents=True)
    if preview:
        base = batch/'smoke/catalog'
    root = dest if smoke else base
    pins = {}
    def by_key(file):
        pin(pins,file)
        return index(file,'event_id')
    queue = by_key(base/'review.csv')
    trials = by_key(base/'repeated.csv')
    comments = by_key(Path(__file__).with_name(sample+'_notes.csv'))
    singles = {k:r for k,r in queue.items() if r['kind']=='single'}
    assert trials.keys().isdisjoint(singles)
    all_events = {**trials,**singles}
    assert set(queue)<=all_events.keys()
    assert all(r['priority'] in ('caution','review') for r in queue.values())
    assert all(r['kind']!='single' for r in trials.values())
    assert all(q['caption'] and q['rationale_ja'] and q['decision'] in ACTIONS-{'reference'} for q in comments.values())
    assert comments.keys()<=all_events.keys()
    remaining = all_events.keys()-comments.keys()
    if remaining:
        print('Missing annotations',sorted(remaining))
        assert preview
    file = base/'events.csv.gz'
    pin(pins,file)
    signed = {}
    with gzip.open(file,'rt') as f:
        for row in csv.DictReader(f):
            k = row['event_id']
            if k in all_events:
                assert k not in signed and row['sample']==sample
                assert row['tic_id']==all_events[k]['tic_id'] and row['source_id']==all_events[k]['source_id']
                signed[k] = row
    assert signed.keys()==all_events.keys()
    states = []
    if not preview:
        flux = by_key(base/'flux_scale.csv')
        images = by_key(base/'repeat_images.csv')
        fit = by_key(base/'repeat_epochs.csv')
        single = by_key(base/'single_epochs.csv')
        assert images.keys()==trials.keys()==fit.keys() and singles.keys()<=single.keys()
    for k,r in all_events.items():
        event = signed[k]
        note = combine(event,comments.get(k))
        note.update(sample=sample,sector=event.get('sector',''),atlas=1)
        if not preview:
            img = single[k] if k in singles else images[k]
            result = single[k] if k in singles else fit[k]
            assert all(x['tic_id']==r['tic_id'] and x['source_id']==r['source_id']
                       for x in (img,result,flux[k]))
            note.update(pc4_ppm=img.get('pc4_ppm',''),pc4_error=img.get('pc4_error',img.get('pc4_err','')),
                        pc4_snr=img.get('pc4_snr',''),pc4_other_snr=img.get('pc4_other_snr',''),
                        pc8_snr=img.get('pc8_snr',''),fixed_sky_relative=flux[k].get('fixed_relative',''),
                        aperture_high=flux[k].get('both_high',''))
            for col in 'constraint valid_rv mass_scale fixed_b fixed_delta central_delta'.split():
                note[col]=result.get(col,'')
        states.append(note)
    states.sort(key=lambda r:(r['decision'] not in ('hold','follow_up'),
                r['priority']=='screen',r['priority']!='review',r['no_nss_solution']!='True',
                r['kind']=='single',r['event_id']))
    write(root/'dispositions.csv',states)
    stats = dict(events=len(states),stars=len({r['source_id'] for r in states}),
                 decisions=Counter(r['decision'] for r in states),notes=len(comments),
                 no_nss=sum(r['no_nss_solution']=='True' for r in states))
    dump(dest/'checks.json',dict(inputs=pins,files={'dispositions.csv':sha(root/'dispositions.csv')},summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['faint','edge'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
