"""Compare fixed-position sensitivity for the controls and selected ambiguous repeats.

Use the preferred clock and the original usable visits, including all
faint-source neighbor fits that pass the existing brightness and spacing
criteria. Separately show the influence of cycle 4 for TIC 92442500.
Omit the already documented overlapping minor planet from TIC 63082902.
"""
import argparse
from collections import defaultdict

from . import CAT, OUT, dump, sha, load
from .catalog import write
from .epoch_checks import pin, ASTEROID
from .faint_repeats import groups
from .roster import index
from . import crowded

FOLLOW = ('1419782601691058304_periodic', '1421967331295575424_stack_all',
          '2434145953067248512_stack_all', '6780557886304381184_window')


def select(star, group):
    measured = [v for v in group if v['status']=='measured']
    assert measured
    tic = star['tic_id']
    if tic == '63082902':
        # Sector 46 also covers an uncontaminated conjunction one cycle later.
        crossing = load(ASTEROID)['center_btjd']
        assert all(abs(float(v['center_btjd'])-crossing) > .35 for v in measured)
        assert any(int(v['sector']) == 46 and int(v['cycle']) == 6 for v in measured)
    yield 'measured', measured
    if tic == '92442500':
        high = max(measured, key=lambda r: float(r['pc4_snr']))
        assert int(high['cycle']) == 4 and int(high['sector']) == 1
        yield 'strongest', [high]
        yield 'other', [v for v in measured if v is not high]


def run(smoke, draws):
    assert smoke or draws == crowded.TRIALS
    dest = OUT/('smoke/focal' if smoke else 'focal')
    dest.mkdir(parents=True, exist_ok=True)
    table = dest if smoke else CAT
    pins, files, outputs = {}, {}, defaultdict(list)
    pin(pins, ASTEROID)
    for name in ['controls.csv','repeated.csv','image_visits.csv.gz']:
        pin(pins, CAT/name)
    events = index(CAT/'repeated.csv','event_id')
    controls = index(CAT/'controls.csv','event_id')
    ids = list(FOLLOW)+list(controls)
    assert len(set(ids)) == 8
    keep = groups(CAT, events, True)
    for key in ids:
        e = events[key]
        for label, selected in select(e, keep[key]):
            print('Checking', e['tic_id'], label, len(selected), 'of', len(keep[key]), flush=True)
            d = crowded.examine(e, selected, pins, draws)
            detail = d.pop('detail')
            d['summary'] = detail.pop('summaries')
            for name, group in d.items():
                outputs[name].extend(dict(r, subset=label) for r in group)
            path = dest/(key+'_'+label+'.json')
            dump(path, detail)
            files[path.name] = sha(path)
            outputs['sets'].append(dict(event_id=key,source_id=e['source_id'],tic_id=e['tic_id'],
                subset=label,available=len(keep[key]),chosen=len(selected),file=path.name,
                control=key in controls,cycle_numbers=' '.join(v['cycle'] for v in selected)))
    for name, values in outputs.items():
        path = table/('focal_'+name+'.csv')
        write(path, values)
        files[path.name] = sha(path)
    stats = dict(events=len(ids), draws=draws, subsets=len(outputs['sets']), positions=len(outputs['positions']),
                 visits=sum(r['chosen'] for r in outputs['sets'] if r['subset']=='measured'),
                 controls=len(controls))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--draws',type=int,default=crowded.TRIALS)
    run(**vars(parser.parse_args()))
