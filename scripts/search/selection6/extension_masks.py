"""Apply the survey's fixed-window dip exclusion to extension repeat visits.

Retain all profile diagnostics. The original contrast must reconcile with
the parent image measurement for each visit before a refit is accepted.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from . import dump, sha
from .extension_singles import configure


class RepeatArchive:
    """Locate extension fits under the sample-specific name used at acquisition."""

    def __init__(self, directory):
        self.directory = directory

    def __truediv__(self, key):
        if key != 'repeat_images/fits':
            raise KeyError(key)
        return self.directory/'fits'


def run(sample, smoke):
    configure(sample)
    from . import CAT, OUT, dip_masks
    from .catalog import write
    from .epoch_checks import pin
    from .roster import index
    dest = OUT/('smoke/extension_masks' if smoke else 'extension_masks')
    dest.mkdir(parents=True, exist_ok=True)
    root = dest if smoke else CAT
    pins, rows, visits, panels = {}, [], [], {}
    for f in ['repeated.csv', 'repeat_images.csv']:
        pin(pins, CAT/f)
    events = index(CAT/'repeated.csv', 'event_id')
    images = index(CAT/'repeat_images.csv', 'event_id')
    assert images.keys() == events.keys() and all(e['sample'] == sample for e in events.values())
    selected = tuple(e['tic_id'] for e in events.values())
    archive = RepeatArchive(OUT/(sample+'_repeats'))
    with patch.object(dip_masks, 'EXAMPLES', selected), patch.object(dip_masks, 'OUT', archive):
        for key, e in events.items():
            d = dip_masks.case(e)
            for file, value in d['pins'].items():
                assert pins.setdefault(file, value) == value
            result = d['summary']
            assert result['event_id'] == key and result['visits'] == int(images[key]['wanted'])
            rows.append(result)
            visits.extend(d['visits'])
            panels[key] = d['panels']
            print(e['tic_id'], result['visits'], result['masked'], result['original_snr'],
                  result['pc4_snr'], result['pc4_other_snr'], flush=True)
    assert len({(r['event_id'], r['cycle']) for r in visits}) == len(visits)
    write(root/'dip_masks.csv', rows)
    write(root/'masked_visits.csv.gz', visits)
    dump(dest/'profiles.json', panels)
    stats = dict(events=len(events), visits=len(visits), checked=sum(r['checked'] for r in visits),
                 masked=sum(r['masked'] for r in visits), status=Counter(r['result'] for r in visits))
    files = {p.name: sha(p) for p in [root/'dip_masks.csv', root/'masked_visits.csv.gz', dest/'profiles.json']}
    dump(dest/'checks.json', dict(inputs=pins, files=files, summary=stats))
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample', choices=['faint', 'edge'])
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
