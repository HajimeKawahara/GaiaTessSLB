"""Compare the flux in each extension repeat window to both adjacent continua."""
import argparse
from collections import Counter
from unittest.mock import patch

from . import dump, sha
from .extension_masks import RepeatArchive
from .extension_singles import configure


def run(sample, smoke):
    configure(sample)
    from . import CAT, OUT, continuum
    from .catalog import write
    from .epoch_checks import pin
    from .roster import index
    dest = OUT/('smoke/extension_continuum' if smoke else 'extension_continuum')
    dest.mkdir(parents=True, exist_ok=True)
    root = dest if smoke else CAT
    pins, rows, visits = {}, [], []
    for f in ['repeated.csv', 'repeat_images.csv']:
        pin(pins, CAT/f)
    events = index(CAT/'repeated.csv', 'event_id')
    images = index(CAT/'repeat_images.csv', 'event_id')
    assert images.keys() == events.keys() and all(e['sample'] == sample for e in events.values())
    archive = RepeatArchive(OUT/(sample+'_repeats'))
    with patch.object(continuum, 'OUT', archive):
        for key, e in events.items():
            result, checks, sources = continuum.check(e)
            for file, value in sources.items():
                assert pins.setdefault(file, value) == value
            assert result['event_id'] == key and result['visits'] == int(images[key]['wanted'])
            rows.append(result)
            visits.extend(checks)
            print(e['tic_id'], result['visits'], result['prf_above'],
                  result.get('prf_lower_snr'), result.get('prf_lower_other_snr'), flush=True)
    assert len({(r['event_id'], r['cycle']) for r in visits}) == len(visits)
    write(root/'continuum.csv', rows)
    write(root/'continuum_visits.csv.gz', visits)
    stats = dict(events=len(events), visits=len(visits), prf=sum(v['prf_cycles'] for v in rows),
                 sap=sum(v['sap_cycles'] for v in rows),
                 status=Counter(r['image_status'] for r in visits))
    files = {p.name: sha(p) for p in [root/'continuum.csv', root/'continuum_visits.csv.gz']}
    dump(dest/'checks.json', dict(inputs=pins, files=files, summary=stats))
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample', choices=['edge','faint'])
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
