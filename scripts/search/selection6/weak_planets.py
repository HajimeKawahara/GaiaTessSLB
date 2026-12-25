"""Check the 18 weaker events for moving objects with spacecraft parallax."""
import argparse
from scripts.search.selection3_review import clean
from . import OUT, CAT, dump, sha, crossings
from .catalog import write
from .single_images import all_rows, PLACE
from .reselect import pin


def run(fetch,smoke):
    crossings.DEST = PLACE
    tests,objects = [],[]
    inputs = pin([CAT/'weak_checks.csv',CAT/'weak_singles.csv',CAT/'minor_planets.csv'])
    for group,r in all_rows():
        if group!='weak':
            continue
        event = {k:str(r[k]) for k in crossings.COLUMNS}
        info,matches,associated = crossings.inspect(event,fetch)
        tests.append(info)
        objects.extend(matches)
        for path,h in associated.items():
            assert inputs.setdefault(path,h)==h
    assert len(tests)==18 and len(objects)==sum(r['within_radius'] for r in tests)
    print('events',len(tests),'within radius',len(objects),
          [(v['tic_id'],v['object'],v['arcsec']) for v in objects],flush=True)
    if fetch:
        return
    work = OUT/'smoke/single_images' if smoke else PLACE
    dest = work if smoke else CAT
    files = [dest/'weak_minor_planets.csv',dest/'weak_matches.csv']
    for path,rows in zip(files,[tests,objects],strict=True):
        write(path,clean(rows))
    dump(work/'planets.json',dict(inputs=inputs,files={p.name:sha(p) for p in files},
                                  matched=len(objects),radius=crossings.RADIUS))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
