"""Fit the known-object track within 42 arcsec of a weaker single event."""
import argparse
from scripts.search.selection3_review import clean

from . import CAT, ROOT, OUT, dump, sha, crossings, crossing_images as images, moving_flux as moving
from .roster import records
from .catalog import write

HERE = OUT/'single_images'


def run(fetch,smoke):
    crossings.DEST = images.DEST = HERE
    images.CACHE = HERE/'tracks'
    event, = records(CAT/'weak_matches.csv')
    num = int(event['object'].split()[0])
    assert event['tic_id']=='444048801' and num==69690
    if fetch:
        images.fetch(event,num)
        return
    dest = OUT/'smoke/weak_track' if smoke else HERE/'weak_track'
    table = (dest if smoke else CAT)/'weak_track.csv'
    row,fit,pins = images.measure(event,num,dest)
    info,checks = moving.check(row,images.folder(event,num),fit,pins)
    assert pins.pop(str(fit.relative_to(ROOT)))==sha(fit)
    path = CAT/'weak_matches.csv'
    pins[str(path.relative_to(ROOT))] = sha(path)
    assert all(sha(ROOT/k)==v for k,v in pins.items())
    write(table,clean([{**row,**info}]))
    dump(dest/'checks.json',dict(inputs=pins,offsets=checks,measurement=sha(fit),table=sha(table)))
    for label in moving.MODELS:
        print(label,round(info[label+'_ppm']),round(info[label+'_error']),round(info[label+'_snr'],3))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--fetch',action='store_true')
    run(**vars(cli.parse_args()))
