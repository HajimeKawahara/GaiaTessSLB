"""Fit fields of faint repeat candidates with explicit aperture coverage.

A non-positive sky-subtracted aperture reference precludes a normalized
aperture flux. In this case omit only that aperture. Keep the image and
remote components, target PRF, and archival aperture tests unchanged.
"""
import argparse
from unittest.mock import patch

import numpy as np

from . import crowded


def remote(a):
    """Match long_stability.remote, recording unusable aperture levels."""
    y, x = np.indices((9,9))
    r = np.hypot(x.ravel()-a.xy[0], y.ravel()-a.xy[1])
    raw = a.raw[1]
    other = r>2.5
    im = ((raw-a.ref)/a.noise)[:,other]
    im -= im.mean(axis=0)
    u, s, _ = np.linalg.svd(im,full_matrices=False)
    assert s[7]>1.e-8*s[0]
    a.remote = u[:,:8]
    a.light = dict(prf=a.flux,plane=(raw-a.ref)@a.op['plain'][0]*a.units)
    levels = {}
    for radius in (1.1,1.6,2.1):
        k = r<radius
        curve = np.sum(raw[:,k],axis=1)-np.median(raw[:,r>3],axis=1)*sum(k)
        ref = float(np.median(curve))
        name = f'ap{radius}'
        levels[name] = ref
        if ref>0.:
            a.light[name] = 1.e6*(curve/ref-1.)
    a.cal['aperture_reference_eps'] = levels
    a.remote_wing = float(np.linalg.norm((a.prf/a.noise)[other])/np.linalg.norm(a.prf/a.noise))


def run(smoke, preview, draws):
    from .extension_singles import configure
    configure('faint')
    from . import CAT, OUT, faint_context, long_stability, load
    from .roster import index
    root = OUT/'smoke/catalog' if preview else CAT
    events = index(root/'repeated.csv','event_id')
    assert all(r['sample']=='faint' for r in events.values())
    # The paths are already set. Running paths() twice would append the
    # faint suffix a second time when resolving the output catalog.
    with patch.object(faint_context,'paths',return_value=OUT), patch.object(long_stability,'remote',remote):
        crowded.run('faint',list(events),smoke,preview,draws)
    from . import CAT as current
    assert current==CAT and current.parent.name=='selection6'
    place = OUT/('smoke/crowded' if smoke else 'crowded')
    fits = [f for k in events for f in load(place/(k+'.json'))['fits']]
    print('Reference fits',len(fits),'omitted aperture normalizations',
          sum(v<=0. for f in fits for v in f['aperture_reference_eps'].values()))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--draws',type=int,default=crowded.TRIALS)
    run(**vars(cli.parse_args()))
