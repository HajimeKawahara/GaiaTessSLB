"""Check saved image contrasts with direct regression on cadence-level fluxes."""
import argparse
import csv

import numpy as np
from pathlib import Path
from scripts.pixels.tic52869343 import DEST, ROOT, WIDTH, obj, setup, sha


def verify(folder):
    expected = obj(folder/'inputs.json')['sha256']
    for path, digest in expected.items():
        if sha(ROOT/path)!=digest:
            raise ValueError(f'Changed input {path}')
    aa, _, inputs, _ = setup()
    assert inputs.issubset({ROOT/k for k in expected})
    report = obj(folder/'summary.json')
    with (folder/'events.csv').open() as f:
        events = [r for r in csv.DictReader(f) if r['used']=='True']
    with np.load(folder/'images.npz') as z:
        assert np.isfinite(z['delta']).all()
        assert z['cycles'].tolist()==[int(r['cycle']) for r in events]
        assert np.count_nonzero(np.linalg.norm(z['positions'],axis=1)>=6.5)==1047
        assert z['null'].max()<report['primary']['height']
        direct, injected = [], []
        for i, row in enumerate(events):
            a = next(x for x in aa if x.s==int(row['sector']))
            dt = a.t-float(row['center_btjd'])
            ok = abs(dt)<.75
            x = dt[ok]
            # Numerical quadrature is independent of the analytic exposure average.
            h = np.zeros(len(x))
            core = abs(x)<(WIDTH+a.cad)/2
            u = (x[core,None]+a.cad*((np.arange(4096)+.5)/4096-.5))*2/WIDTH
            h[core] = np.mean((abs(u)<1)*(.4+.6*np.sqrt(np.maximum(0,1-u*u))),axis=1)
            pattern = a.prf*a.level
            yy, xx = np.indices((9,9)).reshape(2,-1)
            models = np.column_stack([pattern,np.ones(81),xx,yy,a.motion])
            temporal = np.column_stack([np.ones(len(x)),x,x*x,h])
            y = a.y[ok]
            artificial = h[:,None]*(.001*pattern+.3+.02*xx-.06*yy+1.4*a.motion[:,0])
            def peak(cube):
                # Fit flux, sky and motion independently on each raw cadence.
                f = np.linalg.lstsq(models/a.noise[:,None],(cube/a.noise).T,rcond=None)[0][0]
                return np.linalg.lstsq(temporal,f,rcond=None)[0][-1]*1e6
            direct.append(peak(y))
            injected.append(peak(y+artificial)-direct[-1])
            # Stored contrasts retain sky structure, hence check their PRF projections.
            est = np.linalg.lstsq(models/a.noise[:,None],
                                  z['delta_native'][i]*a.level/a.noise,rcond=None)[0][0]
            np.testing.assert_allclose(est,float(row['prf']),atol=1e-6,rtol=0)
    diff = np.max(abs(np.array(direct)-[float(r['prf']) for r in events]))
    recovery = np.max(abs(np.array(injected)-1000))
    assert diff<.2 and recovery<1e-6
    w = np.array([float(r['error'])**-2 for r in events])
    assert abs(np.average(direct,weights=w)-report['primary']['height'])<.1
    assert np.isclose(w.sum()**-.5,report['primary']['error'])
    print(f'PASS {len(expected)} input hashes and {len(events)} events')
    print(f'Maximum difference for direct fits and 4096-point integration = {diff:.6g} ppm')
    print(f'Maximum error recovering a 1000 ppm pulse plus sky and motion = {recovery:.6g} ppm')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir',type=Path,default=DEST)
    verify(parser.parse_args().outdir)
