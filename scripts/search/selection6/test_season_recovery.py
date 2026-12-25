"""Test pulse injection against direct fits on a gapped series."""
import unittest

import numpy as np
from scripts.pixels.tic52869343 import contrast,pulse
from .season_recovery import project,extract,locations


class ResponseTests(unittest.TestCase):
    def test_projection_and_empty_rotations(self):
        cadence, width = .021,.24
        times = np.arange(1550.,1552.,cadence)
        times = times[(times<1550.32) | (times>1550.39)]
        grid = np.arange(1550.,1552.,.012)
        centers = np.array([1550.7,1550.328,1551.4,1566.,1536.])
        basis = [contrast(times,tc,cadence,width,.75)[0] for tc in grid]
        d = dict(t=grid,step=.012,ref=1551.,weighted=np.zeros(len(grid)),
                 weight=np.array([m is not None for m in basis],float))
        d['offset'],d['change'] = project(times,cadence,width,d,centers)
        ids=np.arange(len(centers))
        v,b,r,t=extract(d,np.full(len(grid),40.),grid,np.zeros((len(ids),1)),ids[:,None])
        for i,tc in enumerate(centers):
            signal = pulse(times-tc,width,cadence)
            expected = [0. if m is None else m.w@signal[m.sl] for m in basis]
            np.testing.assert_allclose(expected,r[i],atol=1.e-10)
        np.testing.assert_allclose(r[-2:],0.)
        self.assertTrue(np.any(r<-.1))
        self.assertGreater(np.max(r),.97)

    def test_rotation(self):
        center = locations(1999.,40.,1998.,np.array([0.,.1,.99,1.]))
        np.testing.assert_allclose(center,[1998.,2002.,1997.6,1998.])
