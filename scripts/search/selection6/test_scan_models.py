"""Known scan-angle and orbital contaminants on the Gaia basis."""
import unittest

import numpy as np

from . import scan_models as m


class Tests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(8171)
        t=rng.uniform(-150.,1750.,96)
        t[1:25]=t[25:49]+.015
        angle=rng.uniform(-np.pi,np.pi,len(t))
        s,c=np.sin(angle),np.cos(angle)
        self.base=np.column_stack([s,c,t*s/365.25,t*c/365.25,rng.uniform(-1.,1.,len(t))])
        self.sigma=rng.uniform(.05,.25,len(t))
        self.t=t
        self.angle=angle
        self.wave=np.column_stack([s*np.cos(t*.109),c*np.cos(t*.109)])
        self.X=m.matrices(t,self.base)[1]
        self.y=self.base@np.ones(5)
        self.g=m.grouping(t)

    def evaluate(self,mode,y):
        return m.trial(self.X[mode],self.wave,y,self.sigma,self.g,True)

    def test_group(self):
        np.testing.assert_array_equal(self.g[1:25],self.g[25:49])
        t=np.array([1.,4.,5.,6.,12.,3.7])
        np.testing.assert_array_equal(m.grouping(t),[0,1,1,1,2,1])

    def test_angle_bias(self):
        y=self.y+np.cos(self.angle*3)*.5+np.sin(self.angle*5)
        r,_=self.evaluate('odd',y)
        self.assertAlmostEqual(r['orbit_gain'],0.,places=9)
        self.assertAlmostEqual(r['axis_mas'],0.,places=8)

    def test_orbit(self):
        y=self.y+np.cos(self.angle*3)*.5+self.wave@[.3,-.4]
        r,d=self.evaluate('odd',y)
        self.assertEqual(len(d),len(y))
        self.assertAlmostEqual(r['axis_mas'],.5)
        self.assertAlmostEqual(r['plus_orbit_chi2'],0.)
        self.assertAlmostEqual(r['axis_min'],.5)
        self.assertGreater(r['held_gain'],100.)
        self.assertTrue(all(abs(u['test_after'])<1.e-9 for u in d))

    def test_half_year(self):
        y=self.y+self.base[:,1]*np.cos(2.*np.pi*self.t/m.HALF_YEAR)
        r,_=self.evaluate('half_year',y)
        self.assertAlmostEqual(r['orbit_gain'],0.)
        self.assertAlmostEqual(r['held_gain'],0.)


if __name__=='__main__':
    unittest.main()
