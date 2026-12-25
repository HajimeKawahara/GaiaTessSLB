"""Tests of partial exposure masks and the step at a gap."""
import unittest
from types import SimpleNamespace

import numpy as np

from .partial_math import design,filter_flux,fit,offsets,pulse


class PartialSampling(unittest.TestCase):
    def setUp(self):
        self.cad=.01
        self.w=.6
        self.half=1.5
        t=np.arange(-1100,1101,dtype=float)*self.cad
        t=t[(t<-.14)|(t>=.09)]
        u=np.random.default_rng(315).normal(size=(len(t),4))
        self.a=SimpleNamespace(t=t,cad=self.cad,u=u,y=np.zeros(len(t)))

    def test_integral(self):
        t=np.arange(-150,151)*self.cad
        full,mat,problem=design(t,self.cad,self.w,self.half)
        self.assertIsNone(problem)
        self.assertAlmostEqual(full['coverage'],1.,places=10)
        self.assertEqual(full['gaps'],0)
        a,b,h=mat
        np.testing.assert_allclose(a,b)
        self.assertEqual(a.shape[1],3)

    def test_gap_fit(self):
        t=self.a.t
        ok=abs(t)<=self.half
        d=t[ok]
        checks,mat,problem=design(d,self.cad,self.w,self.half)
        self.assertIsNone(problem)
        self.assertTrue(.35<checks['coverage']<.85)
        self.assertEqual(checks['gaps'],1)
        u=self.a.u[ok]
        y=6.*pulse(d,self.w,self.cad)+.31*d**2-.8*d+u@np.arange(4.)+12.*(d>0)+9.
        measurements=filter_flux(mat,y,u)
        amp=measurements[:,0]/measurements[:,1]
        self.assertAlmostEqual(amp[2],6.,places=10)
        self.assertGreater(abs(amp[1]-6.),.1)

    def test_translations(self):
        t=self.a.t
        ix=np.flatnonzero(abs(t)<=self.half)
        candidates=list(offsets(self.a,ix,0.,128.,self.w,self.half))
        self.assertGreater(len(candidates),12)
        for c,j in candidates:
            self.assertGreater(abs(c),1.8)
            np.testing.assert_allclose(t[j]-c,t[ix],atol=2.e-11)
        self.a.y=np.random.default_rng(617).normal(size=len(t))+5.*pulse(t,self.w,self.cad)
        data,ref=fit(self.a,0.,128.,self.w)
        self.assertEqual(data['status'],'measured')
        self.assertEqual(data['controls'],len(ref))
        self.assertTrue(4.<data['gap_eps']<6.)
        self.assertEqual(data['gap_ge'],0)

    def test_no_data(self):
        for dt in [np.array([]),np.array([-.4,.4]),np.array([0.])]:
            self.assertEqual(design(dt,self.cad,self.w,self.half)[2],'core')
        a=design(np.arange(-.29,1.,.01),self.cad,self.w,self.half)
        self.assertEqual(a[2],'baseline')
