from types import SimpleNamespace
import unittest

import numpy as np

from . import draw_efficiency as de,draw_injections as di,lens_curve as lc


class SensitivityTests(unittest.TestCase):
    def test_solve(self):
        t=np.arange(0.,1.,.005)
        t=t[(t<.39)|(t>.51)]
        y=np.random.default_rng(12345).normal(0.,1000.,len(t))
        data=np.column_stack([t,y])
        r,_=lc.make(data,.005,override=(.10,1.7,587.))
        q=dict(period_days=.73,center_btjd=.071,duration_days=.051,mu=.86,peak=948.)
        answer=de.sensitivity(r,q)
        h=di.model(t,.005,*[q[k] for k in ('period_days','center_btjd','duration_days','mu')])*q['peak']
        covariance=(np.eye(len(t))+1.7**2*np.exp(-np.abs(t[:,None]-t)/.10))*587.**2
        inv=np.linalg.inv(covariance)
        x=np.column_stack([t**j for j in range(3)])
        proj=inv-inv@x@np.linalg.inv(x.T@inv@x)@x.T@inv
        self.assertAlmostEqual(answer['raw'],h@inv@h,places=8)
        self.assertAlmostEqual(answer['cross'],h@proj@y,places=8)
        self.assertAlmostEqual(answer['information'],h@proj@h,places=8)
        self.assertGreater(answer['information'],0.)

    def test_clock_overlap(self):
        bank=SimpleNamespace(period=np.array([3.,2.,3.1]),center=np.array([.04,.05,.02]),amp=np.ones(3))
        g=SimpleNamespace(entries=np.array([[0,0],[0,1],[0,2],[1,0],[1,1],[1,2],[2,0],[2,1]]),idx=np.arange(3))
        n,k=de.overlap(bank,[g],[0.,3.,6.],.2)
        self.assertEqual(n.tolist(),[3,3,2])
        self.assertEqual(k.tolist(),[3,1,1])
        a,b=de.nearest(np.array([.1,.8]),np.array([-3.,.32,.73,1.]))
        self.assertEqual(a.tolist(),[0,0,1,1])
        np.testing.assert_allclose(b,[3.1,.22,.07,.2])
