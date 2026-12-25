"""Algebra, angle conventions and independence of omitted Gaia epochs."""
import unittest

import numpy as np

from . import sky_stability as sky,rv,dynamics


class SkyTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(733)
        t=np.sort(rng.uniform(0.,1300.,96))
        angle=rng.uniform(0.,np.pi*2.,len(t))
        base=np.c_[np.sin(angle),np.cos(angle),np.sin(angle)*t/365,np.cos(angle)*t/365,rng.normal(size=len(t))]
        self.t,self.base=t,base

    def test_gap(self):
        ix=sky.groups(np.array([7.2,-2.6,3.2,1.3,7.5,11.6,3.2]))
        np.testing.assert_array_equal(ix,[1,0,0,0,1,2,0])

    def test_orientation(self):
        t,b=self.t,self.base
        p,e,tp=25.,.3,700.
        design=sky.orbit_design(t,b,p,e,tp)
        par=np.array([.12,.07,.95,.18,.23,.4,-.7])
        for omega in [1.56,-.342,6.05]:
            for ci in [-.83,0.,.41]:
                y=dynamics.apparent(t,b,p,e,omega,tp,ci)@par
                beta=np.linalg.lstsq(design,y,rcond=None)[0]
                axis,recover,w=sky.orientation(beta)
                self.assertAlmostEqual(recover,abs(ci))
                self.assertAlmostEqual(axis,np.linalg.norm(par[5:]))
                self.assertAlmostEqual(np.sin(w-omega),0.)
                times=tp+rv.fore(p,e,omega)+np.asarray([112,193])*p
                np.testing.assert_allclose(sky.offsets(times,p,e,tp,w),0.,atol=1.e-8)

    def test_whole_node(self):
        # A solution may use either node but may not switch between two visits.
        times=np.asarray([rv.fore(15.,.08,w) for w in [0.,np.pi]])
        apart=abs(times[1]-times[0])
        actual=max(abs(sky.offsets(times,15.,.08,0.,0.)))
        self.assertAlmostEqual(actual,min(apart,15.-apart))
        self.assertGreater(actual,0.)

    def test_recovery(self):
        t,b=self.t,self.base
        p,e,w,tp=151.,.37,-.91,572.
        c=tp+rv.fore(p,e,w)
        y=dynamics.apparent(t,b,p,e,w,tp,0.)@np.array([.1,.2,-.3,.4,.5,-.4,.2])
        r=dict(period_days=p,center_btjd=c,duration_days=.3,cycles='-3 5 8 9')
        start=dict(p=p+.04,dp=.1,omega=w+.02,tp=tp-.6,e=e-.01)
        train=np.arange(len(t))>=8
        fits=[]
        for u in (y,y+np.where(train,0.,1.)):
            test=sky.problem(r,start,(t,u,np.full(len(t),.05),b,9*len(t)))
            fits.append(test(train))
        self.assertGreater(fits[0][0][0]['held_chi2'],10)
        for i in (1,2):
            clean,perturbed=fits[0][i][0],fits[1][i][0]
            self.assertLess(clean['held_chi2'],1.e-8)
            self.assertAlmostEqual(clean['period'],p)
            self.assertLess(clean['widths'],1.e-6)
            self.assertAlmostEqual(perturbed['held_chi2'],8*20**2,places=4)
            self.assertEqual(clean['train_chi2'],perturbed['train_chi2'])
            self.assertEqual(clean['period'],perturbed['period'])

    def test_linear_weight(self):
        y=np.array([1.,2.,0.,7.])
        f,r,rank,_=sky.linear(np.ones((4,1)),y,np.array([1.,.5,1.,1.]),np.arange(4)<3)
        self.assertEqual(rank,1)
        self.assertAlmostEqual(f[0],1.5)
        np.testing.assert_allclose(r,[.5,-1.,1.5,-5.5])
