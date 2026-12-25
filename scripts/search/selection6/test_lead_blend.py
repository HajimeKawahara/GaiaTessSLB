"""Synthetic tests of a flux-weighted astrometric and spectroscopic orbit."""
import unittest

import numpy as np
from . import lead_binary as binary
from . import lead_blend as fit


class Blend(unittest.TestCase):
    def setUp(self):
        self.params=binary.Binary(40.753,.011,.013,.009,.969,27.39,2.45,1.26)

    def test_endpoints(self):
        m=self.params
        t=np.arange(-30.,40.)
        for w,dist in [(0.,m.a1),(1.,m.a1-m.a)]:
            x,y,_,_,v=m.state(t,dist)
            np.testing.assert_allclose(fit.mixture(m,t,w),[x,y,v],atol=1.e-12)

    def test_recovery(self):
        # Generate AL projections without using the residual function.
        m=self.params
        rng=np.random.default_rng(21113)
        t=np.sort(rng.uniform(-290.,1650.,64))
        theta=rng.uniform(-np.pi,np.pi,len(t))
        dx,dy=np.sin(theta),np.cos(theta)
        dt=(t-900.)/365.25
        design=np.column_stack([dx,dy,dx*dt,dy*dt,np.sin(t/365.25*2.*np.pi)])
        f=.013
        def positions(offset):
            u,v,_,_,w=m.state(t-835.+m.nearest(),offset)
            ang=theta-m.node
            return u*np.cos(ang)+v*m.ci*np.sin(ang),w
        one,rv=positions(m.a1)
        two,rv2=positions(m.a1-m.a)
        y=design@[.2,-.5,124.,-79.,5.5]+5.55*((1.-f)*one+f*two)
        al=(t,y,np.full_like(y,.034),design,0)
        ref=dict(clock='free',period_days=40.75,center_btjd=835.,h=.012,k=.012,ci=.01,
                 K=27.,node=2.45,primary_mass=m.mass,primary_radius=m.radius,plx_bias=-.05)
        for case,r in [('primary',0.),('half',.5*f)]:
            vel=(t[::2],((1.-r)*rv+r*rv2-11.3)[::2],np.full_like(t[::2],.8))
            q=fit.Problem(al,vel,ref,case).fit()
            self.assertAlmostEqual(q['plx'],5.55,places=7)
            self.assertAlmostEqual(q['beta'],f,places=7)
            self.assertAlmostEqual(q['gamma'],-11.3,places=7)
            self.assertLess(q['chi2'],1.e-10)

    def test_luminosity_sign(self):
        # Near the ascending node the secondary and primary move oppositely.
        m=self.params
        t=np.linspace(-20.,20.,501)
        g=m.m2/(m.mass+m.m2)
        a=fit.mixture(m,t,0.)
        b=fit.mixture(m,t,g)
        for u,v in zip(a,b,strict=True):
            self.assertLess(np.max(abs(v)),.0004*np.max(abs(u)))
