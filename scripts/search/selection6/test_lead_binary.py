"""Independent checks on lensing geometry, source integration and light time."""
from math import pi
import unittest

import numpy as np
from scipy.integrate import quad

from . import lead_binary as b
from . import rv,dynamics


class Physical(unittest.TestCase):
    def binary(self,ci=.011):
        return b.Binary(40.755,.015,-.012,ci,.968,27.4,2.35,1.282)

    def test_kinematics(self):
        model=self.binary()
        t=np.linspace(-2500.,1542.,218)
        x,y,dx,dy,v=model.state(t,model.a1)
        t_emit=t-y*model.si/b.C
        f,g=dynamics.axes(t_emit,model.p,model.e,model.w,-model.dt)
        np.testing.assert_allclose([x,y],model.a1*np.array([f,g]),atol=3.e-13)
        test=rv.rv([model.p,model.K,model.e,model.w,-model.dt,0.],t_emit)
        np.testing.assert_allclose(v,test,atol=2.e-10)
        a=model.state(t+1.e-4,model.a1)
        c=model.state(t-1.e-4,model.a1)
        for j,velocity in enumerate([dx,dy]):
            np.testing.assert_allclose((a[j]-c[j])/.0002,velocity,atol=2.e-10)
        f=model.p*model.K**3*(1.-model.e**2)**1.5*1.036149e-7
        self.assertAlmostEqual(f,(model.si*model.m2)**3/(model.mass+model.m2)**2,places=6)

    def test_centers(self):
        for ci in (-.01,0.,.01):
            m=self.binary(ci)
            dt=m.nearest()
            x,y,a,c=m.relative(dt)
            self.assertLess(abs(x*a+y*c*ci*ci),1.e-14)
            self.assertGreater(y,0.)
            self.assertLess(dt,0.)
            for t in m.contact(dt):
                self.assertAlmostEqual(m.distances(t+dt)[0],1.,places=9)
            self.assertAlmostEqual(m.distances(dt)[0],abs(ci)*m.a*(1-m.e**2)/((1+m.k)*m.r),places=6)

    def test_annulus(self):
        re=np.array([.005,.01,.025,.07])
        for p in (0.,.012,.3,.8,1.,1.1,2.5):
            for e in re:
                outer=(1.+np.sqrt(1.+4.*e**2))*.5
                inner=e*e/outer
                exact=outer**2-max(p*e,inner)**2-1.
                self.assertLess(abs(b.finite(0.,e,p*e,0.)-exact),2.e-11)

    def test_ring(self):
        for z in (0.,.1,.95,1.,1.01,2.):
            for a in (0.,.01,.5,.95,1.05,1.5):
                if abs(z-a)>=1.:
                    continue
                upper=pi if z+a<=1. else np.arccos((z*z+a*a-1.)/(2.*z*a))
                for u in (0.,.6,1.):
                    def f(theta):
                        return 1.-u+u*np.sqrt(max(0.,1.-z*z-a*a+2.*z*a*np.cos(theta)))
                    test=quad(f,0.,upper,epsabs=1.e-11)[0]
                    self.assertAlmostEqual(b.intensity(z,a,u),test,places=9)

    def test_sampling(self):
        for ci in (0.,-.011,.020):
            m=self.binary(ci)
            t=np.linspace(-.33,.33,73)
            for cad in (.020833,.002315):
                a,h=b.exposure(m,t,cad)
                y,g=b.exposure(m,t,cad,space=26,time=16)
                np.testing.assert_allclose(a,y,atol=.04)
                self.assertLess(abs(h-g),.001)
                self.assertTrue(np.all(a>=0.))
