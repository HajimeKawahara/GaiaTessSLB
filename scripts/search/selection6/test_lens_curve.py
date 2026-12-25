import unittest
import numpy as np
from . import lens_curve as lc
from .chord_test import chord


class CorrelatedCurve(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(454)
        x=np.arange(740)/120.
        self.t=x[(x<2.)|(x>2.6)]
        self.a=np.column_stack((self.t,rng.standard_normal((len(self.t),6))))

    def test_precision(self):
        t=self.t[::5]
        for h in (0.,.8,32.):
            l,det=lc.precision(t,.25,h)
            matrix=np.eye(len(t))+h*h*np.exp(-abs(t[:,None]-t)/.25)
            np.testing.assert_allclose(np.linalg.slogdet(matrix)[1],det,rtol=1.e-10)
            np.testing.assert_allclose(lc.apply(l,h,t),np.linalg.solve(matrix,t),rtol=1.e-8,atol=1.e-11)
            if h:
                diag,coef=lc.reverse(l,len(t))
                op=lc.apply(l,h,np.eye(len(t)))
                np.testing.assert_allclose(diag,(1.-np.diag(op))/h**2,atol=1.e-12)
                for i,j in [(3,4),(17,25),(40,100)]:
                    self.assertAlmostEqual(-op[i,j]/h**2,diag[j]*np.prod(coef[i:j]),places=10)

    def test_dense(self):
        center=np.array([0.,.994,2.18,3.7,4.503])
        t=self.t
        for h in (0.,2.,13.):
            x=lc.design(self.a)
            c,_=lc.make(self.a,1./120.,(.37,h,1.72))
            details=lc.parts(c,center,.32,.78)
            p=np.linalg.inv(np.eye(len(t))+h*h*np.exp(-abs(t[:,None]-t)/.37))
            w=p-(p@x)@np.linalg.solve(x.T@p@x,x.T@p)
            for j,v in enumerate(center):
                template=chord(t,v,.32,c.cad,.78)
                if j in (0,2):
                    self.assertFalse(details[j,3])
                else:
                    self.assertTrue(details[j,3])
                    power=template@w@template
                    self.assertAlmostEqual(template@w@self.a[:,1]/power,details[j,0],places=8)
                    self.assertAlmostEqual(1.72/power**.5,details[j,1],places=8)
                    self.assertAlmostEqual(details[j,2],1.,places=7)

    def test_full_map(self):
        self.a[:,1]+=50.*chord(self.t,4.6,.25,1./120.,.9)
        c,info=lc.make(self.a,1./120.)
        g=lc.map_times(c,1,.25,.9,14.)
        self.assertGreater(info['trim'],0)
        self.assertGreater(len(g.y),100)
        self.assertAlmostEqual(g.center[g.scores[:,0].argmax()],4.6,delta=.02)
        v=lc.exact(g,4.6)
        self.assertEqual(v['status'],'measured')
        self.assertAlmostEqual(v['ppm'],50.,delta=1.)
        self.assertEqual(lc.exact(g,2.3)['status'],'gap')
