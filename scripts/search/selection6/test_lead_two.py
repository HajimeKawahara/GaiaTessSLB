"""Linear-response and covariance checks for the common two-clock model."""
import unittest
import numpy as np
from . import lead_two as l


class Chronology(unittest.TestCase):
    def test_response(self):
        rng=np.random.default_rng(108)
        t=np.arange(2.,18.,.006)
        pc=rng.normal(size=(len(t),4))
        centers=(10.,9.37)
        widths=(.244,.286)
        mu=(.854,1.)
        y=333.+5*t**2+pc[:,0]*50.
        for c,w,m,a in zip(centers,widths,mu,[280.,-116.],strict=True):
            y+=a*l.chord(t,c,w,.006,m)
        b=l.paired(t,y,pc,.006,centers,widths,mu)
        self.assertFalse(b.T[b.train].any())
        amp,C=l.solve(b,dict(noise=4.,ratio=2.3,length=.3))
        np.testing.assert_allclose(amp,[280.,-116.],atol=1.e-6)
        self.assertGreater(np.linalg.det(C),0.)

    def test_amplitude(self):
        h=np.array([250.,-130.])
        C=np.array([[36.,12.],[12.,25.]])
        out=l.stats(h,C)
        self.assertAlmostEqual(out['improvement']-(out['up_alone']/out['up_alone_error'])**2,out['down_z']**2)
        rows=[{'raw_'+k:v for k,v in out.items()} for _ in range(3)]
        fit=l.combine(rows,'raw',250.)
        self.assertAlmostEqual(fit['up'],250.)
        self.assertAlmostEqual(fit['improvement'],3.*out['improvement'])
        self.assertAlmostEqual(fit['down_error'],5./np.sqrt(3.))
        self.assertAlmostEqual(fit['chi2'],0.)
        self.assertAlmostEqual(fit['cost_expected'],0.)

    def test_extra_covariance(self):
        rng=np.random.default_rng(71)
        pairs=[(np.array([.04,3.])*rng.normal(size=2),np.eye(2)) for _ in range(140)]
        _,cov=l.inflate(pairs)
        self.assertGreater(cov[1,1],4.)
        self.assertGreaterEqual(np.linalg.eigvalsh(cov)[0],.999999)
