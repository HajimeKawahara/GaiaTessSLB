"""Regression tests for an independent moving flux at each exposure."""
import unittest
import numpy as np
from .moving_flux import weights


class MovingTests(unittest.TestCase):
    def test_no_asteroid(self):
        t=np.linspace(-1.,1.,55)
        base=np.vander(t,3)
        h=(abs(t)<.15).astype(float)
        s=np.exp(-np.arange(-5,6)**2/1.3)
        w,ratio=weights(np.eye(11),s,np.zeros((len(t),1,11)),h,base)
        self.assertAlmostEqual(ratio,1.)
        projection=h-base@np.linalg.lstsq(base,h,rcond=None)[0]
        np.testing.assert_allclose(w,np.outer(projection,s)/((projection@projection)*(s@s)),atol=1.e-12)

    def test_unknown_moving_flux_with_drift(self):
        # Both sources overlap at the center. The lost contrast there must
        # not be treated as an independent positive measurement.
        t=np.linspace(-1.,1.,71)
        base=np.vander(t,3)
        h=np.exp(-t*t/.05)
        x=np.arange(-6.,7.)
        star=np.exp(-x*x/1.3)
        dx=x[None,:]-6*t[:,None]
        moving=np.exp(-dx*dx/1.3)
        nuisance=np.stack([moving,dx*moving],axis=1)
        p=np.eye(len(x))-np.ones((len(x),len(x)))/len(x)
        rng=np.random.default_rng(20261223)
        amplitudes=rng.uniform(0,20_000,size=len(t))
        image=(np.outer(h*871.,star)+amplitudes[:,None]*moving+np.cos(t[:,None]*53)*dx*moving*70
               +base@rng.normal(0.,30.,size=(3,len(x)))+rng.normal(0.,40.,size=(len(t),1)))
        w,fraction=weights(p,star,nuisance,h,base)
        self.assertAlmostEqual(np.sum(w*image),871.,places=8)
        self.assertLess(fraction,1.)
        self.assertGreater(fraction,0.)
        # Other pixels still constrain the trend. The stellar flux at
        # perfect overlap must carry no weight.
        np.testing.assert_allclose(w[len(t)//2]@star,0.,atol=1.e-10)

    def test_perfect_overlap_unidentifiable(self):
        t=np.linspace(-1.,1.,41)
        h=(abs(t)<.15).astype(float)
        s=np.array([1.,3.,1.])
        with self.assertRaises(ValueError):
            weights(np.eye(3),s,np.broadcast_to(s,(len(t),1,3)),h,np.vander(t,3))
