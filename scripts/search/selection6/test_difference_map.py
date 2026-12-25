"""Tests for fixed-time difference-image operators."""
import unittest
from types import SimpleNamespace
import numpy as np
from . import difference_map as dm
from .six_visits import fit


class MapTests(unittest.TestCase):
    def test_temporal_response(self):
        t=np.arange(-2.,2.,.01)
        m=fit(t,0.,.01,.22)
        comp=np.column_stack((np.cos(t),np.sin(10*t)))
        for j in (0,2):
            w,k=dm.op(m,comp[:,:j])
            np.testing.assert_allclose(w@m.h,1.)
            np.testing.assert_allclose(w@m.base,0.,atol=1.e-9)
            np.testing.assert_allclose(w@comp[m.sl,:j],0.,atol=1.e-9)
            self.assertAlmostEqual(1/k,np.linalg.norm(w))
        self.assertIsNone(dm.op(m,np.pad(m.h,(m.sl.start,len(t)-m.sl.stop))[:,None]))

    def test_fixed_injection(self):
        rng=np.random.default_rng(45)
        t=np.arange(-18.,18.,.01)
        models=[fit(t,p,.01,.2) for p in np.arange(-16.,16.,.6)]
        profiles=np.array([[1.,.3,0.,.1],[.5,.6,.2,0.],[.4,0.,.5,.4],[.6,.1,.3,.1]])
        a=SimpleNamespace(pixels=rng.normal(size=(len(t),4)),ref=np.zeros(4))
        def measure():
            return dm.information(a,models,np.empty((len(t),0)),profiles,500.,np.eye(4))
        # Only the first time is used here. Ensure that no control overlaps it.
        models.pop(1)
        original=measure()
        m=models[0]
        a.pixels[m.sl]+=m.h[:,None]*profiles[1]*.5
        extra=measure()
        np.testing.assert_allclose(extra.numerator[0]-original.numerator[0],1000.*original.expected[:,1])
        for src,nulled,expected in [(0,1,0.),(1,0,1000.),(1,2,1000.)]:
            x=dm.residual(original,src,nulled)
            y=dm.residual(extra,src,nulled)
            self.assertAlmostEqual(y[0][0]-x[0][0],expected)
            self.assertAlmostEqual(x[1],y[1])

    def test_combine(self):
        rng=np.random.default_rng(67)
        data=[]
        idx=[np.arange(9),np.arange(9)]
        for _ in idx:
            h=rng.normal(size=(5,6))
            x=rng.normal(size=(9,6))
            data.append(SimpleNamespace(numerator=x@h.T,denominator=np.sum(h**2,axis=1),
                                       expected=h@h[:3].T,d=x,h=h))
        z,d,g=dm.combine(data,idx)
        H=np.hstack([r.h for r in data])
        D=np.hstack([r.d for r in data])
        np.testing.assert_allclose((D@H.T)/np.linalg.norm(H,axis=1),z)
        np.testing.assert_allclose(g*np.sqrt(d)[:,None],H@H[:3].T)
        result=dm.pair(data,idx,1,0)
        self.assertTrue(0<=result['off_ge']<=8)

    def test_sky_injection(self):
        xy=np.array([[0.,0.],[3.,4.],[2.,-1.]])
        z=np.zeros((2,3))
        z[:,1]=9.
        k,p,r=dm.inject(z,xy,np.array([.5,.05,0.]),50.)
        np.testing.assert_array_equal(r,[0.,0.])
        np.testing.assert_array_equal(p,[25.,25.])
        self.assertEqual(dm.locate(z,xy)[2][0],5.)
