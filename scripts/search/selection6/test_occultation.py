"""Cross-check timing, exposure integration, and the conditional likelihood."""
import unittest
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.integrate import quad
from . import lead_binary as binary,lead_profile,occultation as oc,lens_curve as lc


class Timing(unittest.TestCase):
    def test_contacts(self):
        for h,k,ci in ((0.,0.,0.),(.015,-.002,.012),(-.004,.011,-.003)):
            a=binary.Binary(40.75,h,k,ci,.968,27.4,2.35,1.282)
            delay,b,edges=oc.conjunction(a)
            x=delay+a.nearest()
            minimum=minimize_scalar(lambda t:a.distances(t)[0]**2,bounds=(.4*a.p,.6*a.p),
                                    method='bounded',options={'xatol':1.e-10})
            self.assertTrue(minimum.success)
            self.assertAlmostEqual(x,minimum.x,places=5)
            self.assertAlmostEqual(b,a.distances(x)[0],places=9)
            for i,u in enumerate(edges):
                z,los=a.distances(x+u)
                self.assertLess(los,0.)
                w=a.radius_wd()/a.radius
                self.assertAlmostEqual(z,1.+(w if i in (0,3) else -w),places=9)
            if not (h or k):
                self.assertAlmostEqual(delay-a.p/2.,2.*(a.a-2.*a.a1)/binary.C,places=8)

    def test_hour(self):
        for cad in [1./48.,1./432.,1./720.]:
            t=np.arange(-.72,.72,cad)
            x=lead_profile.basis(t,cad)
            self.assertLessEqual(x.min(),1.e-14)
            self.assertTrue(np.all(x>=0.))
            self.assertTrue(np.all(x.sum(axis=1)<1.00000001))
            np.testing.assert_allclose(x.sum(axis=0)*cad,1./24.)

    def test_integral(self):
        contacts=np.array([[-.14,-.133,.13,.145],[-.109,-.106,.106,.109]])
        x=np.linspace(-.19,.17,51)
        values=oc.integral(x[None,:],contacts)
        for (a,b,c,d),row in zip(contacts,values,strict=True):
            def f(u):
                return min(max((u-a)/(b-a),0.),max((d-u)/(d-c),0.),1.)
            for t,y in zip(x,row,strict=True):
                q=quad(f,-.3,t,points=[v for v in (a,b,c,d) if v<t])[0]
                self.assertAlmostEqual(y,q,places=10)

    def test_chi(self):
        rng=np.random.default_rng(89044)
        cad=.013
        t=np.arange(190)*cad
        t=t[(t<1.2)|(t>1.65)]
        windows=np.tile([-.133,-.126,.137,.142],(4,1))
        epochs=np.array([.24,.78,1.42,2.78])
        data=np.column_stack((t,rng.standard_normal((len(t),6))))
        design=lc.design(data)
        h=3.5
        c,_=lc.make(data,cad,(.085,h,1.3))
        cov=np.eye(len(t))+h**2*np.exp(-abs(t[None,:]-t[:,None])/.085)
        p=np.linalg.inv(cov)
        part=oc.evaluate(c,epochs,windows)
        self.assertFalse(np.any(part[2:,3]))
        for j,tc in enumerate(epochs[:2]):
            self.assertTrue(part[j,3])
            a,b,d,e=windows[j]
            def anti(r):
                u=np.maximum(r-a,0.)**2-np.maximum(r-b,0.)**2
                v=np.maximum(r-d,0.)**2-np.maximum(r-e,0.)**2
                return .5*(u/(b-a)-v/(e-d))
            pulse=(anti(t-tc+.5*cad)-anti(t-tc-.5*cad))/cad
            X=np.column_stack((pulse,design))
            covar=np.linalg.inv(X.T@p@X)
            value=covar@X.T@p@data[:,1]
            self.assertAlmostEqual(part[j,0],value[0],places=8)
            self.assertAlmostEqual(part[j,1],1.3*covar[0,0]**.5,places=8)
            self.assertAlmostEqual(part[j,2],1.,places=8)
