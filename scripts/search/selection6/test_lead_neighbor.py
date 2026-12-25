import unittest
import numpy as np
from types import SimpleNamespace

from . import neighbor_psf as psf, lead_neighbor as analysis


class NeighborTest(unittest.TestCase):
    def test_photometry(self):
        # The real data can have a masked saturation trail and a sloping halo.
        par=np.array([.05,-.1,1.6,.1,.15,2.6])
        x=psf.XX+.21
        y=psf.YY-.18
        dx,dy=3.4,10.5
        P=psf.profile(x,y,par)
        R=np.hypot(x-dx,y-dy)
        z=2500.*P+90.+15*x-10*y+.2*x*y+100.*(10./R)**3
        a=SimpleNamespace(x=x,y=y,z=z,r=np.hypot(x,y),usable=(x<3.))
        s=SimpleNamespace(patches={2:a},xy=np.array([[dx,dy],[0.,0.],[0.,0.]])-par[:2]*np.array([[1],[0],[0]]),
                 noise=8.,gain=6.)
        for mode in ('halo','core','wing','shift'):
            r=psf.measure(s,2,par,mode)
            self.assertAlmostEqual(r['rate'],2500.,places=5)
            self.assertLess(r['retained'],1.)
            self.assertGreater(r['error'],0.)

    def test_area(self):
        y,x=np.indices((141,141),dtype=float)-70.
        centered=psf.profile(x,y,[.25,-.13,1.8,.17,-.15,3.5])
        self.assertTrue(np.isclose(centered.sum(),1.,atol=3.e-6))

    def test_repeated_controls(self):
        # Multiple observations in one night, same comparison nights.
        observations=[]
        raw={}
        controls=[51,52,53,54,55]
        for j in controls:
            raw[j]=dict(flux=100.,night=j,error=.5)
        for j,n in enumerate([1,2,2,2,3,4],1):
            h=.6+.05*j
            y=100.+10.*h
            raw[j]=dict(flux=y,night=n,error=1.)
            a=dict(raw[j],pid=j,position=2,filter='zr',method='halo',clock='dense',
                   reference=' '.join(map(str,controls)),member='2',normalization=100.,
                   weight=h,cycle=n,baseline=100.,fraction=.1*h,median_fraction=.1*h)
            observations.append(a)
        test,omissions=analysis.summarize(observations,raw,raw,{(2,'dense'):(.1,.02)})
        self.assertAlmostEqual(test['measured'],.1)
        self.assertAlmostEqual(test['nominal_difference'],0.)
        self.assertEqual(test['nights'],4)
        self.assertEqual(len(omissions),9)
        self.assertTrue(all(abs(q['amplitude']-.1)<1.e-10 for q in omissions))
        self.assertGreater(test['formal'],0.)
        self.assertLess(test['error'],1.e-10)


if __name__=='__main__':
    unittest.main()
