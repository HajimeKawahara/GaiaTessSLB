"""Sign, units and resampling checks for the stacked spectral diagnostics."""
import unittest

import numpy as np
from . import ca_panel as orbit
from . import rvs_score as sc


class VelocityTest(unittest.TestCase):
    def test_scale(self):
        self.assertAlmostEqual(orbit.amplitude(365.25,0.,90.,2.,2.),29.78525,places=4)
        self.assertIsNone(orbit.amplitude(3.,.1,80.,2.,-1.))
        self.assertAlmostEqual(orbit.amplitude(7.,.8,30.,2.,2.),
                               orbit.amplitude(7.,0.,90.,2.,2.)*.5/.6)

    def test_approach(self):
        # For the convention used here the primary's line of sight
        # distance peaks when the companion is in front.
        r=dict(period_days=10.,eccentricity=0.,omega_rad=np.pi/2,periastron_btjd=0.)
        v=orbit.waveform(r,[-2.5,0.,2.5])
        np.testing.assert_allclose(v,[1.,0.,-1.],atol=1.e-8)
        self.assertGreater(sc.LAM[sc.lines(sc.LAM,120,sc.TRIPLET[1]).argmax()],sc.TRIPLET[1])

    def test_time_block(self):
        t=np.array([1.01,1.2,1.6,7.1,7.21,12.])
        np.testing.assert_array_equal(sc.groups(t),[0,0,0,1,1,2])
        q=sc.block_weights(t,31,172)
        np.testing.assert_array_equal(q[:,0],q[:,2])
        np.testing.assert_array_equal(q[:,3],q[:,4])
        np.testing.assert_array_equal(q[:,[0,3,5]].sum(axis=1),3)

    def test_injected(self):
        x=sc.LAM
        base=1.+.001*(x-858.)+.0007*(x-858.)**2
        f=np.cos(2.*np.pi*np.arange(16)/16)
        true_k=-71.
        gamma=17.
        v=gamma+true_k*f
        y=np.broadcast_to(base,(len(f),len(x))).copy()
        for j,line in enumerate(sc.TRIPLET):
            y-=.45*sc.STRENGTH[j]*sc.lines(x,v,line)
        e=np.full_like(y,.05)
        y[3,2::17]=np.nan
        q,n,nkeep=sc.prepare(y,e)
        results,grid,lines=sc.profiles(q,f,abs(true_k))
        self.assertAlmostEqual(results['free'][0],true_k,delta=.75)
        self.assertAlmostEqual(results['free'][1],gamma,delta=.75)
        self.assertLess(results['constant'][2],results['reversed'][2])
        self.assertLess(results['predicted'][2],results['reversed'][2])
        self.assertEqual(len(lines),3)
        self.assertAlmostEqual(max(grid,key=grid.get),true_k,delta=2.)
        weights=sc.block_weights(np.arange(len(f))*5.,15,61248)
        k,g,z,d=sc.resample(q.sum(axis=1),f,abs(true_k),weights,results)
        np.testing.assert_allclose(k,true_k,atol=1.)
        np.testing.assert_allclose(g,gamma,atol=1.)
        self.assertTrue(np.all(d['reversed']>d['constant']))

    def test_interp(self):
        n=7
        ab=np.random.default_rng(234).normal(size=(2,n,len(sc.V)))
        vel=np.linspace(-127.,37.45,n)
        ans=sc.values(ab,vel)
        for j in range(2):
            for k in range(n):
                self.assertAlmostEqual(ans[j,k],np.interp(vel[k],sc.V,ab[j,k]))
