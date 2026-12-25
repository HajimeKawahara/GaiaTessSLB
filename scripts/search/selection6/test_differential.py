"""Regression tests for apparent sign changes and the pixel-level cross-check."""
from copy import copy
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.pixels.tic52869343 import pulse
from . import differential, six_visits
from .aperture_levels import levels
from .inverted_masks import mask
from .polarity import change
from .polarity_images import expected, summarize


class ReferenceTests(unittest.TestCase):
    def test_flip_in_physical_flux(self):
        rng=np.random.default_rng(448)
        times=np.arange(300)/144
        y,x=np.indices((7,7))
        aperture=np.hypot(x-3,y-3)<1.6
        for sign in (1,-1):
            a=70.+rng.normal(size=(len(times),7,7))*.1
            a[:,aperture]+=sign*5.
            a[150,3,3]+=3.
            a[165,3,3]-=3.
            r,t,b=levels(times,a,3.,3.,1./86400)
            self.assertEqual(r['negative'],sign<0)
            self.assertEqual(r['raw_negative'],sign<0)
            np.testing.assert_allclose(t,times)
            b['search_flux']=b['flux'].copy()
            s,z=change(dict(sector={},events=[]),b,r['negative'],r['raw_negative'])
            for key in b:
                np.testing.assert_allclose(z[key],sign*b[key])
                self.assertGreater(z[key][150],.025)
                self.assertLess(z[key][165],-.025)

    def test_undefined_reference(self):
        # Nonzero sky variation, exactly zero differences and exactly zero median.
        times=np.arange(80)/48
        images=np.broadcast_to(np.arange(80)[:,None,None],(80,7,7)).astype(float)
        with self.assertRaises(AssertionError):
            levels(times,images,3.,3.,1./48)

    def test_separate_signs_and_immutable_archive(self):
        e=dict(amplitude_ppm=-100.,sign=-1,local_snr=-12.,score=-7.,sap_amplitude_ppm=22.,
               sap_local_snr=1.5,time=2018.)
        a=dict(events=[e],sector=dict(orbital_harmonic_coefficients=[3.,-1.]))
        b=dict(flux=np.array([3.]),search_flux=np.array([1.]),sap=np.array([-6.]))
        q,z=change(a,b,True,False)
        self.assertEqual(q['sector']['orbital_harmonic_coefficients'],[-3.,1.])
        self.assertEqual(q['events'][0],dict(e,amplitude_ppm=100.,sign=1,local_snr=12.,score=7.))
        self.assertEqual(z['sap'][0],-6.)
        q,z=change(a,b,False,True)
        self.assertFalse(q['events'])
        self.assertEqual(z['sap'][0],6.)
        self.assertEqual(z['flux'][0],3.)
        q,z=change(a,b,True,True)
        self.assertEqual(q['events'][0]['sap_amplitude_ppm'],-22.)
        self.assertEqual(q['events'][0]['sap_local_snr'],-1.5)
        self.assertEqual(a['events'][0]['score'],-7.)
        self.assertEqual(a['sector']['orbital_harmonic_coefficients'],[3.,-1.])
        self.assertEqual(b['search_flux'][0],1.)
        self.assertEqual(b['sap'][0],-6.)

    def test_cycle_selection_keeps_signed_measurements(self):
        e=dict(center_btjd=10.,single_sector=None,period_days=5.)
        sector=dict(first_btjd=4.,last_btjd=15.,sector=95)
        self.assertEqual(list(expected(e,sector)),[(-1,5.),(0,10.),(1,15.)])
        self.assertEqual(list(expected(dict(e,single_sector=95),sector)),[(0,10.)])
        self.assertEqual(list(expected(dict(e,single_sector=94),sector)),[])
        rows=[]
        for n,value,error in [(0,7.,3.),(1,-1.,1.),(0,3.,1.)]:
            q=dict(cycle=n,status='measured')
            for mode in ('pc4','native','pc8'):
                q[mode+'_eps']=value
                q[mode+'_err']=error
            rows.append(q)
        rows.append(dict(cycle=2,status='sparse'))
        result=summarize(e,rows,20.44)
        self.assertEqual([q['selected'] for q in rows],[False,True,True,False])
        self.assertEqual(result['measured'],2)
        self.assertEqual(result['pc4_positive'],1)
        self.assertEqual(result['pc4_other'],-1.)
        self.assertAlmostEqual(result['pc4_tic_ppm'],1.e6)
        self.assertAlmostEqual(result['native_snr'],np.sqrt(2))
        self.assertNotIn('pc4_snr',summarize(e,[rows[-1]],None))


class DetectorTests(unittest.TestCase):
    @staticmethod
    def scene():
        rng=np.random.default_rng(2309)
        x,y=np.indices((7,7))
        center=np.array([3.,3.])
        def profile(z):
            v=np.exp(-((x-z[0])**2+(y-z[1])**2)/1.15)
            return v.ravel()/v.sum()
        field=rng.normal(size=x.shape)*12.+10.
        noise=rng.uniform(.3,.9,x.size)
        proj=differential.projector(field,noise,center)
        t=np.arange(-576,576)/48.
        delta=rng.normal(size=(len(t),x.size))*noise[None,:]
        return SimpleNamespace(times=t,pixels=field.ravel()+delta,cad=1./48,ref=field.ravel(),
                               profile=profile,center=center,proj=proj,noise=noise,sky=np.eye(2))

    def test_whitened_projection_and_exact_pulse_response(self):
        a=self.scene()
        x,y=np.indices((7,7))
        for term in (np.ones_like(x),x,y,*np.gradient(a.ref.reshape(x.shape))):
            np.testing.assert_allclose(a.proj@term.ravel(),0.,atol=1.e-11)
        b=differential.fit_target(copy(a))
        ctrl=differential.stats(b,0.,31.,.14,.75)
        original=differential.photo(b,0.,.14,.75,ctrl)
        for amplitude in (-35.,35.):
            c=copy(a)
            c.pixels=a.pixels+np.outer(amplitude*pulse(a.times,.14,a.cad),a.profile(a.center))
            c=differential.fit_target(c)
            result=differential.photo(c,0.,.14,.75,differential.stats(c,0.,31.,.14,.75))
            for mode in ('native','pc4','pc8'):
                self.assertAlmostEqual(result[mode+'_eps']-original[mode+'_eps'],amplitude,places=8)
                self.assertAlmostEqual(result[mode+'_err'],original[mode+'_err'],places=8)

    def test_mask_width_zero_and_neighbor(self):
        a=self.scene()
        ephem=dict(center_btjd=0.,period_days=4.,nearest=dict(east=.3,north=-1.))
        b=mask(a,ephem,0.,False,'catalog')
        np.testing.assert_array_equal(a.times,b.times)
        np.testing.assert_allclose(b.proj@a.profile(a.center+[.3,-1.]),0.,atol=1.e-11)
        first=mask(a,ephem,.22,False,'single')
        both=mask(a,ephem,.22,True,'single')
        self.assertNotIn(0.,first.times)
        self.assertIn(2.,first.times)
        self.assertNotIn(2.,both.times)
        self.assertIn(2.25,both.times)

    def test_undersampled_or_no_comparisons(self):
        a=self.scene()
        t=a.times[abs(a.times)>.10]
        self.assertIsNone(six_visits.fit(t,0.,a.cad,.06,.75))
        b=differential.fit_target(a)
        b.times=b.times[:24]
        with self.assertRaisesRegex(ValueError,'comparison windows'):
            differential.stats(b,0.,31.,.12,.75)


if __name__=='__main__':
    unittest.main()
