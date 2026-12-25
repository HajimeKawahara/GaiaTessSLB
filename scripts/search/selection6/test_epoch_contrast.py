"""Calibration, timing and one-epoch-per-cycle checks."""
import unittest
import numpy as np
from . import epoch_contrast as ec


class PredictionTests(unittest.TestCase):
    def test_variance(self):
        row=dict(period_days=30.,center_btjd=1110.,sigma_period=.001,sigma_tc=.004,
                 covariance_pt=-.000002,chi2dof=4.,central_width_days=.30,duration_days=0.)
        t,sig,w,wider=ec.forecast(row,2)
        self.assertEqual(t,1170.)
        self.assertAlmostEqual(sig,.002*np.sqrt(12))
        self.assertEqual(w,.30)
        self.assertAlmostEqual(wider**2-w**2,12*sig**2)
        self.assertGreater(ec.forecast(row,-2)[1],sig)

    def test_shift(self):
        rng=np.random.default_rng(240)
        t=np.arange(0.,26.,.01)
        y=.012*t+rng.normal(0.,.0005,len(t))
        clear=ec.observe(ec.series(t,y,.01),10.,36.,.24)
        y[abs(t-10.)<=.12000001]+=.003
        pulse=ec.observe(ec.series(t,y,.01),10.,36.,.24)
        self.assertEqual(clear['status'],'measured')
        self.assertAlmostEqual(pulse['ppm']-clear['ppm'],3000.,places=4)
        self.assertGreater(pulse['snr'],10.)
        self.assertEqual(pulse['core'],24)
        self.assertEqual(ec.observe(ec.series(t,y,.01),10.,.5,.2)['status'],'phase dispersion')
        self.assertEqual(ec.observe(ec.series(t,y,.01),0.,36.,.24)['status'],'sampling')

    def test_adjacent_eclipse(self):
        rng=np.random.default_rng(182)
        t=np.arange(.001,28.,.005)
        y=rng.normal(0.,.0005,len(t))
        y[(t>10.13)&(t<10.28)]-=.02
        eclipse=ec.observe(ec.series(t,y,.005),10.,20.,.20)
        self.assertGreater(eclipse['snr'],15.)
        self.assertLess(abs(eclipse['far_snr']),3.)
        y[abs(t-10.)<.10]+=.002
        peak=ec.observe(ec.series(t,y,.005),10.,20.,.20)
        self.assertAlmostEqual(peak['far_ppm']-eclipse['far_ppm'],2000.,places=4)
        self.assertGreater(peak['far_snr'],8.)

    def test_aggregate(self):
        values=[(1,0,2,1.),(1,1,5,1.),(2,1,20,2.),(2,2,-2,1.)]
        rows=[dict(sector=s,cycle=n,ppm=y,error=e,snr=y/e,product='direct',status='measured',
                   sigma_btjd=.001,nominal_days=.1) for s,n,y,e in values]
        q=ec.summarize(rows)
        self.assertEqual((q['attempted'],q['tested'],q['positive']),(4,3,2))
        self.assertFalse(rows[2]['used'])
        self.assertAlmostEqual(q['snr'],5./np.sqrt(3))
        self.assertAlmostEqual(q['rise_drop'],0.)
        self.assertAlmostEqual(q['rise_elsewhere'],-2.)
        self.assertAlmostEqual(q['dip_drop'],7./np.sqrt(2))
