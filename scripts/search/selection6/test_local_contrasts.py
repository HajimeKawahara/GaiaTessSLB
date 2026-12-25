"""Positive/negative, missing data and shared leave-one-out diagnostics."""
import unittest

import numpy as np

from . import local_contrasts as lc


class Tests(unittest.TestCase):
    def setUp(self):
        t=np.arange(-12.,12.,1./144)
        baseline=np.random.default_rng(53).normal(0.,.002,len(t))
        y=baseline+(.1*(abs(t)<.07))
        self.series=np.stack((t,y,-y,t*0))

    def test_signed(self):
        r=lc.scan(self.series,1.,0.,100.,.2,0.)
        self.assertEqual(r['status'],'measured')
        self.assertGreater(r['pc4_left_snr'],10.)
        self.assertAlmostEqual(r['pc4_mean_snr'],-r['native_mean_snr'])
        self.assertLess(abs(r['pc4_mean_ppm']-1.e5),3000)
        self.assertEqual(r['pc4_mean_ge'],0)

    def test_inside_gap(self):
        curve=self.series[:,abs(self.series[0])>.03]
        self.assertEqual(lc.scan(curve,1.,0.,100.,.2,0.)['status'],'sampling')
        self.assertEqual(lc.scan(self.series,1.,0.,1.,.4,0.)['status'],'cycle overlap')

    def test_dip(self):
        t=self.series[0]
        flux=self.series[1]-.1*(abs(t)<.07)-.2*(abs(t+.21)<.08)
        y=lc.scan(np.stack((t,flux,flux,t*0)),1.,0.,100.,.2,0.)
        self.assertGreater(y['pc4_left_snr'],10.)
        self.assertLess(abs(y['pc4_right_snr']),3.)

    def test_shared_peak(self):
        a=lc.scan(self.series,1.,0.,100.,.2,0.)
        a['cycle']=7
        b=dict(a,cycle=2,pc4_mean_snr=1.,pc4_mean_ppm=1.,native_mean_ppm=1.)
        c=dict(a,pc4_mean_err=a['pc4_mean_err']*3)
        result=lc.combine([b,c,a])
        self.assertEqual(result['measured'],2)
        self.assertTrue(a['selected'] and b['selected'])
        self.assertFalse(c['selected'])
        self.assertEqual(result['best_cycle'],7)
        self.assertAlmostEqual(result['native_mean_other'],1./b['native_mean_err'])


if __name__=='__main__':
    unittest.main()
