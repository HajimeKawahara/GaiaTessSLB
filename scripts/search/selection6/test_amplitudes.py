"""Independent small examples for predictive discrepancies."""
import unittest

import numpy as np
from .amplitude_tests import calculate


def entry(c,s,y,d=1.):
    return dict(cycle=c,sector=s,pc4_eps=y,pc4_err=d,pc4_snr=y/d,center_btjd=1000.,
                coverage=1.,masked='False')


class PredictionTests(unittest.TestCase):
    def test_same_sector(self):
        m,p=calculate([entry(1,4,4.),entry(2,4,3.)],2.)
        self.assertAlmostEqual(m['amplitude'],7.)
        self.assertAlmostEqual(m['cycle_gain'],23.)
        self.assertNotIn('sector_gain',m)
        self.assertEqual(p[1]['cycle_expect'],8.)
        self.assertAlmostEqual(m['cycle_lowest'],-1/np.sqrt(2))

    def test_other_sector(self):
        m,p=calculate([entry(1,4,1.),entry(2,4,3.),entry(3,5,-2.,2.)],1.)
        self.assertAlmostEqual(p[2]['sector_expect'],2.)
        self.assertAlmostEqual(p[2]['sector_uncertainty'],1/np.sqrt(2))
        self.assertAlmostEqual(m['sector_gain'],-3.)
        self.assertAlmostEqual(m['drop2'],-1.)
        self.assertEqual(m['cycle_worst'],3)
        self.assertEqual(p[1]['sector_train'],1)

    def test_absent(self):
        q,v=calculate([],1.)
        self.assertEqual(q['available'],0)
        self.assertEqual(v,[])
        q,v=calculate([entry(1,1,0.)],1.)
        self.assertEqual(q['positive'],0)
        self.assertNotIn('drop1',q)
        with self.assertRaises(AssertionError):
            calculate([entry(1,2,1.),entry(1,3,1.)],1.)

    def test_missed_pulses(self):
        m,p=calculate([entry(1,1,20.),entry(2,2,0.),entry(3,2,20.),entry(4,2,0.)],1.)
        self.assertAlmostEqual(m['sector_lowest'],-20./np.sqrt(2))
        self.assertEqual(m['cycle_inconsistent'],4)
        self.assertEqual(m['drop2'],0.)
        self.assertGreater(m['snr'],10.)


if __name__=='__main__':
    unittest.main()
