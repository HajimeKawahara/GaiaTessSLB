"""Regression tests for the additional single-epoch search."""
import unittest

import numpy as np
from .anchor_clocks import opportunities,representatives
from .anchor_results import measurements


def visit(n,sector,y,ok=True):
    return dict(sector=str(sector),cycle=str(n),selected=str(ok),status='measured',sign='1',
                pc4_eps=y,pc4_err=1.,pc4_snr=y,native_eps=y,native_err=1.,native_snr=y,
                ppm=y,error_ppm=1.,snr=y,center_btjd=2300.+n*4.,coverage=1.,masked=False)


class AnchorTests(unittest.TestCase):
    def test_distinct_cycles(self):
        row=dict(tic_id='100',seed_sector='25')
        q=measurements(row,[visit(0,25,8),visit(1,25,-1),visit(2,26,3),visit(2,27,2,False)],10.,False)
        self.assertAlmostEqual(q['seed_amplitude'],80.)
        self.assertAlmostEqual(q['other_amplitude'],10.)
        self.assertEqual(q['other_positive'],1)
        self.assertEqual(q['outside_available'],1)
        self.assertAlmostEqual(q['outside_amplitude'],30.)
        self.assertAlmostEqual(q['outside_delta'],-5./np.sqrt(2))
        self.assertAlmostEqual(q['other_drop1'],-1.)

    def test_compromised(self):
        row=dict(tic_id='63082902',seed_sector='44')
        v=[visit(0,44,5),visit(1,46,22),visit(-1,44,3)]
        q=measurements(row,v,1.e5,True)
        self.assertEqual(q['other_amplitude'],3.)
        self.assertEqual(q['outside_available'],0)
        self.assertEqual(q['other_positive'],1)
        with self.assertRaises(AssertionError):
            measurements(row,v+[visit(-1,45,-1)],1.e5,True)
        self.assertFalse(measurements(row,v[1:],1.e5,True)['seed_measured'])

    def test_duration_and_scale(self):
        z=dict(period=np.array([5.,3.,4.,8.,9.,2.,1.]),duration=np.ones(7)*.2,t0=np.zeros(7),
               m2=np.ones(7),detached=np.array([1,1,1,1,1,1,0],bool),impact=np.zeros(7),
               usable=np.ones(7,bool),amplitude_point=np.ones(7)*.001,amplitude=np.ones(7)*.001)
        z['duration'][0]=1.
        z['t0'][3]=1.
        z['amplitude_point'][1]=.00001
        params=dict(center_btjd=0.,duration_days=.14,primary_scale='FLAME',raw_ppm=1000.,raw_snr=5.)
        stats,q=representatives(z,params)
        self.assertEqual(stats['duration_contact'],4)
        self.assertEqual(stats['point_compatible'],3)
        self.assertEqual([v['period_days'] for v in q],[4.,2.,9.])
        stats,q=representatives(z,dict(params,raw_ppm=-1.,raw_snr=-2.))
        self.assertEqual(stats['draw_basis'],'width')
        self.assertEqual(stats['kept'],4)
        stats,q=representatives(dict(z,impact=np.ones(7)),params)
        self.assertEqual(q,[])
        self.assertEqual(stats['draw_basis'],'none')

    def test_boundaries(self):
        row=dict(center_btjd=10.,period_days=5.)
        stamps={1:dict(first_btjd=0.,last_btjd=10.),2:dict(first_btjd=14.,last_btjd=19.)}
        self.assertEqual(list(opportunities(row,stamps)),[(1,-2,0.),(1,-1,5.),(1,0,10.),(2,1,15.)])


if __name__=='__main__':
    unittest.main()
