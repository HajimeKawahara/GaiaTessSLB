"""Tests for prediction, time matching and the archived control distributions."""
import unittest

import numpy as np
from astropy.time import Time

from . import CAT, OUT
from .clock_scan import gather
from .lead import calendar
from .paired import pair
from .roster import records
from .season_test import PRIMARY, crossfit, predict, seasons


class HeldOutTests(unittest.TestCase):
    def test_gap(self):
        parts=seasons({1:(1000,1003),2:(1183,1213),3:(1393.01,1405)})
        self.assertEqual([r['sectors'] for r in parts],[[1,2],[3]])

    def test_train_blind(self):
        spectra={}
        for s in range(8):
            spectra[s]=dict(t=1000.+np.arange(100)/10,step=.1,weight=np.ones(100),
                            weighted=np.zeros(100))
            spectra[s]['weighted'][30]=10
        phases=(np.array([40.,40.]),np.array([1003.,1005.]),np.zeros(2))
        splits=[dict(sectors=list(range(4))),dict(sectors=list(range(4,8)))]
        def evaluate():
            return crossfit({PRIMARY:spectra},splits,phases,np.zeros(1),True)
        _,before,old=evaluate()
        for s in range(4):
            spectra[s]['weighted'][50]=1.e9
            spectra[s]['weighted'][30]=-500.
        _,after,new=evaluate()
        self.assertEqual(before[0],after[0])
        self.assertNotEqual(before[1],after[1])
        self.assertNotEqual(old[0]['held_ppm'],new[0]['held_ppm'])
        self.assertEqual(old[0]['center_btjd'],new[0]['center_btjd'])

    def test_prediction(self):
        curve=dict(t=np.arange(100)/10, step=.1, weight=np.ones(100), weighted=np.arange(100))
        p=np.array([21.,22.,21.])
        t=np.array([2.,3.,5.])
        shifts=np.array([0.,.05,.42])
        for vals,reference in zip(predict(curve,p,t,shifts),gather(curve,p,t,shifts)):
            np.testing.assert_allclose(vals,np.diag(reference))

    def test_time_join(self):
        t=np.arange(7)*.1
        j,ok=pair(t,np.array([-.003,.098,.201,.371,.52]),.1)
        self.assertEqual(list(np.flatnonzero(ok)),[0,1,2,5])
        self.assertEqual(list(j[ok]),[0,1,2,4])

    def test_barycentric_date(self):
        t=4421.452222204971
        self.assertEqual(calendar(t).date(),Time(2457000+t,format='jd',scale='tdb').datetime.date())

    @unittest.skipUnless((CAT/'season_test.csv').exists(),'requires the released timing check')
    def test_rotation_counts(self):
        with np.load(OUT/'season'/'rotations.npz') as data:
            self.assertEqual(len(data['phase']),4001)
            self.assertEqual(data['phase'][0],0.)
            for r in records(CAT/'season_test.csv'):
                n,agree,w,v,score,g,nz=data[r['direction']+'_'+r['product']]
                self.assertAlmostEqual(score[0],float(r['improvement']))
                self.assertAlmostEqual(v[0]/w[0],float(r['height_ppm']))
                self.assertEqual(n[0],int(r['visits']))
                self.assertEqual(agree[0],int(r['signed_visits']))
                self.assertEqual(nz[0],int(r['nonzero_predictions']))
                take=(n[1:]>=4)&(g[1:]>=2)
                self.assertEqual(int(r['controls']),take.sum())
                self.assertEqual(int(r['controls_ge']),int((score[1:][take]>=score[0]).sum()))
