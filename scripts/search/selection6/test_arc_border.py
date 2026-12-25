"""Reject gaps in the detector interior and time-varying support."""
import unittest
import numpy as np

from .arc_rates import rectangle


class Support(unittest.TestCase):
    def test_slices(self):
        for y,x in [(1,0),(4,0),(0,3),(2,2)]:
            ok=np.zeros((8,9,9),bool)
            ok[:,y:,:9-x]=True
            i,j=rectangle(ok)
            self.assertEqual((i,j),(slice(y,9),slice(0,9-x)))
            self.assertTrue(ok[:,i,j].all())
            self.assertEqual(ok[:,i,j].size,ok.sum())

    def test_unfit(self):
        full=np.ones((8,9,9),bool)
        for invalid in [full,~full,full[:0]]:
            with self.assertRaises(ValueError):
                rectangle(invalid)
        for missing in [np.s_[:,0:5,:],np.s_[:,1,1],np.s_[0,:2,:]]:
            damaged=full.copy()
            damaged[missing]=False
            with self.assertRaises(ValueError):
                rectangle(damaged)
