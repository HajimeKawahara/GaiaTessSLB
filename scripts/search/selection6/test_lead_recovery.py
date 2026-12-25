"""Protect the sampling units, noise shifts and time reference in the lead test."""
import unittest
from types import SimpleNamespace

import numpy as np

from . import lead_recovery as lr


class Recovery(unittest.TestCase):
    def test_shift_map_gaps_and_duplicates(self):
        grids=[SimpleNamespace(scores=np.zeros(n)) for n in [5,1,3,6]]
        rows=np.array([[0,0,4,0,5,0],[0,1,0,2,3,6],[1,0,4,0,5,0],
                       [1,1,1,2,3,6],[1,2,0,3,6,9],[2,2,5,3,6,9]])
        col,sect,where,size=lr.shifted_cells(grids,rows)
        self.assertEqual(col[0],col[2])
        self.assertEqual(sorted(set(col)),list(range(5)))
        np.testing.assert_array_equal(sect[col],rows[:,3])
        np.testing.assert_array_equal(where[col],rows[:,2])
        np.testing.assert_array_equal(size[col],rows[:,4])

    def test_independent_trim_and_penalty(self):
        grid=np.array([[40.,5.,7.],[40.,6.,.4],[40.,7.,0.]])
        index=np.array([[0],[0],[1],[1],[2]])
        v=np.array([[2.,3.],[9.,4.],[4.,1.],[5.,2.],[40.,50.]])
        answer=np.array([np.sqrt(2.)*4.-.2,1,0])
        lr.check_scores(grid,index,np.arange(5),v,answer)
        with self.assertRaises(AssertionError):
            lr.check_scores(grid,index,np.arange(5),v,answer+[.1,0.,0.])

    def test_clock_labels_are_distinct_from_cycles(self):
        q=dict(period_days=40.75,center_btjd=835.,expected=300.,width=.25)
        best=np.zeros((len(lr.CASES),3,4))
        best[:,0,0]=2.
        best[:,1,0]=3.
        best[:,2,1]=1.
        grid=np.array([[40.75,835.,0.],[40.75+1./(24.*91.),835.,0.]])
        out=list(lr.collect(best,grid,{60:88,63:91},dict.fromkeys(lr.STATES,q)))
        self.assertEqual(len(out),len(lr.CASES)*2)
        self.assertNotIn('error_60_h',out[1])
        self.assertTrue(out[2]['strong'])
        self.assertFalse(out[3]['strong'])
        self.assertAlmostEqual(out[3]['error_60_h'],88./91.)
        self.assertAlmostEqual(out[3]['error_63_h'],1.)
        rows=lr.aggregate(out,{60:88,63:91})
        self.assertEqual(len(rows),16)
        self.assertEqual(rows[1]['strong'],1)
        self.assertAlmostEqual(rows[1]['error_63_h_q50'],.5)
        self.assertAlmostEqual(rows[2]['error_63_h_q50'],0.)
        self.assertEqual(rows[1]['in_pulse_63'],2)
        self.assertEqual(rows[2]['in_pulse_63'],1)

    def test_no_selected_injection_is_allowed(self):
        best=np.zeros((len(lr.CASES),2,4))
        best[:,0,0]=1.
        grid=np.array([[40.75,835.,0.]])
        q=dict(period_days=40.75,center_btjd=835.,expected=300.,width=.25)
        out=list(lr.collect(best,grid,{60:88,63:91},dict.fromkeys(lr.STATES,q)))
        for row in lr.aggregate(out,{60:88,63:91}):
            if row['subset']=='strong':
                self.assertEqual(row['n'],0)
                self.assertNotIn('error_63_h_q50',row)
