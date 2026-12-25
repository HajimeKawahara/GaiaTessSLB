"""Tests for blocked timing forecasts and conditioning on coverage."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from . import rank_kernel as rk,transfer_math as tm,epoch_contrast as ec


class Blocked(unittest.TestCase):
    def test_seasons(self):
        tag=lambda s,l,r:(s,'data',(np.array([l,r]),))
        groups=[('x',[tag(1,0.,20.),tag(2,26.,43.),tag(30,708.,730.),tag(25,690.,710.)]),
                ('y',[tag(2,25.,42.),tag(3,133.,146.)])]
        self.assertEqual(tm.seasons(groups),[{1,2,3},{25,30}])

    def test_rotations(self):
        total=np.array([3.,4.,4.,2.])
        count=np.array([3,4,2,0])
        maximum=np.array([1.25,3.,3.,-np.inf])
        parts=np.array([2,3,1,0])
        r,data=tm.metric(total,count,maximum,parts)
        self.assertEqual(r['held_visits'],3)
        self.assertEqual(r['comparison'],1)
        self.assertEqual(r['score_tail'],1.)
        self.assertEqual(r['other_tail'],.5)
        self.assertEqual(data[-1,2],0.)

    def test_no_leak(self):
        t=np.arange(0.,25.,.02)
        y=np.random.default_rng(123).normal(0.,.01,len(t))
        y[abs(t-5.)<.10]+=.08
        a={s:ec.series(t+s*200.,y,.02) for s in [1,2,3]}
        trial=np.array([[10.,5.,0.],[10.008,5.1,.8],[10.,3.,.6]])
        blocks=[rk.mapper(s,'test',x,.2) for s,x in a.items()]
        choices=[({},'foo',1.,trial,None,blocks)]
        shifts={s:np.array([0.,.145,.46,.64]) for s in a}
        with tempfile.TemporaryDirectory() as tmp:
            lib=rk.build(Path(tmp))
            first=tm.selects(choices,{3},lib,shifts,3)
            (z,n,m),events=tm.held_values(choices,{3},first,shifts,0)
            self.assertTrue(all(v['sector']==3 for v in events))
            self.assertGreater(n[0],0)
            blocks[-1].scores[:]=0.
            second=tm.selects(choices,{3},lib,shifts,3)
            self.assertTrue(np.array_equal(first,second))
            (zs,ns,ms),new=tm.held_values(choices,{3},second,shifts,0)
            self.assertTrue(np.all(zs==0.))
            self.assertFalse(np.all(z==0.))
            self.assertTrue(np.array_equal(ns,n))
