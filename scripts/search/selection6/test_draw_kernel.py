import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
import unittest

import numpy as np

from . import draw_kernel as dk, lens_kernel as lk, rank_kernel as rk


class DrawFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory()
        cls.lib=dk.build(Path(cls.temp.name))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_shared_mass_and_cutoffs(self):
        z=dict(period=np.ones(5)*4.,t0=np.arange(5.),impact=np.array([0.,.3,.4,.5,.6]),
               duration=np.array([.2,.16,.24,.48,.25]),usable_wd=np.array([1,1,0,1,0],bool),
               usable_nsbh=np.array([0,1,1,0,0],bool),amplitude_wd=np.arange(1,6)*1.e-4,
               amplitude_point=np.arange(1,6)*3.e-4)
        x=dk.bank(z)
        self.assertEqual(x.all,5)
        self.assertEqual(x.draw.tolist(),[0,1,1,2])
        self.assertEqual(x.model.tolist(),[0,0,1,1])
        self.assertEqual(x.shape[0],.2)
        self.assertAlmostEqual(x.amp[0],125.)
        self.assertAlmostEqual(x.amp[2]/x.amp[1],3.)
        self.assertTrue(np.all(abs(np.log(x.width/x.shape))<=.5*math.log(dk.FACTOR)))
        z['usable_wd'][:]=False
        z['usable_nsbh'][:]=False
        self.assertEqual(len(dk.bank(z).amp),0)

    def test_kernel_and_shifts(self):
        rng=np.random.default_rng(112996)
        bank=Record(amp=np.array([220.,350.,7.e4,104.,1.,20.,.01]))
        grids=[]
        rolls={}
        for s,size in [(1,33),(4,46),(19,5)]:
            y=rng.normal(0,400,size)
            y[0]=-7.e4
            grids.append(Record(scores=np.empty((size,2)),y=y,error=rng.uniform(40,500,size),sector=s))
            rolls[s]=np.r_[0.,rng.random(37)]
        all_rows=[]
        for k,n in enumerate([0,4,1,2,3,1,2]):
            for j in range(n):
                h=(j+k)%len(grids)
                size=len(grids[h].scores)
                start=sum(len(g.scores) for g in grids[:h])
                all_rows.append([k,j,(11*j+3*k+5)%size,h,size,start])
        entries=np.array(all_rows,dtype=np.int32)
        option=Record(grids=grids,idx=np.arange(7),entries=entries)
        scores,n=dk.evaluate(self.lib,option,bank,rolls)
        self.assertEqual(n.tolist(),[0,4,1,2,3,1,2])
        for shift in range(len(scores)):
            for j,sign in enumerate((1,-1)):
                choices=[]
                for k,amp in enumerate(bank.amp):
                    gains=[]
                    for m,_,i,h,size,_ in entries:
                        if m!=k:
                            continue
                        g=grids[h]
                        row=(i+int(rolls[g.sector][shift]*size))%size
                        gains.append(lk.evidence(sign*g.y[row]/g.error[row],amp/g.error[row]))
                    if gains:
                        a,b,_=lk.score(gains,0.)
                        choices.append([a,b if len(gains)>1 else -np.inf,k])
                for col in range(2):
                    winner=max(choices,key=lambda r:r[col])
                    self.assertAlmostEqual(scores[shift,j,col,0],winner[col],places=10)
                    self.assertEqual(scores[shift,j,col,1],winner[2])
        option.entries=entries[np.isin(entries[:,0],[2,5])]
        best,counts=dk.select(self.lib,[option],bank,rolls)
        self.assertTrue(np.all(np.isneginf(best[:,:,1,0])))
        self.assertEqual(counts.sum(),2)

    def test_overlapping_sectors_and_gap(self):
        grid=Record(start=0.,step=1.,valid=np.array([True,False,True,True,True]),
                    index=np.array([0,0,1,2,3]),scores=np.zeros((4,2)))
        second=Record(start=0.,step=1.,valid=np.ones(5,bool),index=np.arange(5),
                      scores=np.zeros((5,2)))
        e=rk.lookup([grid,second],np.array([[2.,1.],[2.,0.]]))
        self.assertEqual(e[:,:4].tolist(),[[0,1,2,0],[0,0,1,1],[1,0,0,0],[1,1,1,0],[1,2,3,0]])
