"""Numerical checks for the two-sign Gaia timing scan."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from . import rank_kernel as rk
from .epoch_contrast import series


class LocalRanks(unittest.TestCase):
    @staticmethod
    def example():
        x=dict(period_days=45.,center_btjd=810.,sigma_period=.0023,sigma_tc=.024,
               chi2dof=1.7,covariance_pt=-.00001,central_width_days=.12,source_id='282151499001334001')
        return x

    def test_geometry(self):
        q=self.example()
        grid,stats=rk.ellipse(q,1400,4700)
        self.assertEqual(stats['points'],len(grid))
        self.assertTrue(np.array_equal(grid[0],[45.,810.,0.]))
        dp,dt,z=grid.T
        x=np.array([dp-dp[0],dt-dt[0]])
        cov=np.array([[.0023**2,-.00001],[-.00001,.024**2]])*1.7
        self.assertTrue(np.allclose(np.sum(x*np.linalg.solve(cov,x),axis=0),z))
        self.assertLessEqual(max(z),9.)
        self.assertAlmostEqual(np.mean(z),4.5,delta=.04)

    def test_kernel(self):
        t=np.arange(0,27.,.02)+.001
        y=np.random.default_rng(321).normal(0.,.001,len(t))
        y[abs(t-4.)<.1]+=.005
        y[abs(t-9.)<.1]-=.005
        curves=[rk.mapper(j,'test',series(t+j*20.,y,.02),.2) for j in (1,2)]
        self.assertTrue(all(c is not None for c in curves))
        row=curves[0]
        self.assertGreater(row.scores[np.argmin(abs(row.center-24)),0],2.5)
        self.assertGreater(row.scores[np.argmin(abs(row.center-29)),1],2.5)
        tests=np.column_stack([np.linspace(4.99,5.01,128),np.linspace(3.7,4.4,128),
                               np.linspace(0.,.81,128)])
        rolls={1:np.array([0.,.8728,.1,.75]),2:np.array([0.,.188,.5,.25])}
        with tempfile.TemporaryDirectory() as d:
            lib=rk.build(Path(d))
            got,e,tally=rk.search(lib,curves,tests,rolls)
        self.assertLessEqual(max(tally),10)
        self.assertEqual(len(set(map(tuple,e[:,:2]))),len(e))
        for j in range(len(got)):
            for col in range(2):
                scores=[]
                for m,(p,c,d2) in enumerate(tests):
                    points=[]
                    for _,k,i,h,size,_ in e[e[:,0]==m]:
                        g=curves[h]
                        self.assertLessEqual(abs(c+k*p-g.center[i]),.5001*g.step)
                        points.append(g.scores[(i+int(size*rolls[g.sector][j]))%size,col])
                    scores.append(rk.score(np.array(points),d2)[0])
                self.assertAlmostEqual(max(scores),got[j,col,0])
                self.assertEqual(np.argmax(scores),got[j,col,1])

    def test_gap(self):
        t=np.arange(11.,35.,.02)
        t=t[abs(t-20.)>1.5]
        y=np.sin(t)
        g=rk.mapper(1,'survey',series(t,y,.02),.2)
        grid=np.array([[28.,20.,0.],[28.,25.,0.]])
        e=rk.lookup([g],grid)
        self.assertEqual(e.shape,(1,6))
        self.assertEqual(e[0,0],1)
        self.assertIsNone(rk.mapper(1,'survey',series(t,y,.02),.05))
