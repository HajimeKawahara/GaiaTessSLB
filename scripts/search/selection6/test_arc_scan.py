"""Check the timing envelope, pulse projection and held-visit arithmetic."""
import unittest
import numpy as np
from scripts.pixels.tic52869343 import pulse
from . import arc_frames as frames,arc_math as am,rank_kernel as rk


class ArcTests(unittest.TestCase):
    def test_envelope(self):
        orbit=dict(period_days=28.,center_btjd=1520.,central_width_days=.23,
                   sigma_period=.025,sigma_tc=.05,covariance_pt=-.0001,chi2dof=1.4)
        for n in [-38,-3,0,60]:
            center=orbit['center_btjd']+n*orbit['period_days']
            radius=.23+3*np.sqrt(1.4*(.05**2+.025**2*n*n-.0002*n))
            self.assertEqual(list(frames.coverage(orbit,center+radius-.001,center+radius+.001)),[n])
            self.assertEqual(list(frames.coverage(orbit,center+radius+.001,center+radius+1.)),[])

    def test_project(self):
        t=np.arange(2.,10.,.02)
        h=pulse(t-5.,.2,.02)
        pc=np.random.default_rng(157).normal(size=(len(t),4))
        x=np.column_stack((t,235.*h-50*t+3.*t*t+pc.sum(axis=1),-86*h+5.*pc[:,0],pc))
        r=am.contrast(x,5.,.02,.2,.75)
        self.assertAlmostEqual(r[0]/r[3],235.)
        self.assertAlmostEqual(r[2]/r[5],-86.)
        self.assertIsNone(am.contrast(x,1.,.02,.2,.75))

    def test_held(self):
        rng=np.random.default_rng(71)
        t=np.arange(2.,20.,.05)
        samples=np.column_stack((t,rng.normal(size=(len(t),6))))
        a=am.grid(4,samples,.05,.25,5.)
        b=am.grid(5,samples,.05,.25,5.)
        grid=np.array([[5.,4.,.1],[5.1,5.,.2]])
        options=[(None,None,None,grid,None,[a,b])]
        roll={4:np.array([0.,.3,.7]),5:np.array([0.,.9,.1])}
        picked=np.array([0,1,1])
        v,n,z=am.held(options,np.zeros(3,int),picked,{5},roll,0)
        entries=rk.lookup([b],grid)
        for j,i in enumerate(picked):
            use=entries[entries[:,0]==i]
            exp=[b.scores[(r[2]+int(roll[5][j]*r[4]))%r[4],0] for r in use]
            self.assertEqual(n[j],len(exp))
            self.assertAlmostEqual(v[j],sum(exp))
            self.assertAlmostEqual(z[j],max(exp))
        vis=list(am.selected([b],grid,0,1))
        self.assertAlmostEqual(v[0],sum(q['rank_z'] for q in vis))
        self.assertAlmostEqual(v[0],-sum(q['rank_z'] for q in am.selected([b],grid,0,-1)))

    def test_signed(self):
        entries=[]
        for i,(s,y) in enumerate([(4,-40.),(4,-17.),(7,20.),(8,-8.)]):
            entry=dict(status='measured',sector=s,cycle=i)
            for k in am.LABELS:
                entry.update({k+'_ppm':y,k+'_error':2.})
            entries.append(entry)
        s=am.combine(entries,-1)
        self.assertEqual(s['measured'],4)
        self.assertAlmostEqual(s['target_z'],11.25)
        self.assertEqual(s['joint_agree'],3)
        self.assertAlmostEqual(s['native_elsewhere'],-6/np.sqrt(2))
        self.assertAlmostEqual(s['target_drop1'],2.5/np.sqrt(3))
