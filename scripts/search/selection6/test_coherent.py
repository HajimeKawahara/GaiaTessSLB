"""Independent checks for the optional orbit-weighted repeat experiment."""
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np

from . import coherent


class CoherentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp=TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder=Path(tmp.name)
        source=Path(__file__).with_name('coherent.cpp')
        subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra','-Werror','-fPIC',
                        '-shared',str(source),'-o',str(cls.folder/'coherent.so')],check=True)
        coherent.library.cache_clear()
        with patch.object(coherent,'OUT',cls.folder):
            coherent.library()
        cls.addClassCleanup(coherent.library.cache_clear)

    def test_grid(self):
        rng=np.random.default_rng(327)
        dt=.02
        t=1787.+np.arange(850)*dt
        t=t[np.arange(len(t))%17!=5]+rng.normal(0.,dt*.025,size=800)
        y=rng.normal(0.,700.,size=len(t))+1800.*np.sin(t/5.)
        n=1660
        step=.01
        width=.245
        half=.8
        s=np.empty((n,2))
        coherent.library().light_grid(t,y,len(t),dt,width,half,step,n,s)
        centers=t[0]+step*np.arange(n)
        self.assertTrue(np.all(s[:40,1]==0.))
        self.assertGreater(np.sum(s[:,1]>0.),1200)
        for i in np.flatnonzero(s[:,1]>0)[::17]:
            use=abs(t-centers[i])<=half
            u=t[use]-centers[i]
            x=(u[:,None]+dt*np.arange(-2,3)/5.)/(width/2)
            profile=np.where(abs(x)<1.,.4+.6*np.sqrt(np.maximum(0.,1.-x*x)),0.).mean(axis=1)
            cols=np.polynomial.polynomial.polyvander(u,2)
            resid=profile-cols@np.linalg.lstsq(cols,profile,rcond=None)[0]
            a=np.linalg.norm(resid)
            np.testing.assert_allclose(s[i],[y[use]@resid/a,a],rtol=2.e-8,atol=5.e-7)

    def test_student_oracle(self):
        # Synthetic series with gaps and an independently evaluated phase grid.
        rng=np.random.default_rng(5102)
        sector=[(72,100.5),(73,126.),(76,215.)]
        t=np.arange(1250)*.02
        fields=[]
        for s,a in sector:
            u=t+a
            f=rng.normal(0.,180.,len(t))
            f[abs((u-107.+2.85)%5.7-2.85)<.1]+=240.
            fields.append((s,u,f,.02))
        headers,values=coherent.build(fields,np.array([.12,.2,.4]),5.7)
        draws=np.array([[5.7,107.,1.,220.],[5.71,107.003,2.,330.],
                        [5.6,107.1,0.,180.],[8.,106.,2.,100.],[90.,105.,0.,200.]])
        phases=np.r_[0.,rng.random(36)]
        scores=coherent.scores(headers,values,draws,28,phases)
        expected=np.zeros_like(scores)
        expected[:,:,2]=-1
        for j,phase in enumerate(phases):
            for k,d in enumerate(draws):
                visits=coherent.retrieve(headers,values,d,phase)
                if len(visits)<3:
                    continue
                expected[j,:,6]+=1
                for sign in (1,-1):
                    m=0 if sign>0 else 1
                    z=sign*np.array([e['snr'] for e in visits])
                    if np.mean(z>0)<.60:
                        continue
                    err=np.array([e['error_ppm'] for e in visits])
                    for f in (.50,1.,1.50):
                        log=2.5*(np.log(4.+z*z)-np.log(4.+(z-d[3]*f/err)**2))
                        trimmed=np.sum(log)-np.max(log)
                        if trimmed>0 and (log>0).sum()>=2:
                            r=expected[j,m]
                            r[0]+=np.expm1(trimmed)/(3.*28)
                            if trimmed>r[1]:
                                r[1:6]=[trimmed,k,f,np.sum(log),len(visits)]
        expected[:,:,0]=np.log1p(expected[:,:,0])
        np.testing.assert_allclose(expected,scores,atol=1.e-11)
        self.assertTrue(scores[0,0,0]>10.)
        reversed_values=values.copy()
        reversed_values[:,0]*=-1
        flip=coherent.scores(headers,reversed_values,draws,28,phases)
        np.testing.assert_allclose(flip,scores[:,::-1],atol=1.e-11)

    def test_flare_and_duplicate(self):
        # A single strong epoch may not sustain a positive prediction.
        header=np.array([[[0.,1.,10.,0.,10.]],[[5.,1.,10.,10.,11.]]])
        grid=np.zeros((20,2))
        grid[:,1]=.01
        grid[5,0]=5.
        grid[10]=[8.,.02]
        hyp=np.array([[5.,0.,0.,500.]])
        visits=coherent.retrieve(header,grid,hyp[0])
        self.assertEqual([e['sector'] for e in visits],[10,11,11])
        result=coherent.scores(header,grid,hyp,1,np.array([0.]))
        self.assertTrue(np.all(result[:,:,0]==0.))
        self.assertEqual(result[0,0,6],1)
        empty=coherent.scores(header*0.,np.empty((0,2)),hyp,1,np.array([0.]))
        self.assertFalse(empty[:,:,6].any())
        with self.assertRaises(ValueError):
            coherent.scores(header,grid[:-1],hyp,1,np.array([0.]))

    def test_chance_counts(self):
        sample=[dict(control_tic=control,new_source=new,no_astro_two_body=new,
                  no_nss_solution=new,three_visits=4,up_score=x,down_score=.1)
                for control,new,x in [('', 'True',3),('', 'False',2),('7','False',10)]]
        scores=np.array([[[r['up_score'],.1],[3.,.2],[0.,.2]] for r in sample])
        with patch.object(coherent,'ROTATIONS',2):
            counts=coherent.summarize(sample,scores)
        self.assertEqual(counts['non_control']['evaluated'],2)
        self.assertEqual(sample[0]['up_non_control_ge'],1.)
        self.assertEqual(sample[0]['up_no_nss_solution_ge'],.5)
        self.assertNotIn('up_no_nss_solution_ge',sample[1])
        self.assertEqual(sample[2]['up_non_control_ge'],0.)
