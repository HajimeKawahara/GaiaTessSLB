"""Small synthetic checks for the external and empirical spectroscopy tests."""
from unittest import TestCase
import math
import numpy as np
from scipy.interpolate import CubicSpline
from astropy.utils import iers

from . import external_times as times,external_lrs as lrs,external_velocity as vel
from . import check_external as verify,rvs_templates as rt
from . import external_visits as visits,external_nodes as nodes


class Tests(TestCase):
    def test_zero_padded_utc(self):
        self.assertEqual(times.mjd('2020-01-04T05:06:3.1'),times.mjd('2020-01-04T05:06:03.1'))

    def test_barycentric_window(self):
        with iers.conf.set_temp('auto_download',False):
            q=times.timing(dict(ra=10.,dec=25.),59000.,59000.1,59000.2,59000.15)
        self.assertTrue(q['earliest']<q['btjd']<q['alternate']<q['latest'])
        self.assertAlmostEqual(q['alternate_minutes'],72.,7)
        self.assertLess(abs(q['btjd']-2000.6),.008)

    def test_catalogue(self):
        text='#INFO\tservice_protocol=ASU\n'
        for label in visits.TABLES:
            text+='#Name: '+label+'\n'
        text+='_r\tObsID\narcsec\t\n---\t---\n0.99\t1111\n'
        q=visits.parse(text.encode())
        self.assertEqual(q[visits.TABLES[-1]][0]['ObsID'],'1111')
        for bad in [text+'#ERROR\n',text.replace('0.99','8.88'),text.replace(visits.TABLES[0],'x')]:
            with self.assertRaises(AssertionError):
                visits.parse(bad.encode())

    def test_masked_pair(self):
        a=dict(source_id='a',tic_id='b',test_id='c',stage='d',condition='free',sign='1',
               survey='same',velocity=-40.,error=3.,relative=-20.,minimum=-24.,maximum=-19.,
               visit='1',btjd=19.,clean=False)
        b=dict(a,velocity=31.,error=4.,relative=50.,minimum=49.,maximum=56.,visit='2',btjd=50.,clean=True)
        q=vel.difference(a,b)
        self.assertEqual((q['residual'],q['opposite_residual'],q['error']),(1.,141.,5.))
        self.assertEqual((q['minimum'],q['maximum']),(68.,80.))
        self.assertFalse(q['clean'])

    def test_reverse_node(self):
        a=np.array([1.])
        theta=[40.*a,30.*a,0.*a,0.*a,5.*a,0.*a]
        np.testing.assert_allclose(nodes.predict(theta,dict(btjd=5.)),[30.,-30.])
        np.testing.assert_allclose(nodes.predict(theta,dict(btjd=25.)),[-30.,30.])

    def test_scale(self):
        q=vel.parameters(dict(period=100.,eccentricity=.6,omega=.2,tp=5.,cos_i=.6,
                              axis_mas=1.,parallax_mas=10.,delta=0.,converged=True))
        self.assertAlmostEqual(q['semi'],math.tau*vel.AU/1000.)
        t=np.array([0.,5.5,84.])
        np.testing.assert_allclose(vel.prediction(q,None,t),[verify.velocity_at(q,d) for d in t],atol=1.e-8)
        self.assertIsNone(q['gamma'])

    def test_peak(self):
        u=np.array([-400.,-160.2,-1.,0.,1.,85.2,300.,500.])
        scores=-np.square(lrs.VELOCITY[None,:]-u[:,None])
        np.testing.assert_allclose(lrs.peak(scores),np.clip(u,-360.,360.))

    def test_lrs_pair(self):
        rng=np.random.default_rng(10)
        wave=10.**(3.5682+np.arange(3900)*1.e-4)
        x=np.arange(len(wave))
        profile=np.zeros_like(wave)
        for p in rng.uniform(15,3800,230):
            profile+=np.exp(-.5*((x-p)/1.5)**2)
        a=(wave,profile,np.full_like(wave,50.),np.ones_like(wave,bool))
        parts=lrs.bands(a,a)
        self.assertEqual(len(parts),len(lrs.BANDS))
        for v in [-184.,37.,89.]:
            self.assertAlmostEqual(lrs.injection(a,parts,v),v,delta=.5)

    def test_template_profile(self):
        t=np.arange(10.)*3.
        curve=np.cos(math.tau*t/30.)
        x=rt.LAM
        rest=sum(.28*np.exp(-.5*((x-u)/.055)**2) for u in (848.15,850.035,854.444,857.82,866.452))
        for k0 in (-32.,0.,32.):
            v=18.+k0*curve
            f=1.-CubicSpline(x,rest)(x[None,:]/rt.shift(v[:,None]))+.004*(x-855.)
            f[:,120:125]=np.nan
            data=(t,f,np.full(len(f),.1),np.isfinite(f),np.ones(len(f),bool),[])
            ab=rt.normal(rest,data,k0==0.)
            q,_,_=rt.profile(ab,t,curve,32.,20.,15,16255)
            self.assertAlmostEqual(q['free_k'],k0,delta=1.)
            self.assertAlmostEqual(q['free_gamma'],18.,delta=1.)
            self.assertFalse(q['boundary'])
            if k0:
                self.assertEqual(q['above_reverse'],15 if k0>0 else 0)
            else:
                self.assertGreater(q['constant_z'],q['predicted_z'])
